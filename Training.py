import traci
import traci.constants as tc
import numpy as np
import random
import os
import multiprocessing
import csv

# --- SUMO Configuration ---
SUMO_BINARY = "sumo"
SUMOCFG = "file.sumocfg"

# --- AI Hyperparameters ---
ALPHA = 0.1
GAMMA = 0.9
EPSILON_START = 0.3
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995
EVAL_PERIOD = 5
MIN_GREEN_TIME = 40
MAX_GREEN_TIME = 90
MAX_STEPS = 10000

# --- Simulation parameters ---
num_phases = 4
num_states = 15
incoming_lane = ["-E2_0", "-E2_1", "-E2_2", "E2_0", "E2_1", "E2_2", "-E1_0", "E1_0"]


def discretize(val, max_len=50):
    return min(int(val / 5), num_states - 1)


def get_state(traffic_light_id):
    total_wait = 0
    for lane_id in incoming_lane:
        total_wait += traci.lane.getLastStepHaltingNumber(lane_id)
    avg_wait = total_wait / max(1, len(incoming_lane))
    state = discretize(avg_wait)
    current_phase = traci.trafficlight.getPhase(traffic_light_id)
    return state, current_phase


def calculate_reward():
    waits = np.array([traci.lane.getLastStepHaltingNumber(l) for l in incoming_lane])
    mean_wait = waits.mean()
    std_wait = waits.std()
    reward = -(mean_wait + std_wait)
    longest_wait = max(traci.lane.getWaitingTime(l) for l in incoming_lane)
    reward -= 0.5 * longest_wait
    return reward

def combined_state_index(state, phase):
    return state * num_phases + phase

def run_worker(proc_id, episode, episode_per_worker, q_table, epsilon, evaluate):
    print(f"Worker {proc_id + 1}: running episode {episode + 1}/{episode_per_worker}")
    traffic_light_id = "clusterJ11_J12"
    sumoCmd = [
        SUMO_BINARY, "-c", SUMOCFG,
        "--no-step-log", "true",
        "--no-warnings", "true",
        "--duration-log.disable", "true",
        "--error-log", "NUL",
        "--step-length", "1.0",
        "--scale", "1.0",
    ]
    traci.start(sumoCmd, label=f"sim_{proc_id}_{episode}")
    conn = traci.getConnection(f"sim_{proc_id}_{episode}")

    conn.trafficlight.setPhase(traffic_light_id, 0)
    current_phase_duration = 0
    step = 0

    total_wait_collector = []

    while conn.simulation.getMinExpectedNumber() > 0 and step < MAX_STEPS:
        state, old_phase = get_state(traffic_light_id)
        s_idx = combined_state_index(state, old_phase)

        epsilon = EPSILON_START * (EPSILON_DECAY ** episode)
        epsilon = max(EPSILON_MIN, epsilon)
        if random.random() < epsilon:
            action = random.randint(0, num_phases - 1)
        else:
            action = np.argmax(q_table[s_idx, :])

        if current_phase_duration < MIN_GREEN_TIME:
            action = old_phase
        elif current_phase_duration >= MAX_GREEN_TIME:
            q_values = q_table[s_idx, :].copy()
            q_values[old_phase] = -np.inf
            action = np.argmax(q_values)

        if action != old_phase:
            conn.trafficlight.setPhase(traffic_light_id, action)
            current_phase_duration = 0

        conn.simulationStep()
        step += 1
        current_phase_duration += 1

        waits = [traci.lane.getLastStepHaltingNumber(l) for l in incoming_lane]
        total_wait_collector.append(sum(waits))

        new_state, new_phase = get_state(traffic_light_id)
        new_s_idx = combined_state_index(new_state, new_phase)

        if not(new_s_idx == s_idx and action == old_phase) and not(evaluate):
            reward = np.tanh(calculate_reward()/10)
            old_q = q_table[s_idx, action]
            max_future_q = np.max(q_table[new_s_idx, :])
            q_table[s_idx, action] = old_q + ALPHA * (reward + GAMMA * max_future_q - old_q)
                    
    conn.close()
    avg_wait = np.mean(total_wait_collector) if total_wait_collector else 0
    return q_table, avg_wait

def worker(proc_id, episodes_per_worker):
    mix = num_states*num_phases
    if os.path.exists("q_table.npy"):
        q = np.load("q_table.npy")
    else:
        q = np.zeros((mix,num_phases))

    epsilon = EPSILON_START

    with open(f"eval_worker_{proc_id}.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode","avg_wait"])

        for ep in range(episodes_per_worker):

            q, _ = run_worker(proc_id, ep, episodes_per_worker, q, epsilon, evaluate=False)

            epsilon = max(EPSILON_MIN, epsilon*EPSILON_DECAY)

            if (ep+1) % EVAL_PERIOD == 0:
                _, eval_wait = run_worker(proc_id, ep, episodes_per_worker, q, epsilon, evaluate=True)
                w.writerow([ep+1, eval_wait])

        np.save(f"q_table_worker_{proc_id}.npy", q)

def merge_results(n_workers):
    tables = []
    for i in range(n_workers):
        path = f"q_table_worker_{i}.npy"
        if os.path.exists(path):
            tables.append(np.load(path))
        else:
            print(f"Warning: missing {path}")
    if not tables:
        print("No worker tables found.")
        return
    q_final = np.mean(tables, axis=0)
    np.save("q_table.npy", q_final)
    print("Merged final Q-table.")


if __name__ == "__main__":
    core_usage = min(int(input(f"How many cores will be used (max:{multiprocessing.cpu_count()}) : ")), multiprocessing.cpu_count())
    n_episode = int(input("How many episode will be runned : "))
    episodes_per_worker = []

    base = n_episode // core_usage
    extra = n_episode % core_usage

    procs = []
    for i in range(core_usage):
        if i < extra:
            eps = base + 1
        else:
            eps = base

        p = multiprocessing.Process(target=worker, args=(i, eps))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()

    merge_results(core_usage)
    input("Parallel training complete.\nAffirm to end this program")
