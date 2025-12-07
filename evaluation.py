import traci
import numpy as np
import time
import csv

MIN_GREEN_TIME = 40
MAX_GREEN_TIME = 90

sumoBinary = "sumo"
sumoCmd = [
    sumoBinary,
    "-c", "file.sumocfg",
    "--no-step-log", "true",
    "--step-length", "1.0",
    "--scale", "1.0",
]

q_table = np.load("q_table.npy")

num_phases = 4
num_states = 10
incoming_lane = ["-E2_0", "-E2_1", "-E2_2", "E2_0", "E2_1", "E2_2", "-E1_0", "E1_0"]

def discretize(val, max_len=50):
    return min(int(val / 5), num_states - 1)

def combined_state_index(state, phase):
    return state * num_phases + phase

def get_state(tl_id):
    total_wait = 0
    for lane_id in incoming_lane:
        total_wait += traci.lane.getLastStepHaltingNumber(lane_id)
    avg_wait = total_wait / max(1, len(incoming_lane))
    state = discretize(avg_wait)
    current_phase = traci.trafficlight.getPhase(tl_id)
    return state, current_phase

if __name__ == "__main__":
    tl = "clusterJ11_J12"
    traci.start(sumoCmd)

    real_phases = traci.trafficlight.getCompleteRedYellowGreenDefinition(tl)[0].phases
    real_n = len(real_phases)
    phase_map = {i: i % num_phases for i in range(real_n)}
    reverse_map = {i: i % real_n for i in range(num_phases)}

    total_wait_collector = []
    
    w = csv.writer(open(f"eval_worker(new).csv","w",newline=""))
    w.writerow(["episode","avg_wait"])

    traci.trafficlight.setPhase(tl, 0)

    current_phase_duration = 0
    Step = 0

    while traci.simulation.getMinExpectedNumber() > 0 and Step < 10000:
        state, phase = get_state(tl)
        s_idx = combined_state_index(state, phase)

        act = np.argmax(q_table[s_idx, :])

        if current_phase_duration < MIN_GREEN_TIME:
            act = phase
        elif current_phase_duration >= MAX_GREEN_TIME:
            qv = q_table[s_idx, :].copy()
            qv[phase] = -np.inf
            act = int(np.argmax(qv))

        mapped = reverse_map[act]
        traci.trafficlight.setPhase(tl, mapped)

        waits = [traci.lane.getLastStepHaltingNumber(l) for l in incoming_lane]
        total_wait_collector.append(sum(waits))

        traci.simulationStep()
        Step += 1

        current_phase_duration = 0 if act != phase else current_phase_duration + 1
        time.sleep(0.001)

    eval_wait = np.mean(total_wait_collector)
    w.writerow([1, eval_wait])
    
    traci.close()

    traci.start(sumoCmd)
    total_wait_collector=[]
    while traci.simulation.getMinExpectedNumber() > 0 and Step < 20000:
        waits = [traci.lane.getLastStepHaltingNumber(l) for l in incoming_lane]
        total_wait_collector.append(sum(waits))

        traci.simulationStep()
        Step += 1
        time.sleep(0.001)

    eval_wait = np.mean(total_wait_collector)
    w.writerow([2, eval_wait])

    traci.close()
