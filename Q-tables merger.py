import numpy as np
import os

tables = []
i = 0
while i < 10:
    path = f"q_table_worker_{i}.npy"
    if os.path.exists(path):
        tables.append(np.load(path))
    else:
        print(f"Warning: missing {path}")
    i += 1
q_final = np.mean(tables, axis=0)
np.save("q_table.npy", q_final)
print("Merged final Q-table.")