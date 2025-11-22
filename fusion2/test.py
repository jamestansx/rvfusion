import pandas as pd
import matplotlib.pyplot as plt

# Load CSV data
df = pd.read_csv('../fusion/frames_latest.csv', parse_dates=['timestamp'])

# Group by id
groups = df.groupby('id')

plt.figure(figsize=(10, 6))

for track_id, group in groups:
    plt.plot(group['x'], group['y'], marker='o', markersize=1, label=f'ID {track_id}')

plt.xlabel('X Position')
plt.ylabel('Y Position')
plt.title('Trajectory plot grouped by ID')
plt.legend()
plt.grid(True)
plt.show()
