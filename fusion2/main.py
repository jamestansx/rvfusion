from parser import *
from radar import *

import matplotlib.pyplot as plt

ev = TimeEvent()
tracker = RadarTracker()

if __name__ == "__main__":
    parse_radar_csv("./frames_latest.csv", ev)
    parse_cam_csv("./cam_tracker.csv", ev)

    for t in sorted(ev):
        r_meas = [v.data for v in ev[t] if v.type == Sources.Radar]
        tracker.update(t, r_meas)

    plt.figure(figsize=(10, 6))
    for trk_id, history in tracker.track_history.items():
        # history is list of (timestamp, x, y)
        xs = [pos[1] for pos in history]
        ys = [pos[2] for pos in history]
        plt.plot(xs, ys, marker='o', markersize=1, label=f'Track {trk_id}')

    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('Track trajectories')
    plt.legend()
    plt.grid(True)
    plt.show()

