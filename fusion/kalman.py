import csv
import math
import numpy as np
import subprocess

from datetime import datetime, timedelta
from dataclasses import dataclass, field
from filterpy.kalman import ExtendedKalmanFilter
from filterpy.common import Q_discrete_white_noise
from typing import Optional

@dataclass
class Radar:
    timestamp: datetime
    range: Optional[float] = None
    azimuth: Optional[float] = None
    velocity: Optional[float] = None
    keyframe: bool = field(init=False)

    def __post_init__(self):
        self.keyframe = self.range is None or self.azimuth is None or self.velocity is None

    def rad(self):
        if self.keyframe:
            return None
        rad = math.radians(self.azimuth)
        rad = math.atan2(math.sin(rad), math.cos(rad))
        return float(rad)

    def x(self):
        if self.keyframe:
            return None
        return self.range * math.cos(self.rad())

    def y(self):
        if self.keyframe:
            return None
        return self.range * math.sin(self.rad())

    def vx(self):
        if self.keyframe:
            return None
        return self.velocity * math.cos(self.rad())

    def vy(self):
        if self.keyframe:
            return None
        return self.velocity * math.sin(self.rad())


class Track:
    _id = 0

    def __init__(self, radar: Radar, timestamp: datetime):
        Track._id += 1
        self.id = Track._id
        self.last_timestamp = timestamp
        self.time_since_update = 0
        self.hits = 1
        self.age = 1

        # ---- EKF initialization ----
        rad = radar.rad()
        vx = radar.vx()
        vy = radar.vy()

        self.kf = ExtendedKalmanFilter(dim_x=4, dim_z=3)

        # initial state
        self.kf.x = np.array([
            [radar.range * math.cos(rad)],
            [radar.range * math.sin(rad)],
            [vx],
            [vy]
        ])

        # covariance
        self.kf.P = np.eye(4)

        # measurement noise
        self.kf.R = np.diag([
            0.5**2,            # range
            (2.5/100)**2,      # angle
            0.1**2             # radial velocity
        ])

    def predict(self, dt):
        self.kf.F = np.array([
            [1., 0., dt, 0.],
            [0., 1., 0., dt],
            [0., 0., 1., 0.],
            [0., 0., 0., 1.]
        ])

        self.kf.Q = Q_discrete_white_noise(
            2, dt=dt, order_by_dim=False, block_size=2, var=0.9**2
        )

        self.kf.predict()
        self.age += 1
        self.time_since_update += 1

    def update(self, radar: Radar):
        z = np.array([
            [radar.range],
            [radar.rad()],
            [radar.velocity]
        ])

        self.kf.update(z, hx_jab, hx)
        self.hits += 1
        self.time_since_update = 0

    def get_position(self):
        """Return Cartesian x,y for matching/tracking."""
        return self.kf.x[0, 0], self.kf.x[1, 0]

from scipy.optimize import linear_sum_assignment

class Tracker:
    def __init__(self, dist_thresh=3.0, max_age=5, min_hits=2):
        self.tracks = []
        self.dist_thresh = dist_thresh
        self.max_age = max_age
        self.min_hits = min_hits

    def _distance_matrix(self, tracks, detections):
        T = len(tracks)
        D = len(detections)
        M = np.zeros((T, D))

        for i, trk in enumerate(tracks):
            tx, ty = trk.get_position()
            for j, det in enumerate(detections):
                dx, dy = det.x(), det.y()
                M[i, j] = math.hypot(tx - dx, ty - dy)

        return M

    def update(self, detections, timestamp):
        # ---------------------------
        # 1. Predict all tracks
        # ---------------------------
        for trk in self.tracks:
            dt = abs((timestamp - trk.last_timestamp).total_seconds())
            trk.last_timestamp = timestamp
            trk.predict(dt)

        if len(self.tracks) == 0:
            # Create new tracks for all detections
            for det in detections:
                self.tracks.append(Track(det, timestamp))
            return self.tracks

        # ---------------------------
        # 2. Association
        # ---------------------------
        cost_matrix = self._distance_matrix(self.tracks, detections)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched, unmatched_tracks, unmatched_detections = [], [], []

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] > self.dist_thresh:
                unmatched_tracks.append(r)
                unmatched_detections.append(c)
            else:
                matched.append((r, c))

        # Remaining unmatched
        for t in range(len(self.tracks)):
            if t not in [m[0] for m in matched] and t not in unmatched_tracks:
                unmatched_tracks.append(t)

        for d in range(len(detections)):
            if d not in [m[1] for m in matched] and d not in unmatched_detections:
                unmatched_detections.append(d)

        # ---------------------------
        # 3. Update matched tracks
        # ---------------------------
        for trk_idx, det_idx in matched:
            self.tracks[trk_idx].update(detections[det_idx])

        # ---------------------------
        # 4. Create new tracks
        # ---------------------------
        for det_idx in unmatched_detections:
            self.tracks.append(Track(detections[det_idx], timestamp))

        # ---------------------------
        # 5. Delete old tracks
        # ---------------------------
        self.tracks = [
            trk for trk in self.tracks
            if trk.time_since_update <= self.max_age
        ]

        return self.tracks

# Retrieve timestamp from camera
start_time = datetime.fromisoformat("2025-11-08T18:04:57.886515Z")
video_file = "./data/2025-11-08T18:04:57.886515/camera_frames.mkv"
pts_file = "./pts_times.log"
pts_times = []
# with open(pts_file, "r") as f:
#     pts_times = list(map(lambda x: timedelta(seconds=float(x.strip())) + start_time, f.readlines()))
# measurements = [Radar(time) for time in pts_times]
measurements = []

# Get the radar points
# filename = "./frames_latest.csv"
filename = "./frames_4.csv"
with open(filename, "r", newline='') as f:
    reader = csv.DictReader(f)
    for r in reader:
        measurements.append(Radar(
                    datetime.fromisoformat(r["timestamp"]),
                    r["range"] and float(r["range"]),
                    r["azimuth"] and float(r["azimuth"]),
                    r["velocity"] and float(r["velocity"])))


measurements = sorted(measurements, key = lambda x: x.timestamp)

for i in measurements:
    print(f"{i.timestamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ")} ", end='')
    if not i.keyframe:
        print(f"{i.range:.3f}, {i.azimuth:.3f}, {i.velocity:.3f}")
    else:
        print()

init_data = measurements.pop(0)
last_timestamp = init_data.timestamp

def F(dt):
    return np.array([[1., 0., dt, 0.],
                     [0., 1., 0., dt],
                     [0., 0., 1., 0.],
                     [0., 0., 0., 1.]])

def hx(state):
    x = state[0][0]
    y = state[1][0]
    vx = state[2][0]
    vy = state[3][0]

    return np.array([[math.hypot(x, y)],
                     [math.atan2(y, x)],
                     [(x*vx + y*vy)/math.hypot(x, y)]])

def hx_jab(state):
    x = state[0][0]
    y = state[1][0]
    vx = state[2][0]
    vy = state[3][0]

    r2 = x**2 + y**2
    r = np.sqrt(r2)

    return np.array([[x/r,   y/r,  0., 0.],
                     [-y/r2, x/r2, 0., 0.],
                     [y*(y*vx - x*vy)/r**3, x*(x*vy - vx*y)/r**3, x/r, y/r]])

# kf = ExtendedKalmanFilter(dim_x=4, dim_z=3)
#
# range = init_data.range
# rad = init_data.rad()
# velocity = init_data.velocity
#
#
#
# kf.x = np.array([[range*math.cos(rad)],
#                  [range*math.sin(rad)],
#                  [velocity*math.cos(rad)],
#                  [velocity*math.sin(rad)]])
# kf.P = np.eye(4)
# kf.R = np.diag([0.5**2, (2.5/100)**2, 0.1**2])
#
# print("-----------------------------------")
# print("Timestamp,X,Y,Vx,Vy")
# outputs = []
# for i in measurements:
#     dt = math.fabs((i.timestamp - last_timestamp).total_seconds())
#     last_timestamp = i.timestamp
#
#     kf.Q = Q_discrete_white_noise(2, dt=dt, order_by_dim=False, block_size=2, var=0.9**2)
#     kf.F = F(dt)
#
#     kf.predict()
#
#     if not i.keyframe:
#         # update
#         z = np.array([[i.range], [i.rad()], [i.velocity]])
#         kf.update(z, hx_jab, hx)
#
#     if i.keyframe:
#         print(f"{i.timestamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ")},{kf.x[0][0]},{kf.x[1][0]},{kf.x[2][0]},{kf.x[3][0]}")
#         outputs.append(kf.x)
#
# # Plot out the states
# kf_x = []
# kf_y = []
# meas_x = []
# meas_y = []
#
# for state in outputs:
#     # Kalman filter state
#     kf_x.append(float(state[0]))
#     kf_y.append(float(state[1]))
#
# for radar in measurements:
#     # Measurement (skip keyframe / invalid readings)
#     if radar.x() is None or radar.y() is None:
#         meas_x.append(None)
#         meas_y.append(None)
#     else:
#         meas_x.append(radar.x())
#         meas_y.append(radar.y())
#
#
# import matplotlib.pyplot as plt
#
# plt.figure(figsize=(8, 6))
#
# # Raw radar measurements
# plt.scatter(meas_x, meas_y, label="Radar measurement", s=1)
#
# # Kalman filter trajectory
# plt.scatter(kf_x, kf_y, label="KF state", s=1)
#
# plt.xlabel("X (meters)")
# plt.ylabel("Y (meters)")
# plt.title("Kalman Filter State vs Radar Measurement")
# plt.legend()
# plt.grid(True)
# plt.axis("equal")  # keeps scale equal
# plt.show()



# ----------------------------------------

tracker = Tracker()

outputs = []

print("Timestamp,X,Y,Vx,Vy")
for m in measurements:
    if not m.keyframe:
        tracks = tracker.update([m], m.timestamp)
    else:
        tracks = tracker.update([], m.timestamp)

    # save track states when needed
    if m.keyframe:
        for trk in tracks:
            print(f"{trk.last_timestamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ")},{trk.kf.x[0, 0]},{trk.kf.x[1, 0]},{trk.kf.x[2, 0]},{trk.kf.x[3, 0]}")
            outputs.append((trk.id, trk.kf.x.copy()))


# Build track trajectories from outputs
track_history = {}

for tid, state in outputs:
    x = float(state[0])
    y = float(state[1])

    if tid not in track_history:
        track_history[tid] = []

    track_history[tid].append((x, y))

import matplotlib.pyplot as plt

def plot_tracks(track_history):
    plt.figure(figsize=(8, 6))

    for track_id, points in track_history.items():
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]

        plt.scatter(xs, ys, label=f"Track {track_id}")
        plt.scatter(xs[-1], ys[-1])    # last position

    plt.xlabel("Radar X (m)")
    plt.ylabel("Radar Y (m)")
    plt.title("Radar Track Trajectories")
    plt.legend()
    plt.grid(True)
    plt.axis("equal")
    plt.show()


meas_x = []
meas_y = []
for radar in measurements:
    # Measurement (skip keyframe / invalid readings)
    if radar.x() is None or radar.y() is None:
        meas_x.append(None)
        meas_y.append(None)
    else:
        meas_x.append(radar.x())
        meas_y.append(radar.y())

plot_tracks(track_history)

