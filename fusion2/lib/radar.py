import math
import numpy as np
import cv2

from filterpy.kalman import ExtendedKalmanFilter
from filterpy.common import Q_discrete_white_noise


def process_noise(dt):
    return Q_discrete_white_noise(2, dt=dt, order_by_dim=False, block_size=2, var=0.9**2)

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

class RadarTrack:
    __id = 0

    def __init__(self, ts, meas, H):
        self.H = H
        RadarTrack.__id += 1
        self.id = RadarTrack.__id
        self.last_timestamp = ts
        self.time_since_update = ts

        self.kf = ExtendedKalmanFilter(dim_x=4, dim_z=3)

        self.kf.P = np.eye(4)

        self.kf.x = np.array([
            [meas.x()],
            [meas.y()],
            [meas.vx()],
            [meas.vy()],
        ])

        self.kf.R = np.diag([
            0.5**2,
            (2.5/100)**2,
            0.1**2,
        ])

        self.cam_track = {}

    def predict(self, ts):
        dt = math.fabs((ts - self.last_timestamp).total_seconds())
        self.last_timestamp = ts

        self.kf.Q = process_noise(dt)
        self.kf.F = F(dt)
        self.kf.predict()

    def update(self, meas, ts):
        z = np.array([
            [meas.range],
            [meas.radian()],
            [meas.velocity],
        ])

        self.kf.update(z, hx_jab, hx)
        self.time_since_update = ts

    def is_expired(self, ts, threshold):
        return threshold <= (ts - self.time_since_update).total_seconds()

    def get_state(self):
        return self.kf.x.reshape(1, -1)

    def project_to_pixel(self):
        x, y = self.kf.x[0:2, 0]
        uv = self.H @ np.array([x, y, 1])
        uv /= uv[2]
        return int(uv[0]), int(uv[1])

    def project_to_pixel2(self, x, y):
        pt = np.array([[x, y]], dtype=np.float32).reshape(-1,1,2)
        projected = cv2.perspectiveTransform(pt, self.H)
        x, y = projected[0,0]
        return x, y

    def annontate_frame(self, frame, marker_size=6, color=(0, 255, 0), font_size=0.6):
        u, v = self.project_to_pixel()

        cv2.circle(frame, (u, v), marker_size, color, 2)

        cv2.putText(frame, f"id {self.id}", (u, v-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    def add_camera_track(self, t, c_meas):
        self.cam_track[t] = c_meas

from lib.hungarian import associate_tracks, associate_cam

class RadarTracker:
    def __init__(self, H):
        self.active_tracks = []
        self.track_history = {}

        self.H = H

    def project_to_pixel(self, x, y):
        uv = self.H @ np.array([x, y, 1])
        uv /= uv[2]
        return int(uv[0]), int(uv[1])

    def update(self, ts, detections):
        if len(self.active_tracks) == 0:
            for det in detections:
                self.active_tracks.append(RadarTrack(ts, det, self.H))
            return np.empty((0, 5))

        for trk in self.active_tracks:
            trk.predict(ts)

        assignments, unassigned_tracks, unassigned_detections = associate_tracks(self.active_tracks, detections)

        for track_idx, det_idx in assignments:
            track = self.active_tracks[track_idx]
            detection = detections[det_idx]
            track.update(detection, ts)


        for trk in self.active_tracks:
            pos = trk.kf.x[:2].flatten()  # x and y
            if trk.id not in self.track_history:
                self.track_history[trk.id] = []
            self.track_history[trk.id].append((ts, pos[0], pos[1]))


        for det_idx in unassigned_detections:
            self.active_tracks.append(RadarTrack(ts, detections[det_idx], self.H))

        self.active_tracks = [
            trk for i, trk in enumerate(self.active_tracks)
            if i not in unassigned_tracks or not trk.is_expired(ts, 1/9.0)
        ]

        ret = []
        for trk in self.active_tracks:
            state = trk.get_state()[0]
            ret.append(np.concatenate((state, [trk.id])).reshape(1, -1))

        return np.concatenate(ret) if len(ret) > 0 else np.empty((0, 5))

    def match_camera(self, ts, detections):
        if len(self.active_tracks) == 0:
            return # nothing to match

        assignments, unassigned_tracks, unassigned_detections = associate_cam(self.active_tracks, detections)

        for track_idx, det_idx in assignments:
            track = self.active_tracks[track_idx]
            detection = detections[det_idx]
            track.add_camera_track(ts, detection)



####################################################################
# AI Generated Experiment

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.stats import chi2
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter
from filterpy.common import Q_discrete_white_noise

# ---------------------------
# Small helper dataclasses
# ---------------------------
@dataclass
class RadarCluster:
    """
    Representative output of cluster merging.
    x_vec: 4x1 numpy column [x, y, vx, vy]
    P: 4x4 covariance for that x_vec
    members: list of original Radar objects
    timestamp: datetime
    """
    x_vec: np.ndarray    # shape (4,1)
    P: np.ndarray        # shape (4,4)
    members: list
    timestamp: datetime

# ---------------------------
# Utility functions
# ---------------------------
def maha_sq(y: np.ndarray, S: np.ndarray) -> float:
    """Compute squared Mahalanobis robustly: y (n,1), S (n,n)."""
    try:
        c, low = cho_factor(S, check_finite=False)
        v = cho_solve((c, low), y, check_finite=False)
        d2 = float(y.T @ v)
        return max(0.0, d2)
    except LinAlgError:
        Sinv = np.linalg.pinv(S)
        d2 = float(y.T @ Sinv @ y)
        return max(0.0, d2)

def chi2_threshold(dim_z:int, gate_prob:float=0.99) -> float:
    return float(chi2.ppf(gate_prob, df=dim_z))

# ---------------------------
# Single radar track (linear KF)
# ---------------------------
class RadarTrack2:
    _id_counter = 0

    def __init__(self, cluster: RadarCluster, init_timestamp: datetime,
                 process_var: float = 1.0):
        """
        Initialize a track from a merged RadarCluster (x_vec 4x1, P 4x4).
        state vector: [x, y, vx, vy]^T
        measurement vector: z = [x, y, vx, vy] (we assume cluster provides full-state)
        """
        RadarTrack2._id_counter += 1
        self.id = RadarTrack2._id_counter

        # Kalman filter (linear)
        self.kf = KalmanFilter(dim_x=4, dim_z=4)
        # initialize state
        self.kf.x = cluster.x_vec.astype(float).reshape(4,1).copy()
        # covariance: initialize from cluster P (but inflate a bit)
        self.kf.P = cluster.P.astype(float).copy()

        # measurement matrix: identity (we measure full state)
        self.kf.H = np.eye(4)
        # measurement noise R will be set per-update from cluster.P (or you can keep default)
        self.kf.R = cluster.P.copy()

        # process noise Q will be set per-predict using Q_discrete_white_noise
        self.process_var = float(process_var)

        # bookkeeping
        self.last_update = init_timestamp
        self.last_predict = init_timestamp
        self.age = 1
        self.hits = 1
        self.misses = 0
        self.history = [(init_timestamp, float(self.kf.x[0,0]), float(self.kf.x[1,0]))]

    def predict(self, timestamp: datetime):
        dt = (timestamp - self.last_predict).total_seconds()
        if dt <= 0:
            dt = 1e-6
        # F for CV 4-state
        F = np.array([[1., 0., dt, 0.],
                      [0., 1., 0., dt],
                      [0., 0., 1., 0.],
                      [0., 0., 0., 1.]])
        self.kf.F = F
        # process noise: model per 2D block
        Q = Q_discrete_white_noise(dim=2, dt=dt, var=self.process_var, block_size=2, order_by_dim=False)
        self.kf.Q = Q
        self.kf.predict()
        self.last_predict = timestamp
        self.age += 1
        self.misses += 1
        # append predicted position to history (optional)
        self.history.append((timestamp, float(self.kf.x[0,0]), float(self.kf.x[1,0])))

    def update(self, cluster: RadarCluster, timestamp: datetime):
        # measurement z (4x1)
        z = cluster.x_vec.reshape(4,1).astype(float)
        # use cluster covariance as measurement noise
        self.kf.R = cluster.P.copy()
        self.kf.update(z)
        self.last_update = timestamp
        self.hits += 1
        self.misses = 0
        # store history
        self.history.append((timestamp, float(self.kf.x[0,0]), float(self.kf.x[1,0])))

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (x (4x1), P (4x4))"""
        return self.kf.x.copy(), self.kf.P.copy()

    def mahalanobis_to_cluster(self, cluster: RadarCluster) -> float:
        """
        Compute Mahalanobis squared between predicted measurement (H x) and cluster z,
        using S = H P H^T + R_cluster
        """
        z = cluster.x_vec.reshape(4,1).astype(float)
        z_pred = (self.kf.H @ self.kf.x).reshape(4,1)
        y = z - z_pred
        S = self.kf.H @ self.kf.P @ self.kf.H.T + cluster.P
        return maha_sq(y, S)

    def is_expired(self, timestamp: datetime, max_miss_seconds: float = 2.0) -> bool:
        """Track expiration policy"""
        return (timestamp - self.last_update).total_seconds() > max_miss_seconds

# ---------------------------
# Tracker manager
# ---------------------------
class RadarTracker2:
    def __init__(self,
                 process_var: float = 1.0,
                 gate_prob: float = 0.99,
                 max_miss_seconds: float = 2.0,
                 create_if_unmatched: bool = True):
        """
        process_var: process noise variance param for Q
        gate_prob: chi2 gate probability
        max_miss_seconds: how long to keep track without radar updates
        """
        self.tracks: List[RadarTrack2] = []
        self.process_var = process_var
        self.gate_prob = gate_prob
        self.max_miss_seconds = max_miss_seconds
        self.create_if_unmatched = create_if_unmatched

    def predict_all(self, timestamp: datetime):
        for tr in self.tracks:
            tr.predict(timestamp)

    def associate(self, clusters: List[RadarCluster]) -> Tuple[List[Tuple[int,int]], List[int], List[int], np.ndarray]:
        """
        Compute cost matrix using Mahalanobis distance between tracks and clusters.
        Returns matches (list of (track_idx, cluster_idx)), unmatched_tracks, unmatched_clusters, cost_matrix
        """
        N = len(self.tracks)
        M = len(clusters)
        if N == 0:
            return [], [], list(range(M)), np.full((0, M), np.inf)
        if M == 0:
            return [], list(range(N)), [], np.full((N, 0), np.inf)

        cost = np.full((N, M), np.inf, dtype=float)
        for i, tr in enumerate(self.tracks):
            for j, cl in enumerate(clusters):
                try:
                    d2 = tr.mahalanobis_to_cluster(cl)
                except Exception:
                    d2 = np.inf
                cost[i, j] = d2

        # Hungarian
        row_ind, col_ind = linear_sum_assignment(cost)
        matches = []
        unmatched_tracks = list(range(N))
        unmatched_clusters = list(range(M))

        chi2_thr = chi2_threshold(dim_z=4, gate_prob=self.gate_prob)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= chi2_thr:
                matches.append((r, c))
                unmatched_tracks.remove(r)
                unmatched_clusters.remove(c)
            # else treated as unmatched due to gating

        return matches, unmatched_tracks, unmatched_clusters, cost

    def update(self, clusters: List[RadarCluster], timestamp: datetime):
        """
        Full update: predict, associate, update matched tracks, create new tracks for unmatched clusters,
        and remove expired tracks.
        """
        # 1) Predict
        self.predict_all(timestamp)

        # 2) Associate
        matches, un_trks, un_cls, cost = self.associate(clusters)

        # 3) Update matched
        for tr_idx, cl_idx in matches:
            tr = self.tracks[tr_idx]
            cl = clusters[cl_idx]
            tr.update(cl, timestamp)

        # 4) Create tracks from unmatched clusters
        for ci in un_cls:
            if self.create_if_unmatched:
                new_tr = RadarTrack2(clusters[ci], timestamp, process_var=self.process_var)
                self.tracks.append(new_tr)

        # 5) Prune expired tracks
        survivors = []
        for tr in self.tracks:
            if not tr.is_expired(timestamp, max_miss_seconds=self.max_miss_seconds):
                survivors.append(tr)
        self.tracks = survivors

    def get_active_tracks(self) -> List[RadarTrack2]:
        return list(self.tracks)
