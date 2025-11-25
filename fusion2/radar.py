import math
import numpy as np
import cv2

from filterpy.kalman import ExtendedKalmanFilter
from filterpy.common import Q_discrete_white_noise

from hungarian import *

def process_noise(dt):
    return Q_discrete_white_noise(2, dt=dt, order_by_dim=False, block_size=2, var=10**2)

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
        self.time_since_update = ts # datetime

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

    def project_to_pixel(self, x, y):
        uv = self.H @ np.array([x, y, 1])
        uv /= uv[2]
        return int(uv[0]), int(uv[1])
        # pt = np.array([[x, y]], dtype=np.float32).reshape(-1,1,2)
        # projected = cv2.perspectiveTransform(pt, self.H)
        # x, y = projected[0,0]
        # return x, y


    def add_camera_track(self, t, c_meas):
        self.cam_track[t] = c_meas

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
            return # no active tracks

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

    def match_camera(self, ts, detections):
        if len(self.active_tracks) == 0:
            return # nothing to match

        assignments, unassigned_tracks, unassigned_detections = associate_cam(self.active_tracks, detections)


        for track_idx, det_idx in assignments:
            track = self.active_tracks[track_idx]
            detection = detections[det_idx]
            track.add_camera_track(ts, detection)
