# fusion.py
"""
Fusion tracker that consumes *track outputs* from your RadarTracker and CameraTracker.

Usage (in main.py):
    fusion = FusionTracker(H_homography=H, ...)
    ...
    rtracker.update(t, r_meas)
    ctracker.update(t, c_meas)
    fusion.update(t, rtracker.active_tracks, ctracker.get_tracks())
"""

from __future__ import annotations
import math
import copy
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2
from scipy.linalg import cho_factor, cho_solve
from filterpy.common import Q_discrete_white_noise
from datetime import datetime

# You already have radar.py with hx and hx_jab and RadarTrack.kf
import radar   # expects radar.hx and radar.hx_jab exist


# -------------------------
# Helpers
# -------------------------
def project_ground_to_image(H: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    v = H @ np.array([x, y, 1.0])
    if v[2] == 0:
        return float(v[0]), float(v[1])
    v = v / v[2]
    return float(v[0]), float(v[1])


def project_pixel_to_ground(Hinv: np.ndarray, u: float, v: float) -> Tuple[float, float]:
    p = Hinv @ np.array([u, v, 1.0])
    p = p / p[2]
    return float(p[0]), float(p[1])


def chol_maha_squared(y: np.ndarray, S: np.ndarray) -> float:
    """
    Mahalanobis squared robustly using Cholesky where possible.
    y is column vector (n,1), S is (n,n).
    """
    try:
        c, lower = cho_factor(S, check_finite=False)
        v = cho_solve((c, lower), y, check_finite=False)
        d2 = float(y.T @ v)
        return max(0.0, d2)
    except Exception:
        Sinv = np.linalg.pinv(S)
        d2 = float(y.T @ Sinv @ y)
        return max(0.0, d2)


# -------------------------
# Fusion track state machine
# -------------------------
class TrackState:
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    STATIC = "STATIC"
    LOST = "LOST"
    DELETED = "DELETED"


# -------------------------
# FusionTrack: holds own Cartesian KF (x,y,vx,vy) and history
# -------------------------
class FusionTrack:
    def __init__(self,
                 gid: int,
                 init_from_radar_track: Optional[Any],   # radar.RadarTrack instance or None
                 created_ts: datetime,
                 H_inv: np.ndarray):
        """
        init_from_radar_track: RadarTrack object from your radar tracker (has .kf.x (4x1) and .kf.P (4x4))
                                If None and camera-only -> create static candidate.
        created_ts: datetime
        H_inv: homography inverse (pixel -> ground)
        """
        self.id = gid
        self.state = TrackState.PENDING
        self.created_ts = created_ts
        self.last_update_ts = created_ts
        self.H_inv = H_inv

        self.age = 1               # frames seen (approx)
        self.hits = 0              # radar confirmations
        self.misses = 0            # consecutive missed association frames

        self.is_static = False
        self.history: List[Tuple[datetime, float, float]] = []  # (ts, x, y) in ground

        # KF: we'll use pure numpy linear Kalman (predict + linear updates)
        # Keep x as 4x1 numpy column and P 4x4
        if init_from_radar_track is not None:
            # copy radar KF state & covariance into fusion KF
            try:
                x0 = init_from_radar_track.kf.x.copy().reshape(4, 1)
                P0 = init_from_radar_track.kf.P.copy()
            except Exception:
                # fallback: try methods x(), y(), vx(), vy()
                px = float(init_from_radar_track.kf.x[0, 0]) if hasattr(init_from_radar_track, "kf") else float(init_from_radar_track.x())
                py = float(init_from_radar_track.kf.x[1, 0]) if hasattr(init_from_radar_track, "kf") else float(init_from_radar_track.y())
                vx = float(init_from_radar_track.kf.x[2, 0]) if hasattr(init_from_radar_track, "kf") else float(init_from_radar_track.vx())
                vy = float(init_from_radar_track.kf.x[3, 0]) if hasattr(init_from_radar_track, "kf") else float(init_from_radar_track.vy())
                x0 = np.array([[px], [py], [vx], [vy]])
                P0 = np.eye(4) * 5.0

            self.x = x0
            self.P = P0
            # mark as moving
            self.is_static = False
            # add initial history
            self.history.append((created_ts, float(self.x[0, 0]), float(self.x[1, 0])))
        else:
            # camera-only static candidate: no KF
            self.x = None
            self.P = None
            self.is_static = True

    # ---------- predict (linear constant velocity) ----------
    def predict(self, timestamp: datetime):
        """
        Predict local KF to timestamp.
        timestamp: datetime
        """
        self.age += 1
        if self.x is None or self.is_static:
            # no prediction for static candidates
            self.misses += 1
            self.last_update_ts = timestamp
            return

        dt = (timestamp - self.last_update_ts).total_seconds()
        if dt <= 0:
            dt = 1e-6

        F = np.array([[1., 0., dt, 0.],
                      [0., 1., 0., dt],
                      [0., 0., 1., 0.],
                      [0., 0., 0., 1.]])
        Q = Q_discrete_white_noise(dim=2, dt=dt, var=0.9**2, order_by_dim=False, block_size=2)

        # predict
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.last_update_ts = timestamp
        self.misses += 1

    # ---------- linear Kalman update when given a tracked radar_state (4x1) and covariance (4x4) ----------
    def update_with_radar_state(self, radar_state: np.ndarray, radar_P: np.ndarray, timestamp: datetime):
        """
        radar_state: numpy array shape (4,1) representing [x,y,vx,vy] from radar track kf.x
        radar_P: numpy array shape (4,4) representing covariance of radar track's state
        We perform optimal fusion of two Gaussians by treating radar_state as a measurement:
            z = x_r, H = I4, R = radar_P
        """
        if self.x is None:
            # initialize fusion KF from radar state
            self.x = radar_state.copy().reshape(4, 1)
            self.P = radar_P.copy()
        else:
            H = np.eye(4)
            z = radar_state.reshape(4, 1)
            y = z - H @ self.x  # 4x1
            S = H @ self.P @ H.T + radar_P  # 4x4
            # K = P H^T S^{-1}
            try:
                c, low = cho_factor(S, check_finite=False)
                Sinv = cho_solve((c, low), np.eye(S.shape[0]), check_finite=False)
            except Exception:
                Sinv = np.linalg.pinv(S)
            K = self.P @ H.T @ Sinv
            self.x = self.x + K @ y
            self.P = (np.eye(4) - K @ H) @ self.P

        self.last_update_ts = timestamp
        self.hits += 1
        self.misses = 0
        self.is_static = False
        self.history.append((timestamp, float(self.x[0, 0]), float(self.x[1, 0])))

    # ---------- linear Kalman update with camera position in pixel -> ground ----------
    def update_with_camera_pixel(self, u: float, v: float, timestamp: datetime, Hinv: np.ndarray,
                                 R_cam_xy: Optional[np.ndarray] = None):
        """
        Convert pixel->ground using Hinv, then update only position:
        H_pos = [[1,0,0,0],[0,1,0,0]]
        z = [xg, yg], R = R_cam_xy (2x2)
        """
        xg, yg = project_pixel_to_ground(Hinv, u, v)
        if self.x is None:
            # camera-only static candidate: append history
            self.is_static = True
            self.history.append((timestamp, xg, yg))
            self.last_update_ts = timestamp
            self.misses = 0
            return

        H_pos = np.array([[1., 0., 0., 0.],
                          [0., 1., 0., 0.]])
        z = np.array([[xg], [yg]])
        z_pred = H_pos @ self.x
        y = z - z_pred
        if R_cam_xy is None:
            R_cam_xy = np.diag([1.0**2, 1.0**2])  # meters^2; tune to your homography error
        S = H_pos @ self.P @ H_pos.T + R_cam_xy
        try:
            c, low = cho_factor(S, check_finite=False)
            Sinv = cho_solve((c, low), np.eye(S.shape[0]), check_finite=False)
        except Exception:
            Sinv = np.linalg.pinv(S)
        K = self.P @ H_pos.T @ Sinv
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H_pos) @ self.P

        self.last_update_ts = timestamp
        self.misses = 0
        self.history.append((timestamp, float(self.x[0, 0]), float(self.x[1, 0])))

    def get_position(self) -> Optional[Tuple[float, float]]:
        if self.x is not None:
            return float(self.x[0, 0]), float(self.x[1, 0])
        if len(self.history) > 0:
            ts, xg, yg = self.history[-1]
            return xg, yg
        return None

    def mark_missed(self):
        self.misses += 1

    def is_expired(self, max_missed_frames: int, max_radar_absence_seconds: float) -> bool:
        """
        Expire rules:
         - If moving (has KF) and misses > max_missed_frames -> expire
         - Optionally also if last radar hit older than max_radar_absence_seconds
        """
        if self.x is not None and not self.is_static:
            if self.misses > max_missed_frames:
                return True
            # do NOT check absolute radar time here; caller may implement if desired
            return False
        else:
            return self.misses > max_missed_frames


# -------------------------
# FusionTracker: orchestrates pairing, association, lifecycle
# -------------------------
class FusionTracker:
    def __init__(self,
                 H_homography: np.ndarray,
                 pixel_gate: float = 60.0,
                 confirm_hits: int = 2,
                 max_missed_frames: int = 6,
                 radar_gate_prob: float = 0.995):
        """
        H_homography: ground->image 3x3 (same ground units as radar)
        pixel_gate: pixel threshold for radar<->camera pairing
        confirm_hits: radar hits required to confirm a pending track
        max_missed_frames: frames without any association before deletion
        radar_gate_prob: chi2 probability for 4-DOF Mahalanobis gating (cartesian)
        """
        self.H = H_homography
        self.H_inv = np.linalg.inv(H_homography)
        self.pixel_gate = float(pixel_gate)
        self.confirm_hits = int(confirm_hits)
        self.max_missed_frames = int(max_missed_frames)
        # Mahalanobis gating for 4D Cartesian state
        self.cart_gate_d2 = float(chi2.ppf(radar_gate_prob, df=4))

        self.tracks: List[FusionTrack] = []
        self.next_id = 1
        # track_id -> consecutive radar hits (for confirmation)
        self._hits: Dict[int, int] = {}

    # ---------- Stage A: pair radar tracks with camera tracks (in pixel space) ----------
    def pair_radar_camera(self, radar_tracks: List[Any], camera_tracks: List[Any]) -> List[dict]:
        """
        radar_tracks: list of RadarTrack objects (each with .kf.x, .kf.P)
        camera_tracks: list of CameraTrack objects (each with .history)
        returns a list of fused detection dicts:
            { 'radar': RadarTrack|None, 'camera': CameraTrack|None, 'pixel': (u,v) }
        """
        radar_px = []
        for r in radar_tracks:
            # radar track predicted position: use current kf.x if present
            try:
                px = float(r.kf.x[0, 0])
                py = float(r.kf.x[1, 0])
            except Exception:
                # fall back to methods if different shape
                px = float(r.kf.x[0]) if hasattr(r.kf.x, '__len__') else float(r.x())
                py = float(r.kf.x[1]) if hasattr(r.kf.x, '__len__') else float(r.y())
            u, v = project_ground_to_image(self.H, px, py)
            radar_px.append((r, u, v))

        M = len(radar_px)
        N = len(camera_tracks)
        fused: List[dict] = []

        if M == 0 and N == 0:
            return fused
        if M == 0:
            # all camera-only
            for c in camera_tracks:
                cx = float(c.history[-1][1]); cy = float(c.history[-1][2])
                fused.append({'radar': None, 'camera': c, 'pixel': (cx, cy)})
            return fused
        if N == 0:
            # all radar-only
            for r, u, v in radar_px:
                fused.append({'radar': r, 'camera': None, 'pixel': (u, v)})
            return fused

        # build pixel cost matrix
        cost = np.zeros((M, N), dtype=float)
        for i, (_r, u, v) in enumerate(radar_px):
            for j, c in enumerate(camera_tracks):
                cx = float(c.history[-1][1]); cy = float(c.history[-1][2])
                cost[i, j] = math.hypot(u - cx, v - cy)

        row_ind, col_ind = linear_sum_assignment(cost)
        used_r = set(); used_c = set()
        for i, j in zip(row_ind, col_ind):
            if cost[i, j] <= self.pixel_gate:
                r, u, v = radar_px[i]; c = camera_tracks[j]
                fused.append({'radar': r, 'camera': c, 'pixel': (u, v)})
                used_r.add(i); used_c.add(j)

        # remaining radar-only
        for i, (r, u, v) in enumerate(radar_px):
            if i not in used_r:
                fused.append({'radar': r, 'camera': None, 'pixel': (u, v)})

        # remaining camera-only
        for j, c in enumerate(camera_tracks):
            if j not in used_c:
                cx = float(c.history[-1][1]); cy = float(c.history[-1][2])
                fused.append({'radar': None, 'camera': c, 'pixel': (cx, cy)})

        return fused

    # ---------- Stage B: associate fused_detections -> existing fusion tracks ----------
    def associate_to_tracks(self, fused_dets: List[dict]):
        """
        Compute cost between each fusion track and each fused detection.
        For radar-bearing detections: use Cartesian Mahalanobis where we compare state vectors:
            d2 = (x_r - x_f)^T (P_r + P_f)^{-1} (x_r - x_f)  (4D)
        For camera-only: convert pixel->ground (xg,yg) and use squared Euclid (meters^2)
        Returns: matches, unmatched_track_indices, unmatched_det_indices, cost_matrix
        """
        T = len(self.tracks)
        D = len(fused_dets)
        big_cost = 1e9
        if T == 0:
            return [], list(range(T)), list(range(D)), np.full((0, D), big_cost)

        cost = np.full((T, D), big_cost, dtype=float)

        for i, trk in enumerate(self.tracks):
            for j, det in enumerate(fused_dets):
                rd = det['radar']; cam = det['camera']
                if rd is not None:
                    # radar provides a track-level state and P
                    try:
                        xr = rd.kf.x.reshape(4, 1)
                        Pr = rd.kf.P
                    except Exception:
                        # fallback: attempt from methods
                        xr = np.array([[rd.x()], [rd.y()], [rd.vx()], [rd.vy()]])
                        Pr = np.eye(4) * 5.0
                    # fusion track state
                    if trk.x is None or trk.P is None:
                        # if fusion track has no KF, fallback to ground Euclid
                        pos_f = trk.get_position()
                        if pos_f is None:
                            cost[i, j] = big_cost
                        else:
                            dx = pos_f[0] - float(xr[0, 0]); dy = pos_f[1] - float(xr[1, 0])
                            cost[i, j] = dx * dx + dy * dy
                    else:
                        xf = trk.x.reshape(4, 1)
                        Pf = trk.P
                        y = xr - xf
                        S = Pf + Pr   # covariance of difference
                        d2 = chol_maha_squared(y, S)
                        if d2 <= self.cart_gate_d2:
                            cost[i, j] = d2
                        else:
                            cost[i, j] = big_cost
                else:
                    # camera-only: pixel->ground and position-only cost (meters^2)
                    u, v = det['pixel']
                    xg, yg = project_pixel_to_ground(self.H_inv, u, v)
                    pos_f = trk.get_position()
                    if pos_f is None:
                        cost[i, j] = big_cost
                    else:
                        dx = pos_f[0] - xg; dy = pos_f[1] - yg
                        cost[i, j] = dx * dx + dy * dy

        row_ind, col_ind = linear_sum_assignment(cost)
        matches = []
        unmatched_tracks = list(range(T))
        unmatched_dets = list(range(D))
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] >= big_cost:
                continue
            matches.append((r, c))
            if r in unmatched_tracks: unmatched_tracks.remove(r)
            if c in unmatched_dets: unmatched_dets.remove(c)

        return matches, unmatched_tracks, unmatched_dets, cost

    # ---------- Main update ----------
    def update(self, timestamp: datetime, radar_tracks: List[Any], camera_tracks: List[Any]):
        """
        timestamp: datetime
        radar_tracks: list of RadarTrack objects from your RadarTracker.active_tracks
        camera_tracks: list of CameraTrack objects from your CameraTracker.get_tracks()
        """
        # 0) Predict existing fusion tracks to current timestamp
        for trk in self.tracks:
            trk.predict(timestamp)

        # 1) Pair radar <-> camera to produce fused detections
        fused_dets = self.pair_radar_camera(radar_tracks, camera_tracks)

        # 2) Associate fused detections to fusion tracks (Mahalanobis / euclid hybrid)
        matches, un_trk_idx, un_det_idx, cost = self.associate_to_tracks(fused_dets)

        matched_trk_idxs = set()
        matched_det_idxs = set()

        # 3) Update matched fusion tracks
        for trk_idx, det_idx in matches:
            trk = self.tracks[trk_idx]
            det = fused_dets[det_idx]

            # Radar part present: use radar track state & covariance (4D) to update Fusion KF
            if det['radar'] is not None:
                rd = det['radar']
                try:
                    radar_state = rd.kf.x.reshape(4, 1)
                    radar_P = rd.kf.P
                except Exception:
                    radar_state = np.array([[rd.x()], [rd.y()], [rd.vx()], [rd.vy()]])
                    radar_P = np.eye(4) * 5.0
                trk.update_with_radar_state(radar_state, radar_P, timestamp)
                # track confirmation bookkeeping
                self._hits.setdefault(trk.id, 0)
                self._hits[trk.id] += 1
                if trk.state == TrackState.PENDING and self._hits[trk.id] >= self.confirm_hits:
                    trk.state = TrackState.CONFIRMED

            # Camera part present: refine position via pixel->ground update
            if det['camera'] is not None:
                u, v = det['pixel']
                trk.update_with_camera_pixel(u, v, timestamp, self.H_inv)

            trk.misses = 0
            matched_trk_idxs.add(trk_idx)
            matched_det_idxs.add(det_idx)

        # 4) Handle unmatched fused detections -> spawn new tracks or static candidates
        for di in un_det_idx:
            det = fused_dets[di]
            if det['radar'] is not None and det['camera'] is None:
                # radar-only detection: spawn moving pending FusionTrack (initialized from radar track state)
                new_trk = FusionTrack(self.next_id, init_from_radar_track=det['radar'], created_ts=timestamp, H_inv=self.H_inv)
                self._hits[new_trk.id] = 1
                self.tracks.append(new_trk)
                self.next_id += 1

            elif det['radar'] is None and det['camera'] is not None:
                # camera-only detection: static candidate (do not create KF)
                u, v = det['pixel']
                xg, yg = project_pixel_to_ground(self.H_inv, u, v)
                # try merge with existing static track within small radius
                found = False
                for trk in self.tracks:
                    if trk.is_static:
                        last = trk.get_position()
                        if last is not None and math.hypot(last[0] - xg, last[1] - yg) < 2.0:
                            trk.history.append((timestamp, xg, yg))
                            trk.misses = 0
                            found = True
                            break
                if not found:
                    new_static = FusionTrack(self.next_id, init_from_radar_track=None, created_ts=timestamp, H_inv=self.H_inv)
                    new_static.is_static = True
                    new_static.state = TrackState.STATIC
                    new_static.history.append((timestamp, xg, yg))
                    self.tracks.append(new_static)
                    self.next_id += 1

            elif det['radar'] is not None and det['camera'] is not None:
                # radar+camera unmatched unlikely but safe: create moving track and apply camera update
                new_trk = FusionTrack(self.next_id, init_from_radar_track=det['radar'], created_ts=timestamp, H_inv=self.H_inv)
                u, v = det['pixel']
                new_trk.update_with_camera_pixel(u, v, timestamp, self.H_inv)
                self._hits[new_trk.id] = 1
                self.tracks.append(new_trk)
                self.next_id += 1

        # 5) Mark unmatched tracks as missed
        for ti in un_trk_idx:
            if ti < len(self.tracks):
                self.tracks[ti].mark_missed()

        # 6) Prune expired tracks
        survivors = []
        for trk in self.tracks:
            if trk.is_expired(self.max_missed_frames, max_radar_absence_seconds=0.8):
                if trk.id in self._hits:
                    del self._hits[trk.id]
                continue
            survivors.append(trk)
        self.tracks = survivors

    def get_tracks(self) -> List[FusionTrack]:
        return copy.copy(self.tracks)
