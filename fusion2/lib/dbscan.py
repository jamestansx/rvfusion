import math
import numpy as np

from scipy.stats import chi2
from scipy.linalg import cho_factor, cho_solve
from typing import Tuple, List

from lib.parser import Radar

def default_radar_R():
    return np.diag([ 0.5**2, (2.5/100)**2, 0.1**2 ])

def wrap_angle_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi

def radar_mahalanobis_same(r1, r2, gate_prob: float = 0.99) -> Tuple[bool, float, float]:
    """
    Statistical check if two radar measurements are consistent (duplicates).
    - r1, r2: Radar dataclass instances (range, azimuth, velocity)
    - gate_prob: chi-square gating probability (e.g. 0.99)
    Returns: (is_same, d2, chi2_thresh)
      - is_same True if d2 <= chi2_thresh
      - d2 is Mahalanobis squared
      - chi2_thresh is the chi2 cutoff used (for df=3)
    """
    # build z vectors: [range, az(rad), vel]
    z1 = np.array([[r1.range], [r1.radian()], [r1.velocity]])
    z2 = np.array([[r2.range], [r2.radian()], [r2.velocity]])

    # residual with angle wrapping on element 1
    y = z1 - z2
    y[1, 0] = wrap_angle_rad(float(y[1, 0]))

    R1 = default_radar_R()
    R2 = default_radar_R()

    S = R1 + R2  # combined covariance for difference
    # Mahalanobis squared robustly
    try:
        c, low = cho_factor(S, check_finite=False)
        Sinv = cho_solve((c, low), np.eye(S.shape[0]), check_finite=False)
    except Exception:
        Sinv = np.linalg.pinv(S)

    d2 = float(y.T @ Sinv @ y)

    # gating threshold
    df = 3
    chi2_thresh = float(chi2.ppf(gate_prob, df=df))

    is_same = (d2 <= chi2_thresh)
    return is_same, d2, chi2_thresh

def radar_cartesian_and_cov(r, R_meas=None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert radar measurement (range, azimuth, vel) to Cartesian state x = [x,y,vx,vy] and
    compute approximate covariance for x,y using Jacobian from (r,theta) to (x,y).
    - R_meas: measurement covariance for (range, az(rad), vel)
    Returns: x4 (4x1), P4 (4x4)
    """
    rr = float(r.range)
    theta = float(r.radian())
    vr = float(r.velocity)
    # Cartesian
    x = rr * math.cos(theta)
    y = rr * math.sin(theta)
    vx = vr * math.cos(theta)
    vy = vr * math.sin(theta)
    x_vec = np.array([[x], [y], [vx], [vy]])

    # Covariance: get 2x2 for pos from (r,theta) jacobian
    if R_meas is None:
        R_meas = default_radar_R()
    var_r = float(R_meas[0,0])
    var_theta = float(R_meas[1,1])
    # Jacobian Jpos = d[x,y]/d[r,theta]
    J = np.array([[math.cos(theta), -rr * math.sin(theta)],
                  [math.sin(theta),  rr * math.cos(theta)]])
    Ppos = J @ np.diag([var_r, var_theta]) @ J.T

    # For velocity we can approximate var from var_r and var_theta and var_vel
    # Build 4x4 P with pos cov, vel cov approximated (large if unsure)
    P = np.eye(4) * 1e6
    P[0:2, 0:2] = Ppos
    # approximate velocity covariance (use var of radial vel projected)
    var_vr = float(R_meas[2,2])
    Jv = np.array([[math.cos(theta)], [math.sin(theta)]])  # vx = vr*cos; vy = vr*sin
    Pvel2 = (Jv * math.sqrt(var_vr)) @ (Jv * math.sqrt(var_vr)).T  # rank-1 approx
    P[2:4, 2:4] = Pvel2 + np.eye(2) * 0.5  # add small floor
    return x_vec, P


def merge_radar_cluster(radars: List, R_list: List[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Merge a list of Radar measurements (assumed duplicates of same object) into a single
    4x1 state and 4x4 covariance using inverse-covariance weighting in Cartesian space.
    - radars: list of Radar objects
    - R_list: optional list of measurement covariances for each radar (same length)
    Returns: (x_merged (4x1), P_merged (4x4))
    """
    xs = []
    Ps = []
    for i, r in enumerate(radars):
        Rm = None
        if R_list is not None:
            Rm = R_list[i]
        xi, Pi = radar_cartesian_and_cov(r, Rm)
        xs.append(xi)
        Ps.append(Pi)

    # Weighted fusion: standard (P^-1 sum) formula
    sum_Pi = np.zeros_like(Ps[0])
    sum_Pi_xi = np.zeros_like(xs[0])
    for xi, Pi in zip(xs, Ps):
        Pi_inv = np.linalg.pinv(Pi)
        sum_Pi += Pi_inv
        sum_Pi_xi += Pi_inv @ xi
    P_merged = np.linalg.pinv(sum_Pi)
    x_merged = P_merged @ sum_Pi_xi
    return x_merged, P_merged


def deduplicate_radars_dbscan(radars: List, eps_meters: float = 1.0, min_samples: int = 1) -> List:
    """
    Cluster radar points in XY using DBSCAN and return one merged radar per cluster.
    Requires scikit-learn. If not available, fallback to greedy algorithm.
    """
    try:
        from sklearn.cluster import DBSCAN
    except Exception:
        # fallback greedy: single-linkage clustering (O(N^2))
        clusters = []
        used = [False]*len(radars)
        for i, r in enumerate(radars):
            if used[i]:
                continue
            cluster = [r]
            used[i] = True
            xi, yi = r.x(), r.y()
            for j in range(i+1, len(radars)):
                if used[j]:
                    continue
                xj, yj = radars[j].x(), radars[j].y()
                if math.hypot(xi-xj, yi-yj) <= eps_meters:
                    cluster.append(radars[j])
                    used[j] = True
            clusters.append(cluster)
        # merge each cluster
        merged = []
        for cluster in clusters:
            xmerged, Pmerged = merge_radar_cluster(cluster)
            # create a simple synthetic Radar-like object? We'll return merged state tuple
            merged.append((xmerged, Pmerged, cluster))
        return merged

    # if sklearn available:
    XY = np.array([[r.x(), r.y()] for r in radars])
    db = DBSCAN(eps=eps_meters, min_samples=max(1, min_samples)).fit(XY)
    labels = db.labels_
    merged = []
    for lab in set(labels):
        if lab == -1:
            # noise: singletons
            idxs = list(np.where(labels == lab)[0])
        else:
            idxs = list(np.where(labels == lab)[0])
        cluster = [radars[i] for i in idxs]
        xmerged, Pmerged = merge_radar_cluster(cluster)
        merged.append((xmerged, Pmerged, cluster))
    return merged
