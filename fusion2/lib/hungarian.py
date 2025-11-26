import numpy as np

from datetime import timedelta
from scipy.stats import chi2
from scipy.optimize import linear_sum_assignment

from lib.radar import hx

def radar_to_measurement(r):
    return np.array([r.range, r.radian(), r.velocity]).reshape(-1, 1)

def mahalanobis_distance(track, z):
    # Predicted measurement: z_hat = H * x_prior
    z_hat = hx(track.kf.x)

    # Innovation
    y = z.reshape(3, 1) - z_hat  # (dim_z, 1)

    S = track.kf.S

    try:
        S_inv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return np.inf  # Avoid crashes if S is singular

    # Mahalanobis squared
    d2 = float(y.T @ S @ y)
    return d2

def build_cost_matrix(tracks, radar_measurements, gate_threshold=25.0):
    M = len(tracks)
    N = len(radar_measurements)

    cost = np.full((M, N), 1e9)  # initialize with big cost

    for i, trk in enumerate(tracks):
        # track_pos = trk.kf.x[:2].flatten()  # assuming x, y are the first two states
        for j, rd in enumerate(radar_measurements):
            # meas_pos = np.array([rd.x(), rd.y()])
            z = radar_to_measurement(rd)
            # dist = np.linalg.norm(track_pos - meas_pos)
            d2 = mahalanobis_distance(trk, z)
            # cost[i, j] = dist

            # Apply gating – reject impossible matches
            if d2 > gate_threshold:
                cost[i, j] = 1e9  # make it "very expensive"
            else:
                cost[i, j] = d2   # smaller = better

    return cost

def associate_tracks(tracks, radar_measurements):
    if len(tracks) == 0:
        return [], [], list(range(len(radar_measurements)))

    if len(radar_measurements) == 0:
        return [], list(range(len(tracks))), []

    # chi-square gating probability
    dof = 4
    gate_prob = 0.5
    gate_threshold = float(chi2.ppf(gate_prob, df=dof))

    # Build cost matrix
    cost = build_cost_matrix(tracks, radar_measurements, gate_threshold)

    # Solve assignment: returns row_indices, col_indices
    row_ind, col_ind = linear_sum_assignment(cost)

    assignments = []
    unassigned_tracks = []
    unassigned_measurements = []

    # Check matched pairs
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] > 1e9:  # This was gated out
            unassigned_tracks.append(r)
            unassigned_measurements.append(c)
        else:
            assignments.append((r, c))

    # Remaining unassigned tracks
    for t in range(len(tracks)):
        if t not in [a[0] for a in assignments]:
            unassigned_tracks.append(t)

    # Remaining unassigned measurements
    for m in range(len(radar_measurements)):
        if m not in [a[1] for a in assignments]:
            unassigned_measurements.append(m)

    return assignments, unassigned_tracks, unassigned_measurements

def build_cost_matrix2(tracks, c_meas):
    M = len(tracks)
    N = len(c_meas)

    cost = np.full((M, N), 1e9)  # initialize with big cost

    for i, trk in enumerate(tracks):
        track_pos = trk.kf.x[:2].flatten()  # assuming x, y are the first two states
        pos = trk.project_to_pixel(track_pos[0], track_pos[1])
        pos = np.array([pos[0], pos[1]])

        for j, rd in enumerate(c_meas):
            meas_pos = np.array([rd.x, rd.y])
            dist = np.linalg.norm(pos - meas_pos)
            cost[i, j] = dist

    return cost

def build_cost_matrix2(tracks, c_meas):
    M = len(tracks)
    N = len(c_meas)

    cost = np.full((M, N), 1e9)  # initialize with big cost

    for i, trk in enumerate(tracks):
        track_pos = trk.kf.x[:2].flatten()
        rx, ry = trk.project_to_pixel(track_pos[0], track_pos[1])

        for j, rd in enumerate(c_meas):
            x1, y1, x2, y2, id = rd
            w = x2 - x1
            h = y2 - y1
            cx, cy = x1 + w/2, y1 + h/2

            # compute center distance
            dist = ((rx - cx)**2 + (ry - cy)**2)**0.5

            # check if radar is inside camera bbox
            inside = (x1 <= rx <= x2) and (y1 <= ry <= y2)

            if inside:
                # lowest cost
                # conf_weight = 1 / (conf + 1e-6)
                cst = 1 + 0.1 * dist # + conf_weight
            else:
                # large penalty + distance
                cst = 1000 + dist

            cost[i, j] = cst

    return cost


def associate_cam(tracks, c_meas):
    if len(tracks) == 0:
        return [], [], list(range(len(c_meas)))

    if len(c_meas) == 0:
        return [], list(range(len(tracks))), []

    # Build cost matrix
    cost = build_cost_matrix2(tracks, c_meas)

    # Solve assignment: returns row_indices, col_indices
    row_ind, col_ind = linear_sum_assignment(cost)

    assignments = []
    unassigned_tracks = []
    unassigned_measurements = []

    # Check matched pairs
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] > 1e9 or cost[r, c] > 100:  # This was gated out
            unassigned_tracks.append(r)
            unassigned_measurements.append(c)
        else:
            assignments.append((r, c))

    # Remaining unassigned tracks
    for t in range(len(tracks)):
        if t not in [a[0] for a in assignments]:
            unassigned_tracks.append(t)

    # Remaining unassigned measurements
    for m in range(len(c_meas)):
        if m not in [a[1] for a in assignments]:
            unassigned_measurements.append(m)

    return assignments, unassigned_tracks, unassigned_measurements
