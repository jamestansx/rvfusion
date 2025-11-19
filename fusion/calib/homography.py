import pandas as pd
import numpy as np
import cv2
from datetime import datetime

RADAR_CSV = "./radar_track.csv"
CAMERA_CSV = "./camera_track.csv"

# ------------------- LOAD FILES -------------------
radar = pd.read_csv(RADAR_CSV)
camera = pd.read_csv(CAMERA_CSV)


# Make sure timestamps are datetime and normalized
radar['Timestamp'] = pd.to_datetime(radar['Timestamp'].str.replace("Z", ""), utc=True)
camera['timestamp'] = pd.to_datetime(camera['timestamp'], utc=True)


radar['Timestamp'] = pd.to_datetime(radar['Timestamp']).dt.tz_convert(None)  # make naive
camera['timestamp'] = pd.to_datetime(camera['timestamp']).dt.tz_convert(None)  # make naive

# Merge on exact timestamps (inner join keeps only matching timestamps)
merged = pd.merge(radar, camera, left_on='Timestamp', right_on='timestamp', how='inner')

# Now extract points for homography
# Radar points as source (X,Y)
src_pts = merged[['X', 'Y']].to_numpy().astype(np.float32)

# Camera points as destination: use bbox centers
dst_pts = (merged[['x', 'y']].to_numpy()).astype(np.float32)

print("Matched points:", len(src_pts))
# ------------------- COMPUTE HOMOGRAPHY -------------------
H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC)

print("Homography matrix H:")
print(H)
np.savez("homography_calibration.npz", H=H)

import cv2
import subprocess
from datetime import timedelta, datetime

# Load camera video
cap = cv2.VideoCapture("/home/jamestansx/Projects/rvfusion/fusion/data/2025-11-08T18:04:57.886515/one_target2.mkv")
time_tol_ms = 0  # tolerance to match radar points to video frames (adjust if needed)
frame_idx = 0

def extract_pts(path):
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_frames",
        "-show_entries", "frame=pts_time",
        "-of", "csv=p=0",
        path
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return [timedelta(seconds=float(line)) for line in res.stdout.strip().split("\n")]

start_time = datetime.fromisoformat("2025-11-08T18:04:57.886515")  # your video start datetime
frame_timestamps = [start_time + td for td in extract_pts("/home/jamestansx/Projects/rvfusion/fusion/data/2025-11-08T18:04:57.886515/one_target2.mkv")]

while True:
    ret, frame = cap.read()
    if not ret or frame_idx >= len(frame_timestamps):
        break

    frame_time = frame_timestamps[frame_idx]
    radar_points = radar[radar['Timestamp'] == frame_time]

    for _, r in radar_points.iterrows():
        X, Y = r['X'], r['Y']
        pt = np.array([X, Y, 1])
        uv = H @ pt
        uv /= uv[2]
        u, v = int(uv[0]), int(uv[1])

        cv2.circle(frame, (u, v), 5, (0, 0, 255), -1)

    # Draw camera bounding boxes for this frame
    cam_rows = camera[camera['frame_idx'] == frame_idx]
    for _, c in cam_rows.iterrows():
        x, y, w, h = int(c['x']), int(c['y']), int(c['w']), int(c['h'])
        x1 = int(x - w/2)
        x2 = int(x + w/2)
        y1 = int(y - h/2)
        y2 = int(y + h/2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.putText(frame, f"Frame: {frame_idx}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    cv2.imshow("Radar Projection", frame)

    if cv2.waitKey(30) == 27:
        break

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()
