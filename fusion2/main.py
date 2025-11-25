from parser import *
from radar import *
from camera import *
from fusion import FusionTracker
from sort import *
import cv2

import matplotlib.pyplot as plt

def create_video_writer(video_cap, output_filename):

    # grab the width, height, and fps of the frames in the video stream.
    frame_width = int(video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(video_cap.get(cv2.CAP_PROP_FPS))

    # initialize the FourCC and a video writer object
    fourcc = cv2.VideoWriter_fourcc(*'MP4V')
    writer = cv2.VideoWriter(output_filename, fourcc, fps,
                             (frame_width, frame_height))

    return writer

def draw_fusion_tracks(ts, frame, tracks, c_meas):
    print(ts, len(tracks))
    print([ts in trk.cam_track for trk in tracks])
    for trk in tracks:
        if ts not in trk.cam_track:
            continue
        cam = trk.cam_track[ts]
        pos = trk.kf.x
        xg = pos[0, 0]
        yg = pos[1, 0]

        u, v = trk.project_to_pixel(xg, yg)
        u, v = int(u), int(v)

        # Draw point
        cv2.circle(frame, (u, v), 6, (0, 255, 0), 2)

        # Track ID
        cv2.putText(frame, f"ID {trk.id}", (u + 10, v - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        x1, y1, x2, y2, id = cam
        # x, y, w, h = cam.x, cam.y, cam.w, cam.h
        x1 = int(x1)
        x2 = int(x2)
        y1 = int(y1)
        y2 = int(y2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

    # for cam in c_meas:
    #     # xx = cam.get_state().astype(np.int64)[0]
    #     x, y, w, h = cam.x, cam.y, cam.w, cam.h
    #     x1 = int(x - w/2)
    #     x2 = int(x + w/2)
    #     y1 = int(y - h/2)
    #     y2 = int(y + h/2)
    #     cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    #     cv2.putText(frame, f"ID {cam.id}", (x1 + 10, y1 - 10),
    #                 cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame

def plot_tracks(items):
    plt.figure(figsize=(10, 6))
    for trk_id, history in items:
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


def save_tracks(items):
    import csv

    detections = []
    for trk_id, history in items:
        for data in history:
            detections.append({
                "Timestamp": data[0],
                "id": trk_id,
                "X": data[1],
                "Y": data[2],
            })

    keys = ["Timestamp", "id", "X", "Y"]
    with open("./radar_with_ids", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(detections)


def pixel_to_world(Hinv, u, v):
    p = Hinv @ np.array([u, v, 1.0])
    if abs(p[2]) < 1e-9:
        return None, None, False
    p = p / p[2]
    return float(p[0]), float(p[1]), True

# -- main --
# H = np.load("./homography_measurements_20251031T172352-915530Z.npz")["H"]
H = np.load("./homography_new_calibration.npz")["H"]
H_inv = np.linalg.inv(H)
# VIDEO_PATH = "/home/jamestansx/Projects/rvfusion/fusion/20251031T172352-915530Z_part000.mkv"
VIDEO_PATH = "/home/jamestansx/Projects/rvfusion/fusion/data/2025-11-08T18:04:57.886515/camera_frames.mkv"

rtracker = RadarTracker(H)
ctracker = CameraTracker()

cap = cv2.VideoCapture(VIDEO_PATH)
# writer = create_video_writer(cap, "output3.mp4")

ev = TimeEvent()
# ev.parse_cam_csv("./tracker_measa.csv")
# ev.parse_radar_csv("./frames_latest_2.csv")
# ev.read_key_frames("./20251031T172352-915530Z_time.log")
ev.parse_cam_csv("./cam_tracker.csv")
ev.parse_radar_csv("./frames_latest.csv")
ev.read_key_frames("./frame_dt.txt")

for t in sorted(ev):
    r_meas = ev.get_measurements(t, Source.Radar)
    c_meas = ev.get_measurements(t, Source.Vision)

    ids = ctracker.update(t, c_meas)

    rtracker.update(t, r_meas)
    rtracker.match_camera(t, ids)

    if ev.is_key_frame(t):
        ret, frame = cap.read()
        frame = draw_fusion_tracks(t, frame, rtracker.active_tracks, ctracker.trackers)
        # frame = draw_fusion_tracks(t, frame, radar_tracks, c_meas)
        cv2.imshow("Fusion", frame)
        # writer.write(frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
cap.release()
# writer.release()
cv2.destroyAllWindows()

plot_tracks(rtracker.track_history.items())
save_tracks(rtracker.track_history.items())
