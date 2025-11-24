from parser import *
from radar import *
from camera import *
from fusion import FusionTracker
from sort import *
import cv2

import matplotlib.pyplot as plt

def draw_fusion_tracks(ts, frame, tracks, c_meas):
    for trk in tracks:
        pos = trk.kf.x
        xg = pos[0, 0]
        yg = pos[1, 0]

        u, v = trk.project_to_pixel(xg, yg)

        # Draw point
        cv2.circle(frame, (u, v), 6, (0, 255, 0), 2)

        # Track ID
        cv2.putText(frame, f"ID {trk.id}", (u + 10, v - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # if t in trk.cam_track:
        #     cam = trk.cam_track[t]
        #     x, y, w, h = cam.x, cam.y, cam.w, cam.h
        #     x1 = int(x - w/2)
        #     x2 = int(x + w/2)
        #     y1 = int(y - h/2)
        #     y2 = int(y + h/2)
        #     cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        #
        # Draw history
        # pts = []
        # for ts, gx, gy in trk.history:
        #     hp = fusion.H @ np.array([gx, gy, 1.0])
        #     if hp[2] != 0:
        #         pts.append((int(hp[0] / hp[2]), int(hp[1] / hp[2])))
        #
        # if len(pts) >= 2:
        #     cv2.polylines(frame, [np.array(pts)], False, (0, 255, 255), 2)


    for cam in c_meas:
        x, y, w, h = cam.x, cam.y, cam.w, cam.h
        x1 = int(x - w/2)
        x2 = int(x + w/2)
        y1 = int(y - h/2)
        y2 = int(y + h/2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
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


# -- main --
H = np.load("./homography_new_calibration.npz")["H"]
VIDEO_PATH = "../fusion/data/2025-11-08T18:04:57.886515/camera_frames.mkv"

rtracker = RadarTracker(H)
ctracker = CameraTracker()
# fusion = FusionTracker(H_homography=H,
#                        pixel_gate=1000.0,
#                        confirm_hits=100,
#                        max_missed_frames=1,
#                        radar_gate_prob=0.5)

cap = cv2.VideoCapture(VIDEO_PATH)

ev = TimeEvent()
parse_cam_csv("./cam_tracker.csv", ev)
parse_radar_csv("./frames_latest.csv", ev)
for t in sorted(ev):
    r_meas = [v.data for v in ev[t] if v.type == Sources.Radar]
    rtracker.update(t, r_meas)
    radar_tracks = rtracker.active_tracks  # list

    c_meas = [v.data for v in ev[t] if v.type == Sources.Vision]
    ctracker.update(t, c_meas)

    # rtracker.match_camera(t, c_meas)

    # ctracker.update(t, c_meas)
    # camera_tracks = ctracker.get_tracks()  # list of CameraTrack objects

    # fusion.update(t, radar_tracks, camera_tracks)

    if len(c_meas) > 0:
        ret, frame = cap.read()
        frame = draw_fusion_tracks(t, frame, radar_tracks, c_meas)
        cv2.imshow("Fusion", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
cap.release()
cv2.destroyAllWindows()

plot_tracks(rtracker.track_history.items())
