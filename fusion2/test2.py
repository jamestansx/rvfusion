import cv2
import numpy as np

from parser import *
from sort import *

VIDEO_PATH = "../fusion/data/2025-11-08T18:04:57.886515/camera_frames.mkv"


ev = TimeEvent()
parse_cam_csv("./cam_tracker.csv", ev)

tracker = Sort()

cap = cv2.VideoCapture(VIDEO_PATH)

from pprint import pprint

for t in sorted(ev):
    detections = []
    c_meas = [v.data for v in ev[t] if v.type == Sources.Vision]
    for meas in c_meas:
        x, y, w, h = meas.x, meas.y, meas.w, meas.h
        x1 = int(x - w/2)
        x2 = int(x + w/2)
        y1 = int(y - h/2)
        y2 = int(y + h/2)
        detections.append([x1, y1, x2, y2, meas.conf])

    if len(detections) > 0:
        ids = tracker.update(np.array(detections))
    else:
        ids = tracker.update(np.empty((0, 5)))

    ret, frame = cap.read()

    tracks = [track for track in tracker.trackers]
    track_ids = [tr.id for tr in tracks]
    print(track_ids)
    for v in ids:
        x1, y1, x2, y2, id = v
        id = int(id) - 1
        for track in tracks:
            if track.id == id:
                x = track.kf.x
                vx, vy, vs = x[4:, 0]
                import math
                if math.fabs(vx) > 1 or math.fabs(vy) > 1:
                    cv2.putText(frame, f"vx={vx:.2f},vy={vy:.2f},vs={vs:.2f}", (int(x1) + 10, int(y1) - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
                    cv2.putText(frame, f"ID {int(id)}", (int(x1) + 10, int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Fusion", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
