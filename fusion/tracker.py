import argparse
import csv
import cv2
import subprocess

from datetime import datetime, timedelta
from ultralytics import YOLO

# VIDEO_PATH = "./data/2025-11-08T18:04:57.886515/camera_frames.mkv"
VIDEO_PATH = "./20251031T172352-915530Z_part000.mkv"
YOLO_MODEL = "./models/yolo11n.pt"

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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start_time", required=True, help="Start time of the video")
    args = parser.parse_args()

    model = YOLO(YOLO_MODEL)
    cap = cv2.VideoCapture(VIDEO_PATH)
    start_time = datetime.fromisoformat(args.start_time)
    frame_t = list(map(lambda x: x + start_time, extract_pts(VIDEO_PATH)))
    print(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(frame_t))

    detections = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, persist=True, verbose=False)

        for res in results:
            annon_frame = res.plot(font_size = 5, line_width = 1)

            # boxes: ultralytics.engine.results.Boxes object
            # names: {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', ...}
            # orig_shape: (1080, 1920)
            # speed: {'preprocess': 5.309329000738217, 'inference': 26.747281000098155, 'postprocess': 17.873267000140913}
            nres = res.numpy()
            classes = nres.names

            # cls: array([          2,           2,           2,           2,           3,           2,           2,           2,           2], dtype=float32)
            # conf: array([    0.89585,     0.82688,     0.75676,       0.592,     0.64281,     0.65159,     0.30997,     0.29683,     0.36243], dtype=float32)
            # id: array([          1,           2,           3,           4,           5,           6,           9,          45,          42], dtype=float32)
            # is_track: True
            # xywh: array([[     261.54,      808.25,      473.81,      238.66],
            #        [     602.57,      765.76,      288.12,      154.72],
            #        [     1273.8,      793.77,      211.94,      189.68],
            #        [     982.33,      698.76,      105.93,      79.245],
            #        [     1343.1,      948.68,      471.02,      262.65],
            #        [     1429.6,      743.11,      167.01,      126.08],
            #        [     1268.1,      679.03,      72.093,      26.124],
            #        [     1072.5,      681.38,      123.81,      61.735],
            #        [     1099.7,      680.36,      66.841,      53.271]], dtype=float32)
            boxes = nres.boxes

            for box in boxes:
                detections.append({
                    "frame_idx": frame_idx,
                    "timestamp": frame_t[frame_idx].isoformat(),
                    "track_id": int(box.id[0]),
                    "x": box.xywh[0][0],
                    "y": box.xywh[0][1],
                    "w": box.xywh[0][2],
                    "h": box.xywh[0][3],
                    "confidence": box.conf[0],
                    "class": classes[box.cls[0]],
                })

            cv2.imshow("Tracking", annon_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    keys = ["frame_idx", "timestamp", "track_id", "x", "y", "w", "h", "confidence", "class"]
    with open("./tracker_measa.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(detections)
