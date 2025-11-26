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
    with open("./radar_with_ids.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(detections)
