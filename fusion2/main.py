import cv2
import numpy as np

from lib.camera import CameraTracker
from lib.dbscan import deduplicate_radars_dbscan
from lib.parser import Source, TimeEvent
from lib.radar import RadarTracker, RadarTracker2, RadarCluster
from lib.video import create_video_writer

if __name__ == "__main__":
    # TODO: config read from toml file
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-radar",    required=True, help="Radar detection csv path")
    parser.add_argument("-camera",   required=True, help="camera detection csv path")
    parser.add_argument("-video",    required=True, help="Video path")
    parser.add_argument("-calib",    required=True, help="Homography calibration npz path")
    parser.add_argument("-keyframe", required=True, help="Frame time log path")
    parser.add_argument("-o", "--output", help="video output path")
    parser.add_argument("-v", "--visualize", action="store_true", help="Show visualization")
    args = parser.parse_args()

    if args.visualize or args.output is not None:
        cap = cv2.VideoCapture(args.video)
    H = np.load(args.calib)["H"]

    writer = None
    if args.output is not None:
        writer = create_video_writer(cap, args.output)

    ev = TimeEvent()
    ev.parse_cam_csv(args.camera)
    ev.parse_radar_csv(args.radar)
    ev.read_key_frames(args.keyframe)

    rtracker = RadarTracker(H)
    ctracker = CameraTracker()
    rt = RadarTracker2(process_var=0.9**2, gate_prob=1.0, max_miss_seconds=1/2.0)

    # TODO: build different test cases (scenarios)
    for t in sorted(ev):
        r_meas = ev.get_measurements(t, Source.Radar)
        c_meas = ev.get_measurements(t, Source.Vision)

        # TODO: preprocess radar measurements
        cluster = []
        merged = deduplicate_radars_dbscan(r_meas, eps_meters=5.0, min_samples=2)
        for m in merged:
            x, p, _ = m
            cluster.append(RadarCluster(x_vec=x, P=p, members=[], timestamp=t))

        rt.update(cluster, t)


        # !fusion tracking here!
        rids = rtracker.update(t, r_meas)
        if ev.is_key_frame(t):
            ids = ctracker.update(t, c_meas)
            # rtracker.match_camera(t, ids)
        # fusion tracking end

        # draw frame
        if args.visualize and ev.is_key_frame(t):
            ret, frame = cap.read()

            for trk in rtracker.active_tracks:
                trk.annontate_frame(frame)

            # for trk in rt.get_active_tracks():
            #     x, _ = trk.get_state()
            #
            #     x, y = x[0:2, 0]
            #     uv = H @ np.array([x, y, 1])
            #     uv /= uv[2]
            #     u, v = int(uv[0]), int(uv[1])
            #     color = (0, 0, 255)
            #     cv2.circle(frame, (u, v), 5, color, 2)
            #     cv2.putText(frame, f"id {trk.id}", (u, v-10),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


            for v in ids:
                x1, y1, x2, y2, id = v.astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"id {id}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            # draw frame, optionally save the frame
            cv2.imshow("Fusion", frame)
            if writer is not None:
                writer.write(frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # cleanup
    if writer is not None or args.visualize:
        cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    # plot_tracks(rtracker.track_history.items())
    # save_tracks(rtracker.track_history.items())
