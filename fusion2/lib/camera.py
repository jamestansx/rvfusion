import numpy as np

from lib.sort import Sort

class CameraTracker(Sort):
    def __init__(self, *args, **kwargs):
        super(CameraTracker, self).__init__(*args, **kwargs)
        self.history = {}

    def update(self, ts, c_meas):
        detections = []
        for meas in c_meas:
            x, y, w, h = meas.x, meas.y, meas.w, meas.h
            x1 = int(x - w/2)
            x2 = int(x + w/2)
            y1 = int(y - h/2)
            y2 = int(y + h/2)
            detections.append([x1, y1, x2, y2, meas.conf])

        if len(detections) > 0:
            detections = np.array(detections)
        else:
            detections = np.empty((0, 5))

        ids = super(CameraTracker, self).update(detections)

        self.history[ts] = ids

        return ids
