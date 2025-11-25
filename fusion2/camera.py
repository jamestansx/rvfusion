import numpy as np

from sort import Sort

def is_vehicle_static(track, velocity_threshold=1.0, min_history=5):
    """
    Detect if a vehicle is static based on Kalman filter velocity state.
    
    The SORT Kalman filter state vector is 7D: [x, y, s, r, vx, vy, vs]
    - Index 4: vx - velocity in x direction
    - Index 5: vy - velocity in y direction
    
    Args:
        track: KalmanBoxTracker instance (from SORT)
        velocity_threshold: threshold for considering velocity as stationary (pixels/frame)
        min_history: minimum history frames to consider
    
    Returns:
        bool: True if vehicle is static, False if moving
    """
    # Check if we have enough history
    if len(track.history) < min_history:
        return False
    
    # Extract velocity components from Kalman filter state
    vx = track.kf.x[4]  # velocity in x direction
    vy = track.kf.x[5]  # velocity in y direction
    
    # Compute velocity magnitude
    velocity = np.sqrt(vx**2 + vy**2)
    
    # Check if below threshold
    return velocity < velocity_threshold


def is_vehicle_static_from_history(track, distance_threshold=5.0, history_frames=10):
    """
    Detect static vehicle by checking position change over recent history.
    More robust than relying on velocity estimation when velocity is unreliable.
    
    Args:
        track: KalmanBoxTracker instance
        distance_threshold: max distance (pixels) for considering static
        history_frames: number of recent frames to check
    
    Returns:
        bool: True if vehicle is static
    """
    if len(track.history) < history_frames:
        return False
    
    # Get recent bounding boxes
    recent = track.history[-history_frames:]
    
    # Get center positions
    positions = []
    for bbox in recent:
        x = (bbox[0] + bbox[2]) / 2
        y = (bbox[1] + bbox[3]) / 2
        positions.append((x, y))
    
    # Compute max distance between first and last position
    start_pos = positions[0]
    end_pos = positions[-1]
    distance = np.sqrt((start_pos[0] - end_pos[0])**2 + 
                       (start_pos[1] - end_pos[1])**2)
    
    return distance < distance_threshold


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

    def get_static_tracks(self, velocity_threshold=1.0, min_history=5):
        """
        Get list of tracks that are currently static.
        
        Returns:
            list: Static track objects
        """
        static_tracks = []
        for trk in self.trackers:
            if is_vehicle_static(trk, velocity_threshold, min_history):
                static_tracks.append(trk)
        return static_tracks
    
    def get_moving_tracks(self, velocity_threshold=1.0, min_history=5):
        """
        Get list of tracks that are currently moving.
        
        Returns:
            list: Moving track objects
        """
        moving_tracks = []
        for trk in self.trackers:
            if not is_vehicle_static(trk, velocity_threshold, min_history):
                moving_tracks.append(trk)
        return moving_tracks

