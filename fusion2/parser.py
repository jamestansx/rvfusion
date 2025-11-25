import csv
import math
import os

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum

class Source(Enum):
    Vision = 0
    Radar = 1

@dataclass
class Camera:
    id: int
    x: float
    y: float
    w: float
    h: float
    conf: float

@dataclass
class Radar:
    range: float
    azimuth: float
    velocity: float

    def radian(self):
        rad = math.radians(self.azimuth)
        return float(math.atan2(math.sin(rad), math.cos(rad)))

    def x(self):
        return self.range * math.cos(self.radian())

    def y(self):
        return self.range * math.sin(self.radian())

    def vx(self):
        return self.velocity * math.cos(self.radian())

    def vy(self):
        return self.velocity * math.sin(self.radian())

@dataclass
class Event:
    type: Source
    data: list[Radar | Camera]

class TimeEvent(dict):
    def __init__(self, *args, **kwargs):
        self.key_frames = []
        super(TimeEvent, self).__init__(*args, **kwargs)

    def get_measurements(self, ts, source):
        return [v.data for v in self[ts] if v.type == source]

    def is_key_frame(self, ts):
        return ts in self.key_frames

    def read_key_frames(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Radar CSV not found: {path}")

        with open(path, "r") as f:
            for line in f.readlines():
                self.key_frames.append(datetime.fromisoformat(line.strip()))

    def parse_radar_csv(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Radar CSV not found: {path}")

        with open(path, "r", newline="") as f:
            for r in csv.DictReader(f):
                ts = datetime.fromisoformat(r["timestamp"])
                range = float(r["range"])
                azimuth = float(r["azimuth"])
                velocity = float(r["velocity"])

                meas = Radar(range, azimuth, velocity)
                event = Event(Source.Radar, meas)
                if ts in self:
                    self[ts].append(event)
                else:
                    self[ts] = [event]

    def parse_cam_csv(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Radar CSV not found: {path}")

        with open(path, "r", newline="") as f:
            for r in csv.DictReader(f):
                ts = datetime.fromisoformat(r["timestamp"])
                id = int(r["track_id"])
                x = float(r["x"])
                y = float(r["y"])
                w = float(r["w"])
                h = float(r["h"])
                conf = float(r["confidence"])

                meas = Camera(id, x, y, w, h, conf)
                event = Event(Source.Vision, meas)
                if ts in self:
                    self[ts].append(event)
                else:
                    self[ts] = [event]
