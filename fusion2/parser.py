import csv
import math
import os

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum

class Sources(Enum):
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
    type: Sources
    data: list[Radar | Camera]

class TimeEvent(dict):
    ...

def parse_radar_csv(path, ev):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Radar CSV not found: {path}")

    with open(path, "r", newline="") as f:
        for r in csv.DictReader(f):
            ts = datetime.fromisoformat(r["timestamp"])
            range = float(r["range"])
            azimuth = float(r["azimuth"])
            velocity = float(r["velocity"])

            meas = Radar(range, azimuth, velocity)
            event = Event(Sources.Radar, meas)
            if ts in ev:
                ev[ts].append(event)
            else:
                ev[ts] = [event]

def parse_cam_csv(path, ev):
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
            event = Event(Sources.Vision, meas)
            if ts in ev:
                ev[ts].append(event)
            else:
                ev[ts] = [event]
