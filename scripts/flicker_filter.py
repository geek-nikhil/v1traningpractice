"""Per-box static-glare (flicker) filter.

Drops fire detections whose confidence / centre / area are statistically frozen over a
window of frames. Real flames flicker; lamps, LEDs, headlights and sun glare do not.

See docs/flicker-logic.md for the design rationale and tuning notes.

Usage:
    filt = FlickerFilter(window=10)
    static_ids = filt.update(fire_detections)   # set of ids of static detections
    for d in fire_detections:
        if id(d) in static_ids: continue        # suppress
"""

from __future__ import annotations

from collections import deque

import numpy as np

FLICKER_MATCH_IOU = 0.3


def iou(a, b) -> float:
    """IoU of two normalised detections (x_center, y_center, width, height)."""
    ax1, ay1 = a.x_center - a.width / 2, a.y_center - a.height / 2
    ax2, ay2 = a.x_center + a.width / 2, a.y_center + a.height / 2
    bx1, by1 = b.x_center - b.width / 2, b.y_center - b.height / 2
    bx2, by2 = b.x_center + b.width / 2, b.y_center + b.height / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


class FlickerFilter:
    """IoU-tracked static detector. One history per object, not per frame."""

    def __init__(self, window: int = 10, conf_std: float = 0.05,
                 drift: float = 0.01, area_change: float = 0.15,
                 max_miss: int = 5):
        self.window = window
        self.conf_std = conf_std
        self.drift = drift
        self.area_change = area_change
        self.max_miss = max_miss
        self.tracks: dict[int, dict] = {}
        self._next_id = 0
        self._last_ids: dict[int, int] = {}

    def update(self, dets: list) -> set[int]:
        """Feed this frame's fire detections; return ids of static ones."""
        matched: set[int] = set()

        for d in dets:
            best_id, best_iou = -1, FLICKER_MATCH_IOU
            for tid, t in self.tracks.items():
                if tid in matched:
                    continue
                score = iou(d, t["box"])
                if score > best_iou:
                    best_id, best_iou = tid, score

            if best_id >= 0:
                t = self.tracks[best_id]
                t["box"] = d
                t["hist"].append((d.x_center, d.y_center,
                                  d.width * d.height, d.confidence))
                t["miss"] = 0
                matched.add(best_id)
            else:
                self.tracks[self._next_id] = {
                    "box": d,
                    "hist": deque([(d.x_center, d.y_center,
                                    d.width * d.height, d.confidence)],
                                  maxlen=self.window),
                    "miss": 0,
                    "static": False,
                }
                matched.add(self._next_id)
                self._next_id += 1

        static_ids: set[int] = set()
        for tid in list(self.tracks):
            t = self.tracks[tid]
            if tid not in matched:
                t["miss"] += 1
                if t["miss"] > self.max_miss:
                    del self.tracks[tid]
                continue
            if len(t["hist"]) >= self.window:
                arr = np.array(t["hist"])
                c_std = float(arr[:, 3].std())
                drift = float(np.hypot(arr[-1, 0] - arr[0, 0],
                                       arr[-1, 1] - arr[0, 1]))
                a0, a1 = float(arr[0, 2]), float(arr[-1, 2])
                a_chg = abs(a1 - a0) / max(a0, 1e-9)

                if not t["static"]:
                    if (c_std < self.conf_std and drift < self.drift
                            and a_chg < self.area_change):
                        t["static"] = True
                elif (c_std > 2 * self.conf_std or drift > 2 * self.drift
                        or a_chg > 2 * self.area_change):
                    t["static"] = False
            if t["static"]:
                static_ids.add(tid)

        self._last_ids = {id(d): tid for tid, t in self.tracks.items()
                          for d in [t["box"]]}
        return static_ids

    def box_id(self, d) -> int:
        return self._last_ids.get(id(d), -1)
