"""Utility helpers: logging, IoU, containment, FPS."""

import logging
import sys
import time


def setup_logger(name: str = "ppe", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(levelname)s | %(message)s",
                          datefmt="%H:%M:%S")
    )
    logger.addHandler(handler)
    return logger


def compute_iou(box_a, box_b) -> float:
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def containment_ratio(small_box, big_box) -> float:
    """Fraction of small_box's area that lies inside big_box."""
    xa1, ya1, xa2, ya2 = small_box
    xb1, yb1, xb2, yb2 = big_box
    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    small_area = max(1e-6, xa2 - xa1) * max(1e-6, ya2 - ya1)
    return inter / small_area


class FPSCounter:
    def __init__(self, window: int = 30):
        self.window = window
        self.times = []

    def tick(self):
        self.times.append(time.time())
        if len(self.times) > self.window:
            self.times.pop(0)

    def fps(self) -> float:
        if len(self.times) < 2:
            return 0.0
        return (len(self.times) - 1) / (self.times[-1] - self.times[0])