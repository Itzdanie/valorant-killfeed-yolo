"""Quick check for whether a kill-feed slot has a row in it: count team-coloured pixels near the right edge."""

import cv2
import numpy as np
from PIL import Image

from kfd.frames import canon_row_right, canon_row_slots, crop_feed


def team_hues(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Masks of saturated teal, red and yellow (me-row) pixels."""
    h, s, v = cv2.split(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV))
    sat = (s >= 90) & (v >= 110)
    return sat & (h >= 80) & (h <= 92), sat & ((h <= 6) | (h >= 174)), sat & (h >= 27) & (h <= 33)


def _slot_bands():
    for top, bot in canon_row_slots():
        yield int(round(top + 4)), int(round(bot - 4))


def slot_scores_canon(crop: Image.Image, strip: int = 200) -> list[float]:
    teal, red, yellow = team_hues(np.asarray(crop.convert("RGB")))
    mask = teal | red | yellow
    x1 = int(round(canon_row_right()))
    return [float(mask[y0:y1, x1 - strip:x1].mean()) for y0, y1 in _slot_bands()]


def slot_two_tone(crop: Image.Image, width: int = 600, min_frac: float = 0.06) -> list[bool]:
    """Real rows have a teal side and a red side. Red/teal scenery and half-drawn rows usually don't."""
    teal, red, _ = team_hues(np.asarray(crop.convert("RGB")))
    x1 = int(round(canon_row_right()))
    x0 = max(0, x1 - width)
    return [bool(teal[y0:y1, x0:x1].mean() >= min_frac and red[y0:y1, x0:x1].mean() >= min_frac)
            for y0, y1 in _slot_bands()]


def slot_scores(frame: Image.Image) -> list[float]:
    return slot_scores_canon(crop_feed(frame))
