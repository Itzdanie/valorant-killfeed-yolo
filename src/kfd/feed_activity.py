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


def bar_team_hues(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Team bar colour masks tuned for compressed/semi-transparent kill-feed name strips.

    720p/stream-compressed Valorant green-teal ally bars often shift to H=60..79, S=45..88
    over map geometry, narrower than raw scenery thresholds in feed_activity.team_hues.
    """
    h, s, v = cv2.split(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV))
    sat = (s >= 42) & (v >= 95)
    teal = sat & (h >= 58) & (h <= 98)
    red = sat & ((h <= 8) | (h >= 172))
    yellow = sat & (h >= 24) & (h <= 36)
    return teal, red, yellow


def _slot_bands():
    for top, bot in canon_row_slots():
        yield int(round(top + 4)), int(round(bot - 4))


def slot_scores_canon(crop: Image.Image, strip: int = 200) -> list[float]:
    teal, red, yellow = team_hues(np.asarray(crop.convert("RGB")))
    mask = teal | red | yellow
    x1 = int(round(canon_row_right()))
    return [float(mask[y0:y1, x1 - strip:x1].mean()) for y0, y1 in _slot_bands()]


def may_have_rows(rgb: np.ndarray, strip: int = 200) -> bool:
    """False only if a feed crop surely has no row: no slot has team colours at the victim's end. Takes well under 1 ms.

    Limits checked on six full matches (3,392 frames with rows): normal rows scored .20+, and the two that were missed
    were fading out, with the same row found in the frames around them. Scenery passes about a third of the time.
    """
    x1 = int(round(canon_row_right()))
    part = rgb[::2, x1 - strip:x1:2]
    bands = [(int(round((top + 4) / 2)), int(round((bot - 4) / 2))) for top, bot in canon_row_slots()]
    if np.percentile(part[slice(*bands[0])].max(axis=2), 98) < 40:  # faded to black; the detector can still read it
        return True
    masks = bar_team_hues(part)
    return any(m[y0:y1].mean() >= 0.15 for m in masks for y0, y1 in bands)


def slot_two_tone(crop: Image.Image, width: int = 600, min_frac: float = 0.06) -> list[bool]:
    """Real rows have a teal side and a red side. Red/teal scenery and half-drawn rows usually don't."""
    teal, red, _ = team_hues(np.asarray(crop.convert("RGB")))
    x1 = int(round(canon_row_right()))
    x0 = max(0, x1 - width)
    return [bool(teal[y0:y1, x0:x1].mean() >= min_frac and red[y0:y1, x0:x1].mean() >= min_frac)
            for y0, y1 in _slot_bands()]


def slot_one_colour(crop: Image.Image, min_frac: float = 0.25, max_frac: float = 0.85) -> list[bool]:
    """Team kills and revives have the same team colour on both sides, so slot_two_tone misses them.

    The colour must be strong at the victim's end and again further left (the shortest rows are about 320 px), which
    half-drawn rows and small scenery fail. A solid coloured wall fails max_frac: a row's portrait and name leave gaps.
    """
    teal, red, _ = team_hues(np.asarray(crop.convert("RGB")))
    x1 = int(round(canon_row_right()))
    return [any(min_frac <= m[y0:y1, x1 - 200:x1].mean() <= max_frac and m[y0:y1, x1 - 320:x1 - 200].mean() >= min_frac
                for m in (teal, red))
            for y0, y1 in _slot_bands()]


def slot_scores(frame: Image.Image) -> list[float]:
    return slot_scores_canon(crop_feed(frame))
