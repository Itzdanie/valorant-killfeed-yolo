"""Read what the detector can't from the portraits in a row, by comparing pixels with the game's own agent art:

- the small assist portraits left of the killer, which the detector is trained to ignore. They are half the size of the
  killer's and level with its top edge, touching it or with an ability icon in between.
- which team the killer is on, when coloured light behind the half-transparent name bar hides it.
- who the killer is, when a map marker is drawn over the portrait.
"""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from kfd import ASSETS_DIR
from kfd.classes import asset_files

AGENTS = [c for c in asset_files() if c.startswith("agent_")]
PLATE = {"ally": (87, 205, 175), "enemy": (235, 85, 85)}
KILLER_W, KILLER_H = 78, 39  # on the canonical feed crop
W, H = 42, 21
REACH = 190  # how far left of the killer to look
MIN_GAP = 25  # px between two portraits; closer hits are the same one
# Averaged over a row's frames, on four full matches: real portraits scored .52+ (.46 for one under purple light),
# an ability icon mistaken for a portrait up to .48, and anything else right beside the killer up to .37.
MIN_SCORE = 0.5
MIN_SCORE_BESIDE, BESIDE = 0.42, 47  # a portrait touching the killer's can only be in one place
MIN_TEAM_MARGIN = 0.03
MIN_GUESS, MIN_GUESS_MARGIN, MIN_GUESS_FRAMES = 0.55, 0.04, 3


@lru_cache(maxsize=None)
def portrait(cls: str, team: str, w: int, h: int) -> np.ndarray:
    art = Image.open(ASSETS_DIR / asset_files()[cls][0]).convert("RGBA")
    plate = Image.new("RGBA", art.size, PLATE[team] + (255,))
    plate.alpha_composite(art)
    return cv2.resize(np.asarray(plate.convert("RGB")), (w, h), interpolation=cv2.INTER_AREA)


def _edges(rgb: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.dstack([cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)])


@lru_cache(maxsize=None)
def _templates(team: str) -> list[tuple[np.ndarray, np.ndarray]]:
    small = [portrait(cls, team, W, H) for cls in AGENTS]
    return [(p[2:-2, 3:-3], _edges(p)[2:-2, 3:-3]) for p in small]


def _match_plate(region: np.ndarray, killer: str, team: str) -> tuple[float, int, int]:
    """Best score of the killer's portrait in the region, and the top-left corner of its plate there."""
    art = portrait(killer, team, KILLER_W, KILLER_H)[2:-2, 4:-6]
    if region.shape[0] < art.shape[0] or region.shape[1] < art.shape[1]:
        return 0.0, 0, 0
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(region, art, cv2.TM_CCOEFF_NORMED))
    return score, x - 4, y - 2


def _around(rgb: np.ndarray, box) -> tuple[np.ndarray, int, int]:
    """The pixels where the killer's plate can be; the detected box can be ~20 px off."""
    x0, y0 = max(0, int(box[2]) - KILLER_W - 14), max(0, int(box[1]) - 10)
    return rgb[y0:int(box[3]) + 10, x0:int(box[2]) + 30], x0, y0


def plate_team(rgb: np.ndarray, box, killer: str) -> str | None:
    """Team from the solid colour behind the killer's portrait. None = too close to call."""
    if killer not in asset_files():
        return None
    region = _around(rgb, box)[0]
    score = {team: _match_plate(region, killer, team)[0] for team in PLATE}
    best = max(score, key=score.get)
    return best if score[best] > 0.5 and score[best] - min(score.values()) >= MIN_TEAM_MARGIN else None


def guess_killer(rgb: np.ndarray, y: float, x_end: float, team: str) -> tuple[dict[str, float], tuple] | None:
    """Score every agent as the killer of the row centred on `y`, left of `x_end`; also the best one's box."""
    x0, y0 = max(0, int(x_end) - 420), max(0, int(y) - KILLER_H // 2 - 10)
    region = rgb[y0:int(y) + KILLER_H // 2 + 10, x0:int(x_end)]
    hits = {cls: _match_plate(region, cls, team) for cls in AGENTS}
    _, x, top = max(hits.values())
    if not any(score for score, _, _ in hits.values()):
        return None
    x, top = x + x0, top + y0
    return {cls: score for cls, (score, _, _) in hits.items()}, (x, top, x + KILLER_W, top + KILLER_H)


def pick_killer(guesses: list[dict[str, float]]) -> str | None:
    """The agent that clearly fits best over several frames, if any."""
    if len(guesses) < MIN_GUESS_FRAMES:
        return None
    ranked = sorted(((float(np.mean([g[cls] for g in guesses])), cls) for cls in guesses[0]), reverse=True)
    clear = len(ranked) < 2 or ranked[0][0] - ranked[1][0] >= MIN_GUESS_MARGIN
    return ranked[0][1] if ranked[0][0] >= MIN_GUESS and clear else None


def assist_scores(rgb: np.ndarray, box, killer: str | None, team: str | None) -> np.ndarray | None:
    """How well each of AGENTS fits at each spot left of the killer, whose box this is, in one frame.

    Column i is a portrait starting REACH - i px left of the killer's plate, so frames can be averaged.
    None = the killer's plate could not be read.
    """
    if killer not in asset_files() or team not in PLATE:
        return None
    region, x0, y0 = _around(rgb, box)
    score, x, y = _match_plate(region, killer, team)
    x, y = x + x0, max(0, y + y0 - 1)
    if score <= 0.5 or x + 2 <= 0 or y + H + 2 > rgb.shape[0]:  # x: the plate is cut off by the crop's left edge
        return None
    strip = cv2.copyMakeBorder(rgb[y:y + H + 2, max(0, x - REACH):x + 2], 0, 0, max(0, REACH - x), 0,
                               cv2.BORDER_REPLICATE)
    inner, edges = strip[2:-2, 3:-3], _edges(strip)[2:-2, 3:-3]
    return np.stack([(cv2.matchTemplate(inner, art, cv2.TM_CCOEFF_NORMED)
                      + cv2.matchTemplate(edges, art_edges, cv2.TM_CCOEFF_NORMED)).max(axis=0) / 2
                     for art, art_edges in _templates(team)])


def pick_assists(frames: list[np.ndarray], killer: str | None) -> list[str]:
    """Agents assisting in a row, from its `assist_scores` in every frame it could be read in."""
    if not frames:
        return []
    mean = np.mean(frames, axis=0)
    cutoff = np.where(REACH - np.arange(mean.shape[1]) <= BESIDE, MIN_SCORE_BESIDE, MIN_SCORE)
    found: list[tuple[int, str]] = []
    for _, i, cls in sorted(((mean[a, i], i, AGENTS[a]) for a, i in zip(*np.nonzero(mean >= cutoff))), reverse=True):
        if cls != killer and all(abs(i - j) > MIN_GAP and cls != other for j, other in found):
            found.append((i, cls))
    return sorted(cls for _, cls in found)
