"""Detections -> kill-feed rows (per frame) -> kill events (tracked across frames).

In a row the leftmost agent is the killer, the rightmost is the victim, and the kill icon sits
between them. A revive icon means it's a revive; same team colour on both sides means a team kill.
"""

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from statistics import median

import numpy as np

from kfd.feed_activity import team_hues

AGENT, NUMERAL = "agent_", "numeral_"
KILL_ICON_PREFIXES = ("weapon_", "ability_", "special_")
REVIVE = "special_revive"


@dataclass
class Det:
    cls: str
    conf: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return self.y1 - self.y0


@dataclass
class FeedRow:
    killer: str | None
    victim: str | None
    icon: str | None
    headshot: bool = False
    wallbang: bool = False
    numeral: int | None = None
    is_me: bool = False
    kind: str = "kill"  # kill | teamkill | revive
    killer_team: str | None = None  # ally | enemy
    y: float = 0.0
    conf: float = 0.0
    dets: list[Det] = field(default_factory=list, repr=False)

    @property
    def environment(self) -> bool:
        return self.killer is None and self.victim is not None


@dataclass
class Event:
    t: float
    t_last: float
    killer: str | None
    victim: str | None
    icon: str | None
    kind: str
    headshot: bool
    wallbang: bool
    is_me: bool
    killer_team: str | None
    numeral: int | None
    multikill: int = 1
    frames: int = 1
    y_last: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("y_last")
        d["t"], d["t_last"] = round(self.t, 2), round(self.t_last, 2)
        return d


def dets_from_result(result, names: Sequence[str] | dict) -> list[Det]:
    b = result.boxes
    return [Det(names[int(c)], float(s), *map(float, xyxy))
            for xyxy, c, s in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist())]


def detect_rows(model, rgb: np.ndarray, conf: float, imgsz: int,
                agnostic: bool = True) -> tuple[list[Det], list["FeedRow"]]:
    """Run the detector on one canonical RGB feed crop; return its detections and parsed rows."""
    res = model.predict(np.ascontiguousarray(rgb[..., ::-1]), imgsz=imgsz, conf=conf, agnostic_nms=agnostic,
                        verbose=False)[0]
    dets = dets_from_result(res, model.names)
    return dets, parse_frame(dets, rgb)


def group_rows(dets: Iterable[Det], tol_frac: float = 0.5) -> list[list[Det]]:
    """Cluster by y-centre, top to bottom."""
    dets = [d for d in dets if d.cls != "me_row"]
    if not dets:
        return []
    ref = [d.h for d in dets if d.cls.startswith(AGENT)] or [d.h for d in dets]
    tol = tol_frac * median(ref)
    rows: list[list[Det]] = []
    for d in sorted(dets, key=lambda d: d.cy):
        if rows and abs(d.cy - median(x.cy for x in rows[-1])) <= tol:
            rows[-1].append(d)
        else:
            rows.append([d])
    return rows


def _team_of(rgb: np.ndarray) -> str | None:
    if rgb.size == 0:
        return None
    teal, red, yellow = team_hues(rgb)
    ally, enemy = teal.mean() + yellow.mean(), red.mean()
    if max(ally, enemy) < 0.08:
        return None
    return "ally" if ally >= enemy else "enemy"


def side_colours(crop: np.ndarray, row: list[Det], killer: Det | None, victim: Det | None) -> tuple[str | None, str | None]:
    """Which team colour is behind the killer's name and behind the victim's name."""
    y0 = int(max(0, min(d.y0 for d in row)))
    y1 = int(min(crop.shape[0], max(d.y1 for d in row)))
    mids = [d for d in row if d is not killer and d is not victim and not d.cls.startswith(NUMERAL)]
    left_end = min((d.x0 for d in mids), default=None)
    right_start = max((d.x1 for d in mids), default=None)
    k = v = None
    if killer is not None and left_end is not None and left_end - killer.x1 > 6:
        k = _team_of(crop[y0:y1, int(killer.x1) + 2:int(left_end) - 2])
    if victim is not None and right_start is not None and victim.x0 - right_start > 6:
        v = _team_of(crop[y0:y1, int(right_start) + 2:int(victim.x0) - 2])
    return k, v


def parse_row(row: list[Det], me_boxes: Sequence[Det] = (), crop: np.ndarray | None = None) -> FeedRow:
    row = sorted(row, key=lambda d: d.cx)
    agents = [d for d in row if d.cls.startswith(AGENT)]
    killer = victim = None
    if len(agents) >= 2:
        killer, victim = agents[0], agents[-1]
    elif len(agents) == 1:
        a = agents[0]
        others = [d for d in row if d is not a and not d.cls.startswith(NUMERAL)]
        # one agent sitting right of every icon = someone died to the environment (fall, spike...)
        if others and a.cx > max(d.cx for d in others):
            victim = a
        else:
            killer = a
    lo = killer.cx if killer else -np.inf
    hi = victim.cx if victim else np.inf
    between = [d for d in row if lo < d.cx < hi]
    icons = [d for d in between if d.cls.startswith(KILL_ICON_PREFIXES)]
    kill_icons = [d for d in icons if d.cls != REVIVE]
    icon = max(kill_icons, key=lambda d: d.conf).cls if kill_icons else None
    revive = any(d.cls == REVIVE for d in row)
    numerals = [d for d in row if d.cls.startswith(NUMERAL) and (killer is None or d.cx < killer.cx)]
    numeral = int(max(numerals, key=lambda d: d.conf).cls.split("_")[1]) if numerals else None
    y = median(d.cy for d in row)
    is_me = any(m.y0 <= y <= m.y1 for m in me_boxes)

    kteam = vteam = None
    if crop is not None:
        kteam, vteam = side_colours(crop, row, killer, victim)
    if revive:
        kind = "revive"
    elif kteam is not None and kteam == vteam:
        kind = "teamkill"
    else:
        kind = "kill"
    if is_me:
        kteam = "ally" if killer is not None else kteam
    return FeedRow(
        killer=killer.cls if killer else None, victim=victim.cls if victim else None, icon=icon,
        headshot=any(d.cls == "headshot" for d in between), wallbang=any(d.cls == "wallbang" for d in between),
        numeral=numeral, is_me=is_me, kind=kind, killer_team=kteam, y=y,
        conf=float(np.mean([d.conf for d in row])), dets=row)


def parse_frame(dets: Sequence[Det], crop: np.ndarray | None = None) -> list[FeedRow]:
    """All rows in one frame. Rows with no victim yet are still sliding in, so skip them."""
    me = [d for d in dets if d.cls == "me_row"]
    rows = [parse_row(r, me, crop) for r in group_rows(dets)]
    return [r for r in rows if r.victim]


def _same_event(e: Event, r: FeedRow, y_tol: float) -> bool:
    """Same killer/victim/kind and no conflicting icon. Rows only ever move up, so a lower match is a new kill."""
    if (e.killer, e.victim, e.kind) != (r.killer, r.victim, r.kind):
        return False
    if r.y > e.y_last + y_tol:
        return False
    return e.icon is None or r.icon is None or e.icon == r.icon


def track(frames: Iterable[tuple[float, list[FeedRow]]], gap: float = 3.0,
          multikill_window: float = 15.0, y_tol: float = 15.0) -> list[Event]:
    """frames is (time_s, rows) in time order. An event's time is the first frame its row showed up."""
    events: list[Event] = []
    open_: list[Event] = []
    for t, rows in frames:
        open_ = [e for e in open_ if t - e.t_last <= gap]
        used: set[int] = set()
        for r in rows:
            match = next((e for e in open_ if id(e) not in used and _same_event(e, r, y_tol)), None)
            if match is None:
                match = Event(t=t, t_last=t, killer=r.killer, victim=r.victim, icon=r.icon, kind=r.kind,
                              headshot=r.headshot, wallbang=r.wallbang, is_me=r.is_me,
                              killer_team=r.killer_team, numeral=r.numeral, frames=0)
                events.append(match)
                open_.append(match)
            used.add(id(match))
            match.t_last = t
            match.y_last = r.y
            match.frames += 1
            match.icon = match.icon or r.icon
            match.headshot |= r.headshot
            match.wallbang |= r.wallbang
            match.is_me |= r.is_me
            match.killer_team = match.killer_team or r.killer_team
            match.numeral = match.numeral or r.numeral
    _count_multikills(events, multikill_window)
    return events


def _count_multikills(events: list[Event], window: float) -> None:
    last: dict[tuple, tuple[float, int]] = {}
    for e in sorted(events, key=lambda e: e.t):
        if e.kind != "kill" or e.killer is None:
            continue
        key = (e.killer, e.killer_team)
        prev = last.get(key)
        n = prev[1] + 1 if prev and e.t - prev[0] <= window else 1
        if e.numeral:
            n = e.numeral
        e.multikill = n
        last[key] = (e.t, n)
