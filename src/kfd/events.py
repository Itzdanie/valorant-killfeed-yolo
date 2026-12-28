"""Detections -> kill-feed rows (per frame) -> kill events (tracked across frames).

In a row the leftmost agent is the killer, the rightmost is the victim, and the kill icon sits
between them. A revive icon means it's a revive; same team colour on both sides means a team kill.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from statistics import median

import cv2
import numpy as np

from kfd.assists import assist_scores, guess_killer, pick_assists, pick_killer, plate_team
from kfd.feed_activity import bar_team_hues, team_hues
from kfd.frames import canon_row_slots

AGENT, NUMERAL = "agent_", "numeral_"
KILL_ICON_PREFIXES = ("weapon_", "ability_", "special_")
REVIVE = "special_revive"
ROW_S = 4.5  # a row stays on screen at least this long
HIDDEN_S = 5.0  # longest a row can be hidden and still be the same row
HIDDEN_MAX_AGE_S = 8.0
UNKNOWN = "unknown"  # victim of a row that stayed up without its victim ever being recognized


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
    assists: np.ndarray | None = field(default=None, repr=False)  # scores from kfd.assists; None = not readable
    guess: dict[str, float] | None = field(default=None, repr=False)  # killer not detected: how well each agent fits
    guess_team: str | None = None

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
    assists: list[str] = field(default_factory=list)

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
                agnostic: bool = True, partial: bool = False) -> tuple[list[Det], list["FeedRow"]]:
    """Run the detector on one canonical RGB feed crop; return its detections and parsed rows (see parse_frame)."""
    res = model.predict(np.ascontiguousarray(rgb[..., ::-1]), imgsz=imgsz, conf=conf, agnostic_nms=agnostic,
                        verbose=False)[0]
    dets = dets_from_result(res, model.names)
    return dets, parse_frame(dets, rgb, partial)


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
    teal, red, yellow = bar_team_hues(rgb)
    ally, enemy = float(teal.mean() + yellow.mean()), float(red.mean())
    if max(ally, enemy) < 0.08:
        # Fallback to strict feed_activity hues for synthetic/high-saturation edge cases
        t2, r2, y2 = team_hues(rgb)
        ally, enemy = float(t2.mean() + y2.mean()), float(r2.mean())
        if max(ally, enemy) < 0.08:
            return None
    return "ally" if ally >= enemy else "enemy"


def side_colours(crop: np.ndarray, row: list[Det], killer: Det | None, victim: Det | None) -> tuple[str | None, str | None]:
    """Which team colour is behind the killer's name and behind the victim's name."""
    y0 = int(max(0, min(d.y0 for d in row)))
    y1 = int(min(crop.shape[0], max(d.y1 for d in row)))
    mids = [
        d for d in row
        if not d.cls.startswith(AGENT) and not d.cls.startswith(NUMERAL)
    ]
    left_end = min((d.x0 for d in mids), default=None)
    right_start = max((d.x1 for d in mids), default=None)
    k = v = None
    if killer is not None and left_end is not None and left_end - killer.x1 > 6:
        # Sample the outer 75% closest to killer portrait, staying clear of the center colour fade
        x0 = int(killer.x1) + 2
        x1 = int(killer.x1 + (left_end - killer.x1) * 0.75)
        if x1 - x0 < 4:
            x1 = int(left_end) - 2
        k = _team_of(crop[y0:y1, x0:x1])
    if victim is not None and right_start is not None and victim.x0 - right_start > 6:
        # Sample the outer 75% closest to victim portrait so the center diagonal blend never bleeds in
        x1 = int(victim.x0) - 2
        x0 = int(victim.x0 - (victim.x0 - right_start) * 0.75)
        if x1 - x0 < 4:
            x0 = int(right_start) + 2
        v = _team_of(crop[y0:y1, x0:x1])
    # Fallback when weapon icon was missed on this frame (mids == []): sample left/right thirds between portraits
    if (k is None or v is None) and killer is not None and victim is not None:
        span = victim.x0 - killer.x1
        if span > 30:
            if k is None:
                k = _team_of(crop[y0:y1, int(killer.x1) + 4:int(killer.x1 + span * 0.34)])
            if v is None:
                v = _team_of(crop[y0:y1, int(victim.x0 - span * 0.34):int(victim.x0) - 4])
    return k, v


def parse_row(row: list[Det], me_boxes: Sequence[Det] = (), crop: np.ndarray | None = None) -> FeedRow:
    row = sorted(row, key=lambda d: d.cx)
    agents = [d for d in row if d.cls.startswith(AGENT)]
    mid_indicators = [
        d for d in row
        if d.cls.startswith(KILL_ICON_PREFIXES) or d.cls in ("headshot", "wallbang")
    ]
    mid_x0 = min((d.cx for d in mid_indicators), default=None)

    killer = victim = None
    if len(agents) >= 2:
        victim = agents[-1]
        # Assist portraits stack to the FAR LEFT of the killer portrait in Valorant's HUD.
        # Pick the rightmost agent sitting to the left of the kill icon as the true killer.
        left_candidates = [a for a in agents[:-1] if mid_x0 is None or a.cx < mid_x0]
        killer = left_candidates[-1] if left_candidates else agents[0]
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
        gun = icon is not None and icon.startswith("weapon_")
        self_death = killer is not None and victim is not None and killer.cls == victim.cls and not gun
        # Coloured light shows through the name bars but not the portraits, so those settle an odd reading.
        if killer is not None and not self_death and (victim is None or kteam == vteam):
            kteam = plate_team(crop, (killer.x0, killer.y0, killer.x1, killer.y1), killer.cls) or kteam
    if revive:
        kind = "revive"
    elif kteam is not None and kteam == vteam:
        kind = "teamkill"
    else:
        kind = "kill"
    if kind == "kill" and killer is not None and kteam is None and vteam in ("ally", "enemy"):
        kteam = "enemy" if vteam == "ally" else "ally"
    if is_me:
        kteam = "ally" if killer is not None else kteam
    assists = guess = guess_team = None
    if crop is not None and killer is not None and (kind == "kill" or (kind == "teamkill" and self_death)):
        assists = assist_scores(crop, (killer.x0, killer.y0, killer.x1, killer.y1), killer.cls, kteam)
    elif crop is not None and killer is None and victim is not None and vteam and gun:
        # Nobody dies to a gun without a killer: the portrait is covered.
        team = "enemy" if vteam == "ally" else "ally"
        found = guess_killer(crop, y, min(d.x0 for d in mid_indicators), team)
        if found is not None:
            guess, box = found
            guess_team, assists = team, assist_scores(crop, box, max(guess, key=guess.get), team)
    return FeedRow(
        killer=killer.cls if killer else None, victim=victim.cls if victim else None, icon=icon,
        headshot=any(d.cls == "headshot" for d in between), wallbang=any(d.cls == "wallbang" for d in between),
        numeral=numeral, is_me=is_me, kind=kind, killer_team=kteam, y=y,
        conf=float(np.mean([d.conf for d in row])), dets=row, assists=assists, guess=guess, guess_team=guess_team)


def parse_frame(dets: Sequence[Det], crop: np.ndarray | None = None, partial: bool = False) -> list[FeedRow]:
    """All rows in one frame. A row with no victim may still be sliding in, which one frame can't tell, so skip it.

    With `partial`, keep those that have a killer and a kill or revive icon: track() can tell by how long they stay.

    Anything below the last slot is not the feed: the Tab scoreboard has agents and guns in a line too.
    """
    me = [d for d in dets if d.cls == "me_row"]
    rows = [parse_row(r, me, crop) for r in group_rows(dets)]
    return [r for r in rows if r.y <= canon_row_slots()[-1][1]
            and (r.victim or (partial and r.killer and (r.icon or r.kind == "revive")))]


def _same_event(e: Event, r: FeedRow, y_tol: float, strict: bool = True) -> bool:
    """Match a frame row to an open tracked kill-feed banner.

    Rows only ever move up, so a lower match (r.y > e.y_last + y_tol) is always a new kill.
    In relaxed mode (`strict=False`), allows matching the same physical kill-feed banner across
    1-frame killer-portrait, bar-color, or missing-icon flickers so majority voting resolves them.
    """
    if e.victim != r.victim:
        return False
    if r.y > e.y_last + y_tol:
        return False
    if (e.kind == "revive") != (r.kind == "revive"):
        return False
    if strict:
        if (e.killer, e.kind) != (r.killer, r.kind):
            return False
        return e.icon is None or r.icon is None or e.icon == r.icon
    # Relaxed physical-banner match (same victim, rising/same y, non-revive):
    # Protect opposite-team kills of mirrored victims when both teams are known and killers differ.
    if e.killer_team and r.killer_team and e.killer_team != r.killer_team and e.killer != r.killer:
        return False
    # If both killer AND non-empty icon disagree, treat as distinct unless same killer flickered weapon
    if e.killer and r.killer and e.killer != r.killer and e.icon and r.icon and e.icon != r.icon:
        return False
    return True


def _match_unnamed(events: list[Event], r: FeedRow, t: float, t_prev: float, y_tol: float) -> Event | None:
    """The event `r` belongs to when the victim is missing from the row, the event or both.

    `events` are the ones not matched to another row of this frame, `t_prev` is the time of the frame before.
    """
    def fits(e: Event) -> bool:
        if (e.victim and r.victim) or r.y > e.y_last + y_tol or (e.kind == "revive") != (r.kind == "revive"):
            return False
        # a row past its time that was already gone in the last frame won't come back: this is the next kill
        if t - e.t > (HIDDEN_MAX_AGE_S if e.t_last >= t_prev else ROW_S):
            return False
        pairs = ((e.killer, r.killer), (e.killer_team, r.killer_team), (e.icon, r.icon))
        return all(a is None or b is None or a == b for a, b in pairs)

    # rows move up because an older one expired, so prefer one that can't have
    return min(filter(fits, events), key=lambda e: (t - e.t > ROW_S, abs(e.y_last - r.y)), default=None)


def _consensus(votes: Counter[str], conf_sum: dict[str, float], fallback: str | None = None) -> str | None:
    if not votes:
        return fallback
    return max(votes.keys(), key=lambda k: (votes[k], conf_sum.get(k, 0.0)))


def track(frames: Iterable[tuple[float, list[FeedRow]]], gap: float = 3.0,
          multikill_window: float = 15.0, y_tol: float = 15.0) -> list[Event]:
    """frames is (time_s, rows) in time order. An event's time is the first frame its row showed up.

    Rows without a victim join the event of the same row read in full. Failing that, they are a kill of UNKNOWN if
    seen in at least two frames, and a row still sliding in otherwise.
    """
    events: list[Event] = []
    open_: list[Event] = []
    # Per-event majority-vote tallies (stored outside Event so asdict/to_dict stays clean)
    votes_by_id: dict[int, dict[str, tuple[Counter[str], dict[str, float]]]] = {}
    sightings: dict[int, list[FeedRow]] = {}
    seen_at: dict[int, list[tuple[float, float]]] = {}

    def _vote(ev_id: int, field_name: str, val: str | None, weight: float) -> None:
        if val is None:
            return
        cnt, csum = votes_by_id[ev_id][field_name]
        cnt[val] += 1
        csum[val] = csum.get(val, 0.0) + max(0.01, float(weight))

    t_prev = -np.inf
    for t, rows in frames:
        open_ = [e for e in open_ if t - e.t_last <= HIDDEN_S]
        used: set[int] = set()
        # rows without a victim get what the others leave, bottom up: a lower row can't match an event above it
        for r in [r for r in rows if r.victim] + [r for r in reversed(rows) if not r.victim]:
            recent = [e for e in open_ if id(e) not in used and t - e.t_last <= gap]
            match = None
            if r.victim:
                # Prefer exact (killer, victim, kind) match first; fall back to flicker-tolerant banner match
                match = next((e for e in recent if _same_event(e, r, y_tol, strict=True)), None)
                if match is None:
                    match = next((e for e in recent if _same_event(e, r, y_tol, strict=False)), None)
            if match is None:
                match = _match_unnamed(recent, r, t, t_prev, y_tol)
            if match is None:
                # the end-of-match banner can hide a row for longer than the gap; only the very same row comes back
                match = next((e for e in open_ if id(e) not in used and t - e.t <= HIDDEN_MAX_AGE_S
                              and (e.killer_team, e.icon) == (r.killer_team, r.icon) and _same_event(e, r, y_tol)
                              and not any(x.kind == "revive" and x.victim == r.victim and x.t >= e.t for x in events)),
                             None)
            if match is None:
                match = Event(t=t, t_last=t, killer=r.killer, victim=r.victim, icon=r.icon, kind=r.kind,
                              headshot=r.headshot, wallbang=r.wallbang, is_me=r.is_me,
                              killer_team=r.killer_team, numeral=r.numeral, frames=0)
                events.append(match)
                open_.append(match)
                votes_by_id[id(match)] = {
                    "killer": (Counter(), {}),
                    "kind": (Counter(), {}),
                    "killer_team": (Counter(), {}),
                    "icon": (Counter(), {}),
                }
            ev_id = id(match)
            used.add(ev_id)
            match.t_last = t
            match.y_last = r.y
            match.frames += 1
            match.victim = match.victim or r.victim
            w = r.conf if r.conf > 0 else 0.5
            _vote(ev_id, "killer", r.killer, w)
            _vote(ev_id, "kind", r.kind if r.victim else None, w)  # a team kill takes both names to see
            _vote(ev_id, "killer_team", r.killer_team, w)
            _vote(ev_id, "icon", r.icon, w)

            match.killer = _consensus(*votes_by_id[ev_id]["killer"], fallback=match.killer)
            match.kind = _consensus(*votes_by_id[ev_id]["kind"], fallback=match.kind) or match.kind
            match.killer_team = _consensus(*votes_by_id[ev_id]["killer_team"], fallback=match.killer_team)
            match.icon = _consensus(*votes_by_id[ev_id]["icon"], fallback=match.icon)
            sightings.setdefault(ev_id, []).append(r)
            seen_at.setdefault(ev_id, []).append((t, r.y))
            match.headshot |= r.headshot
            match.wallbang |= r.wallbang
            match.is_me |= r.is_me
            match.numeral = match.numeral or r.numeral
        t_prev = t
    events = [e for e in events if e.victim or e.frames >= 2]
    # frames without the victim say nothing about whether the victim was read right
    reads = {id(e): [r for r in sightings[id(e)] if r.victim == e.victim] for e in events}
    clear = {i for i, rows_ in reads.items() if any(_read_clearly(r) for r in rows_)}
    events = _drop_misreads(events, seen_at, clear, {i: len(rows_) for i, rows_ in reads.items()}, y_tol)
    for e in events:
        e.victim = e.victim or UNKNOWN
        rows_ = sightings[id(e)]
        if e.killer is None and e.kind == "kill":
            e.killer = pick_killer([r.guess for r in rows_ if r.guess])
        if e.killer is not None:
            for r in rows_:
                _vote(id(e), "killer_team", r.guess_team, r.conf or 0.5)
            e.killer_team = _consensus(*votes_by_id[id(e)]["killer_team"], fallback=e.killer_team)
        if e.kind == "kill" or (e.kind == "teamkill" and e.killer == e.victim):
            e.assists = pick_assists([r.assists for r in rows_ if r.assists is not None], e.killer)
    _count_multikills(events, multikill_window)
    return events


def _read_clearly(r: FeedRow) -> bool:
    return all(d.conf >= 0.5 for d in r.dets if d.cls in (r.killer, r.victim))


def _drop_misreads(events: list[Event], seen_at: dict[int, list[tuple[float, float]]], clear: set[int],
                   reads: dict[int, int], y_tol: float) -> list[Event]:
    """Drop events that are really another row, read wrong while something covered it (a stats graph, a bright wall).

    Rows stay up for ROW_S and only move up. So if a row by the same killer with the same gun is missing from the one
    frame this was seen in, and this sits where it should be, it is that row. When the portraits were never read
    clearly the names and gun prove nothing, so only the place, time and team have to fit.
    """
    def stands_in(x: Event, e: Event) -> bool:
        if x.killer_team and e.killer_team and x.killer_team != e.killer_team:
            return False
        if id(x) in clear:
            if x.killer != e.killer or (x.icon and e.icon and x.icon != e.icon):
                return False
            if (x.kind == e.kind) == (x.victim == e.victim):  # exactly one of the two was misread
                return False
        times = [t for t, _ in seen_at[id(x)]]
        if any(t in times for t, _ in seen_at[id(e)]):
            return False  # both on screen at once
        before = [y for t, y in seen_at[id(e)] if t < times[0]]
        after = [y for t, y in seen_at[id(e)] if t > times[-1]]
        first, last = seen_at[id(x)][0][1], x.y_last
        if (before and first > before[-1] + y_tol) or (after and after[0] > last + y_tol):
            return False
        return bool(before and after) or (x.t - e.t <= ROW_S if before else e.t - x.t <= ROW_S - 1.5)

    out = []
    for x in events:
        brief = reads[id(x)] == 1 or (reads[id(x)] == 2 and id(x) not in clear)
        real = next((e for e in events if e is not x and e.victim and reads[id(e)] >= 2 and id(e) in clear
                     and stands_in(x, e)), None)
        if not brief or real is None:
            out.append(x)
        else:
            real.t = min(real.t, x.t)
    return out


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
