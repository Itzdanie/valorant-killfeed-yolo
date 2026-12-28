"""Detections -> kill-feed rows (per frame) -> kill events (tracked across frames).

In a row the leftmost agent is the killer, the rightmost is the victim, and the kill icon sits
between them. A revive icon means it's a revive; same team colour on both sides means a team kill.
"""

import logging
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from statistics import median

import cv2
import numpy as np

from kfd.assists import assist_scores, guess_killer, pick_assists, pick_killer, plate_team
from kfd.feed_activity import bar_team_hues, team_hues
from kfd.frames import canon_row_slots

log = logging.getLogger(__name__)

AGENT, NUMERAL = "agent_", "numeral_"
KILL_ICON_PREFIXES = ("weapon_", "ability_", "special_")
REVIVE = "special_revive"
ROW_S = 4.5  # a row stays on screen at least this long
HIDDEN_S = 5.0  # longest a row can be hidden and still be the same row
MAX_AGE_S = 8.0  # longest a row can be up, hidden or not, unless the feed is frozen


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
    victim_team: str | None = None

    @property
    def environment(self) -> bool:
        return self.killer is None and self.victim is not None

    @property
    def victim_side(self) -> str | None:
        """The victim's team, worked out from the killer's when only that one was read."""
        if self.victim_team or self.killer_team is None or self.kind != "kill":
            return self.victim_team or self.killer_team
        return "enemy" if self.killer_team == "ally" else "ally"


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
        # The victim is right of the kill icon. If every agent is left of it, the victim was missed in this frame
        # and these are the killer and the assists.
        if mid_x0 is None or agents[-1].cx > mid_x0:
            victim = agents[-1]
        # Assist portraits stack to the FAR LEFT of the killer portrait in Valorant's HUD.
        # Pick the rightmost agent sitting to the left of the kill icon as the true killer.
        left_candidates = [a for a in agents if a is not victim and (mid_x0 is None or a.cx < mid_x0)]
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
        if killer is not None and not self_death and (kteam == vteam):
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
        conf=float(np.mean([d.conf for d in row])), dets=row, assists=assists, guess=guess, guess_team=guess_team,
        victim_team=vteam)


def parse_frame(dets: Sequence[Det], crop: np.ndarray | None = None) -> list[FeedRow]:
    """All rows in one frame. Rows with no victim yet are still sliding in, so skip them.

    Anything below the last slot is not the feed: the Tab scoreboard has agents and guns in a line too.
    """
    me = [d for d in dets if d.cls == "me_row"]
    rows = [parse_row(r, me, crop) for r in group_rows(dets)]
    return [r for r in rows if r.victim and r.y <= canon_row_slots()[-1][1]]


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


def _new_side_from(rows: list[FeedRow]) -> int | None:
    """Where a tracked row became the same kill by the other team: index of its first sighting, None if it didn't.

    One sighting on the other side is a misread colour, so it takes two in a row, after two that agree with each other.
    """
    known = [(i, r.victim_side) for i, r in enumerate(rows) if r.victim_side]
    if len(known) < 4 or known[-1][1] != known[-2][1]:
        return None
    before = [side for _, side in known[:-2]]
    old = len(before) - before.count(known[-1][1])
    return known[-2][0] if old >= 2 and old > len(before) / 2 else None


def _revived_since(e: Event, r: FeedRow, t: float, rows: list[FeedRow], events: list[Event]) -> bool:
    """Whether r is the victim's next death after a revive, and not e's own row still up.

    New rows come in at the bottom and the oldest go first, so e's row is above the revive's and gone before it.
    """
    # a single revive sighting can be a misread kill row
    revives = [x for x in events if x.kind == "revive" and x.victim == r.victim and x.t > e.t and x.frames >= 2]
    if not revives:
        return False
    shown = [q.y for q in rows if q.kind == "revive" and q.victim == r.victim]
    if shown:
        return r.y > max(shown)
    return t - e.t > ROW_S and any(x.t_last > e.t_last for x in revives)


def _consensus(votes: Counter[str], conf_sum: dict[str, float], fallback: str | None = None) -> str | None:
    if not votes:
        return fallback
    return max(votes.keys(), key=lambda k: (votes[k], conf_sum.get(k, 0.0)))


def track(frames: Iterable[tuple[float, list[FeedRow]]], gap: float = 3.0,
          multikill_window: float = 15.0, y_tol: float = 15.0) -> list[Event]:
    """frames is (time_s, rows) in time order. An event's time is the first frame its row showed up."""
    events: list[Event] = []
    open_: list[Event] = []
    # Per-event majority-vote tallies (stored outside Event so asdict/to_dict stays clean)
    votes_by_id: dict[int, dict[str, tuple[Counter[str], dict[str, float]]]] = {}
    sightings: dict[int, list[FeedRow]] = {}
    seen_at: dict[int, list[tuple[float, float]]] = {}

    def _vote(ev_id: int, field_name: str, val: str | int | None, weight: float) -> None:
        if val is None:
            return
        cnt, csum = votes_by_id[ev_id][field_name]
        cnt[val] += 1
        csum[val] = csum.get(val, 0.0) + max(0.01, float(weight))

    def _open(t: float, r: FeedRow) -> Event:
        e = Event(t=t, t_last=t, killer=r.killer, victim=r.victim, icon=r.icon, kind=r.kind,
                  headshot=r.headshot, wallbang=r.wallbang, is_me=r.is_me,
                  killer_team=r.killer_team, numeral=r.numeral, frames=0)
        votes_by_id[id(e)] = {k: (Counter(), {}) for k in
                              ("killer", "kind", "killer_team", "icon", "victim_side", "numeral")}
        sightings[id(e)], seen_at[id(e)] = [], []
        return e

    def _add(e: Event, t: float, r: FeedRow) -> None:
        e.t_last = t
        e.y_last = r.y
        e.frames += 1
        w = r.conf if r.conf > 0 else 0.5
        for name in votes_by_id[id(e)]:
            _vote(id(e), name, getattr(r, name), w)
        votes = votes_by_id[id(e)]
        e.killer = _consensus(*votes["killer"], fallback=e.killer)
        e.kind = _consensus(*votes["kind"], fallback=e.kind) or e.kind
        e.killer_team = _consensus(*votes["killer_team"], fallback=e.killer_team)
        e.icon = _consensus(*votes["icon"], fallback=e.icon)
        e.numeral = _consensus(*votes["numeral"], fallback=e.numeral)
        sightings[id(e)].append(r)
        seen_at[id(e)].append((t, r.y))
        e.headshot |= r.headshot
        e.wallbang |= r.wallbang
        e.is_me |= r.is_me

    def _replay(seen: list[tuple[float, FeedRow]]) -> Event:
        e = _open(*seen[0])
        for t, r in seen:
            _add(e, t, r)
        return e

    def _against(e: Event, r: FeedRow) -> int:
        """How many more of e's sightings put the victim on the other side than on r's; 0 if r's side is unread."""
        sides = votes_by_id[id(e)]["victim_side"][0]
        return sides.total() - 2 * sides[r.victim_side] if r.victim_side else 0

    t_prev, step = -np.inf, np.inf
    for t, rows in frames:
        step, t_prev = min(step, t - t_prev), t
        # a row up in every frame since it came up is one row, however long: the feed is frozen (pause, video stall)
        open_ = [e for e in open_ if t - e.t_last <= HIDDEN_S
                 and (t - e.t <= MAX_AGE_S or t - e.t <= (e.frames + 0.5) * step)]
        used: set[int] = set()
        for n, r in enumerate(rows):
            free = [e for e in open_ if id(e) not in used and not _revived_since(e, r, t, rows, events)]
            recent = [e for e in free if t - e.t_last <= gap]
            # both teams can have the same kill up at once: when one of those rows is gone, r is the one
            # whose colours fit best
            left = sum(q.victim == r.victim and q.kind != "revive" for q in rows[n:])
            if left < sum(e.victim == r.victim and e.kind != "revive" for e in recent):
                recent.sort(key=lambda e: _against(e, r))
            # Prefer exact (killer, victim, kind) match first; fall back to flicker-tolerant banner match
            match = next((e for e in recent if _same_event(e, r, y_tol, strict=True)), None)
            if match is None:
                match = next((e for e in recent if _same_event(e, r, y_tol, strict=False)), None)
            if match is None:
                # the end-of-match banner can hide a row for longer than the gap; only the very same row comes back
                match = next((e for e in free if (e.killer_team, e.icon) == (r.killer_team, r.icon)
                              and _against(e, r) <= 0 and _same_event(e, r, y_tol)
                              and not any(x.kind == "revive" and x.victim == r.victim and x.t >= e.t for x in events)),
                             None)
            if match is None:
                match = _open(t, r)
                events.append(match)
                open_.append(match)
            _add(match, t, r)
            start = _new_side_from(sightings[id(match)])
            if start is not None:
                # the other team's row took this one's place, so this one is gone
                seen = [(at, q) for (at, _), q in zip(seen_at[id(match)], sightings[id(match)])]
                old, new = _replay(seen[:start]), _replay(seen[start:])
                events[next(i for i, e in enumerate(events) if e is match)] = old
                events.append(new)
                open_ = [e for e in open_ if e is not match] + [new]
                match = new
            used.add(id(match))
    clear = {id(e) for e in events if any(_read_clearly(r) for r in sightings[id(e)])}
    events = _drop_misreads(events, seen_at, clear, y_tol)
    for e in events:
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


def _describe(e: Event) -> str:
    return (f"t={e.t:.2f} {e.kind} {e.killer} ({e.killer_team}) > {e.icon} > {e.victim} "
            f"y={e.y_last:.0f} frames={e.frames}")


def _drop_misreads(events: list[Event], seen_at: dict[int, list[tuple[float, float]]], clear: set[int],
                   y_tol: float) -> list[Event]:
    """Drop events that are really another row, read wrong while something covered it (a stats graph, a bright wall).

    Rows stay up for ROW_S and only move up. So if a row by the same killer with the same gun is missing from the one
    frame this was seen in, and this sits where it should be, it is that row. When the portraits were never read
    clearly the names and gun prove nothing, so only the place, time and team have to fit.
    Each dropped event is logged at DEBUG level with the row it was taken for.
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
        brief = x.frames == 1 or (x.frames == 2 and id(x) not in clear)
        real = next((e for e in events if e is not x and e.frames >= 2 and id(e) in clear and stands_in(x, e)), None)
        if not brief or real is None:
            out.append(x)
        else:
            log.debug("dropped misread: %s -> %s", _describe(x), _describe(real))
            real.t = min(real.t, x.t)
    return out


def _count_multikills(events: list[Event], window: float) -> None:
    last: dict[tuple, tuple[float, int]] = {}
    for e in sorted(events, key=lambda e: e.t):
        if e.kind != "kill" or e.killer is None:
            continue
        # agent_veto_ult is the same player as agent_veto
        key = (e.killer.removesuffix("_ult"), e.killer_team)
        prev = last.get(key)
        n = prev[1] + 1 if prev and e.t - prev[0] <= window else 1
        if e.numeral:  # can reveal missed kills, but IV and V are often misread as III, so it never lowers the count
            n = max(n, e.numeral)
        e.multikill = n
        last[key] = (e.t, n)
