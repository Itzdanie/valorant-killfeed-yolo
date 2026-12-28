"""Assist portraits: scored in the pixels left of the killer, then averaged over the frames of one row."""

import cv2
import numpy as np
import pytest

from kfd.assists import AGENTS, PLATE, REACH, assist_scores, guess_killer, pick_assists, plate_team, portrait
from kfd.events import Det, FeedRow, parse_row, track


def feed(killer="agent_omen", team="ally", assists=(), x=400, y=60):
    """A noisy feed crop with one killer plate and small (class, offset from the killer) portraits to its left."""
    rng = np.random.default_rng(0)
    rgb = cv2.GaussianBlur(rng.integers(30, 200, (435, 1024, 3), dtype=np.uint8), (0, 0), 6)
    rgb[y:y + 39, x:x + 78] = portrait(killer, team, 78, 39)
    for cls, dx in assists:
        rgb[y:y + 21, x + dx:x + dx + 42] = portrait(cls, team, 42, 21)
    return rgb, (x + 1.0, y - 1.0, x + 77.0, y + 40.0)


def read(rgb, box, killer, team):
    return pick_assists([assist_scores(rgb, box, killer, team)], killer)


def scores(**by_class):
    """Made-up scores for one frame: agent=(distance left of the killer, score)."""
    s = np.zeros((len(AGENTS), REACH + 1), np.float32)
    for name, (dist, v) in by_class.items():
        s[AGENTS.index(f"agent_{name}"), REACH - dist] = v
    return s


def test_reads_portraits_beside_the_killer():
    rgb, box = feed(assists=[("agent_skye", -62), ("agent_iso", -122)])
    assert read(rgb, box, "agent_omen", "ally") == ["agent_iso", "agent_skye"]
    rgb, box = feed(team="enemy", assists=[("agent_chamber", -43)])
    assert read(rgb, box, "agent_omen", "enemy") == ["agent_chamber"]


def test_no_portrait_is_empty_and_unreadable_is_none():
    rgb, box = feed()
    assert read(rgb, box, "agent_omen", "ally") == []
    assert assist_scores(rgb, box, "agent_jett", "ally") is None  # that isn't who is on the plate
    assert assist_scores(rgb, box, "agent_omen", None) is None


def test_narrow_killer_box_still_reads():
    rgb, (x0, y0, x1, y1) = feed(killer="agent_chamber", assists=[("agent_raze", -43)])
    assert read(rgb, (x0 + 4, y0, x1 - 22, y1), "agent_chamber", "ally") == ["agent_raze"]


def test_killer_at_the_edge_does_not_crash():
    rgb, box = feed(x=10, y=2)
    assert read(rgb, box, "agent_omen", "ally") == []


@pytest.mark.parametrize("cut", [2, 3, 4])
def test_killer_partly_past_the_left_edge_is_not_readable(cut):
    rgb, _ = feed(x=0)
    rgb[60:99, :78 - cut] = portrait("agent_omen", "ally", 78, 39)[:, cut:]
    assert assist_scores(rgb, (0, 59, 77 - cut, 100), "agent_omen", "ally") is None


def test_scores_are_averaged_and_the_slot_beside_the_killer_needs_less():
    tinted = [.47, .44, .43, .60, .46]  # a portrait under coloured light, right beside the killer
    assert pick_assists([scores(astra=(44, v)) for v in tinted], "agent_jett") == ["agent_astra"]
    assert pick_assists([scores(reyna=(78, v)) for v in tinted], "agent_jett") == []  # ability icons score this high
    assert pick_assists([scores(kayo=(44, .9))] + [scores()] * 4, "agent_jett") == []  # scenery in one frame
    assert pick_assists([scores(jett=(44, .9))], "agent_jett") == []
    assert pick_assists([], "agent_jett") == []


def test_track_reads_assists_of_kills_and_spike_deaths_only():
    def assists(**kw):
        row = dict(killer="agent_omen", victim="agent_jett", icon="weapon_vandal", killer_team="ally", y=20)
        (e,) = track([(float(t), [FeedRow(**{**row, **kw}, assists=a)]) for t, a in
                      enumerate([scores(skye=(44, .8)), None, scores(skye=(44, .7))])])
        assert e.to_dict()["assists"] == e.assists
        return e.assists
    assert assists() == ["agent_skye"]
    # the game credits enemies who hurt a player that the spike then killed
    assert assists(victim="agent_omen", icon="special_spike", kind="teamkill") == ["agent_skye"]
    assert assists(kind="teamkill") == []
    assert assists(kind="revive") == []


def full_row(killer, victim, icon, bars=("ally", "enemy"), plates=("ally", "enemy"), assists=()):
    rgb, _ = feed(killer, plates[0], assists)
    rgb[60:99, 478:640], rgb[60:99, 640:800] = PLATE[bars[0]], PLATE[bars[1]]
    rgb[60:99, 800:878] = portrait(victim, plates[1], 78, 39)
    return [Det(killer, .9, 401, 59, 477, 100), Det(icon, .9, 610, 65, 680, 95), Det(victim, .9, 801, 59, 877, 100)], rgb


def test_spike_death_row_is_scored_for_assists():
    dets, rgb = full_row("agent_cypher", "agent_cypher", "special_spike", ("ally", "ally"), ("ally", "ally"),
                         [("agent_fade", -43)])
    r = parse_row(dets, (), rgb)
    assert r.kind == "teamkill" and pick_assists([r.assists], r.killer) == ["agent_fade"]


def test_portrait_plate_settles_a_tinted_name_bar():
    # a green flash behind the half-transparent red bar makes both sides look like allies
    dets, rgb = full_row("agent_kayo", "agent_raze", "weapon_vandal", ("ally", "ally"), ("enemy", "ally"))
    r = parse_row(dets, (), rgb)
    assert (r.kind, r.killer_team) == ("kill", "enemy")
    dets, rgb = full_row("agent_kayo", "agent_raze", "ability_paint_shells", ("ally", "ally"), ("ally", "ally"))
    assert parse_row(dets, (), rgb).kind == "teamkill"
    assert plate_team(rgb, (401, 59, 477, 100), "agent_jett") is None  # not the agent on the plate


def test_covered_killer_is_named_from_the_art():
    dets, rgb = full_row("agent_kayo", "agent_reyna", "weapon_phantom", ("enemy", "ally"), ("enemy", "ally"),
                         [("agent_omen", -43)])
    rgb[66:90, 425:455] = 255  # a map marker drawn over the portrait
    guess, box = guess_killer(rgb, 79.0, 610.0, "enemy")
    assert max(guess, key=guess.get) == "agent_kayo" and abs(box[2] - 478) < 6
    r = parse_row(dets[1:], (), rgb)
    assert r.killer is None and pick_assists([r.assists], "agent_kayo") == ["agent_omen"]
    (e,) = track([(float(t), [r]) for t in range(4)])
    assert (e.killer, e.killer_team, e.assists) == ("agent_kayo", "enemy", ["agent_omen"])


def test_covered_killer_stays_unknown_without_clear_repeated_evidence():
    def killer(frames, **guess):
        r = FeedRow(None, "agent_reyna", "weapon_phantom", y=20, guess={f"agent_{k}": v for k, v in guess.items()},
                    guess_team="enemy")
        return track([(float(t), [r]) for t in range(frames)])[0].killer
    assert killer(4, kayo=.60, sage=.52) == "agent_kayo"
    assert killer(1, iso=.61, kayo=.52) is None  # a row still sliding in
    assert killer(4, iso=.61, kayo=.59) is None
    assert killer(4, iso=.50, kayo=.30) is None
