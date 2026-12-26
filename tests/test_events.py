"""Event logic: rows, roles, kinds (from rendered rows) and tracking across frames."""

import random

import numpy as np

from kfd.events import Det, FeedRow, group_rows, parse_frame, parse_row, track
from kfd.render import RowSpec, render_row


def row_dets(y, killer="agent_jett", icon="weapon_vandal", victim="agent_sage", hs=False, numeral=None):
    out = [Det(killer, .9, 100, y, 170, y + 40), Det(icon, .9, 300, y + 8, 380, y + 32),
           Det(victim, .9, 600, y, 670, y + 40)]
    if hs:
        out.append(Det("headshot", .8, 400, y + 10, 420, y + 30))
    if numeral:
        out.append(Det(f"numeral_{numeral}", .7, 80, y + 14, 94, y + 26))
    return out


def test_rows_grouped_and_roles():
    dets = row_dets(10, hs=True, numeral=3) + row_dets(56, killer="agent_omen", icon="ability_incendiary",
                                                       victim="agent_raze")
    random.Random(0).shuffle(dets)
    assert len(group_rows(dets)) == 2
    top, bottom = parse_frame(dets)
    assert (top.killer, top.icon, top.victim, top.headshot, top.numeral) == ("agent_jett", "weapon_vandal",
                                                                             "agent_sage", True, 3)
    assert (bottom.killer, bottom.icon, bottom.victim, bottom.headshot) == ("agent_omen", "ability_incendiary",
                                                                            "agent_raze", False)


def test_partial_row_without_victim_dropped():
    assert parse_frame([Det("agent_sova", .9, 100, 0, 170, 40)]) == []


def test_environment_kill_has_victim_only():
    r = parse_row([Det("special_fall_damage", .9, 300, 10, 380, 40), Det("agent_sage", .9, 600, 0, 670, 40)])
    assert r.killer is None and r.victim == "agent_sage" and r.environment and r.icon == "special_fall_damage"


def test_revive_row():
    r = parse_row([Det("agent_clove", .9, 100, 0, 170, 40), Det("special_revive", .9, 300, 5, 340, 35),
                   Det("agent_clove", .9, 600, 0, 670, 40)])
    assert r.kind == "revive" and r.icon is None


def test_me_row_flag():
    dets = row_dets(10) + [Det("me_row", .9, 90, 8, 680, 52)]
    (r,) = parse_frame(dets)
    assert r.is_me


def _rendered(spec):
    row = render_row(spec)
    rgb = np.asarray(row.image.convert("RGB"))
    dets = [Det(b.cls, 1.0, b.x0, b.y0, b.x1, b.y1) for b in row.boxes]
    return parse_frame(dets, rgb)[0]


def test_kind_from_team_colours():
    base = dict(killer_agent="agents/Jett.png", victim_agent="agents/Sage.png", weapon="weapons/Vandal.png",
                killer_name="Alpha", victim_name="Bravo", solid_bg=True)
    assert _rendered(RowSpec(**base)).kind == "kill"
    assert _rendered(RowSpec(**base)).killer_team == "ally"
    assert _rendered(RowSpec(**base, enemy_kill=True)).killer_team == "enemy"
    assert _rendered(RowSpec(**base, same_team=True)).kind == "teamkill"
    assert _rendered(RowSpec(**base, same_team=True, enemy_kill=True)).kind == "teamkill"


def fr(**kw):
    d = dict(killer="agent_jett", victim="agent_sage", icon="weapon_vandal", killer_team="ally")
    d.update(kw)
    return FeedRow(**d)


def test_track_merges_persisting_row_and_flags():
    frames = [(10, [fr()]), (11, [fr(headshot=True)]), (12, [fr(icon=None)]), (14, [fr()])]
    (e,) = track(frames)
    assert (e.t, e.t_last, e.frames, e.headshot, e.icon) == (10, 14, 4, True, "weapon_vandal")


def test_track_splits_after_gap_and_on_new_victim():
    frames = [(10, [fr()]), (11, [fr(), fr(victim="agent_raze")]), (20, [fr()])]
    ev = track(frames, gap=3)
    assert [(e.t, e.victim) for e in ev] == [(10, "agent_sage"), (11, "agent_raze"), (20, "agent_sage")]


def test_multikill_counts_and_numeral_override():
    frames = [(10, [fr(victim="agent_sage")]), (14, [fr(victim="agent_raze")]),
              (18, [fr(victim="agent_omen", numeral=3)]), (60, [fr(victim="agent_fade")]),
              (61, [fr(victim="agent_kayo", killer_team="enemy")])]
    ev = track(frames, gap=2, multikill_window=15)
    assert [e.multikill for e in ev] == [1, 2, 3, 1, 1]


def test_revive_not_counted_in_multikill():
    frames = [(10, [fr(victim="agent_sage")]), (12, [fr(victim="agent_raze", kind="revive")]),
              (14, [fr(victim="agent_omen")])]
    ev = track(frames, gap=1)
    assert [(e.kind, e.multikill) for e in ev] == [("kill", 1), ("revive", 1), ("kill", 2)]


def test_same_row_reappearing_lower_is_new_event():
    # killed, revived, killed again: the second kill row shows up lower than the first one
    frames = [(t, [fr(y=20)]) for t in (3, 4, 5, 6)]
    frames += [(7, [fr(y=20), fr(kind="revive", y=65)]), (8, [fr(kind="revive", y=20)]),
              (9, [fr(kind="revive", y=20), fr(y=65)])]
    ev = track(frames, gap=3)
    assert [(e.t, e.kind) for e in ev] == [(3, "kill"), (7, "revive"), (9, "kill")]


def test_parse_row_ignores_left_assist_portraits():
    # Assist portraits sit to the left of the killer portrait; killer must be the agent right before the weapon icon.
    dets = [
        Det("agent_chamber", 0.85, 420, 100, 452, 128),  # assist 1 (far left)
        Det("agent_sova", 0.82, 456, 100, 488, 128),     # assist 2
        Det("agent_omen", 0.94, 505, 95, 579, 135),      # actual killer
        Det("weapon_classic", 0.92, 702, 105, 736, 125),
        Det("headshot", 0.90, 769, 103, 796, 127),
        Det("agent_astra", 0.96, 932, 95, 990, 135),     # victim
    ]
    (r,) = parse_frame(dets)
    assert r.killer == "agent_omen"
    assert r.victim == "agent_astra"
    assert r.icon == "weapon_classic"


def test_side_colours_reads_compressed_green_ally_bar_and_no_icon_fallback():
    # Real 720p Discord-compressed Valorant ally bars have HSV around [68, 74, 176] (H=64..79, S=54..85),
    # which previously fell outside team_hues (H>=80, S>=90) and yielded kteam=None or false teamkill.
    import cv2
    crop = np.zeros((160, 1024, 3), dtype=np.uint8)
    # Paint compressed green-teal ally bar on left (HSV [68, 74, 176]) and red enemy bar on right (HSV [176, 145, 205])
    ally_rgb = cv2.cvtColor(np.uint8([[[68, 74, 176]]]), cv2.COLOR_HSV2RGB)[0, 0]
    enemy_rgb = cv2.cvtColor(np.uint8([[[176, 145, 205]]]), cv2.COLOR_HSV2RGB)[0, 0]
    crop[40:80, 460:760] = ally_rgb
    crop[40:80, 760:1000] = enemy_rgb

    dets_with_icon = [
        Det("agent_sova", 0.94, 461, 40, 535, 80),
        Det("weapon_vandal", 0.95, 663, 48, 753, 72),
        Det("headshot", 0.90, 777, 48, 804, 72),
        Det("agent_sova", 0.93, 927, 40, 1000, 80),
    ]
    (r1,) = parse_frame(dets_with_icon, crop)
    assert r1.kind == "kill"
    assert r1.killer_team == "ally"

    # Even when the weapon icon is missed on that frame (mids == []), fallback strip sampling must read both bars!
    dets_no_icon = [
        Det("agent_sova", 0.94, 461, 40, 535, 80),
        Det("agent_sova", 0.93, 927, 40, 1000, 80),
    ]
    (r2,) = parse_frame(dets_no_icon, crop)
    assert r2.kind == "kill"
    assert r2.killer_team == "ally"


def test_track_consensus_collapses_one_frame_killer_and_teamkill_flickers():
    # Banner appears behind FPS graph on frame 1 (misread killer + missing icon), then scrolls up cleanly for 3 frames.
    frames = [
        (345, [fr(killer="agent_killjoy", victim="agent_jett", icon=None, kind="kill", y=196, conf=0.55)]),
        (346, [fr(killer="agent_neon", victim="agent_jett", icon="ability_overdrive", kind="kill", y=150, conf=0.95)]),
        (347, [fr(killer="agent_neon", victim="agent_jett", icon="ability_overdrive", kind="teamkill", y=104, conf=0.90)]),
        (348, [fr(killer="agent_neon", victim="agent_jett", icon="ability_overdrive", kind="kill", y=58, conf=0.96)]),
    ]
    ev = track(frames, gap=3)
    assert len(ev) == 1
    assert ev[0].killer == "agent_neon"
    assert ev[0].victim == "agent_jett"
    assert ev[0].icon == "ability_overdrive"
    assert ev[0].kind == "kill"
    assert ev[0].frames == 4
