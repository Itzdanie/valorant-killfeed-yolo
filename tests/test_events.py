"""Event logic: rows, roles, kinds (from rendered rows) and tracking across frames."""

import logging
import random

import numpy as np
import pytest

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


VICTIMS = ("agent_sage", "agent_raze", "agent_omen", "agent_fade", "agent_kayo")


def streak(*kills, step=4):
    """One kill every `step` seconds, each on a new victim; returns the running multikill counts."""
    ev = track([(10 + step * i, [fr(victim=v, **kw)]) for i, (v, kw) in enumerate(zip(VICTIMS, kills))],
               gap=2, multikill_window=15)
    assert len(ev) == len(kills)
    return [e.multikill for e in ev]


def test_lower_numeral_does_not_downgrade_streak():
    # IV and V are often misread as III
    assert streak({}, {}, {}, dict(numeral=3), {}) == [1, 2, 3, 4, 5]
    assert streak({}, {}, dict(numeral=3), dict(numeral=3), dict(numeral=3)) == [1, 2, 3, 4, 5]


def test_numeral_raises_streak_when_kills_were_missed():
    assert streak({}, dict(numeral=4), {}) == [1, 4, 5]


def test_streak_restarts_after_window_with_and_without_numeral():
    four = [(10 + 4 * i, [fr(victim=v)]) for i, v in enumerate(VICTIMS[:4])]
    for numeral, want in ((None, 1), (3, 3)):
        ev = track(four + [(60, [fr(victim="agent_kayo", numeral=numeral)])], gap=2, multikill_window=15)
        assert [e.multikill for e in ev] == [1, 2, 3, 4, want]


def test_one_frame_numeral_misread_is_outvoted():
    # too low in the first frame, with the earlier kills missed; then too high, which would inflate the whole streak
    for first, rest in ((3, 4), (5, 3)):
        frames = [(10 + i, [fr(numeral=n)]) for i, n in enumerate((first, rest, None, rest))]
        ev = track(frames + [(17, [fr(victim="agent_raze")])], gap=2)
        assert [(e.numeral, e.multikill) for e in ev] == [(rest, rest), (None, rest + 1)]


def test_veto_ult_portrait_continues_streak():
    veto, ult = dict(killer="agent_veto"), dict(killer="agent_veto_ult")
    assert streak(veto, ult, ult) == [1, 2, 3]
    assert streak(ult, veto, ult) == [1, 2, 3]
    ev = track([(10, [fr(**veto)]), (14, [fr(victim="agent_raze", **ult)])], gap=2)
    assert [e.killer for e in ev] == ["agent_veto", "agent_veto_ult"]  # reported as detected


def test_veto_streaks_stay_separate_per_team():
    ally, enemy = dict(killer="agent_veto"), dict(killer="agent_veto_ult", killer_team="enemy")
    assert streak(ally, enemy, dict(ally, killer="agent_veto_ult"), dict(enemy, killer="agent_veto")) == [1, 1, 2, 2]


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


def seq(*frames):
    """(t, y, overrides) per sighting -> [(t, kind, victim)] of the tracked events; one kill row per frame."""
    ev = track([(float(t), [fr(y=y, **kw)]) for t, y, kw in frames])
    return [(e.t, e.kind, e.victim) for e in ev]


def test_one_frame_misreads_of_a_visible_row_are_dropped():
    omen, yoru = {"victim": "agent_omen"}, {"victim": "agent_yoru"}
    # first sighting misread (another HUD panel lay over it): one kill, at the time it first showed up
    assert seq((10, 196, yoru), (12, 150, omen), (13, 104, omen)) == [(10, "kill", "agent_omen")]
    # misread in the middle
    assert seq((10, 57, omen), (11, 57, yoru), (12, 57, omen)) == [(10, "kill", "agent_omen")]
    # the "downed" symbol fades out over a bright wall in the row's last second
    down = {"kind": "revive"}
    assert seq((22, 104, down), (23, 58, down), (24, 58, down), (25, 58, down), (26, 58, {})) == [
        (22, "revive", fr().victim)]


def test_dropped_misreads_are_logged_with_the_row_they_fold_into(caplog):
    omen, yoru = {"victim": "agent_omen"}, {"victim": "agent_yoru"}
    frames = (10, 196, yoru), (12, 150, omen), (13, 104, omen)
    quiet = seq(*frames)
    assert not caplog.records  # silent unless the caller asks for DEBUG
    with caplog.at_level(logging.DEBUG, logger="kfd.events"):
        assert seq(*frames) == quiet == [(10, "kill", "agent_omen")]
    (rec,) = caplog.records
    assert (rec.name, rec.levelno) == ("kfd.events", logging.DEBUG)
    dropped, real = rec.getMessage().split(" -> ")
    for part in ("t=10.00", "kill", "agent_jett", "weapon_vandal", "agent_yoru", "frames=1"):
        assert part in dropped
    # the real row's own first sighting, not the time it takes over from the misread
    for part in ("t=12.00", "kill", "agent_jett", "weapon_vandal", "agent_omen", "frames=2"):
        assert part in real


def test_kept_rows_are_not_logged_as_dropped(caplog):
    omen, yoru = {"victim": "agent_omen"}, {"victim": "agent_yoru"}
    with caplog.at_level(logging.DEBUG, logger="kfd.events"):
        assert len(seq((10, 57, omen), (11, 57, omen), (12, 104, yoru))) == 2
    assert not caplog.records


def test_a_new_kill_seen_once_is_kept():
    omen, yoru = {"victim": "agent_omen"}, {"victim": "agent_yoru"}
    # the first row has had its ~5 s and the next kill takes its place
    assert len(seq((10, 57, omen), (12, 57, omen), (14, 57, omen), (15, 57, yoru))) == 2
    # it came in below, or with another gun
    assert len(seq((10, 57, omen), (11, 57, omen), (12, 104, yoru))) == 2
    assert len(seq((10, 57, omen), (11, 57, omen), (12, 57, {**yoru, "icon": "weapon_ghost"}))) == 2
    # both rows on screen at once
    ev = track([(10.0, [fr(y=57, **omen)]), (11.0, [fr(y=57, **omen), fr(y=104, **yoru)]), (12.0, [fr(y=57, **omen)])])
    assert len(ev) == 2


def seen_row(conf=.95, **kw):
    r = fr(**kw)
    r.dets = [Det(c, conf, 0, 0, 1, 1) for c in (r.killer, r.victim) if c]
    return r


def test_row_read_badly_under_an_overlay_is_not_an_extra_kill():
    # the FPS graph covers the lower rows; both portraits and the gun can be wrong until the row moves up
    bad = seen_row(.35, victim="agent_neon", y=196)
    good = [(float(t), [seen_row(victim="agent_raze", icon="weapon_bulldog", y=104)]) for t in (11, 12, 13)]
    (e,) = track([(10.0, [bad])] + good)
    assert (e.t, e.victim, e.icon) == (10.0, "agent_raze", "weapon_bulldog")
    # a clearly read row is a kill of its own, however briefly it was up
    assert len(track([(10.0, [seen_row(victim="agent_neon", y=196)])] + good)) == 2
    # so is a covered one that stays up, or one from the other team
    assert len(track([(8.0, [bad]), (9.0, [bad]), (10.0, [bad])] + good)) == 2
    assert len(track([(10.0, [seen_row(.35, victim="agent_neon", y=196, killer_team="enemy")])] + good)) == 2


def test_row_hidden_by_the_end_of_match_banner_is_one_kill():
    ev = track([(t, [fr(y=y)]) for t, y in ((29.0, 104), (32.0, 104), (36.0, 58))])
    assert [e.t for e in ev] == [29.0]


def test_only_the_very_same_row_comes_back_after_a_long_gap():
    def after(**kw):
        return len(track([(29.0, [fr(y=58)]), (30.0, [fr(y=58)]), (34.0, [fr(y=58, **kw)])]))
    assert after() == 1
    assert after(killer_team="enemy") == 2  # both teams can have the same agent
    assert after(icon="special_fall_damage") == 2


def test_a_revived_player_can_die_the_same_way_again():
    rev = fr(killer="agent_sage", victim="agent_sage", icon=None, kind="revive", killer_team="enemy", y=104)
    ev = track([(29.0, [fr()]), (30.0, [fr()]), (32.0, [rev]), (34.5, [fr()])])
    assert [e.kind for e in ev] == ["kill", "revive", "kill"]
    # nor is it the same row once more time has passed than a row can stay up
    assert len(track([(20.0 + t, [fr()]) for t in (0, 2, 4, 9)])) == 2


def test_the_victims_colour_counts_when_the_killer_is_unread():
    # the killer's portrait was only read in the first frame and in a dark last one, which got the team wrong
    unread = [(float(t), [fr(killer=None, killer_team=None, guess_team="enemy")]) for t in (11, 12, 13)]
    (e,) = track([(10.0, [fr(killer_team="enemy")])] + unread + [(14.0, [fr(killer_team="ally", conf=1.0)])])
    assert (e.killer, e.killer_team) == ("agent_jett", "enemy")
    (e,) = track(unread)
    assert (e.killer, e.killer_team) == (None, None)


def test_a_wrongly_guessed_team_does_not_split_a_row():
    first = (10.0, [fr(killer=None, killer_team=None, guess_team="ally")])
    (e,) = track([first] + [(float(t), [fr(killer_team="enemy")]) for t in (11, 12)])
    assert (e.t, e.killer, e.killer_team) == (10.0, "agent_jett", "enemy")


def assisted_row(*missed, icon="weapon_vandal"):
    """Sova assists, Jett kills Sage, minus the classes the detector missed."""
    dets = [Det("agent_sova", .9, 420, 100, 462, 121), Det("agent_jett", .9, 505, 95, 579, 135),
            Det(icon, .9, 690, 103, 760, 127), Det("agent_sage", .9, 932, 95, 1006, 135)]
    return [d for d in dets if d.cls not in missed]


def test_assister_is_not_the_killer_when_the_victim_is_missed():
    frames = [(float(t), parse_frame(assisted_row(*missed))) for t, missed in
              enumerate([(), (), ("agent_sage",), ()])]
    assert [(e.killer, e.victim, e.t, e.t_last) for e in track(frames)] == [("agent_jett", "agent_sage", 0.0, 3.0)]


def test_victim_must_be_right_of_the_kill_icon():
    for icon in ("weapon_vandal", "ability_incendiary", "special_revive", "headshot"):
        r = parse_row(assisted_row(icon=icon))
        assert (r.killer, r.victim) == ("agent_jett", "agent_sage")
        r = parse_row(assisted_row("agent_sage", icon=icon))
        assert (r.killer, r.victim) == ("agent_jett", None)


def test_without_a_kill_icon_the_rightmost_agent_is_the_victim():
    r = parse_row(assisted_row("weapon_vandal"))
    assert (r.killer, r.victim, r.icon) == ("agent_jett", "agent_sage", None)


def kills(*frames):
    """(t, y, overrides) per sighting -> [(t, killer_team, frames)] of the tracked events."""
    return [(e.t, e.killer_team, e.frames) for e in track([(float(t), [fr(y=y, **kw)]) for t, y, kw in frames])]


ENEMY = {"killer_team": "enemy"}


def test_the_same_kill_by_the_other_team_is_a_second_kill():
    # both teams have a Jett and a Sage; the second row takes the first one's place, or a higher one
    first = [(t, 104, {}) for t in (10, 11, 12, 13, 14)]
    for y in (104, 58):
        assert kills(*first, *[(t, y, ENEMY) for t in (16, 17, 18, 19, 20)]) == [(10, "ally", 5), (16, "enemy", 5)]


def test_team_colour_misreads_do_not_split_a_row():
    for bad in range(10, 15):
        assert kills(*[(t, 58, ENEMY if t == bad else {}) for t in range(10, 15)]) == [(10, "ally", 5)]
    assert kills(*[(t, 58, ENEMY if t in (11, 13) else {}) for t in range(10, 15)]) == [(10, "ally", 5)]
    # the killer's side was read wrong for longer, but the victim's side never changed
    seen = [(t, 58, dict(ENEMY if t > 12 else {}, victim_team="enemy", kind="teamkill" if t > 12 else "kill"))
            for t in range(10, 15)]
    assert len(kills(*seen)) == 1


def test_mirrored_rows_on_screen_together_stay_two_kills():
    # the lower row moves up to where the upper one was
    frames = [(10.0, [fr(y=20)]), (11.0, [fr(y=20)])]
    frames += [(float(t), [fr(y=20), fr(y=65, **ENEMY)]) for t in (12, 13, 14)]
    frames += [(float(t), [fr(y=20, **ENEMY)]) for t in (15, 16)]
    assert [(e.t, e.killer_team, e.frames) for e in track(frames)] == [(10, "ally", 5), (12, "enemy", 5)]
    # one row's colour is misread while both are up
    for upper, lower in ((ENEMY, ENEMY), ({}, {})):
        bad = [(t, [fr(y=20, **upper), fr(y=65, **lower)]) if t == 13 else (t, rows) for t, rows in frames]
        assert [(e.t, e.frames) for e in track(bad)] == [(10, 5), (12, 5)]
    # the lower row's colour is misread when it first shows up, and the upper one goes right after
    late = frames[:2] + [(12.0, [fr(y=20)]), (13.0, [fr(y=20)]), (14.0, [fr(y=20), fr(y=65)])]
    late += [(float(t), [fr(y=20, **ENEMY)]) for t in (15, 16, 17, 18)]
    assert [(e.t, e.killer_team, e.frames) for e in track(late)] == [(10, "ally", 5), (14, "enemy", 5)]


def test_both_teams_same_agent_can_die_to_the_spike():
    spike = dict(killer=None, killer_team=None, icon="special_spike")
    ours, theirs = {**spike, "victim_team": "ally"}, {**spike, "victim_team": "enemy"}
    for gap in (2, 4):
        second = [(14 + gap + i, 58, theirs) for i in range(3)]
        assert [k[0] for k in kills(*[(t, 58, ours) for t in range(10, 15)], *second)] == [10, 14 + gap]
    # our Sage was shot, then theirs dies to the spike
    shot = [(t, 58, {**ENEMY, "victim_team": "ally"}) for t in range(10, 15)]
    ev = track([(float(t), [fr(y=y, **kw)]) for t, y, kw in shot + [(t, 58, theirs) for t in (16, 17, 18)]])
    assert [(e.t, e.killer, e.icon) for e in ev] == [(10, "agent_jett", "weapon_vandal"), (16, None, "special_spike")]


def test_victims_side_is_read_without_a_killer():
    crop = np.zeros((160, 1024, 3), dtype=np.uint8)
    crop[40:80, 400:1000] = (230, 60, 70)
    (r,) = parse_frame([Det("special_spike", .9, 300, 45, 380, 75), Det("agent_sage", .9, 930, 40, 1000, 80)], crop)
    assert (r.killer, r.killer_team, r.victim_team) == (None, None, "enemy")


def test_same_kill_again_after_the_revive_row_faded():
    def rev(y):
        return fr(killer="agent_sage", icon=None, kind="revive", killer_team="enemy", y=y)
    first = [(10.0, [fr(y=58)]), (11.0, [fr(y=58)]), (12.0, [fr(y=58), rev(104)]), (13.0, [fr(y=58), rev(104)])]
    faded = first + [(14.0, [fr(y=58), rev(104)]), (15.0, [rev(58)]), (16.0, [rev(58)])]
    ev = track(faded + [(17.0, [fr(y=58)]), (18.0, [fr(y=58)])])
    assert [(e.t, e.kind) for e in ev] == [(10, "kill"), (12, "revive"), (17, "kill")]
    # the revive row is still up, above the new kill
    ev = track(first + [(14.0, [rev(12)]), (15.0, [rev(12), fr(y=58)]), (16.0, [rev(12), fr(y=58)])])
    assert [(e.t, e.kind) for e in ev] == [(10, "kill"), (12, "revive"), (15, "kill")]
    # the first kill's own row, missed for a frame, is not a new kill
    for missed in (13.0, 14.0):
        frames = [(t, [r for r in rows if t != missed or r.kind == "revive"]) for t, rows in faded[:5]]
        assert len(track(frames + [(15.0, [fr(y=58), rev(104)])])) == 2


@pytest.mark.parametrize("step", [0.5, 1.0])
def test_a_frozen_feed_is_not_new_kills(step):
    # a pause or a stalled video keeps the same rows up far longer than MAX_AGE_S
    frames = [(10 + i * step, [fr(y=20), fr(y=65, victim="agent_omen")]) for i in range(round(30 / step))]
    assert [(e.t, e.victim, e.frames) for e in track(frames)] == [
        (10, "agent_sage", len(frames)), (10, "agent_omen", len(frames))]


def test_a_row_does_not_outlast_its_time_on_screen():
    # the revive in between was never read
    ev = track([(float(t), [fr()]) for t in (10, 11, 12, 13, 14, 16, 17, 18, 19, 20)])
    assert len(ev) == 2
