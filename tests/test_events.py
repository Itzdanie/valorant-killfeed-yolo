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


def no_victim(y, killer="agent_jett", icon="weapon_vandal"):
    """Detections of a row whose victim portrait was not recognized."""
    return [d for d in row_dets(y, killer=killer, icon=icon, hs=True) if d.x0 != 600]


def track_dets(*frames):
    """(t, detections) per frame -> events, the way the event scripts do it."""
    return track([(float(t), parse_frame(dets, partial=True)) for t, dets in frames])


def test_only_the_event_pipeline_gets_rows_without_a_victim():
    assert parse_frame(no_victim(10)) == []
    (r,) = parse_frame(no_victim(10), partial=True)
    assert (r.killer, r.icon, r.headshot, r.victim) == ("agent_jett", "weapon_vandal", True, None)
    # a portrait on its own says nothing about a kill
    assert parse_frame([Det("agent_sova", .9, 100, 0, 170, 40)], partial=True) == []


def test_row_that_never_shows_its_victim_is_an_unknown_kill():
    (e,) = track_dets(*[(t, no_victim(10)) for t in range(10, 15)])
    assert (e.t, e.t_last, e.frames, e.killer, e.icon, e.headshot, e.victim, e.kind) == (
        10, 14, 5, "agent_jett", "weapon_vandal", True, "unknown", "kill")
    assert len(track_dets((10, no_victim(10)), (11, no_victim(10)))) == 1


def test_one_frame_without_a_victim_is_not_an_event():
    assert track_dets((10, no_victim(10)), (11, [])) == []
    # nor does it change the time of another row
    (e,) = track_dets((10, no_victim(10, killer="agent_omen")), (11, row_dets(10)), (12, row_dets(10)))
    assert (e.t, e.killer) == (11, "agent_jett")


def test_victim_read_later_or_earlier_names_the_whole_row():
    # the row also moves up on the way
    (e,) = track_dets((10, no_victim(56)), (11, no_victim(56)), (12, row_dets(10)), (13, row_dets(10)))
    assert (e.t, e.t_last, e.frames, e.victim, e.headshot) == (10, 13, 4, "agent_sage", True)
    (e,) = track_dets((10, row_dets(56)), (11, row_dets(56)), (12, no_victim(10)), (13, no_victim(10)))
    assert (e.t, e.t_last, e.frames, e.victim, e.headshot) == (10, 13, 4, "agent_sage", True)
    (e,) = track_dets((10, no_victim(10)), (11, row_dets(10)), (12, no_victim(10)), (13, no_victim(10)))
    assert (e.t, e.frames, e.victim) == (10, 4, "agent_sage")


def test_a_different_row_without_a_victim_is_its_own_kill():
    def victims(*frames):
        return [e.victim for e in track_dets(*frames)]
    both = row_dets(10) + no_victim(56)
    assert victims((10, row_dets(10)), (11, both), (12, both)) == ["agent_sage", "unknown"]
    # it came in below the first one, which had just gone
    assert victims((10, row_dets(10)), (11, no_victim(56)), (12, no_victim(56))) == ["agent_sage", "unknown"]
    for other in ({"killer": "agent_omen"}, {"icon": "weapon_ghost"}):
        assert victims((10, row_dets(10)), (11, no_victim(10, **other)), (12, no_victim(10, **other))) == [
            "agent_sage", "unknown"]
    # the upper row's victim is lost while the lower one's is read: neither takes the other's place
    swap = no_victim(10) + row_dets(56, victim="agent_raze")
    assert victims((10, row_dets(10)), (11, both), (12, both), (13, swap)) == ["agent_sage", "agent_raze"]


def test_next_kill_in_the_place_of_an_expired_row_is_its_own_kill():
    first = [(t, row_dets(10)) for t in range(10, 15)]
    # it was below, and moves up when the first row goes
    ev = track_dets(*first[:-1], (14, row_dets(10) + no_victim(56)), (15, no_victim(10)))
    assert [(e.t, e.victim) for e in ev] == [(10, "agent_sage"), (14, "unknown")]
    # the feed was empty in between
    ev = track_dets(*first, (15, []), (16, no_victim(10)), (17, no_victim(10)))
    assert [(e.t, e.victim) for e in ev] == [(10, "agent_sage"), (16, "unknown")]


def test_frames_without_a_victim_do_not_back_up_a_misread_one():
    # raze was read once by mistake; the frame after it has no victim, which proves nothing about raze
    ev = track_dets((10, row_dets(10, victim="agent_raze")), (11, no_victim(10)), (12, row_dets(10)), (13, row_dets(10)))
    assert [(e.t, e.victim) for e in ev] == [(10, "agent_sage")]
    # nor is a kill read once, too long after an unknown one to be the same row, dropped as a misread of it
    ev = track_dets((10, no_victim(10)), (11, no_victim(10)), (14.5, row_dets(10)))
    assert [e.victim for e in ev] == ["unknown", "agent_sage"]


def test_frames_without_a_victim_do_not_vote_on_teamkill():
    # it takes both names' colours to see a team kill
    frames = [(float(t), [fr(victim=None)]) for t in (10, 11, 12)] + [(13.0, [fr(kind="teamkill")])]
    (e,) = track(frames)
    assert (e.kind, e.victim) == ("teamkill", "agent_sage")


def _canon_row(tint=None, victim=True, enemy=False):
    """A rendered row placed in the top canonical feed slot, optionally with the killer's name bar tinted."""
    import cv2
    from PIL import Image
    from kfd.frames import CANON_H, CANON_W, canon_row_slots

    spec = RowSpec(killer_agent="agents/Jett.png", victim_agent="agents/Sage.png", weapon="weapons/Vandal.png",
                   killer_name="Alpha", victim_name="Bravo", solid_bg=True, enemy_kill=enemy)
    row = render_row(spec)
    im = row.image.convert("RGB")
    top, bot = canon_row_slots()[0]
    scale = (bot - top) / im.size[1]
    im = im.resize((max(1, int(im.size[0] * scale)), max(1, int(bot - top))), Image.BILINEAR)
    canvas = np.full((CANON_H, CANON_W, 3), 30, np.uint8)
    arr = np.asarray(im)
    h, w = arr.shape[:2]
    xoff = CANON_W - w
    canvas[int(top):int(top) + h, xoff:xoff + w] = arr[:, :max(0, CANON_W - xoff)]
    dets = [Det(b.cls, 1.0, b.x0 * scale + xoff, b.y0 * scale + top, b.x1 * scale + xoff, b.y1 * scale + top)
            for b in row.boxes]
    killer = min((d for d in dets if d.cls.startswith("agent_")), key=lambda d: d.cx)
    weapon = next(d for d in dets if d.cls.startswith("weapon_"))
    if tint is not None:
        colour = cv2.cvtColor(np.uint8([[tint]]), cv2.COLOR_HSV2RGB)[0, 0]
        x0, x1 = int(killer.x1), int(weapon.x0)
        canvas[:, x0:int(x0 + (x1 - x0) * 0.6)] = colour
    if not victim:
        dets = [d for d in dets if d.cx < weapon.cx or not d.cls.startswith("agent_")]
    return parse_frame(dets, canvas, partial=True)


def test_tinted_frames_without_a_victim_still_join_the_same_kill():
    # Coloured light can tint the killer's name bar. With the victim read, the portrait settles the team;
    # frames without the victim must do the same, or the team mismatch splits one kill into two.
    red, teal = (176, 145, 205), (68, 74, 176)
    for enemy, tint in ((False, red), (True, teal)):
        missing = _canon_row(tint=tint, victim=False, enemy=enemy)
        full = _canon_row(enemy=enemy)
        assert missing and missing[0].victim is None
        later = track([(10.0, missing), (11.0, missing), (12.0, full), (13.0, full)])
        earlier = track([(10.0, full), (11.0, full), (12.0, missing), (13.0, missing)])
        assert [e.victim for e in later] == ["agent_sage"], enemy
        assert [e.victim for e in earlier] == ["agent_sage"], enemy
