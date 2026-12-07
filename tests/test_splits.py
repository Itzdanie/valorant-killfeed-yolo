"""Split-leak checks: every clip and session belongs to exactly one pool."""

import csv
import json

import pytest

from kfd import REPO_ROOT

POOLS = REPO_ROOT / "data" / "clip_pools.json"
MANIFEST = REPO_ROOT / "data" / "frames" / "manifest.csv"


@pytest.fixture(scope="module")
def pools():
    if not POOLS.exists():
        pytest.skip("data/clip_pools.json not built yet")
    return json.loads(POOLS.read_text(encoding="utf-8"))["pools"]


def test_no_clip_or_session_in_two_pools(pools):
    clip_pool, sess_pool = {}, {}
    for pool, items in pools.items():
        for it in items:
            assert clip_pool.setdefault(it["clip_id"], pool) == pool, it["clip_id"]
            assert sess_pool.setdefault(it["session"], pool) == pool, it["session"]


def test_every_pool_nonempty(pools):
    for name in ("bg", "real_train", "real_val", "real_test"):
        assert pools.get(name), name


def test_frames_match_pools(pools):
    if not MANIFEST.exists():
        pytest.skip("frames not extracted yet")
    clip_pool = {it["clip_id"]: p for p, items in pools.items() for it in items}
    seen = set()
    with MANIFEST.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            assert clip_pool[r["clip_id"]] == r["pool"], r
            seen.add((r["pool"], r["clip_id"]))
    assert {p for p, _ in seen} == set(pools)
