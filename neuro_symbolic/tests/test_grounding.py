"""Grounding channel tests — restraint filtering + replay/live adapters."""
from __future__ import annotations

from neuro_symbolic import (
    DROPPED_SLOTS,
    LiveGrounder,
    ReplayGrounder,
    parse_arm_e,
    parse_raw,
)

EMPTY = {s: [] for s in (
    "unsupported_or_floating", "merged_or_fused", "geometrically_impossible",
    "impossible_anatomy", "malformed_hands", "melted_or_smeared", "garbled_text")}


def test_dropped_slot_never_surfaces():
    d = dict(EMPTY)
    d["unsupported_or_floating"] = [{"what": "horse", "region": "center"}]
    assert parse_arm_e(d) == []
    assert "unsupported_or_floating" in DROPPED_SLOTS


def test_in_scope_slot_becomes_claim():
    d = dict(EMPTY)
    d["merged_or_fused"] = [{"parts": "arm and pole", "region": "left", "why": "no wrist"}]
    claims = parse_arm_e(d)
    assert len(claims) == 1
    c = claims[0]
    assert c.slot == "merged_or_fused" and c.what == "arm and pole"
    assert c.where == "left" and c.evidence == "no wrist" and c.confidence == "high"


def test_all_empty_no_claims():
    assert parse_arm_e(dict(EMPTY)) == []


def test_mixed_dropped_and_inscope():
    d = dict(EMPTY)
    d["unsupported_or_floating"] = [{"what": "x", "region": "y"}]
    d["garbled_text"] = [{"what": "sign", "region": "top"}]
    claims = parse_arm_e(d)
    assert [c.slot for c in claims] == ["garbled_text"]


def test_parse_raw_with_fences():
    raw = '```json\n{"merged_or_fused": [{"parts":"a","region":"b"}]}\n```'
    claims = parse_raw(raw)
    assert len(claims) == 1 and claims[0].what == "a"


def test_parse_raw_garbage_returns_empty():
    assert parse_raw("not json at all") == []


def test_replay_grounder_from_detail_record():
    store = {"img1": {"detail": {**EMPTY, "impossible_anatomy": [{"what": "hand"}]}}}
    g = ReplayGrounder(store)
    claims = g.ground("img1")
    assert len(claims) == 1 and claims[0].slot == "impossible_anatomy"


def test_replay_grounder_missing_stem():
    assert ReplayGrounder({}).ground("nope") == []


def test_live_grounder_uses_injected_chat():
    calls = {}
    def chat(image, system, user):
        calls["sys"] = system
        return '{"garbled_text": [{"what":"x","region":"top"}]}'
    g = LiveGrounder(chat, system="SYS", prompt="PROMPT")
    claims = g.ground(object())
    assert calls["sys"] == "SYS" and len(claims) == 1
