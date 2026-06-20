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


def test_fix9_no_defect_claim_dropped():
    # VLM filled a defect slot with a DENIAL -> must not surface (audit mode-a).
    d = dict(EMPTY)
    d["garbled_text"] = [{"reads_as": "P N E N T", "region": "sign", "why_garbled":
        "The letters are cleanly formed and legible; no glyphs are warped, melted, "
        "broken, or incoherent. This is not garbled text."}]
    assert parse_arm_e(d) == []


def test_fix9_negated_defect_list_dropped():
    d = dict(EMPTY)
    d["garbled_text"] = [{"what": "label", "region": "top", "why_garbled":
        "glyphs are well-formed with no warped, melted, broken, or incoherent strokes"}]
    assert parse_arm_e(d) == []


def test_fix9_real_defect_kept():
    d = dict(EMPTY)
    d["garbled_text"] = [{"what": "sign", "region": "top", "why_garbled":
        "the 'A' is malformed and the strokes are broken"}]
    claims = parse_arm_e(d)
    assert len(claims) == 1 and claims[0].slot == "garbled_text"


def test_fix9_partial_clean_with_real_defect_kept():
    # affirms some letters clean BUT asserts a present malformation -> a finding.
    d = dict(EMPTY)
    d["garbled_text"] = [{"what": "AOA", "region": "sign", "why_garbled":
        "The 'O's are cleanly rendered, but the 'A' is physically malformed."}]
    claims = parse_arm_e(d)
    assert len(claims) == 1


def test_fix9_does_not_touch_non_text_finding():
    d = dict(EMPTY)
    d["merged_or_fused"] = [{"parts": "arm and pole", "region": "left", "why": "no wrist"}]
    assert len(parse_arm_e(d)) == 1   # "no wrist" is not a clean-affirmation


def test_fix10_anatomy_what_promoted_to_evidence():
    # non-text slot, empty `why`, but `what` names the malformation -> `what` IS
    # the evidence so the claim survives the FIX-6 empty-evidence guard.
    d = dict(EMPTY)
    d["malformed_hands"] = [{"parts": "fingers appear elongated, fused, and misshapen",
                             "region": "right hand"}]
    claims = parse_arm_e(d)
    assert len(claims) == 1
    assert claims[0].evidence == "fingers appear elongated, fused, and misshapen"


def test_fix10_bare_object_name_stays_evidenceless():
    # non-text slot, empty `why`, `what` is a bare object-name (no anomaly cue)
    # -> NOT promoted; remains evidence-less and suppressed by FIX-6 downstream.
    d = dict(EMPTY)
    d["merged_or_fused"] = [{"parts": "right hand and controller", "region": "center"}]
    claims = parse_arm_e(d)
    assert len(claims) == 1 and claims[0].evidence == ""


def test_fix10_anthropomorphic_not_promoted():
    # intentional anthropomorphic genre is not a defect and carries no anomaly cue.
    d = dict(EMPTY)
    d["impossible_anatomy"] = [{"parts": "human with large feathered wings attached to back",
                                "region": "back"}]
    claims = parse_arm_e(d)
    assert len(claims) == 1 and claims[0].evidence == ""


def test_fix10_text_slot_not_promoted():
    # garbled_text keeps the strict why_garbled requirement: empty justification on
    # text stays evidence-less even if `what` mentions a defect word.
    d = dict(EMPTY)
    d["garbled_text"] = [{"what": "malformed lettering", "region": "sign"}]
    claims = parse_arm_e(d)
    assert len(claims) == 1 and claims[0].evidence == ""


def test_fix10_explicit_why_takes_precedence():
    # when the VLM does fill `why`, that is the evidence (not the `what` fallback).
    d = dict(EMPTY)
    d["impossible_anatomy"] = [{"parts": "zebra with an extra neck-like appendage",
                                "region": "shoulder", "why": "no skeletal support"}]
    claims = parse_arm_e(d)
    assert len(claims) == 1 and claims[0].evidence == "no skeletal support"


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
