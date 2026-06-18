"""Critic governor tests — one per regime + each FIX invariant."""
from __future__ import annotations

import pytest

from core.interfaces import GroundingClaim
from critic import ChannelInput, decide


def claim(conf="high", slot="merged_or_fused"):
    return GroundingClaim(slot=slot, what="hand", where="lower-left",
                          evidence="fingers fused", confidence=conf)


# ── regimes ──────────────────────────────────────────────────────────────────

def test_confident_fake_global_thin():
    v = decide(ChannelInput(cal_p=0.97, purity=0.9, tightness=0.8, fired=False))
    assert v.verdict == "fake" and v.regime == "GLOBAL-THIN"


def test_confident_real():
    v = decide(ChannelInput(cal_p=0.03, purity=0.05, tightness=0.8, fired=False))
    assert v.verdict == "real" and v.regime == "CONFIDENT-REAL"


def test_localized_when_fire_and_high_claim():
    v = decide(ChannelInput(cal_p=0.6, purity=0.5, tightness=0.8, fired=True,
                            claims=[claim()]))
    assert v.verdict == "fake" and v.regime == "LOCALIZED"
    assert v.claims_used and v.claims_used[0].what == "hand"


def test_abstain_uncertain_no_fire():
    v = decide(ChannelInput(cal_p=0.5, purity=0.5, tightness=0.8, fired=False))
    assert v.verdict == "abstain" and v.regime == "ABSTAIN"


# ── FIX invariants ───────────────────────────────────────────────────────────

def test_fix1_lone_fire_suppressed_when_confident_real():
    # grounding fires but B-Free confident-real -> suppress, stay real
    v = decide(ChannelInput(cal_p=0.05, purity=0.1, tightness=0.8, fired=True,
                            claims=[claim()]))
    assert v.verdict == "real"
    assert "SUPPRESSED" in v.explanation


def test_fix2_ab_fusion_moderate_calp_high_purity():
    v = decide(ChannelInput(cal_p=0.6, purity=0.85, tightness=0.8, fired=False))
    assert v.verdict == "fake" and v.regime == "GLOBAL-THIN"
    assert "A∧B corroborated" in v.explanation


def test_fix4_grounding_none_is_not_real():
    # uncertain cal_p, no fire -> must abstain, never flip to real
    v = decide(ChannelInput(cal_p=0.45, purity=0.4, tightness=0.8, fired=False))
    assert v.verdict == "abstain"


def test_fix5_confidence_damped_when_loose():
    tight = decide(ChannelInput(cal_p=0.97, purity=0.9, tightness=0.8, fired=False))
    loose = decide(ChannelInput(cal_p=0.97, purity=0.9, tightness=0.3, fired=False))
    assert loose.confidence < tight.confidence


def test_low_conf_only_fire_not_trusted():
    # FIX-6: a fire with no high-confidence grounded claim is not a trustworthy
    # fake signal -> abstain (uncertain band), never a lone grounding flip.
    v = decide(ChannelInput(cal_p=0.6, purity=0.5, tightness=0.8, fired=True,
                            claims=[claim(conf="low")]))
    assert v.verdict == "abstain" and v.regime == "ABSTAIN"
    assert v.claims_used == ()


def test_fix6_empty_evidence_fire_not_trusted():
    # high-confidence claim but EMPTY evidence -> not high-trust, fire suppressed.
    bare = GroundingClaim(slot="garbled_text", what="umbrella", where="center",
                          evidence="", confidence="high")
    v = decide(ChannelInput(cal_p=0.30, purity=0.0, tightness=0.83, fired=True,
                            claims=[bare]))
    assert v.verdict == "abstain"          # was fake/LOCALIZED before the guard
    assert v.claims_used == ()


def test_fix6_evidence_bearing_fire_still_localized():
    # the guard must not suppress a properly grounded claim.
    v = decide(ChannelInput(cal_p=0.6, purity=0.5, tightness=0.8, fired=True,
                            claims=[claim()]))  # claim() has evidence="fingers fused"
    assert v.verdict == "fake" and v.regime == "LOCALIZED"


def test_fix8_highest_vote_claim_surfaces_first():
    # grounder emits a weak (2/3) claim before a strong (3/3) one; the surfaced /
    # first-rendered claim must be the most-corroborated, not grounder order.
    weak = GroundingClaim(slot="merged_or_fused", what="leg", where="lower-right",
                          evidence="leg blends with desk edge", confidence="high",
                          vote_count=2, n_samples=3)
    strong = GroundingClaim(slot="malformed_hands", what="hand", where="center",
                            evidence="fingers fused", confidence="high",
                            vote_count=3, n_samples=3)
    v = decide(ChannelInput(cal_p=0.6, purity=0.5, tightness=0.8, fired=True,
                            claims=[weak, strong]))          # weak first in grounder order
    assert v.verdict == "fake" and v.regime == "LOCALIZED"
    assert v.claims_used[0].vote_count == 3 and v.claims_used[0].what == "hand"
    assert "hand" in v.explanation                            # strongest claim rendered


def test_escalated_flag_propagates():
    v = decide(ChannelInput(cal_p=0.95, purity=0.9, tightness=0.8, fired=True,
                            claims=[claim()], escalated=True))
    assert v.escalated is True
