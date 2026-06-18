"""Critic LTE vote-gate tests — vote_count modulates LOCALIZED trust."""
from __future__ import annotations

from core.interfaces import GroundingClaim
from critic import ChannelInput, CriticConfig, decide


def voted_claim(votes, n=3):
    return GroundingClaim("merged_or_fused", "hand", "left", "fused",
                          confidence="high", vote_count=votes, n_samples=n)


def test_unanimous_vote_localizes():
    v = decide(ChannelInput(0.6, 0.5, 0.8, fired=True, claims=[voted_claim(3)]))
    assert v.regime == "LOCALIZED" and v.verdict == "fake"


def test_low_vote_not_localized():
    # 1/3 votes < min_votes(2) -> claim dropped from high -> GLOBAL-THIN
    ci = ChannelInput(0.95, 0.9, 0.8, fired=True, claims=[voted_claim(1)])
    v = decide(ci)
    assert v.regime == "GLOBAL-THIN"
    assert v.claims_used == ()


def test_unvoted_claim_still_passes():
    # vote_count==0 (single-pass grounding) must not be penalized -> LOCALIZED
    c = GroundingClaim("garbled_text", "sign", "top", "gibberish", confidence="high")
    v = decide(ChannelInput(0.6, 0.5, 0.8, fired=True, claims=[c]))
    assert v.regime == "LOCALIZED"


def test_custom_min_votes():
    # cal_p=0.95 keeps the verdict fake via B-Free, isolating the vote-gate's
    # effect on REGIME (a sub-min_votes claim is dropped from LOCALIZED).
    cfg = CriticConfig(min_votes=3)
    v = decide(ChannelInput(0.95, 0.9, 0.8, fired=True, claims=[voted_claim(2)]), cfg)
    assert v.regime == "GLOBAL-THIN"  # 2 < 3
    assert v.claims_used == ()
