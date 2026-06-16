"""Escalation controller tests — trigger gating + upgrade-not-rescue invariant."""
from __future__ import annotations

from core.interfaces import GroundingClaim
from critic.critic import ChannelInput, decide
from critic.escalation import escalate, run_escalation, should_escalate


def global_thin_fake():
    ci = ChannelInput(cal_p=0.95, purity=0.9, tightness=0.8, fired=False)
    return decide(ci), ci


def hi_claim():
    return GroundingClaim("garbled_text", "sign", "top", "gibberish", "high")


def test_trigger_only_fake_globalthin_with_region():
    v, _ = global_thin_fake()
    assert should_escalate(v, region_available=True)
    assert not should_escalate(v, region_available=False)


def test_no_trigger_when_localized():
    v = decide(ChannelInput(0.6, 0.5, 0.8, fired=True, claims=[hi_claim()]))
    assert v.regime == "LOCALIZED"
    assert not should_escalate(v, region_available=True)


def test_escalate_upgrades_to_localized():
    v, ci = global_thin_fake()
    up = escalate(v, ci, reground_fn=lambda: [hi_claim()])
    assert up.regime == "LOCALIZED" and up.escalated is True
    assert up.verdict == "fake"


def test_silent_reground_keeps_original():
    v, ci = global_thin_fake()
    up = escalate(v, ci, reground_fn=lambda: [])
    assert up is v and up.regime == "GLOBAL-THIN"


def test_run_escalation_respects_gate():
    v, ci = global_thin_fake()
    # no region -> untouched even if reground would fire
    out = run_escalation(v, ci, region_available=False, reground_fn=lambda: [hi_claim()])
    assert out.regime == "GLOBAL-THIN"


def test_escalation_never_flips_verdict():
    # even if reground returns a claim, a confident-fake stays fake (not flipped)
    v, ci = global_thin_fake()
    up = run_escalation(v, ci, True, reground_fn=lambda: [hi_claim()])
    assert up.verdict == "fake"
