"""Escalation = Critic-as-controller (agentic conditional, NOT autonomous agent).

Trigger: verdict already FAKE ∧ regime GLOBAL-THIN ∧ a region is available
(perception has_text / loci). Action: re-ground a zoomed crop; if the zoomed pass
yields an in-scope claim, UPGRADE GLOBAL-THIN -> LOCALIZED. This is an
EXPLANATION-upgrade only — it never flips a verdict (no verdict-rescue), and a
silent re-ground leaves the original verdict untouched.

The crop + zoomed-VLM call are encapsulated by an injected `reground_fn` so this
module stays free of GDINO/torch/network — it owns only the control logic.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Callable, Sequence

from core.interfaces import CriticVerdict, GroundingClaim
from critic.critic import DEFAULT, ChannelInput, CriticConfig, decide


def should_escalate(verdict: CriticVerdict, region_available: bool) -> bool:
    return (verdict.verdict == "fake"
            and verdict.regime == "GLOBAL-THIN"
            and region_available)


def escalate(verdict: CriticVerdict, ci: ChannelInput,
             reground_fn: Callable[[], Sequence[GroundingClaim]],
             cfg: CriticConfig = DEFAULT) -> CriticVerdict:
    """Re-ground (zoomed) and upgrade if an in-scope high-confidence claim appears."""
    new_claims = tuple(reground_fn())
    if not any(c.confidence == "high" for c in new_claims):
        return verdict  # silent re-ground -> no upgrade, verdict unchanged
    upgraded = decide(replace(ci, fired=True, claims=new_claims, escalated=True), cfg)
    # safety: escalation must not change the verdict, only the regime/explanation
    if upgraded.verdict != verdict.verdict:
        return verdict
    return upgraded


def run_escalation(verdict: CriticVerdict, ci: ChannelInput, region_available: bool,
                   reground_fn: Callable[[], Sequence[GroundingClaim]],
                   cfg: CriticConfig = DEFAULT) -> CriticVerdict:
    if not should_escalate(verdict, region_available):
        return verdict
    return escalate(verdict, ci, reground_fn, cfg)
