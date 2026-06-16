"""Explainer — verbalizes the Critic verdict into a faithful user-facing report.

Strict rule (Explainer ⊆ grounded-evidence): it never asserts beyond what the
Critic established. It only re-renders the verdict, regime, the channel sentences
(A reference-class, B exemplars), and the localized claim(s) when present. A
template verbalizer (no extra model) keeps it from confabulating.
"""
from __future__ import annotations

from typing import Optional

from core.interfaces import CriticVerdict

_HEAD = {
    "fake": "Assessment: likely AI-generated",
    "real": "Assessment: likely a real photograph",
    "abstain": "Assessment: insufficient evidence (abstain)",
}
_CAVEAT = ("Note: calibrated probabilities assume the reference 50/50 prior; the "
           "real-world base rate differs (apply Bayes).")


def explain(verdict: CriticVerdict,
            cal_sentence: Optional[str] = None,
            knn_sentence: Optional[str] = None) -> str:
    lines = [_HEAD[verdict.verdict],
             f"Confidence: {verdict.confidence:.2f}  |  Regime: {verdict.regime}"
             + ("  (escalated)" if verdict.escalated else "")]

    if verdict.regime == "LOCALIZED" and verdict.claims_used:
        lines.append("Localized visible defect(s):")
        for c in verdict.claims_used:
            where = f" @ {c.where}" if c.where else ""
            ev = f" — {c.evidence}" if c.evidence else ""
            lines.append(f"  • [{c.slot}] {c.what}{where}{ev}")
        lines.append("  (object names are tentative; the region flag is the evidence.)")
    else:
        # GLOBAL-THIN / CONFIDENT-REAL / ABSTAIN: no spatial claim — say so honestly.
        lines.append(verdict.explanation)

    if cal_sentence:
        lines.append(f"Calibration: {cal_sentence}")
    if knn_sentence:
        lines.append(f"Artifact neighbourhood: {knn_sentence}")
    if verdict.verdict != "abstain":
        lines.append(_CAVEAT)
    return "\n".join(lines)
