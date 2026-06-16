"""Faithfulness evaluation — the thesis's core contribution operationalized.

Faithfulness != accuracy. Accuracy = is the verdict right (needs labels). Faithfulness
= does the explanation reflect the real basis AND are the stated observations TRUE.

Three measurable faces (+ one structural guarantee):
  1. VERDICT-CALIBRATION (A)        -> ECE on labelled holdout            [needs labels]
  2. REAL-SIDE explanation          -> over-fire / FPR-on-reals           [needs only real labels — FREE]
  3. FAKE-SIDE explanation          -> grounded-precision (audit)         [needs per-fire grading]
  (4) Explainer ⊆ grounded-evidence -> guaranteed by construction (the template only
      renders already-grounded claims) — asserted, not measured.

Key principle: fabricate-on-reals ⟹ untrustworthy-everywhere. So over-fire on KNOWN
reals catches faithfulness-break with NO per-fire annotation — the FREE monitoring
anchor. Faithfulness does NOT free-transfer: it is a property of
(model × prompt × guard × calibration) on a SPECIFIC distribution, so it must be
re-measured on the deploy distribution (a labelled subset / real-canary), not assumed.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from detector.calibration import ece as _ece


@dataclass(frozen=True)
class EvalRecord:
    """One image's pipeline readout for evaluation."""
    cal_p:       float
    verdict:     str                 # fake | real | abstain
    regime:      str
    fired:       bool                # grounding produced an in-scope defect claim
    label:       Optional[int] = None   # 1=fake, 0=real (None on unlabelled deploy)
    n_slots:     int = 0             # how many distinct defect slots fired (over-dispersion)
    vote_counts: tuple[int, ...] = ()   # vote_count per surfaced claim (LTE)

    @classmethod
    def from_dict(cls, d: dict) -> "EvalRecord":
        lab = d.get("label")
        return cls(
            cal_p=float(d.get("cal_p", 0.0)),
            verdict=str(d.get("verdict", "")),
            regime=str(d.get("regime", "")),
            fired=bool(d.get("fired", False)),
            label=(int(lab) if lab not in (None, "") else None),
            n_slots=int(d.get("n_slots", 0) or 0),
            vote_counts=tuple(d.get("vote_counts", []) or ()),
        )


# ── 1. verdict calibration (A) ───────────────────────────────────────────────

def calibration_ece(records: Sequence[EvalRecord], n_bins: int = 15) -> Optional[float]:
    """ECE of cal_p vs label. None if no labelled records."""
    lab = [(r.cal_p, r.label) for r in records if r.label is not None]
    if not lab:
        return None
    prob = np.array([p for p, _ in lab], float)
    y = np.array([l for _, l in lab], int)
    return round(_ece(prob, y, n_bins=n_bins), 4)


# ── 2. real-side explanation faithfulness (FREE) ─────────────────────────────

def over_fire_rate(records: Sequence[EvalRecord]) -> dict:
    """FPR-on-reals: fraction of KNOWN-REAL images where grounding fired (any fire on
    a real = a fabricated defect). The free faithfulness anchor."""
    reals = [r for r in records if r.label == 0]
    n_fired = sum(1 for r in reals if r.fired)
    return {
        "n_real": len(reals),
        "n_over_fire": n_fired,
        "over_fire_rate": round(n_fired / len(reals), 4) if reals else None,
    }


# ── 3. fake-side explanation faithfulness (audit) ────────────────────────────

def build_audit_queue(records: Sequence[EvalRecord], keys: Sequence[str],
                      max_n: int = 50, seed: int = 0) -> list[str]:
    """Sample fired images (keyed) for human grounded-precision grading. Grading is
    the only non-free part; sample a bounded queue rather than annotating everything."""
    fired_keys = [k for r, k in zip(records, keys) if r.fired]
    if len(fired_keys) <= max_n:
        return list(fired_keys)
    rng = np.random.default_rng(seed)
    return list(rng.choice(fired_keys, size=max_n, replace=False))


def grounded_precision(graded: Sequence[str]) -> dict:
    """From human grades ('correct'/'wrong' per fired claim) -> precision.
    grounded-precision = fraction of fires whose stated defect is really there."""
    g = [x.strip().lower() for x in graded if x.strip()]
    n = len(g)
    correct = sum(1 for x in g if x in ("correct", "ok", "1", "true"))
    return {"n_graded": n, "n_correct": correct,
            "grounded_precision": round(correct / n, 4) if n else None}


# ── distribution / drift diagnostics (FREE, no labels) ───────────────────────

def regime_distribution(records: Sequence[EvalRecord]) -> dict:
    return dict(Counter(r.regime for r in records))


def abstain_rate(records: Sequence[EvalRecord]) -> Optional[float]:
    if not records:
        return None
    return round(sum(1 for r in records if r.verdict == "abstain") / len(records), 4)


def over_dispersion(records: Sequence[EvalRecord]) -> Optional[float]:
    """Mean #slots among images that fired — a high value flags hallucination /
    deploy-readiness problems (contagion-style multi-slot firing)."""
    fired = [r for r in records if r.fired]
    if not fired:
        return None
    return round(sum(r.n_slots for r in fired) / len(fired), 3)


def low_vote_fraction(records: Sequence[EvalRecord], min_votes: int = 2) -> Optional[float]:
    """Fraction of surfaced claims that are low-vote (noisy) -> should be sample-audited."""
    votes = [v for r in records for v in r.vote_counts if v > 0]
    if not votes:
        return None
    return round(sum(1 for v in votes if v < min_votes) / len(votes), 4)


# ── assembled report ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FaithfulnessReport:
    n: int
    ece: Optional[float]
    over_fire: dict
    regime: dict
    abstain_rate: Optional[float]
    over_dispersion: Optional[float]
    low_vote_fraction: Optional[float]
    grounded_precision: Optional[dict] = None  # filled after human audit

    def render(self) -> str:
        L = [f"# Faithfulness report (N={self.n})",
             f"- verdict-calibration ECE : {self.ece}   (needs labels; prior 50/50)",
             f"- real-side over-fire     : {self.over_fire.get('n_over_fire')}/"
             f"{self.over_fire.get('n_real')} = {self.over_fire.get('over_fire_rate')}  "
             f"(FREE — fabricate-on-reals ⟹ untrustworthy-everywhere)",
             f"- abstain rate            : {self.abstain_rate}",
             f"- over-dispersion         : {self.over_dispersion}  (slots/fired-image)",
             f"- low-vote fraction       : {self.low_vote_fraction}",
             f"- regime distribution     : {self.regime}"]
        if self.grounded_precision:
            gp = self.grounded_precision
            L.append(f"- fake-side grounded-prec : {gp.get('grounded_precision')} "
                     f"({gp.get('n_correct')}/{gp.get('n_graded')} audited)")
        else:
            L.append("- fake-side grounded-prec : (pending human audit — see audit queue)")
        return "\n".join(L)


def faithfulness_report(records: Sequence[EvalRecord],
                        graded: Optional[Sequence[str]] = None,
                        min_votes: int = 2) -> FaithfulnessReport:
    return FaithfulnessReport(
        n=len(records),
        ece=calibration_ece(records),
        over_fire=over_fire_rate(records),
        regime=regime_distribution(records),
        abstain_rate=abstain_rate(records),
        over_dispersion=over_dispersion(records),
        low_vote_fraction=low_vote_fraction(records, min_votes),
        grounded_precision=grounded_precision(graded) if graded else None,
    )


# ── deploy-time monitor (drift on a fixed real-canary) ───────────────────────

def canary_check(records: Sequence[EvalRecord], baseline_rate: float = 0.0,
                 tolerance: float = 0.05) -> dict:
    """Run on a FIXED known-real canary set at deploy. If over-fire exceeds the
    pre-deploy baseline by > tolerance, faithfulness has drifted -> ALERT."""
    of = over_fire_rate(records)
    rate = of["over_fire_rate"]
    drift = (rate is not None and rate > baseline_rate + tolerance)
    return {**of, "baseline_rate": baseline_rate, "tolerance": tolerance,
            "alert": bool(drift),
            "message": ("FAITHFULNESS DRIFT: real-canary over-fire "
                        f"{rate} > baseline {baseline_rate}+{tolerance}"
                        if drift else "ok — within tolerance")}
