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


# ── 0. detection metrics (SCAFFOLD, not the contribution) ────────────────────
# These establish the premise "B-Free already solves detection" — which is exactly
# why the contribution can pivot to faithful EXPLANATION. Report them, but frame them
# as context: AUC = backbone discriminability (threshold-free, on cal_p);
# acc/F1/bal-acc = the SYSTEM after the Critic's abstain governance (decided-only +
# coverage). Do NOT sell these numbers as the contribution.

def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), tie-aware — for a numpy-only AUC."""
    a = np.asarray(a, float)
    order = a.argsort()
    sorted_a = a[order]
    res = np.arange(1, len(a) + 1, dtype=float)
    j = 0
    while j < len(a):
        k = j
        while k + 1 < len(a) and sorted_a[k + 1] == sorted_a[j]:
            k += 1
        if k > j:
            res[j:k + 1] = (j + 1 + k + 1) / 2.0
        j = k + 1
    ranks = np.empty(len(a), float)
    ranks[order] = res
    return ranks


def auc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """ROC-AUC via Mann-Whitney (higher score = more fake; label 1=fake)."""
    scores = np.asarray(scores, float); labels = np.asarray(labels, int)
    n_pos = int((labels == 1).sum()); n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    r = _rankdata(scores)
    return round((r[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg), 4)


def detection_metrics(records: Sequence[EvalRecord]) -> dict:
    """Scaffold detection numbers. AUC over ALL labelled (cal_p, threshold-free);
    acc/precision/recall/F1/bal-acc on the Critic's DECIDED verdicts only (+coverage,
    since the system may ABSTAIN)."""
    lab = [r for r in records if r.label is not None]
    if not lab:
        return {"n_labelled": 0}
    a = auc(np.array([r.cal_p for r in lab]), np.array([r.label for r in lab]))

    decided = [r for r in lab if r.verdict in ("fake", "real")]
    tp = sum(1 for r in decided if r.verdict == "fake" and r.label == 1)
    fp = sum(1 for r in decided if r.verdict == "fake" and r.label == 0)
    tn = sum(1 for r in decided if r.verdict == "real" and r.label == 0)
    fn = sum(1 for r in decided if r.verdict == "real" and r.label == 1)
    nd = len(decided)
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    tnr = tn / (tn + fp) if (tn + fp) else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec and rec) else None
    bal = ((rec + tnr) / 2) if (rec is not None and tnr is not None) else None
    return {
        "n_labelled": len(lab),
        "auc": a,
        "coverage": round(nd / len(lab), 4),            # decided / labelled (abstain-aware)
        "accuracy": round((tp + tn) / nd, 4) if nd else None,
        "precision": round(prec, 4) if prec is not None else None,
        "recall_tpr": round(rec, 4) if rec is not None else None,
        "tnr": round(tnr, 4) if tnr is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "balanced_accuracy": round(bal, 4) if bal is not None else None,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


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
                      max_n: int = 200, seed: int = 0,
                      strata: Optional[Sequence[str]] = None) -> list[str]:
    """Sample fired images (keyed) for human grounded-precision grading — the only
    non-free part. Default n=200 gives ~±5.5pp CI at p≈0.2 (vs ±11pp at n=50).

    If `strata` is given (one label per record, e.g. generator), allocate the budget
    EVENLY across strata so the queue is representative (grounded-precision is
    generator-dependent) instead of dominated by the most-firing generator."""
    rng = np.random.default_rng(seed)
    fired = [(k, s) for r, k, s in
             zip(records, keys, strata or [None] * len(records)) if r.fired]
    if len(fired) <= max_n:
        return [k for k, _ in fired]
    if strata is None:
        idx = rng.choice(len(fired), size=max_n, replace=False)
        return [fired[i][0] for i in idx]
    # even allocation across strata, capped by availability
    groups: dict[object, list[str]] = {}
    for k, s in fired:
        groups.setdefault(s, []).append(k)
    per = max(1, max_n // len(groups))
    out: list[str] = []
    for s, ks in groups.items():
        take = min(per, len(ks))
        out.extend(rng.choice(ks, size=take, replace=False).tolist())
    # top up to max_n from the remaining pool if even-split under-fills
    if len(out) < max_n:
        rest = [k for k, _ in fired if k not in set(out)]
        extra = min(max_n - len(out), len(rest))
        out.extend(rng.choice(rest, size=extra, replace=False).tolist())
    return out[:max_n]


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
    detection: dict = field(default_factory=dict)   # scaffold (not the contribution)
    grounded_precision: Optional[dict] = None  # filled after human audit

    def render(self) -> str:
        d = self.detection
        L = [f"# Report (N={self.n})",
             "## Detection (SCAFFOLD — establishes B-Free solves detection; NOT the contribution)",
             f"- AUC (cal_p, threshold-free) : {d.get('auc')}",
             f"- balanced-accuracy / F1      : {d.get('balanced_accuracy')} / {d.get('f1')}",
             f"- accuracy (decided)          : {d.get('accuracy')}  | coverage {d.get('coverage')}",
             f"- precision / recall / TNR    : {d.get('precision')} / {d.get('recall_tpr')} / {d.get('tnr')}",
             f"- confusion                   : {d.get('confusion')}",
             "## Faithfulness (THE CONTRIBUTION)",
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
        detection=detection_metrics(records),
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
