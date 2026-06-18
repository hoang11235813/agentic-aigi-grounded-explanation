"""Critic = symbolic governor (NOT weighted-sum / NOT Bayesian fusion).

Consumes the three channels — A (calibration cal_p), B (k-NN purity/tightness),
and grounding (visible-defect claims) — and adjudicates a verdict + regime +
faithful explanation. The verdict logic is the leak-free-validated Critic-v2
(holdout50_critic_v2.py): dec-acc .986 / real-false-fire .008 on the 2000-LOFO.

Design invariants (from the per-class audit, do not "simplify" away):
  FIX-1  verdict is B-Free-driven; a LONE grounding fire is SUPPRESSED when
         B-Free is confident-real (cal_p<=tau_real AND purity<=real_knn).
  FIX-2  A∧B fusion: cal_p in [fuse_cp, tau_fake) AND purity>=fuse_knn -> fake.
  FIX-3  surface per-CLAIM; object-name is low-trust (handled in GroundingClaim).
  FIX-4  grounding-NONE is NOT evidence-for-real -> abstain, never flip to real.
  FIX-5  confidence from cal_p + k-NN tightness, never from grounding.
  FIX-6  an evidence-LESS fire is not trustworthy: a high-confidence claim with
         an empty `evidence` string cannot make grounding_trusted (verdict) nor
         LOCALIZED (regime). Validated on the 50k stratified run: drops 4/5
         grounding-fabrications on reals, loses 0 fakes (the 25 empty-evidence
         fake fires are all cal_p>=tau_fake -> already B-Free-decided upstream).

A⊥B is FALSE (both derive from B-Free) -> this is governance, not independent
fusion. Only grounding (a different model) is orthogonal.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from core.interfaces import CriticVerdict, GroundingClaim


@dataclass(frozen=True)
class CriticConfig:
    """Leak-free-validated thresholds. IN-SAMPLE-derived on holdout-100, then
    confirmed on the 2000-LOFO (dec-acc .989->.986). Treat as frozen."""
    tau_fake: float = 0.90    # B-Free confident-fake
    tau_real: float = 0.10    # B-Free confident-real
    fuse_cp:  float = 0.50    # FIX-2 A∧B fusion: cal_p floor
    fuse_knn: float = 0.80    # FIX-2 A∧B fusion: purity floor
    real_knn: float = 0.20    # FIX-1 k-NN-agreeing-real for suppression
    tight:    float = 0.70    # mean-sim >= -> "typical" fake (else corroborate)
    k:        int   = 10
    min_votes: int  = 2       # LTE OR-vote gate: a voted claim needs >=min_votes to
                              # count as high-trust LOCALIZED (vote_count==0 = not voted -> pass)


DEFAULT = CriticConfig()


@dataclass(frozen=True)
class ChannelInput:
    """Per-image channel readouts. cal_p/purity/tightness are the A+B numbers;
    claims are the restraint-filtered high-confidence grounding claims."""
    cal_p:        float
    purity:       float
    tightness:    float
    fired:        bool                          # grounding produced any in-scope defect
    claims:       Sequence[GroundingClaim] = ()  # high-confidence subset (for LOCALIZED)
    ref_fake_pct: Optional[float] = None        # A reference-class: % fake in confident bin
    ref_real_pct: Optional[float] = None
    nearest_fake: Sequence[str] = ()            # B exemplars
    escalated:    bool = False


def _confidence(cal_p: float, tightness: float, cfg: CriticConfig) -> float:
    """FIX-5: confidence = how far cal_p is from 0.5, dampened when k-NN is loose."""
    decisiveness = abs(cal_p - 0.5) * 2.0          # [0,1]
    damp = 1.0 if tightness >= cfg.tight else 0.6  # loose neighbourhood -> low trust
    return round(min(1.0, decisiveness * damp), 3)


def decide(ci: ChannelInput, cfg: CriticConfig = DEFAULT) -> CriticVerdict:
    cp, purity, tight = ci.cal_p, ci.purity, ci.tightness
    # high-trust LOCALIZED claims: confidence=high AND, if OR-voted (vote_count>0),
    # surviving the vote gate. Unvoted single-pass claims (vote_count==0) pass through.
    # Ordered by vote_count desc (stable) so the SURFACED/first-rendered claim is the
    # most-corroborated one, not whatever order grounding happened to emit (a low-vote
    # claim rendering first while strong ones hid behind "[+N more]" was a real defect).
    high_claims = tuple(sorted(
        (c for c in ci.claims
         if c.confidence == "high"
         and (c.vote_count == 0 or c.vote_count >= cfg.min_votes)
         and c.evidence.strip()),                                       # FIX-6 no evidence -> not high-trust
        key=lambda c: c.vote_count, reverse=True,                       # FIX-8 strongest claim first
    ))

    # ── VERDICT (B-Free-driven; grounding = corroborator) ──
    confident_real    = cp <= cfg.tau_real and purity <= cfg.real_knn   # FIX-1
    grounding_trusted = (ci.fired and not confident_real                # FIX-1 suppress lone-fire
                         and bool(high_claims))                         # FIX-6 fire needs a grounded claim

    if confident_real:
        verdict = "real"
    elif cp >= cfg.tau_fake:
        verdict = "fake"
    elif cp >= cfg.fuse_cp and purity >= cfg.fuse_knn:                  # FIX-2 A∧B fusion
        verdict = "fake"
    elif grounding_trusted:
        verdict = "fake"
    elif cp <= cfg.tau_real:                                            # B-Free real (cp low, purity not)
        verdict = "real"
    else:
        verdict = "abstain"                                            # FIX-4: NONE != real

    conf = _confidence(cp, tight, cfg)
    conf_lbl = "typical" if tight >= cfg.tight else "atypical(corroborate)"

    # ── EXPLANATION + REGIME (separated from verdict) ──
    if verdict == "fake" and grounding_trusted and high_claims:
        regime = "LOCALIZED"
        c = high_claims[0]
        extra = f"  [+{len(high_claims)-1} more claim(s)]" if len(high_claims) > 1 else ""
        expl = (f"Region-flag (object-name tentative): {c.what} @ {c.where}. "
                f"Evidence: {c.evidence}{extra}")
    elif verdict == "fake":
        regime = "GLOBAL-THIN"
        ex = f", e.g. {list(ci.nearest_fake)[:3]}" if ci.nearest_fake else ""
        if cp >= cfg.tau_fake:
            ref = f" (ref-class {ci.ref_fake_pct:.0%} fake)" if ci.ref_fake_pct is not None else ""
            expl = (f"No localizable defect. Holistic: cal_p={cp:.2f}{ref}; "
                    f"artifact-space {purity:.0%}/{cfg.k} nearest fake "
                    f"(tightness sim={tight:.2f}={conf_lbl}){ex}")
        else:
            expl = (f"No localizable defect. cal_p={cp:.2f} (moderate) BUT artifact-space "
                    f"{purity:.0%}/{cfg.k} nearest are fake (tightness sim={tight:.2f}="
                    f"{conf_lbl}) -> A∧B corroborated{ex}")
    elif verdict == "real":
        regime = "CONFIDENT-REAL"
        ref = f" (ref-class {ci.ref_real_pct:.0%} real)" if ci.ref_real_pct is not None else ""
        sup = " [grounding-fire SUPPRESSED: B-Free+kNN say real]" if ci.fired else ""
        expl = (f"cal_p={cp:.2f}{ref}; artifact-space {1-purity:.0%}/{cfg.k} nearest real{sup}")
    else:
        regime = "ABSTAIN"
        expl = (f"Insufficient evidence: grounding silent, cal_p={cp:.2f} uncertain band, "
                f"k-NN purity {purity:.0%}")

    return CriticVerdict(
        verdict=verdict, regime=regime, confidence=conf, explanation=expl,
        escalated=ci.escalated, claims_used=high_claims,
    )
