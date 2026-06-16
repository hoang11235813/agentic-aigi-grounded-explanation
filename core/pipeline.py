"""End-to-end orchestration (the pivoted architecture).

    Input ─┬─ B-Free ─┬─ Calibrator A (cal_p, ref-class)
           │          └─ Retriever  B (purity, tightness, exemplars)
           └─ Perception (loci, flags)
    Perception.loci ─ Grounding (visible-defect claims, restraint)
    {A, B, grounding} ─ Critic (governor: verdict + regime + explanation)
                            └─ escalation: fake∧GLOBAL-THIN∧region → re-ground → upgrade
    Critic ─ Explainer (faithful report)

Every channel is an injected backend (protocol), so the same Pipeline runs fully
OFFLINE on replay backends and in deploy on live (API/GPU) backends. Detection
(A+B) works without grounding; grounding only adds localization when available.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from core.interfaces import CriticVerdict, GroundingClaim, Locus
from critic.critic import DEFAULT, ChannelInput, CriticConfig, decide
from critic.escalation import run_escalation
from detector.bfree import BFreeBackend
from detector.calibration import Calibrator
from detector.retrieval import Retriever
from explainer import explain


@dataclass(frozen=True)
class PipelineResult:
    key: str
    verdict: CriticVerdict
    report: str
    cal_p: float
    purity: float
    tightness: float


@dataclass
class Pipeline:
    bfree:      BFreeBackend
    calibrator: Calibrator
    retriever:  Retriever
    grounder:   object                 # .ground(key_or_image, loci) -> list[GroundingClaim]
    perceiver:  object                 # .perceive(key_or_image) -> (PerceptionOutput, loci)
    cfg:        CriticConfig = DEFAULT
    # injected zoomed re-ground for escalation; default = no-op (replay has no crop)
    reground_factory: Optional[Callable[[str, Sequence[Locus]], Callable[[], Sequence[GroundingClaim]]]] = None

    def run(self, key, exclude_family: Optional[str] = None,
            exclude_stems: Optional[set] = None) -> PipelineResult:
        # ── B-Free → A, B ──
        logit, emb = self.bfree.infer(key)
        cal_p = self.calibrator.calibrate(logit)
        ref = self.calibrator.reference_class(logit)
        bq = self.retriever.query(emb, k=self.cfg.k,
                                  exclude_family=exclude_family, exclude_stems=exclude_stems)

        # ── Perception → loci/flags ; Grounding (restraint) ──
        po, loci = self.perceiver.perceive(key)
        claims = list(self.grounder.ground(key, loci))
        in_scope = [c for c in claims if c.confidence == "high"]

        ref_fake = ref["local_frac_fake"] if ref.get("side") == "AI-generated" else None
        ref_real = (1 - ref["local_frac_fake"]) if (ref.get("side") == "real"
                    and ref.get("local_frac_fake") is not None) else None
        ci = ChannelInput(
            cal_p=cal_p, purity=bq["purity"], tightness=bq["tightness"],
            fired=bool(in_scope), claims=tuple(claims),
            ref_fake_pct=ref_fake, ref_real_pct=ref_real,
            nearest_fake=tuple(bq["nearest_fake"]),
        )
        verdict = decide(ci, self.cfg)

        # ── escalation (Critic-as-controller) ──
        region = po.flags.has_text or bool(loci)
        reground = (self.reground_factory(key, loci) if self.reground_factory
                    else (lambda: self.grounder.ground(key, loci)))
        verdict = run_escalation(verdict, ci, region, reground, self.cfg)

        report = explain(verdict, ref.get("sentence"), bq.get("sentence"))
        return PipelineResult(key=str(key), verdict=verdict, report=report,
                              cal_p=cal_p, purity=bq["purity"], tightness=bq["tightness"])
