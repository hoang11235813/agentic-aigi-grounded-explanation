from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


# ── Spatial localization ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class Locus:
    """Unified spatial type. Use `type` as discriminant."""
    type: Literal["bbox", "polygon", "mask", "score_map"]
    bbox:       Optional[tuple[float, float, float, float]] = None  # (x, y, w, h)
    polygon:    Optional[list[tuple[float, float]]]         = None
    mask:       Optional[str]                               = None  # RLE-encoded COCO
    score_map:  Optional[str]                               = None  # base64 PNG
    image_size: tuple[int, int]                             = (0, 0)
    normalized: bool                                        = True


# ── Shared evidence unit (all agents produce this) ───────────────────────────

@dataclass(frozen=True)
class Evidence:
    source:        Literal["perception", "neuro_symbolic", "detector", "code_agent"]
    source_detail: str   # e.g. "qwen-vl", "univfd-v1", "rule:hand_5fingers"
    type:          Literal["observation", "detection_score", "rule_violation", "forensic_metric"]
    claim:         str   # natural language — Explainer uses this directly
    polarity:      Literal["fake", "real", "neutral"]
    confidence:    float  # [0, 1] — used as likelihood proxy in Bayesian belief update
                          # assumption: calibrated output, i.e. P(claim is correct) ≈ confidence
    raw_score:     Optional[float]  = None
    locus:         Optional[Locus]  = None
    supporting:    dict             = field(default_factory=dict)
    meta:          dict             = field(default_factory=dict)  # runtime_ms, version


# ── Perception output ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SceneInfo:
    description:  str
    objects:      list[str]
    people_count: int
    setting:      str
    lighting:     str
    time_of_day:  str


@dataclass(frozen=True)
class PerceptionFlags:
    """Boolean signals — tell Planner which rule categories are relevant."""
    has_faces:        bool
    has_hands:        bool
    has_text:         bool
    has_shadows:      bool
    has_reflections:  bool
    has_skin_closeup: bool


@dataclass(frozen=True)
class Hypothesis:
    id:        str
    type:      Literal["real", "deepfake_face", "gen_full", "gen_partial", "edited"]
    prior:     float   # P(type) as estimated by Perception
    rationale: str


@dataclass(frozen=True)
class ConceptToVerify:
    """Pre-formatted input for NS agent. Produced by Perception."""
    concept:    str            # "hand_anatomy", "shadow_consistency", ...
    locus_hint: Optional[Locus]
    expected:   str            # "5 fingers per hand", "single light source"


@dataclass(frozen=True)
class PerceptionOutput:
    scene:              SceneInfo
    flags:              PerceptionFlags
    hypotheses:         list[Hypothesis]   # must be sorted by prior descending; [0] is top hypothesis
    concepts_to_verify: list[ConceptToVerify]
    evidence:           list[Evidence]   # initial observations, polarity usually "neutral"


# ── Downstream agent requests (Planner → agents) ─────────────────────────────

@dataclass(frozen=True)
class CodeAgentRequest:
    description:      str
    techniques:       list[str]   # ["FFT", "ELA", "NoiseResidual", "DiffusionFingerprint"]
    target_anomalies: list[str]   = field(default_factory=list)


@dataclass(frozen=True)
class DetectorRequest:
    detectors: list[str]          # ["UnivFD", "DIRE", "CNNDetect", "NPR"]


@dataclass(frozen=True)
class NeuroSymbolicRequest:
    concepts_to_verify: list[ConceptToVerify]
    scene_description:  str


# ── Grounding channel (VLM visible-defect, restraint) ────────────────────────

@dataclass(frozen=True)
class GroundingClaim:
    """One visible-defect claim from the grounding VLM. Restraint-filtered:
    only slots in scope (visible-defect, NOT functional) and not the dropped
    `unsupported_or_floating` slot reach here."""
    slot:       str   # merged_or_fused | garbled_text | impossible_anatomy | ...
    what:       str   # object/region named (low-trust — see FIX-3)
    where:      str   # locus phrase or normalized box
    evidence:   str
    confidence: Literal["high", "low", ""] = ""
    locus:      Optional[Locus] = None
    # locate-then-examine (partner LTE) OR-vote signal: how many of n_samples
    # zoomed passes surfaced this slot. vote_count=0 means voting was not applied
    # (single-pass grounding) -> the Critic does not penalize it.
    vote_count: int = 0
    n_samples:  int = 0


# ── Critic governor output ───────────────────────────────────────────────────

Verdict = Literal["fake", "real", "abstain"]
Regime  = Literal["LOCALIZED", "GLOBAL-THIN", "CONFIDENT-REAL", "ABSTAIN"]


@dataclass(frozen=True)
class CriticVerdict:
    verdict:     Verdict
    regime:      Regime
    confidence:  float             # from cal_p x k-NN tightness, NOT grounding
    explanation: str
    escalated:   bool = False      # True if escalation upgraded GLOBAL-THIN -> LOCALIZED
    claims_used: tuple[GroundingClaim, ...] = ()
