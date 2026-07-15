"""Grounding channel — the VLM visible-defect evidence (the orthogonal channel).

This is the only channel independent of B-Free (A⊥B is false; only grounding is a
different model). It is faithful BY RESTRAINT: it reports visible defects only, NOT
functional expectations, and the slot `unsupported_or_floating` is DROPPED at parse
time (confidently-wrong .95, validated weak). The garbled-text criterion ("no real
word in any language") lives in the prompt, not here.

Adapter pattern:
  * ReplayGrounder — reads stored Arm-E slot-JSON by stem (offline, dev/test).
  * LiveGrounder   — calls an injected VLM chat_fn with SYS_E/PROMPT_E + loci.
"""
from __future__ import annotations

import json
import re
from typing import Callable, Optional, Sequence

from core.interfaces import GroundingClaim, Locus

# Visible-defect scope. `unsupported_or_floating` is intentionally NOT here (dropped).
IN_SCOPE_SLOTS = (
    "merged_or_fused", "geometrically_impossible", "impossible_anatomy",
    "malformed_hands", "melted_or_smeared", "garbled_text",
)
DROPPED_SLOTS = ("unsupported_or_floating",)
# Text slot keeps the strict why_garbled requirement (FIX-6): "there is text" with
# no described glyph-malformation is a non-finding. The other slots are
# anatomy/structure, where the malformation IS the description (see FIX-10 below).
TEXT_SLOTS = ("garbled_text",)


def _evidence(item: dict) -> str:
    """Justification key varies per slot in the prompt: generic slots use 'why',
    garbled_text uses 'why_garbled'. Match any 'why*' (and evidence/reason) so the
    VLM's reason is never silently dropped from the claim."""
    for k in ("why", "evidence", "reason"):
        if item.get(k):
            return str(item[k]).strip()
    for k, v in item.items():
        if k.startswith("why") and v:
            return str(v).strip()
    return ""


# FIX-10: for a non-text anatomy/structure slot the defect description IS the
# evidence and lives in `what` — the VLM frequently fills `parts`/`what` with the
# full malformation ("fingers elongated, fused, misshapen"; "zebra with an extra,
# curved neck-like appendage") and leaves `why` empty. Under FIX-6 (empty-evidence
# guard) such a fire was demoted LOCALIZED->GLOBAL-THIN, silently dropping genuine
# localizable defects (38 such rows on the 50k run; 22 were real defects, 16 bare
# object-names). We promote `what` to evidence only when it NAMES an anomaly (the
# defect/structure lexicon below). A bare object-name `what` ("right hand and
# controller") has no anomaly cue -> stays evidence-less and correctly suppressed,
# as do anthropomorphic non-defects ("human with feathered wings"). Validated on
# those 38 real rows: 22 promote / 16 suppress, 0 wrong either way. The narrower
# FIX-9 `_DEFECT_RE` is intentionally NOT reused (its cleanliness-denial validation
# would shift); this lexicon is broader (extra/lacking/separated/floating/...).
_ANOMALY_RE = re.compile(
    r"\b(?:malform|misshapen|deform|distort|warp|broken|collaps|incoheren|"
    r"garbled|jumbl|nonsens|scribbl|gibberish|smear|melt|stretch|elongat|"
    r"extra|additional|duplicat|missing|lack|absent|separat|detach|split|"
    r"float|disconnect|impossible|unnatural|anatom|appendage|protrud|fang|"
    r"fuse|fusing|merg|hybrid|asymmetr|bulbous|dissolv)"
    r"|without\b|instead of|replaced by|do(?:es)? not match|emerg", re.I)


def _item_to_claim(slot: str, item) -> GroundingClaim:
    if isinstance(item, dict):
        what = str(item.get("parts") or item.get("what") or "").strip()
        where = str(item.get("region") or item.get("where") or "").strip()
        evidence = _evidence(item)
    else:
        what, where, evidence = str(item).strip(), "", ""
    if not evidence and slot not in TEXT_SLOTS and _ANOMALY_RE.search(what):
        evidence = what                                       # FIX-10
    return GroundingClaim(slot=slot, what=what, where=where, evidence=evidence,
                          confidence="high")


# ── FIX-9: parser-drop explicit no-defect ──────────────────────────────────
# A VLM asked for a defect slot sometimes fills it with a DENIAL ("the glyphs are
# cleanly formed; no letters are warped, melted, or broken") instead of omitting
# the slot. The old parser turned that into a high-confidence claim -> a LOCALIZED
# fire on a non-defect (audit failure-mode (a), 23/31 of fake-LOCALIZED wrongs).
# This is NOT the rejected FIX-7 negation regex: we drop a claim only when it
# AFFIRMS cleanliness AND, after stripping negated defect-lists, asserts no
# present defect. Validated on the 200-claim fake-LOCALIZED audit: drops 21/23
# mode-(a) non-findings, 1/155 false-drop (a "cleanly formed but mirrored" twin
# textually indistinguishable from a true garbled fire -> verdict unaffected, only
# demotes LOCALIZED->GLOBAL-THIN since cal_p still drives the fake verdict).
_NEG_RE = re.compile(r"\b(?:no|not|never|without|lacks?|lacking|n't)\b[^.;—]*", re.I)
_DEFECT_RE = re.compile(
    r"\b(?:malformed|warp|broken|fused|merg|distort|melt|incoheren|misshapen|"
    r"half-formed|collaps|garbled|illegible|deformed|nonsensical|jumbled|"
    r"scribble|gibberish|stretched|smeared|uneven|irregular)", re.I)
_CLEAN_RE = re.compile(
    r"cleanly (?:formed|rendered)|well-formed|structurally intact|"
    r"each character is cleanly|are clean\b", re.I)


def _is_no_defect(claim: GroundingClaim) -> bool:
    """True iff the claim affirms the region is clean and, after removing negated
    defect-lists, asserts no present defect -> a non-finding to drop (FIX-9)."""
    text = f"{claim.what} {claim.evidence}"
    if not _CLEAN_RE.search(text):
        return False
    return not _DEFECT_RE.search(_NEG_RE.sub(" ", text))


def parse_arm_e(detail: dict) -> list[GroundingClaim]:
    """Arm-E slot-JSON ({slot: [items]}) -> restraint-filtered claims.

    Only IN_SCOPE_SLOTS reach output; dropped/unknown slots are ignored silently
    (forward-compatible, same convention as code_agent). FIX-9 also drops in-scope
    items that deny any defect (the VLM filled a defect slot with a non-finding)."""
    out: list[GroundingClaim] = []
    for slot in IN_SCOPE_SLOTS:
        items = detail.get(slot)
        if isinstance(items, list):
            out.extend(_item_to_claim(slot, it) for it in items if it not in ([], "", None))
        elif items:  # bool True / non-empty scalar
            out.append(_item_to_claim(slot, items))
    return [c for c in out if not _is_no_defect(c)]            # FIX-9


def parse_raw(raw: str) -> list[GroundingClaim]:
    """Parse a raw VLM JSON string (tolerant of ```json fences)."""
    s = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        detail = json.loads(s)
    except Exception:
        return []
    return parse_arm_e(detail) if isinstance(detail, dict) else []


class ReplayGrounder:
    """Replay backend: stored Arm-E output by stem. `store` maps stem -> dict
    (the parsed detail) or str (raw JSON)."""

    def __init__(self, store: dict):
        self.store = store

    def ground(self, stem: str, loci: Optional[Sequence[Locus]] = None) -> list[GroundingClaim]:
        rec = self.store.get(stem)
        if rec is None:
            return []
        if isinstance(rec, str):
            return parse_raw(rec)
        # dict: either {slot:[...]} directly, or {"detail": {...}} / {"raw": "..."}
        if "detail" in rec and isinstance(rec["detail"], dict):
            return parse_arm_e(rec["detail"])
        if "raw" in rec and isinstance(rec["raw"], str):
            return parse_raw(rec["raw"])
        return parse_arm_e(rec)


class LiveGrounder:
    """Deploy backend: injected chat_fn(image, system, user) -> raw JSON string.
    System/user prompts are injected too so the locked Arm-E prompt stays a single
    source of truth (experiments/.../openrouter_vlm_grounding_test.py: SYS_E/PROMPT_E)."""

    def __init__(self, chat_fn: Callable[..., str], system: str, prompt: str):
        self.chat_fn = chat_fn
        self.system = system
        self.prompt = prompt

    def ground(self, image, loci: Optional[Sequence[Locus]] = None) -> list[GroundingClaim]:
        raw = self.chat_fn(image, self.system, self.prompt)
        return parse_raw(raw)


def _crop(image, locus: Locus, pad: float = 0.08):
    """Crop a PIL image to a normalized-bbox locus (+pad). Returns image unchanged
    if no usable bbox."""
    if locus.bbox is None:
        return image
    W, H = image.size
    x0, y0, x1, y1 = locus.bbox
    if not locus.normalized:  # already pixels
        x0, y0, x1, y1 = x0 / W, y0 / H, x1 / W, y1 / H
    x0 = max(0.0, x0 - pad); y0 = max(0.0, y0 - pad)
    x1 = min(1.0, x1 + pad); y1 = min(1.0, y1 + pad)
    box = (int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H))
    if box[2] <= box[0] or box[3] <= box[1]:
        return image
    return image.crop(box)


def _vote_aggregate(samples: list[list[GroundingClaim]]) -> list[GroundingClaim]:
    """OR-vote across n_samples passes: a slot SURFACES if it fired in >=1 sample
    (union); vote_count = how many samples it fired in (the confidence signal, not a
    verdict). confidence=high iff majority of samples agree."""
    n = len(samples)
    by_slot: dict[str, list[GroundingClaim]] = {}
    for s in samples:
        seen = set()
        for c in s:
            by_slot.setdefault(c.slot, []).append(c)
            seen.add(c.slot)  # one vote per slot per sample
    out = []
    for slot, claims in by_slot.items():
        votes = sum(1 for s in samples if any(c.slot == slot for c in s))
        rep = claims[0]  # representative surface claim
        conf = "high" if votes * 2 >= n else "low"
        out.append(GroundingClaim(slot=rep.slot, what=rep.what, where=rep.where,
                                  evidence=rep.evidence, confidence=conf,
                                  locus=rep.locus, vote_count=votes, n_samples=n))
    return out


class CropVoteGrounder:
    """Partner LTE (locate-then-examine) — the EXAMINE half of the grounding channel.

    For each locus (from a locator: GDINO / perception): crop the region, ground it
    K times, then OR-vote. The union decides what SURFACES; the vote_count is a
    confidence signal handed to the Critic (3/3 = signal, swing = noise — NOT a
    union-verdict). A holistic full-image pass is always included so global/structure
    defects (which the crop-locator may miss) are not lost.
    """

    def __init__(self, chat_fn: Callable[..., str], system: str, prompt: str,
                 k: int = 3, crop_pad: float = 0.08, holistic: bool = True):
        self.chat_fn = chat_fn
        self.system = system
        self.prompt = prompt
        self.k = k
        self.crop_pad = crop_pad
        self.holistic = holistic

    def _ground_k(self, image) -> list[list[GroundingClaim]]:
        return [parse_raw(self.chat_fn(image, self.system, self.prompt)) for _ in range(self.k)]

    def ground(self, image, loci: Optional[Sequence[Locus]] = None) -> list[GroundingClaim]:
        samples: list[list[GroundingClaim]] = []
        if self.holistic or not loci:
            samples.extend(self._ground_k(image))
        for locus in (loci or []):
            samples.extend(self._ground_k(_crop(image, locus, self.crop_pad)))
        return _vote_aggregate(samples) if samples else []
