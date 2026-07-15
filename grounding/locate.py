"""Locate-half of the grounding channel (locate-then-examine).

GDinoLocator turns an image into candidate loci (object-centric boxes) for the
CropVoteGrounder to examine. Validated on GT-50: 87% recall over localized-anomaly
regions (hand 5/5, text 5/5, face 2/2; structure 8/11 — abstract melt falls back to
the grounder's holistic pass). GDINO is deterministic (no stochastic VLM-locus spam)
and co-locates on the B-Free GPU, so its CPU latency (~19s) is irrelevant at deploy.

Adapter: an injected detect_fn(image) -> list[(label, Locus)] keeps torch/GDINO
optional. build_transformers_gdino() provides a default backed by HF transformers.
GDinoLocator.perceive() is drop-in for the Pipeline's perceiver slot.
"""
from __future__ import annotations

from typing import Callable, Optional

from core.interfaces import (
    Locus,
    PerceptionFlags,
    PerceptionOutput,
    SceneInfo,
)

# fixed query set covering the frontier types (+ catch-all for structure)
DEFAULT_QUERY = "a hand. a human face. a person. text. an animal. an object."
DetectFn = Callable[[object], list]  # image -> list[(label:str, Locus[, score:float])]


def _flags_from_labels(labels: list[str]) -> PerceptionFlags:
    joined = " ".join(labels).lower()
    return PerceptionFlags(
        has_faces=("face" in joined or "person" in joined),
        has_hands=("hand" in joined),
        has_text=("text" in joined),
        has_shadows=False, has_reflections=False, has_skin_closeup=False,
    )


class GDinoLocator:
    """Drop-in perceiver: .perceive(image) -> (PerceptionOutput, loci).

    detect_fn may yield (label, locus) or (label, locus, score); when a score is
    present it is stashed in `self.last_dets` as (label, score, bbox) so callers can
    log GDINO confidence per box WITHOUT it leaking into the Locus contract — needed
    to study whether defect-bearing boxes cluster in a confidence band (score = how
    prototypical the object is, NOT whether it is anomalous)."""

    def __init__(self, detect_fn: DetectFn):
        self.detect_fn = detect_fn
        self.last_dets: list = []   # [(label, score|None, bbox)] from the last perceive

    def perceive(self, image):
        dets = self.detect_fn(image)
        labels = [str(d[0]) for d in dets]
        loci = [d[1] for d in dets]
        self.last_dets = [
            (str(d[0]), (float(d[2]) if len(d) > 2 else None), d[1].bbox) for d in dets
        ]
        po = PerceptionOutput(
            scene=SceneInfo(description="", objects=labels, people_count=0,
                            setting="", lighting="", time_of_day=""),
            flags=_flags_from_labels(labels),
            hypotheses=[], concepts_to_verify=[], evidence=[],
        )
        return po, loci


def _containment(a: tuple, b: tuple) -> float:
    """inter / min(area_a, area_b) — captures fragmentation/nesting (a box largely
    inside another) which IoU misses: GDINO's 2 boxes for one bird overlap ~half
    (IoU~0.46) but the smaller is ~fully inside the larger (containment~1.0)."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    m = min(area_a, area_b)
    return inter / m if m > 0 else 0.0


def nms_per_label(scored: list, overlap_thr: float = 0.6) -> list:
    """Greedy per-label dedup: GDINO returns near-duplicate / fragmented boxes for the
    same object (one bird -> 2 'an animal' boxes). Merge same-label boxes whose
    containment (inter/min-area) >= thr, keeping the highest-score one. Containment >
    IoU here because fragments differ in extent. scored: [(label, locus, score)].
    Returns [(label, locus, score)] (score kept for confidence-band study)."""
    by_label: dict = {}
    for d in scored:
        by_label.setdefault(d[0], []).append(d)
    out = []
    for group in by_label.values():
        group.sort(key=lambda d: d[2], reverse=True)
        kept: list = []
        for d in group:
            if all(_containment(d[1].bbox, k[1].bbox) < overlap_thr for k in kept):
                kept.append(d)
        out.extend((d[0], d[1], d[2]) for d in kept)
    return out


def build_transformers_gdino(model_name: str = "IDEA-Research/grounding-dino-base",
                             query: str = DEFAULT_QUERY,
                             box_threshold: float = 0.25,
                             text_threshold: float = 0.20,
                             overlap_thr: float = 0.6,
                             device: Optional[str] = None) -> DetectFn:
    """Lazily build a GDINO detect_fn (torch/transformers loaded here only).

    Returns a callable image(PIL) -> [(label, Locus[normalized bbox])]. Run on the
    same GPU as B-Free at deploy (set device='cuda')."""
    import torch
    from transformers import AutoProcessor, GroundingDinoForObjectDetection

    proc = AutoProcessor.from_pretrained(model_name)
    model = GroundingDinoForObjectDetection.from_pretrained(model_name).eval()
    if device:
        model = model.to(device)

    def detect(image):
        W, H = image.size
        inp = proc(images=image, text=query, return_tensors="pt")
        if device:
            inp = {k: v.to(device) for k, v in inp.items()}
        with torch.no_grad():
            out = model(**inp)
        try:
            res = proc.post_process_grounded_object_detection(
                out, inp["input_ids"], threshold=box_threshold,
                text_threshold=text_threshold, target_sizes=[(H, W)])[0]
        except TypeError:  # older transformers
            res = proc.post_process_grounded_object_detection(
                out, inp["input_ids"], box_threshold=box_threshold,
                text_threshold=text_threshold, target_sizes=[(H, W)])[0]
        labels = res.get("text_labels") or res.get("labels") or [""] * len(res["boxes"])
        scores = res["scores"].tolist() if "scores" in res else [1.0] * len(res["boxes"])
        scored = []
        for lbl, box, sc in zip(labels, res["boxes"].tolist(), scores):
            x0, y0, x1, y1 = box
            scored.append((str(lbl), Locus(type="bbox",
                           bbox=(x0 / W, y0 / H, x1 / W, y1 / H),
                           image_size=(W, H), normalized=True), float(sc)))
        if overlap_thr < 1.0:
            return nms_per_label(scored, overlap_thr)
        return scored   # [(label, locus, score)]

    return detect
