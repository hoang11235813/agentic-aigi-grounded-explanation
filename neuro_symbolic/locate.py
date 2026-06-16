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
DetectFn = Callable[[object], list]  # image -> list[(label:str, Locus)]


def _flags_from_labels(labels: list[str]) -> PerceptionFlags:
    joined = " ".join(labels).lower()
    return PerceptionFlags(
        has_faces=("face" in joined or "person" in joined),
        has_hands=("hand" in joined),
        has_text=("text" in joined),
        has_shadows=False, has_reflections=False, has_skin_closeup=False,
    )


class GDinoLocator:
    """Drop-in perceiver: .perceive(image) -> (PerceptionOutput, loci)."""

    def __init__(self, detect_fn: DetectFn):
        self.detect_fn = detect_fn

    def perceive(self, image):
        dets = self.detect_fn(image)
        labels = [str(lbl) for lbl, _ in dets]
        loci = [loc for _, loc in dets]
        po = PerceptionOutput(
            scene=SceneInfo(description="", objects=labels, people_count=0,
                            setting="", lighting="", time_of_day=""),
            flags=_flags_from_labels(labels),
            hypotheses=[], concepts_to_verify=[], evidence=[],
        )
        return po, loci


def build_transformers_gdino(model_name: str = "IDEA-Research/grounding-dino-base",
                             query: str = DEFAULT_QUERY,
                             box_threshold: float = 0.25,
                             text_threshold: float = 0.20,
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
        dets = []
        for lbl, box in zip(labels, res["boxes"].tolist()):
            x0, y0, x1, y1 = box
            dets.append((str(lbl), Locus(type="bbox",
                         bbox=(x0 / W, y0 / H, x1 / W, y1 / H),
                         image_size=(W, H), normalized=True)))
        return dets

    return detect
