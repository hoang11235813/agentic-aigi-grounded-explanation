"""Perception channel — VLM scene read that feeds LOCI to grounding and FLAGS to
the escalation trigger. It does NOT verdict; it routes attention.

Per the pivot, Perception is intentionally lean: it provides scene description,
boolean flags (has_text/has_hands/...), and candidate loci. Counting fields are
deliberately omitted (VLM count = prototype-retrieval, not measurement).

Adapter pattern: ReplayPerceiver (stored JSON by stem) + LivePerceiver (chat_fn).
"""
from __future__ import annotations

from typing import Callable, Optional

from core.interfaces import (
    Locus,
    PerceptionFlags,
    PerceptionOutput,
    SceneInfo,
)

_FLAG_KEYS = ("has_faces", "has_hands", "has_text", "has_shadows",
              "has_reflections", "has_skin_closeup")


def _scene(d: dict) -> SceneInfo:
    return SceneInfo(
        description=str(d.get("description", "")),
        objects=list(d.get("objects", [])),
        people_count=int(d.get("people_count", 0) or 0),
        setting=str(d.get("setting", "")),
        lighting=str(d.get("lighting", "")),
        time_of_day=str(d.get("time_of_day", "")),
    )


def _flags(d: dict) -> PerceptionFlags:
    return PerceptionFlags(**{k: bool(d.get(k, False)) for k in _FLAG_KEYS})


def _loci(d: dict) -> list[Locus]:
    out = []
    for L in d.get("loci", []) or []:
        if isinstance(L, dict) and L.get("bbox"):
            b = L["bbox"]
            out.append(Locus(type="bbox", bbox=tuple(b),
                             image_size=tuple(L.get("image_size", (0, 0))),
                             normalized=bool(L.get("normalized", True))))
    return out


def build_perception(d: dict) -> PerceptionOutput:
    """Map a (partial) perception JSON dict to the frozen PerceptionOutput.

    Loci are attached to scene.objects-level evidence is left empty; the pipeline
    consumes flags + loci, so missing fields default safely."""
    scene = _scene(d.get("scene", d))
    flags = _flags(d.get("flags", d))
    loci = _loci(d)
    return PerceptionOutput(
        scene=scene, flags=flags, hypotheses=[], concepts_to_verify=[], evidence=[]
    ), loci


class ReplayPerceiver:
    def __init__(self, store: dict):
        self.store = store

    def perceive(self, stem: str):
        return build_perception(self.store.get(stem, {}))


class HolisticPerceiver:
    """Live no-locator perceiver: returns empty loci so grounding runs on the FULL
    image (holistic). Use when no GDINO/perception locator is wired. Takes an image
    and ignores it — unlike ReplayPerceiver it does NOT key a store (a PIL image is
    unhashable, so ReplayPerceiver({}) would crash on live image input)."""

    def perceive(self, _image):
        return build_perception({})


class LivePerceiver:
    def __init__(self, chat_fn: Callable[..., str], system: str, prompt: str,
                 parse_fn: Optional[Callable[[str], dict]] = None):
        self.chat_fn = chat_fn
        self.system = system
        self.prompt = prompt
        self.parse_fn = parse_fn or _default_parse

    def perceive(self, image):
        raw = self.chat_fn(image, self.system, self.prompt)
        return build_perception(self.parse_fn(raw))


def _default_parse(raw: str) -> dict:
    import json
    import re
    s = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(s)
    except Exception:
        return {}
