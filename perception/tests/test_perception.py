"""Perception channel tests — dict->PerceptionOutput mapping + adapters."""
from __future__ import annotations

from core.interfaces import PerceptionOutput
from perception import (
    HolisticPerceiver,
    LivePerceiver,
    ReplayPerceiver,
    build_perception,
)


def test_build_defaults_safe_on_empty():
    po, loci = build_perception({})
    assert isinstance(po, PerceptionOutput)
    assert po.flags.has_text is False and loci == []
    assert po.scene.people_count == 0


def test_build_flags_and_loci():
    d = {
        "flags": {"has_text": True, "has_hands": True},
        "loci": [{"bbox": [0.1, 0.2, 0.3, 0.4], "normalized": True}],
        "scene": {"description": "a market", "people_count": 3},
    }
    po, loci = build_perception(d)
    assert po.flags.has_text and po.flags.has_hands
    assert po.scene.people_count == 3
    assert len(loci) == 1 and loci[0].type == "bbox"


def test_loci_without_bbox_ignored():
    _, loci = build_perception({"loci": [{"note": "no box"}]})
    assert loci == []


def test_replay_perceiver():
    store = {"img1": {"flags": {"has_text": True}}}
    po, loci = ReplayPerceiver(store).perceive("img1")
    assert po.flags.has_text is True


def test_replay_missing_stem_safe():
    po, loci = ReplayPerceiver({}).perceive("nope")
    assert po.flags.has_text is False


def test_holistic_perceiver_accepts_unhashable_image():
    """run_batch holistic path: must take a live (unhashable) image w/o crashing
    and return empty loci -> grounding runs full-image."""
    class FakeImage:  # unhashable, like PIL.Image
        __hash__ = None

    po, loci = HolisticPerceiver().perceive(FakeImage())
    assert isinstance(po, PerceptionOutput)
    assert loci == [] and po.flags.has_text is False


def test_live_perceiver_parses_chat_json():
    def chat(image, system, user):
        return '{"flags": {"has_hands": true}, "scene": {"description": "x"}}'
    po, loci = LivePerceiver(chat, "SYS", "P").perceive(object())
    assert po.flags.has_hands and po.scene.description == "x"
