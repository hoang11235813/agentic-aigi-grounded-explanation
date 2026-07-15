"""LTE (locate-then-examine) tests: CropVoteGrounder OR-vote + GDinoLocator."""
from __future__ import annotations

from core.interfaces import Locus
from grounding import CropVoteGrounder, GDinoLocator
from grounding.locate import nms_per_label


class FakeImage:
    def __init__(self, size=(100, 100)):
        self.size = size
    def crop(self, box):
        return FakeImage((box[2] - box[0], box[3] - box[1]))


def chat_seq(*responses):
    """chat_fn that returns the queued responses in order, cycling."""
    state = {"i": 0}
    def chat(image, system, user):
        r = responses[state["i"] % len(responses)]
        state["i"] += 1
        return r
    return chat


FIRE = '{"merged_or_fused": [{"parts":"hand and cup","region":"lower-left"}]}'
EMPTY = '{"merged_or_fused": []}'


def test_vote_count_unanimous_high():
    g = CropVoteGrounder(chat_seq(FIRE), "S", "P", k=3, holistic=True)
    claims = g.ground(FakeImage(), loci=None)
    assert len(claims) == 1
    c = claims[0]
    assert c.vote_count == 3 and c.n_samples == 3 and c.confidence == "high"


def test_vote_count_minority_low():
    # 1 fire out of 3 -> low confidence (swing = noise)
    g = CropVoteGrounder(chat_seq(FIRE, EMPTY, EMPTY), "S", "P", k=3, holistic=True)
    claims = g.ground(FakeImage(), loci=None)
    assert claims[0].vote_count == 1 and claims[0].confidence == "low"


def test_holistic_plus_crops_increase_samples():
    loc = Locus(type="bbox", bbox=(0.1, 0.1, 0.5, 0.5))
    g = CropVoteGrounder(chat_seq(FIRE), "S", "P", k=2, holistic=True)
    claims = g.ground(FakeImage(), loci=[loc])
    # 2 holistic + 2 crop = 4 samples
    assert claims[0].n_samples == 4 and claims[0].vote_count == 4


def test_all_empty_no_claims():
    g = CropVoteGrounder(chat_seq(EMPTY), "S", "P", k=3)
    assert g.ground(FakeImage(), loci=None) == []


def test_gdino_locator_builds_flags_and_loci():
    def detect(image):
        return [("a hand", Locus("bbox", bbox=(0.2, 0.3, 0.4, 0.5))),
                ("text", Locus("bbox", bbox=(0.0, 0.0, 0.2, 0.1)))]
    po, loci = GDinoLocator(detect).perceive(FakeImage())
    assert po.flags.has_hands and po.flags.has_text
    assert len(loci) == 2 and "a hand" in po.scene.objects


def test_gdino_locator_empty_detection():
    po, loci = GDinoLocator(lambda img: []).perceive(FakeImage())
    assert loci == [] and not po.flags.has_text


def test_nms_per_label_keeps_score():
    # two overlapping "hand" boxes (containment ~1) -> dedup keeps the higher score,
    # and the kept tuple retains its score (label, locus, score).
    big = Locus("bbox", bbox=(0.0, 0.0, 0.5, 0.5))
    small = Locus("bbox", bbox=(0.1, 0.1, 0.3, 0.3))  # inside big
    out = nms_per_label([("a hand", big, 0.7), ("a hand", small, 0.9)], overlap_thr=0.6)
    assert len(out) == 1
    assert out[0][0] == "a hand" and out[0][2] == 0.9 and len(out[0]) == 3


def test_gdino_locator_surfaces_score_per_box():
    def detect(image):
        return [("a hand", Locus("bbox", bbox=(0.2, 0.3, 0.4, 0.5)), 0.81),
                ("text", Locus("bbox", bbox=(0.0, 0.0, 0.2, 0.1)), 0.42)]
    loc = GDinoLocator(detect)
    po, loci = loc.perceive(FakeImage())
    assert len(loci) == 2                       # locus list unchanged
    assert loc.last_dets == [("a hand", 0.81, (0.2, 0.3, 0.4, 0.5)),
                             ("text", 0.42, (0.0, 0.0, 0.2, 0.1))]


def test_gdino_locator_score_optional_backward_compat():
    # 2-tuple detect_fn (no score) still works; score logged as None.
    def detect(image):
        return [("a hand", Locus("bbox", bbox=(0.2, 0.3, 0.4, 0.5)))]
    loc = GDinoLocator(detect)
    _, loci = loc.perceive(FakeImage())
    assert len(loci) == 1 and loc.last_dets == [("a hand", None, (0.2, 0.3, 0.4, 0.5))]
