"""LTE (locate-then-examine) tests: CropVoteGrounder OR-vote + GDinoLocator."""
from __future__ import annotations

from core.interfaces import Locus
from neuro_symbolic import CropVoteGrounder, GDinoLocator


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


# constant chat_fn (order-independent -> thread-safe; chat_seq's shared counter is not)
def _const(resp):
    return lambda image, system, user: resp


def test_parallel_matches_sequential():
    # the per-image passes are independent, so max_workers>1 must yield the SAME
    # OR-vote as the sequential path — only wall-time differs.
    seq = CropVoteGrounder(_const(FIRE), "S", "P", k=3, holistic=True, max_workers=1)
    par = CropVoteGrounder(_const(FIRE), "S", "P", k=3, holistic=True, max_workers=8)
    cs, cp = seq.ground(FakeImage(), loci=None), par.ground(FakeImage(), loci=None)
    assert len(cs) == len(cp) == 1
    assert (cs[0].slot, cs[0].vote_count, cs[0].n_samples) == \
           (cp[0].slot, cp[0].vote_count, cp[0].n_samples) == ("merged_or_fused", 3, 3)


def test_parallel_holistic_plus_crops():
    loc = Locus(type="bbox", bbox=(0.1, 0.1, 0.5, 0.5))
    par = CropVoteGrounder(_const(FIRE), "S", "P", k=2, holistic=True, max_workers=4)
    claims = par.ground(FakeImage(), loci=[loc])
    # same pass-set as sequential: 2 holistic + 2 crop = 4
    assert claims[0].n_samples == 4 and claims[0].vote_count == 4
