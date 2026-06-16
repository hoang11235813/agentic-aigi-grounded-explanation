"""B-Free adapter tests — precomputed replay + live wrapper."""
from __future__ import annotations

import numpy as np
import pytest

from detector.bfree import BFreeBackend, LiveBFree, PrecomputedBFree


def make_store():
    emb = np.arange(2 * 3840, dtype=np.float32).reshape(2, 3840)
    return PrecomputedBFree(
        logits={"a": 1.5, "b": -2.0},
        emb=emb,
        stem_idx={"a": 0, "b": 1},
    )


def test_precomputed_infer_returns_logit_and_emb():
    s = make_store()
    logit, emb = s.infer("a")
    assert logit == 1.5 and emb.shape == (3840,) and emb.dtype == np.float32


def test_precomputed_returns_copy_not_view():
    s = make_store()
    _, emb = s.infer("a")
    emb[0] = -999.0
    _, emb2 = s.infer("a")
    assert emb2[0] != -999.0


def test_precomputed_has_and_missing_raises():
    s = make_store()
    assert s.has("a") and not s.has("zzz")
    with pytest.raises(KeyError):
        s.infer("zzz")


def test_out_of_range_index_rejected():
    with pytest.raises(ValueError):
        PrecomputedBFree(logits={"a": 1.0}, emb=np.zeros((3, 3840), np.float32),
                         stem_idx={"a": 5})  # index 5 >= 3 rows


def test_duplicate_stems_allowed_more_rows_than_keys():
    # 3 emb rows, 2 unique stems (dup collapsed to last) -> valid
    s = PrecomputedBFree(logits={"a": 1.0, "b": 2.0},
                         emb=np.zeros((3, 3840), np.float32),
                         stem_idx={"a": 0, "b": 2})
    assert s.infer("b")[1].shape == (3840,)


def test_live_wraps_forward_fn_and_flattens():
    def fwd(_img):
        return 0.7, np.zeros((1, 3840), np.float32)
    bf = LiveBFree(fwd)
    logit, emb = bf.infer(object())
    assert logit == 0.7 and emb.shape == (3840,)


def test_both_satisfy_protocol():
    assert isinstance(make_store(), BFreeBackend)
    assert isinstance(LiveBFree(lambda x: (0.0, np.zeros(3840))), BFreeBackend)


def test_load_real_artifacts_if_present():
    try:
        s = PrecomputedBFree.load()
    except FileNotFoundError:
        pytest.skip("B-Free artifacts not present")
    logit, emb = next(iter(((s.infer(k)) for k in list(s.stem_idx)[:1])))
    assert emb.shape == (3840,)
