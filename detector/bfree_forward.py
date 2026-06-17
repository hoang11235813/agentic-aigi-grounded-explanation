"""B-Free forward_fn for the deploy driver — turnkey GPU (or CPU) version.

`scripts/run_batch.py --bfree-module detector.bfree_forward:forward_fn` imports the
`forward_fn(image) -> (logit, embedding[3840])` this module exposes. It is the only
piece that needs the B-Free model weights + repo code (both large, NOT committed).

Setup (one-time, partner / GPU box) — see README "Deploy":
  1. Clone B-Free code:   git clone https://github.com/grip-unina/B-Free
  2. Download weights:    BFREE_dino2reg4 (config.yaml + model_epoch_best.pth)
  3. Point env vars:
       BFREE_CODE = /path/to/B-Free/code       (has networks/, utils/)
       BFREE_DIR  = /path/to/BFREE_dino2reg4    (has config.yaml + weights file)
       BFREE_DEVICE = cuda | cpu                (optional; default: cuda if available)

Contract (must match the bank that calibrator.json + retrieval_bank.npz were built
on): jpgNAT condition — JPEG q90, NATIVE resolution, NO resize. logit = scalar
B-Free score (higher = more fake); emb = 5-crop pooled feature fed to the head.
"""
from __future__ import annotations

import io
import os
import sys
import threading
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

_MODEL = None
_TF = None
_DEVICE = None
_FEAT: dict = {}
# the head pre-hook writes into the shared _FEAT dict, so concurrent forwards (e.g.
# run_batch --workers) would race. Serialize model-load + forward+read under one lock;
# the GPU forward is ~0.1-0.5s so this is not the bottleneck (grounding API is), and
# grounding runs OUTSIDE this lock -> still overlaps across worker threads.
_LOCK = threading.Lock()


def _torch():
    import torch
    return torch


def _resolve_paths() -> tuple[Path, Path]:
    code = os.environ.get("BFREE_CODE")
    wdir = os.environ.get("BFREE_DIR")
    if not code or not wdir:
        raise RuntimeError(
            "Set BFREE_CODE (B-Free/code dir) and BFREE_DIR (dir with config.yaml + "
            "weights). See detector/bfree_forward.py docstring / README Deploy.")
    code, wdir = Path(code), Path(wdir)
    if not (code / "networks").is_dir():
        raise RuntimeError(f"BFREE_CODE has no networks/: {code}")
    if not (wdir / "config.yaml").is_file():
        raise RuntimeError(f"BFREE_DIR has no config.yaml: {wdir}")
    return code, wdir


def _head_linear(model):
    torch = _torch()
    lin = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    heads = [(n, m) for n, m in lin if m.out_features <= 2]
    return (heads or lin)[-1]


def _load() -> None:
    global _MODEL, _TF, _DEVICE
    if _MODEL is not None:
        return
    torch = _torch()
    # double-checked under lock so concurrent first-calls don't load twice
    with _LOCK:
        if _MODEL is not None:
            return
        _load_locked(torch)


def _load_locked(torch) -> None:
    global _MODEL, _TF, _DEVICE
    code, wdir = _resolve_paths()
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    from networks import get_network, load_weights          # noqa: E402
    from torchvision.transforms import Compose               # noqa: E402
    from utils.normalization import get_list_norm            # noqa: E402

    _DEVICE = os.environ.get("BFREE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    with open(wdir / "config.yaml") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    weights = wdir / cfg["weights_file"]
    model = load_weights(get_network(cfg["arch"]), str(weights)).to(_DEVICE).eval()
    _, head = _head_linear(model)
    head.register_forward_pre_hook(
        lambda mod, inp: _FEAT.__setitem__("f", inp[0].detach()))
    _MODEL = model
    _TF = Compose(get_list_norm(cfg["norm_type"]))


def _equalize(img: Image.Image) -> Image.Image:
    """jpgNAT: JPEG q90, native resolution, no resize (matches calibrator + bank)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def forward_fn(image: Image.Image):
    """image -> (float logit, np.ndarray[3840] float32). Higher logit = more fake."""
    torch = _torch()
    _load()
    x = _TF(_equalize(image).convert("RGB")).unsqueeze(0)  # CPU transform (no lock)
    # forward + shared-hook read are atomic per call (the _FEAT hook is global)
    with _LOCK:
        xx = x.to(_DEVICE)
        with torch.no_grad():
            out = _MODEL(xx)
        logit = float(out.reshape(-1)[0].item())
        emb = _FEAT["f"].squeeze(0).float().cpu().numpy().ravel().astype(np.float32)
    return logit, emb
