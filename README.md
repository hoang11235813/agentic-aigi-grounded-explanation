# Agentic AIGI — Training-Free Detection with Evidence-Grounded Explanation

Training-free pipeline: **B-Free** (off-the-shelf, frozen) drives the verdict; a
**symbolic Critic** governs; the VLM **grounding channel (locate-then-examine)**
produces a *faithful* explanation. The contribution is the explanation layer and its
governance — not the detector.

```
Input ─┬─ B-Free ─┬─ Calibrator A (cal_p, ref-class)
       │          └─ Retriever  B (purity, tightness, exemplars)
       └─ Locate (GDINO / Perception) ─ Examine (CropVote LTE, 235B) ─ claims + vote_count
   {A, B, grounding} ─ Critic (verdict + regime + explanation) ─┬─ escalation
                                                                └─ Explainer ─ report
```

## Modules (live)
| dir | role |
|---|---|
| `core/` | `interfaces.py` (contract), `pipeline.py` (orchestration), `vlm_client.py` |
| `detector/` | `bfree.py` (logit+emb), `calibration.py` (A), `retrieval.py` (B) + artifacts |
| `grounding/` | `grounding.py` (LTE examine, crop+vote), `locate.py` (GDINO locate) |
| `critic/` | `critic.py` (symbolic governor), `escalation.py` |
| `perception/`, `explainer/` | scene/flags (optional), faithful report |

Every channel has a **replay** backend (runs offline) and a **live** backend (API/GPU).

## Run with Docker (rented GPU)
```bash
docker build -t aigi .
docker run --gpus all -e OPENROUTER_API_KEY=$KEY \
  -v hf_cache:/root/.cache/huggingface aigi          # default: pytest
```

## Run locally
```bash
pip install -r requirements.txt
PYTHONPATH=. pytest -q core critic detector grounding perception explainer
```

## What you must provide (the only GPU piece not in repo)
`LiveBFree` needs a `forward_fn(image) -> (logit, embedding[3840])` — the DINOv2
bias-free B-Free forward. A **turnkey wrapper is committed**: `detector/bfree_forward.py`.
You only supply the model (large, not committed):

```bash
git clone https://github.com/grip-unina/B-Free            # repo code
# download BFREE_dino2reg4 weights (config.yaml + model_epoch_best.pth)
export BFREE_CODE=/path/to/B-Free/code                     # has networks/, utils/
export BFREE_DIR=/path/to/BFREE_dino2reg4                  # has config.yaml + weights
export BFREE_DEVICE=cuda                                   # optional (default: cuda if avail)

python scripts/run_batch.py --img-dir <dir> --no-gdino \
       --bfree-module detector.bfree_forward:forward_fn --out verdicts.csv
```

GDINO loads automatically via `transformers` (drop `--no-gdino` to enable locate).
See **`docs/DEPLOY.md`** for full deploy modes, wiring, cost, and monitoring.

> Secrets (`OPENROUTER_API_KEY`, etc.) are never committed — pass via env at runtime.
