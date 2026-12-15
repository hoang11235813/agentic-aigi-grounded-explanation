# Agentic AIGI — Training-Free Detection with Evidence-Grounded Explanation

Training-free pipeline: **B-Free** (off-the-shelf, frozen) drives the verdict; a
**symbolic Critic** governs; the VLM **grounding channel** (whole-image examine in the
reported run; locate-then-examine crops are experimental) produces a *faithful* explanation. The contribution is the explanation layer and its
governance — not the detector.

> **Research code** for our undergraduate thesis (HCMUS, 2026). It is organised for
> reproducing the thesis results, not as a packaged product: the main pipeline is in
> `core/` and the channel folders below; evaluation code is in `eval/` and `scripts/`.

```
Input ─┬─ B-Free ─┬─ Calibrator A (cal_p, ref-class)
       │          └─ Retriever  B (purity, tightness, exemplars)
       └─ Examine whole image (235B, sampled K=3, OR-vote) ─ claims + vote_count
          [optional, experimental: Locate (GDINO) → examine crops]
   {A, B, grounding} ─ Critic (verdict + regime + explanation) ─┬─ [escalation: needs crop path; never fired in 50k run]
                                                                └─ Explainer ─ report
```

## Modules (live)
| dir | role |
|---|---|
| `core/` | `interfaces.py` (contract), `pipeline.py` (orchestration), `vlm_client.py` |
| `detector/` | `bfree.py` (logit+emb), `calibration.py` (A), `retrieval.py` (B) + artifacts |
| `grounding/` | `grounding.py` (examine: K samples + OR-vote), `locate.py` (GDINO locate — experimental; disable with `--no-gdino`) |
| `critic/` | `critic.py` (symbolic governor), `escalation.py` |
| `perception/`, `explainer/` | scene/flags (optional), faithful report |

Every channel has a **replay** backend (runs offline) and a **live** backend (API/GPU).

> **Status of the crop path:** the locate-then-examine crop branch (GDINO → crop → vote,
> adapted from LTE, 2025) is **experimental**. It was tried only on small image batches with
> little to no improvement, and was **off** (`--no-gdino`) for the reported 50,000-image
> evaluation, which examined the whole image only.
>
> **Escalation** (`critic/escalation.py`: re-ground a zoomed region to upgrade GLOBAL-THIN →
> LOCALIZED, never changing the verdict) only fires when a region is available. With the crop
> path off there are no regions, so escalation **never fired** in the 50,000-image evaluation.

## Evaluation code
| path | what it backs |
|---|---|
| `scripts/run_batch.py` | the 50,000-image run (resumable; `--exclude-bank` keeps it disjoint from the 2k reference) |
| `scripts/run_eval.py`, `eval/` | faithfulness report: calibration (ECE), false alarms on real images, canary check |
| `scripts/postproc/build_refill_list.py`, `finalize_refill.py` | replacing evaluation images that overlapped the reference bank |
| `scripts/kaggle_holmes_infer.py`, `scripts/postproc/*holmes*` | head-to-head with AIGI-Holmes (sample manifest, inference, hand-grade viewers) |
| `scripts/postproc/judge_*.py`, `kappa_sensitivity.py` | LLM-judge vs hand grades (Cohen's κ, cutoff sweep) |
| `results/holmes_compare/*.csv` | sample manifest, model outputs, hand grades, judge scores |

## Run tests with Docker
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
See **`docs/RUNNING.md`** for run modes, wiring and evaluation details.

> Secrets (`OPENROUTER_API_KEY`, etc.) are never committed — pass via env at runtime.

## Authors
Undergraduate thesis, University of Science, VNU-HCM (HCMUS), 2026 — advisor: Dr. Ngô Minh Mẫn.
*Hệ agentic training-free cho phát hiện ảnh do AI tạo sinh với giải thích neo vào bằng chứng*
(A Training-Free Agentic System for AI-Generated Image Detection with Evidence-Grounded Explanations).

- **Hoàng Thái Hoàng** ([@hoang11235813](https://github.com/hoang11235813)) — implemented the pipeline and evaluation code.
- **Hồng Đức Hoàng** ([@Hoang2603](https://github.com/Hoang2603)) — led model/method exploration (including identifying the B-Free detector).

We shared the initial research and ran the 50,000-image evaluation together; the automated
`results:` checkpoint commits from that run appear under @Hoang2603.
