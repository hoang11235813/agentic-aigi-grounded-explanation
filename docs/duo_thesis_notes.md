# Duo Thesis — Scope & Differences from Solo

> Current codebase = **solo thesis baseline**.
> This file documents what a duo thesis would change/add on top of the solo version.
> Load this file at the start of a duo thesis session.

---

## Constraint Changes

| | Solo | Duo |
|--|------|-----|
| Training | Training-free (no fine-tuning) | Can fine-tune agents |
| Compute | Colab Free + Kaggle | Larger GPU budget acceptable |
| Accuracy target | AUC ≥ 0.70 | Higher target possible |
| Scope | Same (photorealistic, fully generated) | Same |

---

## Agent Upgrades (Duo)

### Frequency Agent → DCT-based
- Replace FFT with DCT analysis (less JPEG false positive)
- Reference: standard JPEG forensics literature
- Why not solo: requires calibration dataset + training for threshold

### Noise Agent → Full SRM 30 filters
- Replace Laplacian (SRM-lite) with full SRM 30-filter bank
- Reference: Fridrich & Kodovský TIFS 2012 (full version)
- Why not solo: 30 filters → need learned combination weights

### CLIP Agent → SemAnti-style fine-tuning
- Fine-tune CLIP ViT with LoRA + patch shuffle (suppress semantic bias)
- Reference: SemAnti arXiv 2511.19126 — SOTA on GenImage (95.34% Midjourney)
- Why not solo: requires LoRA training (2×RTX4090 in paper, but lighter config possible)
- Implementation: freeze deep semantic layers, fine-tune shallow artifact-sensitive layers only

### Detector Agent → DIRE
- Replace `umm-maybe/AI-image-detector` with DIRE (Diffusion Reconstruction Error)
- Reference: Wang et al. CVPR 2023
- Why not solo: needs diffusion model + DDIM inversion per image (~heavy GPU)

---

## New Components (Duo)

### JPEG Pre-filter
- Detect JPEG quality from quantization table
- Downweight Frequency + Noise agents if quality < 85
- Formula: `avg = sum(quant_table[0]) / 64`; `quality = (200-avg)/2` if avg≤100, else `5000/avg`
- Partially mitigates the systematic JPEG/PNG bias in GenImage

### Local VLM
- Replace Gemini Flash with LLaVA (offline, private)
- Why not solo: heavier inference, needs setup

---

## Known Issues to Fix (from Solo Testing)

### Noise Agent — JPEG/PNG format bias (discovered during solo testing)
- GenImage: all real images are JPEG, all AI images are PNG
- JPEG compression smooths natural noise → real images score high on noise agent
- Fix options: JPEG pre-filter, or evaluate on PNG-only subset, or re-encode real to PNG

### Frequency Agent — JPEG false positive
- DCT 8×8 block artifacts from JPEG mimic periodic peaks
- Fix: switch to DCT-based analysis (see Frequency Agent upgrade above)

### Noise Agent — formula calibration
- Solo version: pct=50 edge filter + no attenuation (updated from original broken formula)
- Solo limitation: Midjourney images score low (0.123) — similar to real (0.251)
- Duo fix: SemAnti-style approach or full SRM

---

## Dataset

Same as solo: GenImage (primary) + ForenSynths (cross-dataset generalization).

For duo: consider also evaluating on DGM4 or FakeBench for broader coverage.

---

## Related Papers to Read for Duo

- SemAnti (2025): https://arxiv.org/abs/2511.19126 — CLIP fine-tuning approach
- UGAD (2024): https://arxiv.org/abs/2409.07913 — FFT + trained classifier (AUC 0.957)
- DIRE (CVPR 2023): diffusion reconstruction error detector
- AIFo (2025): https://arxiv.org/abs/2511.00181 — closest multi-agent system (uses EXIF+internet)

---

## Solo Baseline Files

All current code is the solo baseline:
- `agents/` — 4 agents (training-free)
- `core/` — orchestrator (pending), VLM reasoning (pending)
- `docs/knowledge_decisions_log.md` — all design decisions for solo
- `docs/presentation.md` — Marp slides for solo architecture
- `papers_links.txt` — all references including duo-relevant papers
