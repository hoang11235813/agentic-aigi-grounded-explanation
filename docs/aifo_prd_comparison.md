# PRD: AIFo Architecture (Comparison Reference)

**Status:** Reference Only (not implemented in thesis)
**Source:** arXiv 2511.00181, submitted Oct 2025, revised Apr 2026
**Purpose:** Comparison baseline — document AIFo's design choices vs. thesis approach

---

## Overview

AIFo là training-free multi-agent framework cho AI-generated image detection. Framework formulate bài toán như "forensic investigation" — dùng nhiều nguồn evidence (EXIF, reverse search, classifiers, VLM) và resolve conflict qua debate mechanism giữa các LLM agents.

**Claim:** 97.05% accuracy trên 6,000 images (controlled + real-world), outperforms GPT-4o standalone (94.83%).

---

## Problem AIFo Giải Quyết

Single VLM/classifier không đủ robust vì:
1. Single VLM dễ hallucinate, không traceable
2. Single classifier không generalize sang unseen generators
3. Conflicting evidence (EXIF nói real, visual nói AI) cần mechanism để resolve

AIFo giải quyết bằng cách dùng nhiều nguồn evidence độc lập + debate để reach consensus.

---

## Pipeline (Step-by-Step)

```
Input Image
    ↓
[Stage 1] Evidence Gatherer
    ├── Reverse Image Search (Google Cloud Vision + web scraping)
    ├── EXIF Metadata Extraction (ExifTool, ~40 fields)
    ├── Classifier Ensemble (5 HuggingFace models, weighted voting)
    └── VLM Analysis (GPT-4o — lighting, texture, anatomy anomalies)
    ↓
Evidence Set E = {⟨type_k, signal_k, output_k⟩}
    where signal_k ∈ {AI, Real, Unknown}
    ↓
[Stage 2] Reasoning Agent (GPT-4o)
    ├── Assess sufficiency: đủ evidence để conclude?
    ├── Assess consistency: các sources có consistent không?
    └── [If confident] → Final Verdict + Explanation
    ↓ [If ambiguous]
[Stage 3] Debate Module
    ├── Pro Agent: argue ảnh là AI-generated
    ├── Con Agent: argue ảnh là Real
    ├── n rounds (n=3-5), each agent reads opponent's prior args
    └── Judge Agent: terminate khi convergence + synthesize verdict
    ↓
Final Output: D ∈ {AI, Real} + Rationale R
```

---

## Components Chi Tiết

### 1. Evidence Gatherer

**Role:** Thu thập evidence từ 4 nguồn, normalize thành unified schema.

**Tools:**
| Tool | Approach | Coverage | Reliability |
|------|----------|----------|-------------|
| Reverse Image Search | Google Cloud Vision API + web automation | ~15% | ~80% |
| EXIF Metadata | ExifTool (~40 fields: camera, lens, GPS, timestamp) | ~15% | ~80% |
| Classifier Ensemble | 5 HuggingFace models, equal-weight voting | ~100% | ~65% |
| VLM Analysis | GPT-4o: lighting/texture/anatomy/context | ~95% | ~70% |

**Output schema:**
```
e_k = ⟨type_k, signal_k, output_k⟩
  type_k: "reverse_search" | "metadata" | "classifier" | "vlm"
  signal_k: "AI" | "Real" | "Unknown"
  output_k: tool-specific structured data
```

**Note:** Metadata + Reverse Search có reliability cao nhất (~80%) nhưng coverage thấp (~15%) — chỉ có signal khi ảnh có EXIF thật hoặc xuất hiện online.

### 2. Reasoning Agent

**Role:** LLM (GPT-4o) đọc toàn bộ evidence set, quyết định có đủ để conclude không.

**Mechanism:** Không dùng formula/threshold — pure LLM qualitative reasoning.

**Prompt goal:** "Critically evaluate each evidence source and its reliability. Output: boolean verdict + detailed analysis."

**Output:**
- Confident case → `{verdict: AI|Real, explanation: str}`
- Ambiguous case → triggers Debate Module

### 3. Debate Module

**Role:** Resolve conflicting/insufficient evidence qua structured debate.

**Structure:**
- **Pro Agent:** instantiated với hypothesis "image is AI-generated"
- **Con Agent:** instantiated với hypothesis "image is Real"
- **Judge Agent:** monitor convergence, terminate khi:
  - Một bên rõ ràng dominates
  - Cả hai có unreconciled compelling evidence
  - Discussion lặp lại (diminishing returns)

**Debate format:** Mỗi round → đọc opponent's args → re-examine evidence qua assigned lens → bullet-point response.

**Judge synthesis:** full debate history H + raw evidence E → final verdict + explanation.

### 4. Memory-Augmented Module (Optional)

**Role:** Retrieve similar historical cases để improve reasoning.

**Implementation:**
- Knowledge base: 600 images (300 real + 300 AI) với CLIP-ViT-B/32 embeddings
- Retrieve top-k=1 most similar historical case
- Include retrieved case (evidence + decision + reflection) as context cho Reasoning Agent
- Agent không bắt buộc follow past decision, chỉ use as reference

**Performance:** Tested separately, 40% error recovery rate trên 50 misclassified samples.

**Not included in main benchmark** (label leakage risk).

---

## Evaluation Setup

**Dataset:** 6,000 images total
- 3,000 "in-the-lab": Flickr30k + ImageNet + DIV2K (real) vs GenImage + FakeBench (AI)
- 3,000 "in-the-wild": Flickr + Wikimedia + Holopix50k (real) vs Lexica + NightCafe + Civitai (AI)
- Balanced: 1,500 real + 1,500 AI per setting

**Generators covered:** BigGAN, GLIDE, VQDM, ADM, Midjourney, Stable Diffusion (multiple versions), ProGAN, StyleGAN, CogView2, DALL·E 2/3, 20+ community fine-tunes

**Metrics:** Accuracy, Precision, Recall, F1

**Robustness tests:** Gaussian blur (r=2), Gaussian noise (σ²=2), sharpening (factor=2.0)

**Adversarial tests:**
- Reverse search manipulation (counterfactual GPT-4o-generated results)
- Metadata forgery (EXIF swapping)
- Performance drop: -8.7% (reverse search attack), -10.3% (metadata forgery)

---

## Technical Stack

- **Framework:** LangGraph (stateful multi-agent workflows)
- **LLM backbone:** GPT-4o (all agents — Evidence Gatherer VLM, Reasoning, Debate, Judge)
- **Temperature:** 0, seed: 42
- **Cost:** ~5,230 tokens/image, ~40.08s/image (~7.5× slower than direct GPT-4o)
- **External tools:** Google Cloud Vision API, ExifTool, HuggingFace classifiers

---

## Thesis vs AIFo: Key Differences

| Dimension | AIFo | Thesis |
|-----------|------|--------|
| Evidence sources | EXIF + reverse search + classifiers + VLM | Visual-only: frequency + noise + CLIP + detector |
| Constraint | Training-free | Training-free |
| Architecture | LLM-orchestrated debate | Confidence-weighted aggregation formula |
| Aggregation | Qualitative LLM reasoning | `weight = \|score - 0.5\| × 2`, numeric formula |
| Conflict resolution | Multi-agent debate (Pro/Con/Judge) | Flag `system_reliable=False`, VLM sees flag |
| Explainability | LLM-generated narrative | Grounded evidence → VLM explains traceable evidence |
| Routing | None (always run all tools) | Adaptive Router (format-based agent selection) |
| LLM backend | GPT-4o (proprietary, cost-heavy) | Gemini Flash (cheaper) |
| Cost/image | ~40s, ~5,230 tokens | TBD (target: <10s) |
| Accuracy | 97.05% | Target: AUC ≥ 0.70 |
| Attack surface | EXIF forgery, reverse search poison | Visual perturbation only |
| Scope | In-the-wild (with internet access) | Photorealistic, no external data needed |
| Internet dependency | Required (reverse search) | None |
| Explanation verifiability | Hard — LLM can rationalize any evidence | Easier — computed scores are ground-truth |

---

## Design Choices Thesis Deliberately Does NOT Adopt

1. **EXIF metadata:** Không available cho ảnh synthetic từ generator (không có camera metadata). Thesis scope = detect from visual signal only.

2. **Reverse image search:** Requires internet + ảnh phải đã xuất hiện online. Coverage chỉ ~15%, không reliable cho synthetic images mới.

3. **LLM debate mechanism:** Adds ~40s/image cost và requires GPT-4o (proprietary). Thesis prefer deterministic aggregation formula → reproducible, cheaper, auditable.

4. **GPT-4o backbone:** Thesis dùng Gemini Flash để reduce cost trên Colab/Kaggle compute budget.

5. **Memory module:** Risk label leakage trong eval. Thesis không implement để keep evaluation clean.

---

## What Thesis Adopts from AIFo's Concept

- Training-free principle ✅
- Multi-agent collaboration ✅
- Structured evidence → VLM reasoning ✅ (grounding principle giống nhau)
- Multi-source coverage (different signal types) ✅
- Final explainability ✅

**Core differentiator thesis claims:** Visual-only approach với traceable, numeric evidence → explanation ít hallucinate hơn vì VLM ground trên computed scores, không phải LLM-generated rationale.

---

## Limitations AIFo Admits

- 8.7% accuracy drop under reverse search manipulation
- 10.3% accuracy drop under metadata forgery
- Cannot handle images with no EXIF and no online presence well
- ~7.5× more expensive than direct VLM baseline
- Dependent on GPT-4o availability and API cost
