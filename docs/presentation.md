---
marp: true
theme: default
paginate: true
backgroundColor: "#1a1a2e"
color: "#eaeaea"
style: |
  section {
    font-family: 'Segoe UI', sans-serif;
    padding: 40px 60px;
  }
  h1 { color: #4fc3f7; font-size: 1.8em; }
  h2 { color: #81d4fa; font-size: 1.4em; border-bottom: 2px solid #4fc3f7; padding-bottom: 8px; }
  h3 { color: #b3e5fc; }
  code { background: #0d1b2a; padding: 2px 6px; border-radius: 4px; color: #80cbc4; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85em; }
  th { background: #0d47a1; color: white; padding: 8px; }
  td { padding: 6px 8px; border-bottom: 1px solid #333; }
  .columns { display: grid; grid-template-columns: 1fr 1fr; gap: 30px; }
  blockquote { border-left: 4px solid #4fc3f7; padding-left: 16px; color: #b0bec5; }
---

# Hệ thống Multi-Agent phát hiện ảnh AI-Generated

**Xây dựng hệ thống Multi-Agent tích hợp VLM và cơ chế Multimodal Reasoning**
cho bài toán phát hiện và giải thích nội dung AI-Generated trong hình ảnh

---

*Draft — pending professor confirmation*

---

## Vấn đề

Ảnh AI-generated ngày càng khó phân biệt bằng mắt thường.

**Các approach hiện tại có hạn chế:**
- **Single classifier** → cho score, không giải thích được *tại sao*
- **Single VLM** (Gemini/GPT-4V) → giải thích nhưng dễ hallucinate, không traceable
- **Fine-tuned MLLM** (AIGI-Holmes, ForenX) → cần training data lớn, không generalizable

**Thesis hướng đến:**
> Phát hiện *và* tạo ra giải thích có cơ sở — mỗi kết luận đều trace được về computed evidence cụ thể.

---

## Câu hỏi nghiên cứu

**MRQ:** Một hệ thống Multi-Agent visual-only kết hợp các detector chuyên biệt với VLM có thể phát hiện và tạo ra giải thích có cơ sở cho nội dung AI-generated hay không?

| SRQ | Câu hỏi |
|-----|---------|
| SRQ1 | Visual evidence nào đóng góp nhiều nhất? |
| SRQ2 | Confidence-weighted aggregation tốt hơn single detector? |
| SRQ3 | VLM explanation ít hallucinate hơn VLM-only? |
| SRQ4 | Full system vs baselines (single, VLM-only, ensemble)? |

---

## Tổng quan kiến trúc

```
Input Image (photorealistic)
        │
        ▼
┌─────────────────────────┐
│    Adaptive Router      │  ← VLM Round 1: classify image type
│  face / scene / general │    → điều chỉnh weights cho agents
└────────────┬────────────┘
             │
    ┌────────┴────────┐
    │   4 Agents      │  ← chạy độc lập, mỗi agent 1 loại evidence
    └────────┬────────┘
             │
    ┌────────▼────────┐
    │   Orchestrator  │  ← confidence-weighted aggregation
    └────────┬────────┘
             │
    ┌────────▼────────┐
    │  VLM Reasoning  │  ← Round 2: image + evidence → verdict + explanation
    └────────┬────────┘
             │
         Output: verdict + grounded explanation
```

---

## Luồng dữ liệu chi tiết

**Bước 1 — Adaptive Router:**
VLM nhận ảnh → classify → `face-centric` / `scene` / `general`
→ set weights cho orchestrator

**Bước 2 — 4 Agents (độc lập):**
Mỗi agent nhận ảnh, trả về `score [0,1]` + evidence metrics

**Bước 3 — Orchestrator:**
```
weight_i = |score_i - 0.5| × 2
final_score = Σ(weight_i × score_i) / Σ(weight_i)
```
→ `final_score`, `verdict`, `conflicting_evidence`, `system_reliable`

**Bước 4 — VLM Reasoning:**
Nhận ảnh + structured evidence → tạo verdict + grounded explanation

---

## Agent 1: Frequency Agent

**Ý tưởng:** Ảnh AI thường có pattern lặp lại ẩn trong tần số — mắt thường không thấy nhưng FFT phát hiện được.

**Lý thuyết:**
- GAN (transposed conv stride=2) → checkerboard → FFT peaks tại Nyquist
- Diffusion (attention patch 16px) → grid pattern → harmonic peaks

**Pipeline:**
`grayscale → 2D FFT → fftshift → radial average → peak detection (2×median threshold)`

**Output — ý nghĩa từng giá trị:**

| Giá trị | Ý nghĩa |
|---------|---------|
| `score` | Mức độ nghi ngờ (0 = bình thường, 1 = rất nghi) |
| `peaks_detected` | Có tìm thấy đỉnh tần số bất thường không? |
| `peak_count` | Bao nhiêu đỉnh bất thường (càng nhiều càng nghi) |
| `azimuthal_variance` | Năng lượng tần số phân bố đều hay lệch hướng? |

> Paper: Durall et al., CVPR 2020

⚠️ *Limitation: JPEG compression artifacts có thể gây false positive*

---

## Agent 2: Noise Agent

**Ý tưởng:** Ảnh chụp thật có nhiễu ngẫu nhiên từ cảm biến — ảnh AI thì không, generator gần như deterministic.

**Lý thuyết:**
- Camera thật: spatially-varied noise (shot noise, dark current)
- AI image: generator output gần deterministic → noise đồng đều, nhỏ

**Pipeline:**
`grayscale → Laplacian filter → noise residual → patch variance analysis`

**Score formula:**
```
attenuation = 1 + log1p(noise_variance × 1e5)
score = uniformity × 2.0 / attenuation
```
*Attenuation suppresses false positive khi noise tự nhiên lớn*

**Output — ý nghĩa từng giá trị:**

| Giá trị | Ý nghĩa |
|---------|---------|
| `score` | Mức độ nghi ngờ (0 = bình thường, 1 = rất nghi) |
| `noise_variance` | Lượng nhiễu tổng thể — ảnh thật thường nhiều hơn |
| `residual_uniformity` | Nhiễu có đều bất thường không? (đều quá = nghi AI) |

> Paper: Fridrich & Kodovský, IEEE TIFS 2012

---

## Agent 3: CLIP Agent

**Ý tưởng:** Chia ảnh thành 16 ô nhỏ — ảnh AI đôi khi có vùng "lạc lõng" không hợp với nội dung chung (bàn tay 6 ngón, text vô nghĩa, background bất hợp lý).

**Lý thuyết:**
- CLIP encode ảnh thành 512-dim embedding trong shared space
- Ảnh AI đôi khi có patches không consistent với global context

**Pipeline:**
`resize 224×224 → batch encode (global + 16 patches) → cosine similarity → outlier detection`

**Score formula:**
```
score = outlier_ratio × 2.0 + patch_variance × 50.0
```

**Output — ý nghĩa từng giá trị:**

| Giá trị | Ý nghĩa |
|---------|---------|
| `score` | Mức độ nghi ngờ (0 = bình thường, 1 = rất nghi) |
| `mean_similarity` | Mức liên kết trung bình — thấp = ảnh kém coherent |
| `patch_variance` | Độ chênh lệch giữa các ô — cao = có vùng bất thường |
| `outlier_ratio` | Tỷ lệ ô "lạc lõng" so với nội dung chung |

> Paper: Radford et al., ICML 2021

⚠️ *Limitation: Yếu với AI portrait chất lượng cao (style-consistent)*

---

## Agent 4: Detector Agent

**Ý tưởng:** Dùng model đã train sẵn — học trực tiếp từ hàng nghìn cặp ảnh thật/AI, không cần giải thích lý thuyết cụ thể.

**Lý thuyết:**
- Pretrained ViT fine-tuned trên real/AI image pairs
- Learned features generalize across generator types (Wang et al. 2020)

**Pipeline:**
`image → ViT encoder → binary classification → probability score`

**Model:** `umm-maybe/AI-image-detector`
*(cited as "off-the-shelf pretrained detector" — training-free constraint)*

**Output — ý nghĩa từng giá trị:**

| Giá trị | Ý nghĩa |
|---------|---------|
| `score` | Xác suất là ảnh AI (0 = thật, 1 = AI) |
| `confidence` | Mức độ chắc chắn (0 = không chắc, 1 = rất chắc) |
| `label` | Kết luận: "ai-generated" hoặc "real" |

> Paper: Wang et al., CVPR 2020

---

## Orchestrator

**Vấn đề với simple average:**
Agent uncertain (score=0.5) có weight bằng agent confident (score=0.95) → noise nhiều

**Confidence-weighted aggregation:**

| Agent | Score | Weight = \|score−0.5\|×2 | Contribution |
|-------|-------|--------------------------|-------------|
| Frequency | 0.90 | 0.80 | high |
| Noise | 0.50 | 0.00 | ignored |
| CLIP | 0.65 | 0.30 | medium |
| Detector | 0.85 | 0.70 | high |

`final_score = (0.80×0.90 + 0×0.50 + 0.30×0.65 + 0.70×0.85) / (0.80+0+0.30+0.70)`

**Edge cases:**
- Tất cả uncertain → naive average + `system_reliable = False`
- Agents conflict → `conflicting_evidence = True` → VLM reason thêm

**Output — ý nghĩa từng giá trị:**

| Giá trị | Ý nghĩa |
|---------|---------|
| `final_score` | Điểm tổng hợp cuối cùng (0 = thật, 1 = AI) |
| `verdict` | Kết luận sơ bộ: "ai-generated" / "real" / "uncertain" |
| `system_reliable` | Hệ thống có đủ tự tin để kết luận không? |
| `conflicting_evidence` | Các agents có mâu thuẫn nhau không? |

---

## VLM Reasoning

**Input:**
```python
{
  "image": <PIL Image>,
  "final_score": 0.82,
  "agent_scores": {
    "frequency": {"score": 0.90, "peaks_detected": True, "peak_count": 12},
    "noise":     {"score": 0.50, "residual_uniformity": 0.51},
    "clip":      {"score": 0.65, "outlier_ratio": 0.25},
    "detector":  {"score": 0.85, "label": "ai-generated"}
  },
  "conflicting_evidence": False
}
```

**Output:**
- `verdict`: ai-generated / real / uncertain
- `explanation`: grounded trong evidence ("Frequency agent detected 12 peaks consistent with GAN upsampling artifacts...")

---

## Tại sao thiết kế như vậy?

<div class="columns">
<div>

**Multi-agent thay vì single VLM:**
- Mỗi agent có lý thuyết riêng → traceable
- Ablation study rõ ràng
- VLM không hallucinate khi có evidence cụ thể

**4 agents, không hơn:**
- Cover 4 loại signal độc lập
- Thêm = marginal gain + phức tạp
- Candidates loại: EXIF (out of scope), color stats (weak)

</div>
<div>

**VLM chạy 2 lần:**
- Round 1 (nhẹ): classify image type
- Round 2 (nặng): reason trên evidence
- Tách để router không bias explanation

**Tất cả agents luôn chạy:**
- Router chỉ adjust weight, không skip
- Bỏ agent = mất evidence type = explanation không đầy đủ

</div>
</div>

---

## Scope & Limitations

**Trong scope:**
- Photorealistic AI-generated images (GAN + Diffusion)
- Fully generated (không detect AI-edited/inpainting)

**Limitations đã biết:**
- Frequency agent: JPEG compression → false positive
  - Mitigation: JPEG quality pre-filter (pending implementation)
- CLIP agent: yếu với AI portrait chất lượng cao
- Router misclassification propagates → không có error recovery
- Explanation faithfulness: rule-based check + human eval (20-30 samples) → statistical power hạn chế

**Future work:** DIRE, full SRM, DCT-based frequency, CLIP attention rollout, local VLM

---

## Evaluation Plan

| Baseline | So sánh |
|----------|---------|
| Single best agent | SRQ1, SRQ2 |
| VLM-only (Gemini Flash direct) | SRQ3 |
| Ensemble (no VLM) | SRQ4 |
| Full system | Primary |

**Metrics:** AUC-ROC, Accuracy, F1 (detection) + Faithfulness score (explanation)

**Dataset:** GenImage (primary) + ForenSynths (cross-dataset generalization)

**Target:** AUC ≥ 0.70, multi-agent > single agent

---

## Tóm tắt

- **4 agents** phát hiện qua 4 loại evidence độc lập
- **Orchestrator** aggregate bằng confidence-weighted formula
- **VLM** reason trên structured evidence → explanation grounded
- **Training-free** — không fine-tune, off-the-shelf models
- **Visual-only** — không dùng EXIF hay internet

> Mục tiêu: *competitive accuracy + transparent, grounded explanation*

---

*Draft — pending professor confirmation*
*Questions: verdict threshold, conflict detection, routing weights, VLM output schema*
