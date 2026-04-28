# RL Decision Log

## Architecture Decision: 2-nhánh vs 3-nhánh

Diagram gốc có 3 nhánh song song: Code agent (RL) | Detection agents | Neuro-symbolic.

**Nhánh giữa (Detection agents) bị overlap:**
- FFT spectral analysis → đã có `frequency_agent` (RL)
- Noise pattern detector → đã có `noise_agent` (RL)
- CLIP embedding distance → unique, nhưng cần thêm model
- CNN artifact classifier → unique, nhưng cần thêm model + data

**Decision**: Bỏ nhánh giữa, giữ 2 nhánh:
```
Code agent (RL)  +  Neuro-symbolic
        ↓               ↓
         Orchestrator
```
- Đơn giản hơn, dễ defend hơn trong thesis
- 2 nhánh cover đủ: statistical features (RL) + logical constraints (neuro-symbolic)
- Nếu sau này có resource: thêm CLIP vào neuro-symbolic branch thay vì tách nhánh riêng

**Neuro-symbolic role** (nhánh phải trong diagram):
- Hard logical constraints không cần train: shadow consistency, anatomy rules (5 ngón tay), physics validation, spatial logic
- Complement Code agent: Code agent học statistical patterns từ data, Neuro-symbolic check logical rules cố định
- Implementation hướng đi: DSL-based program synthesis (model chọn primitives, symbolic executor chạy)

---

## Tại sao dùng RL

Mục tiêu là để model **tự cải thiện code** qua feedback từ execution, thay vì chỉ dùng prompting 1 lần.

- **Prompting baseline** (Step 2): VLM mô tả feature → Coder gen code → chạy 1 lần, không có cơ chế cải thiện
- **RL (Step 3)**: Coder gen nhiều candidates → execute trên val set → accuracy = reward signal → update model weights theo hướng tăng reward

Điểm khác biệt so với chỉ chat với model để gen code:
- Chat chỉ cải thiện prompt, không thay đổi model weights
- RL thay đổi weights → model "học" được rằng code nào cho accuracy cao hơn
- Feedback loop: code → execute → reward → gradient → model weights → code tốt hơn

Phù hợp với thesis **Multi-Agent**: VLM agent (vision description) + Code agent (RL fine-tuning) — mỗi agent có vai trò riêng, kết quả của VLM agent là input cho Code agent.

---

## Run: 2026-04-23

### Dataset
- **AI sources**: `stable_diffusion`, `glide`
- **Real sources**: `imagenet`, `coco`
- **Size**: 200 train / 200 val / 200 test per source
- **Why**: 2 AI + 2 Real thay vì 1 nguồn để tăng diversity, tránh overfit vào 1 generator

### Code Generation
- **Model**: Qwen2.5-Coder-7B
- **Constraint**: Full `compute(img)` body — bỏ skeleton 1-expression fill
- **Why**: Skeleton quá hẹp, RL không có search space → tất cả delta=0 ở run trước. Full body cho model tự viết multi-line logic
- **Fixed**: `fit()` và `analyze()` vẫn cố định; chỉ `compute()` là generated

### GRPO Config
- `NUM_EPISODES=100`, `GROUP_SIZE=4`, `MAX_NEW_TOKENS=128`
- **Reward**: execution accuracy trên val set
- **OOM fix**: backward immediately per completion (thay vì stack 4 graphs rồi backward), `del logits` sau khi tính log_probs, `torch.cuda.empty_cache()` sau generate phase

### Memory Management
- Qwen2-VL-7B unload sau Step 1, trước khi load Coder
- **Why**: T4 không đủ VRAM chạy đồng thời 2 model 7B

---

## Results: Step 2 vs Step 3

| Agent | Step2 test | Step3 test | Delta |
|---|---|---|---|
| frequency_agent | 0.5767 | 0.5850 | +0.0083 |
| texture_agent | 0.5667 | 0.4917 | -0.0750 |
| gradient_agent | 0.4983 | 0.4983 | 0.0000 |
| color_agent | 0.6017 | 0.6017 | 0.0000 |
| noise_agent | 0.6033 | 0.6033 | 0.0000 |
| structure_agent | 0.5533 | **0.6850** | **+0.1317** |
| Ensemble | 0.6150 | 0.6017 | -0.0133 |

---

## Findings

### structure_agent (+0.1317) — RL tìm được feature mới
- Step 2: DCT center frequency → mean absolute value
- Step 3: **DCT asymmetry** = `mean(|DCT[H//2:] - DCT[:H//2]|) / mean_DCT`
- **Insight**: AI images có DCT pattern đối xứng hơn ảnh thật do cơ chế upsampling/attention trong generator → asymmetry thấp hơn → feature có giá trị phân biệt

### texture_agent (-0.0750) — Code gen bug
- Model dùng entropy formula nhưng không normalize patches về probability distribution
- `patches` có giá trị 0–255, dùng trực tiếp trong `p * log2(p + eps)` → vô nghĩa
- Không phải RL fault, là code quality issue của 7B model

### frequency_agent (+0.0083)
- Step 2: FFT magnitude spectrum → mean (log scale)
- Step 3: DCT energy / count (bỏ DC component) → nhỉnh hơn chút

### gradient / color / noise (0.0)
- Code không thay đổi đủ để tạo ra sự khác biệt
- Reward signal quá sparse cho những agents này

---

## Gemini Cross-Review (2026-04-24)

Review độc lập bởi Gemini để tránh bias từ Claude (người viết code).

### Điểm 1 — Skip condition: FIXED
- Bug: `if rewards.std() < 1e-8 or 0.0 in all_rewards: continue`
- Vấn đề: skip khi có reward=0 → model không bao giờ học tránh code lỗi (phải có negative advantage)
- Fix: chỉ skip khi `rewards.std() < 1e-8` (tất cả completions giống hệt nhau)

### Điểm 2+3 — KL Divergence & Old Policy: NOT FIXED (documented)
- Đúng là thiếu KL penalty → technically là REINFORCE với group baseline, không phải full GRPO
- Đây là simplification chủ động: thêm KL cần ref_model riêng → tốn thêm VRAM trên T4
- Write-up phải ghi rõ: "simplified GRPO without KL penalty (REINFORCE with group baseline)"

### Điểm 5 — EOS masking: NOT FIXED (minor)
- Giữ EOS đầu tiên trong loss giúp model học stopping criteria tốt hơn
- Nice-to-have, để sau nếu cần improve

---

## Workflow Decision: PR trước, notebook sau

Nên tạo branch + PR draft ngay từ đầu, commit notebook từng cell khi phát triển, dùng `/ultrareview <PR#>` tại các checkpoint quan trọng (sau khi viết GRPO logic, sau OOM fix...).

Thay vì code xong mới review → có thể catch bug sớm hơn. Ví dụ: texture entropy bug (dùng giá trị 0-255 như probability) có thể phát hiện trước khi chạy Kaggle nếu review sớm hơn.

---

## Conclusion
RL hoạt động — `structure_agent` tìm được feature tốt hơn rõ rệt (+13%). Ensemble giảm nhẹ do `texture_agent` bị bug. Với model lớn hơn (32B), code quality cao hơn → ít lỗi logic hơn, nhiều agents có thể improve.

**Best single agent**: structure_agent test=0.685  
**Best ensemble**: Step 2 = 0.615
