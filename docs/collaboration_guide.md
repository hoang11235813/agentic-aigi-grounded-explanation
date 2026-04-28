# Collaboration Guide — Cách Làm Việc Với Claude

> File này mô tả cách Claude tiếp cận thesis để người còn lại có thể làm việc nhất quán.
> Load file này cùng với `duo_thesis_notes.md` khi bắt đầu session mới.

---

## 1. Nguyên Tắc Ra Quyết Định

### Thứ tự ưu tiên tham chiếu
1. **Paper trước** — bất kỳ quyết định kỹ thuật nào (formula, threshold, architecture) đều phải có paper backing
2. **Professor confirmation** — những gì chưa chốt với thầy thì implement draft + note "pending confirmation"
3. **Empirical test** — sau khi có paper backing, chạy thử trên sample ảnh từ GenImage/DRAGON để verify signal đúng hướng

### Không làm gì khi chưa có paper
Nếu không tìm được paper backing cho một approach → note là "heuristic, cần justify thêm" thay vì implement tự do.

---

## 2. Cách Mở Session Mới

**Files cần load đầu session:**
```
docs/knowledge_decisions_log.md   — tất cả decisions đã chốt
docs/duo_thesis_notes.md          — scope + differences từ solo
papers_links.txt                  — tất cả references
```

**Cách hỏi hiệu quả:**
- Hỏi cụ thể, hẹp — "noise agent score formula hoạt động ntn" tốt hơn "explain noise agent"
- Nếu muốn thảo luận → bắt đầu bằng context ngắn ("đang xem xét X vì Y")
- Nếu muốn implement → nói rõ constraint ("solo nên training-free" / "duo có thể fine-tune")

---

## 3. Workflow Implement Agent

```
1. Đọc PRD tương ứng (docs/prds/<agent>.md)
2. Tìm paper backing cho formula/approach
3. Implement minimal version
4. Test trên 1 AI image + 1 real image từ nebula/GenImage-arrow
5. Debug nếu score không đúng hướng (AI > real)
6. Note limitations rõ ràng
```

**Test nhanh:**
```bash
source .venv/bin/activate
python test_on_genimage.py  # stream 1 AI + 1 real từ HuggingFace
```

**Dataset stream (không cần download):**
```python
from datasets import load_dataset
ds = load_dataset("nebula/GenImage-arrow", split="train", streaming=True)
# AI images: '/ai/' in sample['image_path']
# Real images: '/nature/' in sample['image_path']
```

---

## 4. Cấu Trúc Project

```
agents/          — 4 agents (solo baseline, training-free)
core/            — orchestrator + VLM (pending)
docs/
  knowledge_decisions_log.md  — source of truth cho decisions
  duo_thesis_notes.md         — scope duo thesis
  collaboration_guide.md      — file này
  presentation.md             — Marp slides (solo architecture)
  prds/                       — spec từng agent
  future_heavy.md             — ideas nặng hơn (DIRE, full SRM...)
papers_links.txt              — tất cả references + notes
test_on_genimage.py           — quick test script
```

---

## 5. Điều Đã Biết — Không Hỏi Lại

### Format bias trong GenImage
- Real images = JPEG, AI images = PNG → frequency + noise agents bị bias
- **Fix cho duo:** re-encode hoặc JPEG normalization trong preprocessing
- Reference: đã test empirically, documented trong knowledge_decisions_log

### Noise agent calibration (solo)
- Formula gốc broken (uniformity = 0 cho mọi ảnh phức tạp)
- Fix hiện tại: pct=50 edge filter + no attenuation
- Vẫn còn yếu với Midjourney (score 0.123, gần bằng real 0.251)
- **Fix duo:** SemAnti-style CLIP hoặc full SRM 30 filters

### Frequency agent JPEG false positive
- DCT 8×8 artifacts từ JPEG mimics FFT peaks → false positive trên ảnh thật JPEG
- **Fix duo:** switch sang DCT-based analysis

### Agents không training-free trong paper
- UGAD (frequency): train ResNet trên 430K images
- SemAnti (CLIP): LoRA fine-tune với 2×RTX4090
- Cả hai đều NOT training-free → thesis solo không thể match accuracy của họ, đó là by design

---

## 6. Decisions Chưa Chốt (Cần Hỏi Thầy)

*(Xem đầy đủ trong knowledge_decisions_log.md)*

- Dataset: GenImage vs AI-GenBench vs DRAGON cho duo
- VLM: Gemini Flash API vs LLaVA local
- Orchestrator: threshold cho conflicting_evidence
- Evaluation metric: accuracy per-generator vs overall AUC

---

## 7. Cách Tìm Papers

**Thứ tự ưu tiên:**
1. `gh search code` + `gh search repos` (GitHub)
2. Context7 MCP cho library docs
3. Exa web search cho papers
4. arxiv.org trực tiếp

**Khi tìm paper cho một agent:**
```
Query: "<technique> AI generated image detection paper"
       "<technique> synthetic image forensics"
Verify: paper có training-free version không? Nếu không → note là future work
```

---

## 8. Cách Viết Log Quyết Định

Khi chốt một decision mới, add vào `knowledge_decisions_log.md` theo format:

```markdown
### [Tên quyết định]
**Quyết định:** ...
**Lý do:** ...
**Paper backing:** ...
**Pending:** (nếu chưa chốt với thầy)
```

Không để decision nằm chỉ trong chat — luôn persist vào file.

---

## 9. Khi Bị Stuck

| Tình huống | Hành động |
|-----------|-----------|
| Score AI < Real | Debug intermediate values (uniformity, attenuation, noise_variance) |
| Agent luôn = 0 | Check formula với từng bước, in raw values trước khi scale |
| Không biết dùng paper nào | Search Exa + verify paper có use case giống không |
| Chưa chốt với thầy | Implement draft + comment "# PENDING PROFESSOR CONFIRMATION" |
| Muốn thêm feature | Hỏi "có cần không?" trước khi implement |
