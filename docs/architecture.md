# Chương 3 — Kiến trúc hệ thống (skeleton)

> Tài liệu khung cho Chương 3 (Phương pháp / Kiến trúc đề xuất). Văn bản tiếng Việt,
> thuật ngữ + tên module để tiếng Anh. Mỗi mục có nội dung lõi (đúng theo code đã
> commit) + marker `[BỔ SUNG: …]` cho hình/số/prose cần viết thêm.
> Tham chiếu code: `core/`, `detector/`, `neuro_symbolic/`, `critic/`, `explainer/`,
> `perception/`, `eval/`. Sơ đồ: `docs/architecture.drawio`. Triển khai: `docs/DEPLOY.md`,
> `docs/vastai_deploy_guide.md`.

---

## 3.1 Tổng quan & triết lý thiết kế

**Bài toán.** Phát hiện ảnh do AI sinh (AIGI) **kèm giải thích trung thực (faithful)** —
không chỉ trả nhãn fake/real mà phải nêu bằng chứng *đúng với cái mô hình thực sự
dựa vào*, kiểm chứng được.

**Hai trục tách biệt (luận điểm trung tâm):**
- **Detection** đã được giải quyết bởi **B-Free** (off-the-shelf, CVPR'25) → KHÔNG phải
  đóng góp của luận văn.
- **Explanation trung thực** mới là **đóng góp**. Detection ⟂ explanation: hệ tách phần
  *quyết định* (B-Free + calibration) khỏi phần *giải thích* (retrieval + grounding),
  và một **symbolic governor** (Critic) điều phối để giữ tính trung thực.

**"Training-free" nghĩa chính xác là gì** (tránh over-claim): mọi mạng neural đều
**frozen / off-the-shelf** (B-Free, GDINO, VLM grounding) — không fine-tune, không
gradient. Hệ *có* dùng một **tập 2K ảnh có nhãn** để (i) fit calibrator isotonic,
(ii) dựng k-NN bank, (iii) đặt ngưỡng Critic — đây là **hiệu chỉnh post-hoc, không
huấn luyện**. ⇒ "training-free" ≠ "zero-shot không nhãn".

**Faithfulness-first.** Nguyên tắc xuyên suốt: **thà abstain còn hơn bịa**. Hệ ưu tiên
precision của bằng chứng/verdict hơn coverage; chỗ tín hiệu yếu → abstain có kiểm soát.

[BỔ SUNG: 1 đoạn nối Chương 2 → 3: vì sao các SOTA (Ji et al. multi-prompt, LTE/TRACE)
chưa giải bài faithfulness — dẫn vào thiết kế này.]

---

## 3.2 Tổng quan pipeline

```
            ┌─ Calibrator A  (cal_p, reference-class)
Image → B-Free ─┤
            └─ Retriever  B  (purity, tightness, exemplars)
   │
   └────────────── Perception/GDINO  locate ─→ Grounding LTE (examine, crop+vote)
                                                     │
        {A, B, grounding}  ──→  Critic (symbolic governor: verdict + regime + explanation)
                                     └─ escalation: fake ∧ GLOBAL-THIN ∧ region → re-ground → upgrade
                                     │
                                  Explainer  → báo cáo (EN, faithful)
```

[BỔ SUNG: chèn hình từ `docs/architecture.drawio` (export PNG/SVG) làm Figure 3.1.]

**Bản đồ tính toán (cho phần triển khai):** B-Free + GDINO chạy GPU (nhẹ, ViT-B);
grounding 235B qua **API** (không nhét vừa GPU đơn); Calibrator/Retriever/Critic/
Explainer chạy CPU (numpy/pure-python).

**⭐ Locate là component PLUGGABLE — cấu hình mặc định = holistic.** Bước locate có 3
lựa chọn cắm vào: GDINO / perception-VLM (32B) / **none = holistic** (grounding examine
TOÀN ảnh, không crop). **Cấu hình triển khai + đánh giá mặc định = holistic** (đã
validate: dry-run 100 + deploy-scale). Locate (GDINO/32B) = **enrichment optional** cho
localization defect nhỏ, đánh giá RIÊNG dưới dạng ablation (§3.7, Ch4-locate) — KHÔNG
nằm trong số faithfulness chính. Phần dưới mô tả LTE đầy đủ như thiết kế; số headline ở
Ch4 đo trên holistic.

---

## 3.3 Hợp đồng dữ liệu chung — `core/interfaces.py`

Mọi agent giao tiếp qua các `@dataclass(frozen=True)` (bất biến — tạo object mới, không
mutate). Đọc mục này trước khi xem từng thành phần.

- **`Evidence`**: `(source, claim, polarity ∈ {fake,real,neutral}, confidence, locus?)`.
  `confidence` dùng như likelihood proxy.
- **`PerceptionOutput`**: `(scene, flags, hypotheses, concepts_to_verify, evidence)`.
- **`GroundingClaim`**: `(slot, what, where, evidence, confidence ∈ {high,low}, locus?,
  vote_count, n_samples)` — `vote_count/n_samples` là tín hiệu OR-vote của LTE.
- **`CriticVerdict`**: `(verdict, regime, confidence, explanation, escalated, claims_used)`.

[BỔ SUNG: bảng liệt kê đầy đủ field + kiểu; nhấn mạnh tính bất biến như lựa chọn thiết kế.]

---

## 3.4 B-Free — xương sống phát hiện (frozen)

**Là gì.** Guillaro et al., *"A Bias-Free Training Paradigm for More General
AI-generated Image Detection"*, CVPR 2025. Backbone DINOv2 (ViT-B/14 + 4 register),
huấn luyện theo paradigm bias-free trên cặp ảnh SD-from-real. Dùng **off-the-shelf,
frozen**.

**Giao diện trong hệ.** `forward_fn(image) → (logit, embedding[3840])`:
- `logit`: điểm vô hướng (cao = giả hơn). Điều kiện **jpgNAT** (JPEG q90, độ phân giải
  gốc, không resize) — phải khớp điều kiện đã dựng bank.
- `embedding[3840]`: đặc trưng 5-crop pooled (CLS + 4 register × 768) đưa vào head =
  không gian k-NN của Kênh B.
- Code: `detector/bfree.py` (`LiveBFree`/`PrecomputedBFree`), wrapper turnkey
  `detector/bfree_forward.py`.

**Vai trò kép (quan trọng cho framing):** B-Free vừa là *backbone phát hiện*, vừa là
*động cơ của bài toán faithfulness* — vì nó là **black-box** (chỉ logit, heatmap
không trung thực), **giải được detection** và **robust hai phía** ⇒ chính vì vậy mới
cần một lớp **giải thích trung thực riêng** đặt lên trên.

**Giới hạn đã biết:** SD-trained ⇒ ảnh **autoregressive (Janus/LlamaGen/VAR)** là OOD
("AR dead-zone"); ảnh sạch ∧ in-family là góc chết.

[BỔ SUNG: số AUC/robustness của B-Free trên P3 + Chameleon (đã có ở pilot); 1 hình
phân bố logit real/fake.]

---

## 3.5 Kênh A — Calibration (`detector/calibration.py`)

**Mục tiêu.** Biến `logit` thô → xác suất hiệu chỉnh `cal_p` + một **con số
reference-class trung thực** để giải thích.

- **Isotonic regression** fit một lần trên 2K-bank (out-of-fold) → `cal_p`.
- **reference-class**: với một logit, lấy cửa sổ local quanh nó trong bank và báo
  "trong các ảnh benchmark cùng vùng điểm này, X% là fake" — câu giải thích neo vào
  *tần suất quan sát*, không phải niềm tin của model.
- Artifact: `detector/calibrator.json`.

[BỔ SUNG: ECE trên holdout (dry-run sơ bộ ECE ≈ 0.024, n=99); giải thích reference-class
LOCAL ≠ cumulative (đã sửa bug faithfulness).]

---

## 3.6 Kênh B — Retrieval / example-based (`detector/retrieval.py`)

**Mục tiêu.** Giải thích bằng *ví dụ*: "ảnh này nằm gần các ảnh fake/real nào trong
bank" → `purity` (tỉ lệ fake trong k láng giềng), `tightness` (độ chụm), `exemplars`.

- k-NN trong embedding B-Free (3840-d), leave-self-out khi eval chính bank.
- **Tính trung thực đã kiểm:** láng giềng được dẫn dắt bởi **artifact**, không phải
  content (content-twin test: gap lớn giữa same-label vs giống-content-ngược-nhãn).
- Artifact: `detector/retrieval_bank.npz`.

**⚠ A ⟂ B là SAI.** Cả A và B đều đọc từ **cùng substrate B-Free** ⇒ **không độc lập**;
style-confound có thể làm cả hai sai cùng hướng. Chỉ **grounding (VLM khác)** mới
orthogonal. Đây là lý do Critic không cộng dồn A,B như hai phiếu độc lập.

[BỔ SUNG: bảng purity fake vs real (leave-self-out); 1 hình exemplars.]

---

## 3.7 Grounding = LTE (locate-then-examine) — `neuro_symbolic/`

Kênh giải thích **không gian** (visible-defect), đặt cạnh A/B. Hai nửa:

- **Locate** (`neuro_symbolic/locate.py`) — **PLUGGABLE, mặc định = none**: GDINO
  (`GDinoLocator`) / perception-VLM (32B) / **none (holistic)** cấp các `loci` (vùng
  nghi: text/hand/face/structure). Mặc định triển khai+eval = **none** → chỉ pass holistic.
- **Examine** (`neuro_symbolic/grounding.py`, `CropVoteGrounder`): pass **holistic**
  (toàn ảnh) **luôn chạy**, + với mỗi locus (nếu có locate) → crop, hỏi VLM 235B **K lần**
  (mặc định K=3); **OR-vote** hợp nhất → mỗi slot có `vote_count` (3/3 = signal nhất
  quán; swing = nhiễu). `vote_count` đưa vào Critic làm **tín hiệu confidence**, KHÔNG
  phải union-verdict.

**⭐ Cấu hình mặc định = HOLISTIC (locate=none).** Examine chỉ chạy pass toàn-ảnh, không
crop — đã validate (dry-run 100, deploy). Bật locate (GDINO/32B) = **enrichment optional**
cho defect nhỏ, đo RIÊNG (ablation Ch4): GDINO over-detect crowd (person/object≈49% loci,
gate frontier ≤5 phủ 88%, NMS-containment −18%); cost crop ~6×; chưa validate live. Số
faithfulness headline ở Ch4 đo trên holistic; locate là nhánh v2.

**Scope = visible-defect, faithful-by-restraint.** Chỉ báo lỗi *nhìn thấy & trỏ được*;
slot trong phạm vi (`IN_SCOPE_SLOTS`: garbled_text, merged_or_fused, impossible_anatomy,
melted_or_smeared, …); slot rủi ro (`unsupported_or_floating`) bị **drop**.

**Model grounding:** `qwen3-vl-235b-a22b-instruct` (235B faithful vs A3B/32B over-fire
cao → bị loại; 235B đạt 0/60 over-fire GT-hard-real với criterion non-word cũ). Reasoning OFF.

**Garbled criterion = MALFORMED-GLYPH** (đổi từ "non-dictionary word"): chỉ fire khi
glyph méo (warped/melted/broken strokes), meaning irrelevant. Lý do: "non-word" over-fire
trên handle/signature/proper-noun/mirror real (ca deploy thật FLUX/0_real geohot → lật
real thành fake). Đánh đổi: mất recall clean-glyph-gibberish (faithfulness>recall). Số
0/60 ở trên là criterion CŨ; glyph-malform stricter, cần re-validate (xem 3.12).

[BỔ SUNG: criterion từng slot; ví dụ crop + vote; bảng re-validate glyph-malform.]

---

## 3.8 Critic — symbolic governor (`critic/critic.py`)

**Vai trò:** *governor*, không phải fusion. Nhận `{cal_p, purity/tightness, claims}` →
ra **`verdict ∈ {fake, real, abstain}`** + **`regime ∈ {LOCALIZED, GLOBAL-THIN,
CONFIDENT-REAL, ABSTAIN}`** + explanation.

**Cơ chế (rule + ngưỡng, KHÔNG weighted-sum/Bayesian):**
- `confident_real = cal_p ≤ τ_real ∧ purity ≤ real_knn` → CONFIDENT-REAL.
- **FIX-1 (override):** khi `confident_real`, **không tin grounding lone-fire** — B-Free
  chắc chắn real thì grounding kêu cũng không lật được verdict (chống over-fire kênh
  grounding lên ảnh real).
- fake khi `cal_p ≥ τ_fake`; có claim high-vote → LOCALIZED, không → GLOBAL-THIN.
- vùng xám / kênh mâu thuẫn / cụm lỏng → **ABSTAIN**.
- Lọc claim: `confidence == high ∧ vote_count ≥ min_votes`.

**Vì sao governor chứ không fusion:** A⊥B sai (3.6) ⇒ không cộng phiếu; thay vào đó là
**elimination + gate theo regime + override liên kênh** — đúng tinh thần "lý luận trên
predicate" mà vẫn lean (2 kênh độc lập: B-Free vs grounding).

**Escalation controller** (`critic/escalation.py`): nếu `fake ∧ GLOBAL-THIN ∧ có vùng
text` → re-ground vùng zoom → **nâng GLOBAL-THIN ↑ LOCALIZED**. Đây là **nâng cấp
explanation**, KHÔNG cứu verdict.

[BỔ SUNG: bảng các ngưỡng (τ_fake, τ_real, real_knn, tight, min_votes) + giá trị; sơ đồ
cây quyết định; ghi parity 100/100 vs pipeline đã validate.]

---

## 3.9 Explainer (`explainer/explainer.py`)

**Nguyên tắc Explainer ⊆ grounded-evidence:** chỉ verbalize cái Critic đã thiết lập,
template (không model phụ → không confabulate).

- **LOCALIZED (fake):** liệt kê claim spatial (`[slot] what @ where — evidence`) +
  câu A/B.
- **CONFIDENT-REAL / GLOBAL-THIN / ABSTAIN:** **không** claim spatial → giải thích bằng
  **A (reference-class) + B (exemplars)**, kèm caveat Bayes (prior 50/50).

⇒ Giải thích cho verdict **real** đến từ kênh A+B, **không** từ grounding (đúng thiết kế:
grounding chỉ cấp explanation ở regime localized).

[BỔ SUNG: 2–3 ví dụ report thật (1 LOCALIZED-fake, 1 CONFIDENT-REAL, 1 ABSTAIN).]

---

## 3.10 Faithfulness — đóng góp & cách đo (`eval/faithfulness.py`)

**Faithfulness ≠ accuracy.** Ba mặt đo:
1. **verdict-calibration** (ECE) — cần nhãn.
2. **real-side over-fire** (FREE) — mọi fire/verdict-fake trên ảnh THẬT = bịa ⇒
   "fabricate-on-reals ⟹ untrustworthy-everywhere"; chỉ cần nhãn-real.
3. **fake-side grounded-precision** — audit thủ công per-claim (queue trong eval).
Cộng: **Explainer ⊆ grounded-evidence** (đúng by-construction).

**Detection metrics = scaffold** (AUC/acc/F1/bal-acc) — chỉ để chứng minh tiền đề
"B-Free giải detection", KHÔNG bán như đóng góp.

[BỔ SUNG: bảng kết quả. Dry-run sơ bộ 100 P3 holdout (disjoint 2K-bank, qua API thật):
AUC 0.9996, system real→fake over-fire 0, ECE 0.024, abstain 4%, grounding-channel
over-fire 3/50. → cần chạy bộ eval chính thức + audit fake-side.]

---

## 3.11 Triển khai (deployment)

- **Bản đồ tính toán** (3.2): GPU(B-Free+GDINO) ‖ API(235B) ‖ CPU(A/B/Critic/Explainer).
- **API vs self-host:** 235B (~472GB BF16) không nhét vừa GPU đơn → API pay-per-token
  rẻ (~$0.001/ảnh, đo thật) ⇒ không cần self-host 166GB.
- Driver: `scripts/run_batch.py` (resume theo CSV); chi tiết môi trường Vast.ai trong
  `docs/vastai_deploy_guide.md`.

[BỔ SUNG: bảng chi phí + thời gian thật trên 100k; có thể đưa vào phần Thực nghiệm thay
vì Chương 3 tùy bố cục.]

---

## 3.12 Giới hạn đã đặc trưng hoá (characterized limitations)

Trình bày như **giới hạn có cơ chế** (không phải lỗi ngẫu nhiên) — củng cố tính trung
thực ("hệ biết chỗ nó không chắc").

- **Real-side over-fire của kênh grounding (3 mode, đều bị Critic override chặn):**
  (a) *melt-on-blur* (motion blur đọc nhầm thành melted_or_smeared); (b) *mirrored-text*
  (chữ thật bị lật → garbled, vd LlamaGen banner / Breitling); (c) *crumpled-warped text*
  (chữ trên túi/giấy nhăn). (a)(c) = quan sát-thật + over-verdict (để Critic xử); (b)
  prompt-fix đã thử thất bại + VLM confabulate → để Critic.
- **Tiêu chí garbled_text — 3 vùng:** A *heavy-garble* (glyph gãy → bắt được); B
  *pseudo-word glyph-sạch* (vd "SMILTH"≈SMITH → **hole cố hữu** của mọi tiêu chí dựa
  VLM-đọc-chữ, chấp nhận); *mirror* (false-fire → nên chuyển tiêu chí sang
  glyph-malform). Hướng: criterion theo **malformed glyph** thay vì "không-là-từ".
- **Abstain ∝ object-sparsity (giả thuyết):** abstain tụ ở ảnh nghèo texture / cảnh mịn
  (food, landscape, đêm) — nơi tín hiệu B-Free yếu. [BỔ SUNG: cần đo correlation
  (GDINO object-count × abstain) trên ≥100–200 ảnh để claim định lượng; hiện n=4.]
- **AR dead-zone của B-Free** (3.4).
- **Faithfulness không free-transfer** giữa phân phối → phải đo lại canary trên phân
  phối deploy.

[BỔ SUNG: mỗi mode kèm 1 ví dụ hình + cách hệ xử lý.]

---

## Ghi chú cho người viết Chương 3

- Bám đúng **kỷ luật framing**: dẫn bằng *faithfulness*, KHÔNG bán detection; KHÔNG
  để "neuro-symbolic" lên tiêu đề (symbolic chỉ mô tả cơ chế governance trong thân bài);
  tránh over-claim "reasoning engine" (hệ lean, 2 kênh).
- Mọi số trong tài liệu này là **dry-run sơ bộ** — thay bằng kết quả bộ eval chính thức
  trước khi nộp.
- Code là nguồn sự thật: đối chiếu lại module trước khi mô tả API (đừng để doc lệch code).
