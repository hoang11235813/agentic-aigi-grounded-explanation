# Run guide — faithful AIGI-explanation pipeline

> Research code from an undergraduate thesis. The reported 50,000-image evaluation was run in
> batch mode (`scripts/run_batch.py`) on a rented GPU. **Mode B (service)** below is a design
> sketch only — it was not built or tested.

## 0. Cái gì chạy ở đâu (quan trọng nhất)

| Thành phần | Compute | Nơi chạy |
|---|---|---|
| **B-Free forward** (logit + 3840-emb) | GPU (CUDA) | Kaggle 2×T4 / 1 GPU |
| **GDINO locate** (loci cho LTE) | GPU (co-locate B-Free) | **cùng GPU với B-Free** (CPU 19s/ảnh → chỉ chạy trên GPU) |
| **Calibrator A** (`detector/calibration.py`) | numpy, CPU | bất kỳ đâu |
| **Retriever B** (`detector/retrieval.py`) | numpy, CPU | bất kỳ đâu |
| **Grounding 235B** (LTE examine, crop+vote) | API | OpenRouter — KHÔNG self-host |
| **Perception 32B** (locate, OPTIONAL nếu dùng GDINO) | API | OpenRouter |
| **Critic + Explainer + escalation** | pure Python, CPU | bất kỳ đâu |

→ GPU cần cho **B-Free + GDINO** (co-locate, batch Kaggle). Máy bạn (Mac) **không bao giờ** host VLM/B-Free/GDINO.

## 0b. Kênh grounding = locate-then-examine (LTE)

> **Trạng thái:** nhánh LOCATE → crop chỉ là **thử nghiệm** — mới thử trên vài lô ảnh nhỏ, cải thiện gần như không có;
> lần chạy 50.000 ảnh dùng `--no-gdino` (chỉ soi toàn ảnh, K=3 lần + OR-vote).

Thiết kế đầy đủ là **LTE 2 nửa** (`grounding/`):
- **LOCATE** (`GDinoLocator` / perception): ảnh → loci frontier. GDINO deterministic, GT-50 recall 87% (hand 5/5, text 5/5, face 2/2; structure 8/11 → holistic đỡ). = đòn-bẩy #1 (crop-availability).
- **EXAMINE** (`CropVoteGrounder`): mỗi locus → crop → ground K lần + 1 pass holistic → **OR-vote** → claims + **`vote_count`**. `vote_count` = confidence-signal vào Critic (3/3=signal, swing=noise), **KHÔNG** union-verdict.
- Critic gate LOCALIZED bằng `vote_count >= min_votes` (mặc định 2); `vote_count==0` = single-pass không bị phạt.

## 1. Artifact đã build sẵn (post-hoc, training-free)
- `detector/calibrator.json` — isotonic fit trên 2000-reference (OOF-ECE 0.010).
- `detector/retrieval_bank.npz` — 2000 B-Free embeddings + label + family.

Hai file này là "labeled-subset products". Không cần build lại trừ khi đổi bộ reference.

## 2. Hai chế độ chạy

### Mode A — BATCH (khuyến nghị cho thesis: chạy 1 lần lấy số, tắt máy được)
```
[Kaggle GPU]  B-Free forward toàn bộ ảnh → bfree_emb.npy + logits.csv
      │  (download store)
[VM rẻ / local] Perception+Grounding qua API (có resume) → grounding store
      │
[VM rẻ / local] Critic+Explainer (pure CPU, replay) → verdicts.csv + reports
```
- Phần GPU tách rời, chạy 1 lần trên Kaggle.
- Phần API + Critic chạy trên VM luôn-bật (Mac tắt được). Có resume nên ngắt/mở lại không mất.

### Mode B — SERVICE (phác thảo thiết kế, chưa xây / chưa kiểm thử)
- Tất cả backend **live**: `LiveBFree(forward_fn)` (cần GPU host) + `OpenRouterVLM` + Calibrator/Retriever.
- `Pipeline.run(image)` mỗi request. Blocker duy nhất = phải có GPU host cho B-Free.

## 3. Wire pipeline (code thật trong repo)

```python
from PIL import Image
from core.pipeline import Pipeline
from core.vlm_client import OpenRouterVLM, GROUND_MODEL, PERCEPTION_MODEL
from detector.bfree import PrecomputedBFree, LiveBFree
from detector.calibration import Calibrator
from detector.retrieval import Retriever
from grounding import LiveGrounder
from perception import LivePerceiver
# prompts đã khoá:
from grounding.prompts import SYS_E, PROMPT_E

# --- channels ---
calibrator = Calibrator.load("detector/calibrator.json")
retriever  = Retriever.load("detector/retrieval_bank.npz")

# B-Free: Mode A dùng replay store; Mode B dùng LiveBFree(forward_fn-trên-GPU)
bfree = PrecomputedBFree.load(oof_csv=..., emb_npy=..., keys_csv=...)   # Mode A
# bfree = LiveBFree(my_gpu_forward)                                     # Mode B

# LOCATE-half: GDINO (deterministic, co-locate B-Free GPU) — drop-in perceiver
from grounding import GDinoLocator, build_transformers_gdino, CropVoteGrounder
detect_fn = build_transformers_gdino(device="cuda")      # GPU host
locator   = GDinoLocator(detect_fn)
# (hoặc giữ perception-VLM: LivePerceiver(OpenRouterVLM(PERCEPTION_MODEL), SYS_PERC, PROMPT_PERC))

# EXAMINE-half: partner LTE crop+vote (235B, reasoning OFF, validated 0/60; A3B đã loại)
ground_chat = OpenRouterVLM(model=GROUND_MODEL, max_tokens=2000, reasoning=False)
grounder = CropVoteGrounder(ground_chat, system=SYS_E, prompt=PROMPT_E, k=3, holistic=True)

pipe = Pipeline(bfree, calibrator, retriever, grounder, perceiver=locator)

res = pipe.run(Image.open("img.jpg"))   # Mode B: truyền ảnh; Mode A: truyền stem
print(res.verdict.verdict, res.verdict.regime)
print(res.report)
```

⚠️ **Trên ảnh MỚI (ngoài bộ reference): KHÔNG truyền `exclude_stems`.** Ảnh mới không nằm trong bank nên không có self-match. `exclude_family/exclude_stems` chỉ dùng khi *đánh giá chính bộ labeled-subset* (leave-self-out).

## 4. Phần bạn phải tự cung cấp (chưa nằm trong repo vì là model lớn)
1. **B-Free model** (code + weights). **Wrapper đã committed**: `detector/bfree_forward.py` (turnkey, GPU/CPU, jpgNAT q90 đúng điều kiện bank). Chỉ cần cấp model qua env var:
   ```bash
   git clone https://github.com/grip-unina/B-Free        # repo code → networks/, utils/
   # tải BFREE_dino2reg4: config.yaml + model_epoch_best.pth
   export BFREE_CODE=/path/to/B-Free/code
   export BFREE_DIR=/path/to/BFREE_dino2reg4
   export BFREE_DEVICE=cuda                                # mặc định cuda nếu có
   # rồi: --bfree-module detector.bfree_forward:forward_fn
   ```
   (Không cần tự viết forward_fn nữa; bản cũ ở Kaggle notebook chỉ để tham chiếu.)
2. **Prompt Perception** (`SYS_PERC/PROMPT_PERC`): scene + flags(has_text/has_hands…) + loci. Lift từ runner perception đang dùng. *Hoặc bỏ qua:* chạy `--no-gdino` (holistic-only, `HolisticPerceiver`) — đã validate trong dry-run 100 ảnh, không cần perception/locator.

(Grounding prompt `SYS_E/PROMPT_E` đã khoá trong repo.)

## 5. Chạy dài + tiếp tục khi bị ngắt
- **Resume**: `run_batch.py` bỏ qua ảnh đã có trong CSV kết quả → ngắt/mở lại không mất tiến độ.
- Giám sát / cảnh báo tự động (Slack, healthchecks, …) **chưa được xây** — chỉ là hướng mở rộng.

## 6. Chi phí
- Grounding 235B gọi qua API, tính theo token (luận văn ghi nhận ở mức vài phần nghìn USD mỗi ảnh).
- KHÔNG self-host 235B (~472GB ở BF16, không vừa một GPU đơn).

## 6b. Evaluation faithfulness (lõi thesis) — `eval/` + `scripts/run_eval.py`

Faithfulness ≠ accuracy. Accuracy = verdict đúng (cần nhãn). Faithfulness = lời giải
thích **phản ánh đúng cơ sở** + quan sát **có thật**. 3 mặt đo được:

| mặt | metric | cần GT? |
|---|---|---|
| verdict-calibration (A) | ECE trên labeled-holdout | có nhãn |
| **real-side explanation** | **over-fire / FPR-on-reals** (mọi fire trên ảnh-thật = bịa) | chỉ nhãn-real → **FREE** |
| fake-side explanation | grounded-precision (chấm tay per-fire) | audit mẫu |
| Explainer ⊆ grounded | bảo đảm **by-construction** | — |

Nguyên lý FREE: *fabricate-on-reals ⟹ untrustworthy-everywhere* → over-fire trên
known-reals bắt faithfulness-break không cần annotate từng fire.

**Hai chế độ:**
- **ĐÁNH GIÁ** (số cho thesis): `run_eval.py --csv holdout_labelled.csv` → ECE +
  over-fire + audit-queue (chấm tay → `--graded`). Chạy trên **labeled-holdout DISJOINT
  với 2k bank**.
- **CANARY** (không GT per-ảnh): `run_eval.py --canary --csv canary_reals.csv`
  trên **real-canary cố định**; over-fire vượt baseline+tol → exit≠0 (để script/CI bắt lỗi).
  + theo dõi abstain-rate / regime-dist / over-dispersion / low-vote (FREE, drift).

⚠️ Faithfulness **KHÔNG free-transfer** = property của (model×prompt×guard×calibration)
trên **phân phối cụ thể** → phải đo lại canary trên phân phối mới, KHÔNG giả định
số P3 đúng nguyên.

## 6c. Disjointness 2k-reference vs ảnh mới (chống leakage)
- **2k** (calibrator A + bank B) = labeled-reference, "tiêu" làm cơ sở so sánh — KHÔNG phải đối tượng phân loại.
- Ảnh đánh giá / ảnh mới = ảnh **NGOÀI 2k**, query VÀO bank 2k → **phải DISJOINT** với 2k, nếu không ảnh tự-match → purity-B thổi phồng = leakage. `run_eval.py` tự cảnh báo (`check_disjoint`).
- `run_batch.py` trên ảnh mới KHÔNG truyền `exclude_stems` (ảnh mới vốn ngoài bank). `exclude_*` chỉ để eval CHÍNH 2k (leave-self-out).
- **P3 (Protocol-III) ≈ 100K** = ~10 generator × (5K COCO-real + 5K fake). 2K reference carve từ đây → đánh giá trên **phần còn lại, disjoint**. Cùng phân phối P3 → calibration/faithfulness transfer tốt (KHÔNG dính caveat cross-distribution của 6b); chỉ cần **per-family LOFO** để bank không leak biến-thể cùng-họ (Janus×N gộp 1 family).
- (Caveat free-transfer ở 6b chỉ áp khi chạy trên phân phối KHÁC P3 — vd ảnh in-the-wild ngoài 10 generator này.)

## 7. Caveat trung thực (đưa vào thesis)
- Calibrator giả định prior 50/50 của reference; base-rate thực tế khác → Explainer đã in caveat Bayes.
- Faithful = property của (model × prompt × guard × calibration). 235B-A22B-instruct là bản đã đo 0/60 hard-real; **A3B đã loại (16/60)**.
- Paradigm scope = diffusion + AR (P3). GAN/masked/flow-matching ngoài scope → khai báo thẳng.
