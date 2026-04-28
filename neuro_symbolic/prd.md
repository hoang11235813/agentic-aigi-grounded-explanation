# PRD: Neuro-Symbolic Branch

## Problem
Neural agents (RL branch) học statistical patterns từ data nhưng không thể enforce hard logical constraints. Ảnh AI-generated thường vi phạm các quy tắc vật lý và giải phẫu mà con người nhận ra ngay — những vi phạm này không cần train, chỉ cần check.

## Goal
Xây dựng một tập symbolic rules chạy song song với RL branch, output confidence score để Orchestrator kết hợp.

## Interface
```python
def check(image: PIL.Image) -> dict:
    # returns: {'score': float (0=real, 1=AI), 'confidence': float, 'violations': list[str]}
```

## Rules cần implement

### P0 — Khả thi, không cần model nặng
| Rule | Signal | Approach |
|------|--------|----------|
| Finger count | AI hay gen sai số ngón tay | MediaPipe hand detection → count fingers |
| Texture repetition | AI repeat pattern vô lý | Patch similarity heatmap |
| Edge coherence | AI blur edges không đồng đều | Sobel variance tại boundaries |

### P1 — Cần pretrained model nhẹ
| Rule | Signal | Approach |
|------|--------|----------|
| Shadow direction | Nhiều nguồn sáng mâu thuẫn | Estimate light direction per region |
| Reflection consistency | Gương/mắt không reflect đúng | Compare reflected region vs source |

### P2 — Complex, để sau
| Rule | Signal | Approach |
|------|--------|----------|
| Physics validation | Vật thể bay không đúng trọng lực | Depth estimation + physics check |
| Perspective consistency | Vanishing point mâu thuẫn | Line detection → vanishing point |

## Integration với RL branch
```
RL branch score   → weight w1
Neuro-sym score   → weight w2
Ensemble = w1 * rl_score + w2 * ns_score
```
Weights học từ val set hoặc set tay.

## Out of scope
- Training bất kỳ model nào trong neuro-symbolic branch
- CLIP / CNN (thuộc detection agents branch, đã drop)

## Success metric
- Neuro-symbolic alone: > 0.55 test accuracy
- Ensemble (RL + NS): > 0.65 test accuracy (so với RL alone 0.615)

## Open questions
1. MediaPipe có chạy được trên Kaggle T4 không?
2. Với ảnh không có người (landscape, object) thì anatomy rules skip → confidence thấp → ít weight hơn trong ensemble?
3. DSL-based approach (Option A từ rl_decision.md) có nên integrate vào đây không, hay để riêng trong RL branch?
