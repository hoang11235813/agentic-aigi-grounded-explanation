# Hướng Dẫn: Chạy Auto-Coding Test trên Google Colab

## Overview

Script `test_autocoding_colab.py` sẽ:
1. Load Qwen 7B model + Unsloth trên Colab GPU (free)
2. Tạo synthetic dataset (mock AI vs real images)
3. Chạy 10 iterations của auto-coding
4. Log mỗi step, visualize convergence
5. Analyze kết quả

**Thời gian**: ~15-20 phút  
**Cost**: Free (Colab)  
**Mục đích**: Verify auto-coding hoạt động như thế nào trước khi deploy Vast.ai

---

## Step 1: Setup Colab

### 1.1 Mở Google Colab
```
https://colab.research.google.com
```

### 1.2 Tạo New Notebook
```
File → New notebook
```

### 1.3 Enable GPU
```
Runtime → Change runtime type
→ Hardware accelerator: GPU (T4 or A100)
→ Save
```

---

## Step 2: Copy Code vào Colab

### 2.1 Copy toàn bộ script
Mở file: `test_autocoding_colab.py`  
Copy-paste toàn bộ nội dung vào cell đầu tiên của Colab

### 2.2 Chạy Cell
```
Ctrl+Enter (hoặc click play button)
```

### 2.3 Chờ kết quả
Expected time:
- Load model: 3-5 minutes
- Run 10 iterations: 8-10 minutes
- Analysis: 2 minutes
- **Total: ~15 minutes**

---

## Expected Output

### Phase 1: Setup (3-5 min)
```
======================================================================
AUTO-CODING TEST ON COLAB
======================================================================

[SETUP] Importing libraries...
[SETUP] Loading Qwen model with Unsloth...
This may take 2-3 minutes on first run...

✓ Model loaded on Tesla T4
✓ Memory: 8.2GB

[DATA] Creating synthetic test dataset...
✓ Created training set: 50 AI + 50 real
✓ Created test set: 20 AI + 20 real
```

### Phase 2: Auto-Coding Loop (8-10 min)
```
[TEST] Starting auto-coding experiment...

======================================================================
STARTING AUTO-CODING LOOP (10 iterations)
======================================================================

[ITER  1] Generating code...
[ITER  1] ✓ Code generated (447 chars)
[ITER  1] Testing code...
[ITER  1] ✓ Accuracy: 58.00%
[SUMMARY] Iter 1: 58.00% | Best: 58.00%

[ITER  2] Generating code...
[ITER  2] ✓ Code generated (521 chars)
[ITER  2] Testing code...
[ITER  2] ✓ Accuracy: 72.00%
[SUMMARY] Iter 2: 72.00% | Best: 72.00%

[ITER  3] Generating code...
[ITER  3] ✓ Code generated (489 chars)
[ITER  3] Testing code...
[ITER  3] ✓ Accuracy: 68.00%
[SUMMARY] Iter 3: 68.00% | Best: 72.00%

[ITER  4] Generating code...
[ITER  4] ✓ Code generated (556 chars)
[ITER  4] Testing code...
[ITER  4] ✓ Accuracy: 78.00%
[SUMMARY] Iter 4: 78.00% | Best: 78.00%

... (iterations 5-10)

[ITER 10] ✓ Accuracy: 85.00%
[SUMMARY] Iter 10: 85.00% | Best: 88.00%

======================================================================
AUTO-CODING LOOP COMPLETED
======================================================================
```

### Phase 3: Analysis & Visualization (2 min)
```
[ANALYSIS] Analyzing results...
✓ Convergence plot saved: autocoding_convergence.png

======================================================================
DETAILED RESULTS
======================================================================

Total iterations: 10
Best accuracy: 88.00%
Final accuracy: 85.00%

Accuracy progression:
  ✓ Iter  1: ████████                        58.00% |  447 chars
  ✓ Iter  2: ██████████████████████          72.00% |  521 chars
  ✓ Iter  3: ██████████████                  68.00% |  489 chars
  ✓ Iter  4: ████████████████████████████    78.00% |  556 chars
  ✓ Iter  5: ██████████████████████████████  84.00% |  602 chars
  ✓ Iter  6: ████████████████████████████████88.00% |  638 chars
  ... (more)
```

### Phase 4: Best Code Generated
```
======================================================================
BEST CODE DISCOVERED
======================================================================

def detect_ai_images(features_list):
    results = []
    for features in features_list:
        # AI images have high frequency peaks + low texture variance
        freq_score = features['frequency_peak']
        texture_score = features['texture_variance']
        
        # Weighted combination
        ai_likelihood = (freq_score * 0.6) + (1 - texture_score) * 0.4
        
        if ai_likelihood > 0.65:
            results.append(1)  # AI
        else:
            results.append(0)  # Real
    
    return {
        'predictions': results,
        'explanation': 'Detects AI images by combining frequency peaks (high for AI) 
                       and texture variance (low for AI). Threshold optimized at 0.65.'
    }
```

### Phase 5: Code Analysis
```
======================================================================
CODE ANALYSIS
======================================================================

Techniques explored:
  frequency_analysis       : Iterations [1, 3, 5, 7, 8]
  texture_analysis         : Iterations [2, 4, 6, 9, 10]
  noise_analysis           : Iterations [3, 7]
  threshold_logic          : Iterations [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

Observation:
  - LLM discovered frequency analysis is important (5 iterations)
  - LLM combined with texture variance (5 iterations)
  - Settled on weighted combination approach
```

### Phase 6: Test Summary
```
======================================================================
TEST SUMMARY
======================================================================

{
  "test_date": "2026-04-13T...",
  "total_iterations": 10,
  "best_accuracy": 0.88,
  "final_accuracy": 0.85,
  "convergence_achieved": true,
  "training_samples": 100,
  "test_samples": 40,
  "best_code_length": 638,
  "techniques_explored": {
    "frequency_analysis": [1, 3, 5, 7, 8],
    "texture_analysis": [2, 4, 6, 9, 10],
    ...
  }
}

✓ Report saved: autocoding_test_report.json
```

### Phase 7: Conclusions
```
======================================================================
CONCLUSIONS
======================================================================

✓ AUTO-CODING SUCCESSFUL
  - Achieved 88.0% accuracy in 10 iterations
  - Algorithm converged to good solution
  - Ready for Vast.ai deployment with real dataset

Next steps:
  1. Review generated code (see BEST CODE above)
  2. Analyze what features worked (see CODE ANALYSIS)
  3. If successful: Deploy on Vast.ai with real CIFAKE dataset
  4. If not: Iterate on prompts or dataset

======================================================================
TEST COMPLETE
======================================================================
```

---

## What You'll Learn

### 1. Does Auto-Coding Work?
- ✓ If accuracy reaches 75%+: "Yes, LLM can discover patterns"
- ⚠ If accuracy < 75%: "Needs better prompts or features"

### 2. What Did LLM Discover?
- Look at "BEST CODE DISCOVERED" section
- See what features/techniques it focused on
- Check "CODE ANALYSIS" for pattern

### 3. How Does It Converge?
- Plot shows S-curve (typical machine learning)
- Steep improvement in iterations 1-5
- Plateau after iteration 7-8
- Validates that 15-20 iterations is good sweet spot

### 4. Is It Reproducible?
- Same model + seed should give similar results
- Different iterations might explore different paths
- Final accuracy should be stable (within 5%)

---

## Outputs Generated

After running, you'll have:

### 1. Console Output
All logs printed above

### 2. Visualization
```
autocoding_convergence.png
  - Plot 1: Accuracy vs iteration (S-curve)
  - Plot 2: Per-iteration improvement (bar chart)
```

### 3. JSON Report
```
autocoding_test_report.json
  - Structured results for analysis
  - Can be loaded into Python for further study
```

---

## What to Look For

### ✓ Success Indicators
```
1. Accuracy reaches 75%+ → Algorithm works
2. Convergence visible → System stable
3. Best code is interpretable → Not black box
4. Same techniques appear multiple times → Pattern recognition
5. Final accuracy close to best → Not overfitting
```

### ✗ Warning Signs
```
1. Accuracy <60% → LLM not learning
2. Random fluctuation → No convergence pattern
3. Code gets longer each iteration → Not optimizing
4. Same accuracy all iterations → Model not improving
5. Error messages → Code generation broken
```

---

## Next Steps After Test

### If Successful (accuracy > 75%):
```
1. Screenshot or save console output
2. Download autocoding_convergence.png
3. Analyze generated code
4. Plan Vast.ai deployment with real CIFAKE dataset
5. Discuss results (Section below)
```

### If Not Successful (accuracy < 75%):
```
1. Check error messages
2. Try adjusting num_iterations=15 instead of 10
3. Or try different model (32B instead of 7B)
4. Discuss issues and refinements needed
```

---

## Quick Troubleshooting

### "No GPU detected"
```
Runtime → Change runtime type → Select GPU (T4)
Then restart: Runtime → Restart runtime
Then re-run cell
```

### "Out of Memory"
```
Model already uses 4-bit quantization
If still OOM: Use Qwen 3.5B instead of 7B
(Change: "Qwen/Qwen2.5-7B-Instruct" → "Qwen/Qwen2.5-3B-Instruct")
```

### "Code execution timeout"
```
Colab T4 is slow
This is normal - may take 20 min total
If >30 min: use Colab Pro (A100 faster)
Or just accept slow speed
```

### "Model download fails"
```
Colab internet sometimes slow
Retry: Runtime → Restart runtime
Then run cell again
Or wait a few minutes and retry
```

---

## Ready to Run?

```
1. Open Colab
2. Create new notebook
3. Copy-paste test_autocoding_colab.py
4. Enable GPU
5. Run cell
6. Wait 15-20 minutes
7. Screenshot results
8. Come back to discuss!
```

**Questions before running? Ask!** 🚀

---

## After You Run the Test

Once you finish, come back here and we'll discuss:

1. **What did the code learn?**
2. **Is it reproducible?**
3. **How does it compare to 4-agent approach?**
4. **Should we move to Vast.ai with real dataset?**
5. **How to integrate into thesis?**

Looking forward to seeing your results! 🎯
