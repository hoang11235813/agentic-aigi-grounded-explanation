#!/usr/bin/env python3
"""
Auto-Coding với Qwen2-VL  —  Multi-Agent Pool approach
VLM tự generate chuyên biệt detector agents, MetaAgent học weights.

Usage:
    python autocoding_qwen2vl.py --ai-dir /path/to/fake --real-dir /path/to/real
    python autocoding_qwen2vl.py --ai-dir ... --real-dir ... --iterations 10 --samples 3
"""

import argparse
import subprocess

subprocess.run(
    ["pip", "install", "-q", "transformers", "pillow", "numpy", "scipy", "matplotlib", "qwen-vl-utils"],
    check=False,
)

import json
import os
import random
import tempfile
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.fft as sfft
import scipy.ndimage as ndimage
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

# ============================================================
# CONFIG
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--ai-dir",       type=str, required=True)
parser.add_argument("--real-dir",     type=str, required=True)
parser.add_argument("--iterations",   type=int, default=10)
parser.add_argument("--samples",      type=int, default=3,   help="Images per class shown to LLM")
parser.add_argument("--dataset-size", type=int, default=200, help="Images per class to load")
parser.add_argument("--candidates",   type=int, default=3,   help="Candidates per iteration")
parser.add_argument("--img-size",     type=int, default=128)
parser.add_argument("--model",        type=str, default="Qwen/Qwen2-VL-7B-Instruct")
args, _ = parser.parse_known_args()

NUM_ITERATIONS        = args.iterations
NUM_SAMPLES_PER_CLASS = args.samples
DATASET_SIZE          = args.dataset_size
N_CANDIDATES          = args.candidates
IMG_SIZE              = args.img_size
AI_DIR                = args.ai_dir
REAL_DIR              = args.real_dir
MODEL_NAME            = args.model

SUPPORTED_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

print("=" * 70)
print("AUTO-CODING WITH QWEN2-VL  (Multi-Agent Pool)")
print("=" * 70)
print(f"Iterations: {NUM_ITERATIONS} | Samples/class: {NUM_SAMPLES_PER_CLASS} | "
      f"Dataset: {DATASET_SIZE}/class | Candidates: {N_CANDIDATES}")
print(f"AI dir:   {AI_DIR}")
print(f"Real dir: {REAL_DIR}")

if torch.cuda.is_available():
    print(f"[GPU] {torch.cuda.get_device_name()} — "
          f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
else:
    print("[GPU] WARNING: No GPU detected!")
print()

# ============================================================
# LOAD MODEL
# ============================================================

print(f"[MODEL] Loading {MODEL_NAME}...")
_t0 = time.time()
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_NAME, torch_dtype="auto", device_map="auto"
)
processor = AutoProcessor.from_pretrained(MODEL_NAME)
print(f"  ✓ Loaded in {time.time() - _t0:.1f}s  "
      f"mem={torch.cuda.memory_allocated() / 1e9:.2f}GB\n")

# ============================================================
# CONSTANTS
# ============================================================

EXEC_GLOBALS_BASE = {
    'np': np, 'Image': Image,
    'float': float, 'int': int, 'list': list, 'len': len,
    'ndimage': ndimage,
    'sfft':    sfft,
    'asarray': np.asarray,
    'diff':    np.diff,
    'fft2':    np.fft.fft2,
    'rfft2':   sfft.rfft2,
    'fftshift': np.fft.fftshift,
    'laplace': ndimage.laplace,
    'sobel':   ndimage.sobel,
    'dctn':    sfft.dctn,
    'gaussian_filter': ndimage.gaussian_filter,
}

AGENT_ROLES = [
    ("frequency_agent",
     "Use FFT/DCT to measure frequency distribution differences between AI and real images"),
    ("texture_agent",
     "Use local patch statistics (std, entropy, uniformity) to detect texture differences"),
    ("gradient_agent",
     "Use gradient magnitude and direction to detect smoothness differences"),
    ("edge_agent",
     "Use Laplacian, Sobel or edge-based features to detect sharpness patterns"),
    ("color_agent",
     "Use channel correlations, color histograms, or inter-channel differences"),
    ("ensemble_agent",
     "Combine 2-3 different feature types into a single discriminative score"),
]

CANDIDATE_HINTS = [
    "Focus on per-channel analysis — compute the feature separately for R, G, B then combine.",
    "Use ratios or log-scale to make features more separable.",
    "Try combining two different feature types into a single score.",
]

# ============================================================
# AGENT + META-AGENT
# ============================================================


class Agent:
    def __init__(self, name: str, code: str):
        self.name     = name
        self.code     = code
        self.params   = {}
        self.accuracy = 0.0
        self.weight   = 1.0
        self._fit_fn     = None
        self._analyze_fn = None
        self._valid      = False
        try:
            g = dict(EXEC_GLOBALS_BASE)
            exec(code, g)
            self._fit_fn     = g.get('fit')
            self._analyze_fn = g.get('analyze')
            self._valid      = self._analyze_fn is not None
        except Exception as e:
            print(f"  [Agent {name}] compile error: {e}")

    def fit(self, ai_images: list, real_images: list) -> bool:
        if not self._valid or not self._fit_fn:
            return False
        try:
            self.params = self._fit_fn(ai_images, real_images)
            return isinstance(self.params, dict)
        except Exception as e:
            print(f"  [Agent {self.name}] fit() error: {e}")
            return False

    def analyze(self, image) -> dict:
        if not self._valid:
            return {"score": 0.5, "confidence": 0.0}
        try:
            result = self._analyze_fn(image, self.params)
            if isinstance(result, dict):
                score = float(max(0.0, min(1.0, result.get("score", 0.5))))
                conf  = float(max(0.0, min(1.0, result.get("confidence", 0.5))))
            else:
                score = float(max(0.0, min(1.0, float(result))))
                conf  = 0.5
            return {"score": score, "confidence": conf}
        except Exception:
            return {"score": 0.5, "confidence": 0.0}

    @property
    def valid(self) -> bool:
        return self._valid


class MetaAgent:
    """Weighted-average ensemble. Weight = agent accuracy on training set."""

    def fit(self, agents: list, train_images: list) -> None:
        ai_imgs   = [img for img, lbl in train_images if lbl == 1]
        real_imgs = [img for img, lbl in train_images if lbl == 0]
        for agent in agents:
            if not agent.valid:
                agent.weight = 0.0
                continue
            agent.fit(ai_imgs, real_imgs)
            correct = sum(
                1 for img, lbl in train_images
                if (1 if agent.analyze(img)["score"] > 0.5 else 0) == lbl
            )
            agent.accuracy = correct / len(train_images)
            agent.weight   = agent.accuracy

    def predict(self, image, agents: list) -> float:
        total_w = sum(a.weight for a in agents if a.valid)
        if total_w == 0:
            return 0.5
        return sum(
            a.analyze(image)["score"] * a.weight for a in agents if a.valid
        ) / total_w

    def evaluate(self, agents: list, train_images: list) -> tuple:
        correct = fp = fn = 0
        for img, label in train_images:
            pred = 1 if self.predict(img, agents) > 0.5 else 0
            if pred == label:
                correct += 1
            elif pred == 1 and label == 0:
                fp += 1
            else:
                fn += 1
        return correct / len(train_images), fp, fn


# ============================================================
# HELPERS
# ============================================================


def load_images_from_dir(directory: str, n: int, seed: int = 42) -> list:
    paths = [p for p in Path(directory).rglob('*') if p.suffix.lower() in SUPPORTED_EXT]
    if not paths:
        raise FileNotFoundError(f"No images found in: {directory}")
    random.seed(seed)
    random.shuffle(paths)
    images = []
    for p in paths[:n]:
        try:
            img = Image.open(p).convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
            images.append(img)
        except Exception as e:
            print(f"  [WARN] Skip {p.name}: {e}")
    return images


def compute_feature_stats(images: list) -> dict:
    arrs = [np.asarray(img).astype(np.float32) for img in images]
    local_vars = []
    for a in arrs:
        patch_stds = [
            a[i:i+8, j:j+8, 0].std()
            for i in range(0, a.shape[0]-8, 8)
            for j in range(0, a.shape[1]-8, 8)
        ]
        local_vars.append(float(np.mean(patch_stds)))
    return {
        'mean':      float(np.mean([a.mean() for a in arrs])),
        'std':       float(np.mean([a.std()  for a in arrs])),
        'local_var': float(np.mean(local_vars)),
        'laplace':   float(np.mean([np.abs(ndimage.laplace(a[:,:,0])).mean() for a in arrs])),
    }


def generate_agent_code(
    ai_samples: list,
    real_samples: list,
    role: tuple,
    best_pool_acc: float | None = None,
    ai_stats: dict | None = None,
    real_stats: dict | None = None,
    tried_roles: list | None = None,
    candidate_hint: str = "",
) -> str:
    tmp_files = []
    try:
        def save_tmp(img):
            f = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            img.save(f.name)
            tmp_files.append(f.name)
            return f.name

        ai_paths   = [save_tmp(img) for img in ai_samples]
        real_paths = [save_tmp(img) for img in real_samples]
        role_name, role_desc = role

        stats_block = ""
        if ai_stats and real_stats:
            def row(s: dict) -> str:
                return (f"mean={s['mean']:.1f} std={s['std']:.1f} "
                        f"local_var={s['local_var']:.1f} laplace={s['laplace']:.1f}")
            stats_block = (f"\n=== DATASET STATISTICS ===\n"
                           f"AI:   {row(ai_stats)}\n"
                           f"Real: {row(real_stats)}\n")

        pool_block = ""
        if best_pool_acc is not None and best_pool_acc > 0.55:
            pool_block = (f"\n=== CURRENT ENSEMBLE ACCURACY: {best_pool_acc:.1%}"
                          " — write an agent that contributes something NEW ===\n")

        avoid_block = ""
        if tried_roles:
            avoid_block = (f"\n=== ROLES ALREADY IN POOL: {', '.join(tried_roles)}"
                           " — use a DIFFERENT feature approach ===\n")

        content = [{"type": "text", "text": "=== AI-GENERATED images ==="}]
        for p in ai_paths:
            content.append({"type": "image", "image": p})
        content.append({"type": "text", "text": "=== REAL images ==="})
        for p in real_paths:
            content.append({"type": "image", "image": p})

        prompt = f"""You are designing a specialist detector agent for an ensemble AI-image detection system.
Look at the images — first group is AI-generated, second is Real.
{stats_block}{avoid_block}{pool_block}
Your agent's role: {role_desc}
Hint: {candidate_hint}

Write these two functions:

def fit(ai_images, real_images) -> dict:
    # ai_images, real_images: list of PIL Images
    # Learn thresholds/parameters from data — do NOT hardcode numbers
    # Return a dict of learned parameters

def analyze(image, params) -> dict:
    # image: one PIL Image, params: dict from fit()
    # Return {{"score": float, "confidence": float}}
    # score: 1.0 = definitely AI, 0.0 = definitely Real
    # confidence: how confident this agent is (0.0-1.0)

You may write helper functions above fit() and analyze() if needed.

Available without importing:
- np (full numpy): np.histogram, np.percentile, np.corrcoef, np.fft.fft2, etc.
- ndimage (scipy.ndimage): ndimage.gaussian_filter, ndimage.laplace, ndimage.sobel, etc.
- sfft (scipy.fft): sfft.dctn, sfft.fft2, sfft.rfft2, etc.
- asarray(img).astype(np.float32) → shape (H, W, 3), axes 0 and 1 only

Output ONLY the Python functions, no explanation."""

        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to("cuda")

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs, max_new_tokens=900, do_sample=True,
                temperature=0.9, top_p=0.95,
            )
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        return processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
    finally:
        for f in tmp_files:
            os.unlink(f)


def fix_crashed_code(code: str, error_msg: str) -> str:
    prompt = f"""Fix this Python detector agent code that crashed.

Error: {error_msg}

```python
{code}
```

Keep fit(ai_images, real_images) -> dict and analyze(image, params) -> dict.
analyze() must return {{"score": float 0-1, "confidence": float 0-1}}.
Available without importing: np, ndimage, sfft, asarray.
arr = asarray(img).astype(np.float32), shape (H, W, 3), axes 0 and 1 only."""

    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], padding=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, max_new_tokens=600, do_sample=True, temperature=0.8,
        )
    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
    return processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]


def sanitize_code(code: str) -> str:
    return '\n'.join(
        l for l in code.strip().split('\n')
        if not l.strip().startswith('import ')
        and not l.strip().startswith('from ')
    )


def extract_code(response: str) -> str:
    if "```python" in response:
        return response.split("```python")[1].split("```")[0].strip()
    if "```" in response:
        return response.split("```")[1].split("```")[0].strip()
    return response.strip()


def extract_techniques(code: str) -> list:
    c = code.lower()
    t = []
    if "fft" in c or "freq" in c:            t.append("fft")
    if "dct" in c:                            t.append("dct")
    if "patch" in c or "local" in c:          t.append("local")
    if "gradient" in c or "diff" in c:        t.append("gradient")
    if "laplace" in c or "sobel" in c:        t.append("edge")
    if "histogram" in c or "percentile" in c: t.append("histogram")
    if "corr" in c or "cov" in c:             t.append("correlation")
    if "mean" in c or "std" in c:             t.append("stats")
    return t if t else ["unknown"]


# ============================================================
# LOAD DATASET
# ============================================================

print("[DATA] Loading dataset...")
ai_images   = load_images_from_dir(AI_DIR,   DATASET_SIZE)
real_images = load_images_from_dir(REAL_DIR, DATASET_SIZE)
train_images = [(img, 1) for img in ai_images] + [(img, 0) for img in real_images]
print(f"  AI: {len(ai_images)} | Real: {len(real_images)}")

print("[DATA] Computing feature statistics...")
ai_stats   = compute_feature_stats(ai_images[:5])
real_stats = compute_feature_stats(real_images[:5])
print(f"  AI:   std={ai_stats['std']:.1f}  local_var={ai_stats['local_var']:.1f}  laplace={ai_stats['laplace']:.1f}")
print(f"  Real: std={real_stats['std']:.1f}  local_var={real_stats['local_var']:.1f}  laplace={real_stats['laplace']:.1f}")
print()

# ============================================================
# AUTO-CODING LOOP
# ============================================================

print("=" * 70)
print("AUTOCODING AGENT POOL  (no pruning — MetaAgent learns weights)")
print("=" * 70)

MAX_FIX_RETRIES   = 3
agent_pool        = []
meta              = MetaAgent()
ensemble_accs     = []
best_ensemble_acc = 0.0
log               = []
tried_roles       = []
rng               = random.Random(42)

for iteration in range(1, NUM_ITERATIONS + 1):
    role      = AGENT_ROLES[(iteration - 1) % len(AGENT_ROLES)]
    role_name = role[0]
    print(f"\n[ITER {iteration:2d}] Role: {role_name}")

    best_agent    = None
    best_solo_acc = -1.0

    for c_idx in range(N_CANDIDATES):
        hint        = CANDIDATE_HINTS[c_idx % len(CANDIDATE_HINTS)]
        ai_sample   = rng.sample(ai_images,   min(NUM_SAMPLES_PER_CLASS, len(ai_images)))
        real_sample = rng.sample(real_images, min(NUM_SAMPLES_PER_CLASS, len(real_images)))

        t0 = time.time()
        response = generate_agent_code(
            ai_sample, real_sample,
            role=role,
            best_pool_acc=best_ensemble_acc if best_ensemble_acc > 0 else None,
            ai_stats=ai_stats,
            real_stats=real_stats,
            tried_roles=tried_roles if tried_roles else None,
            candidate_hint=hint,
        )
        gen_time = time.time() - t0
        code  = sanitize_code(extract_code(response))
        agent = Agent(name=f"{role_name}_c{c_idx+1}", code=code)

        fix_attempts = 0
        while not agent.valid and fix_attempts < MAX_FIX_RETRIES:
            fix_response = fix_crashed_code(code, "analyze() function missing or compile error")
            code  = sanitize_code(extract_code(fix_response))
            agent = Agent(name=f"{role_name}_c{c_idx+1}", code=code)
            fix_attempts += 1

        if not agent.valid:
            print(f"  [C{c_idx+1}] INVALID after {fix_attempts} fixes | {gen_time:.1f}s")
            continue

        ai_imgs   = [img for img, lbl in train_images if lbl == 1]
        real_imgs = [img for img, lbl in train_images if lbl == 0]
        agent.fit(ai_imgs, real_imgs)
        correct   = sum(
            1 for img, lbl in train_images
            if (1 if agent.analyze(img)["score"] > 0.5 else 0) == lbl
        )
        solo_acc = correct / len(train_images)
        techs    = extract_techniques(code)
        print(f"  [C{c_idx+1}] solo={solo_acc:.2%} | {len(code)}c | {gen_time:.1f}s | {', '.join(techs)}")

        if solo_acc > best_solo_acc:
            best_solo_acc = solo_acc
            best_agent    = agent

    if best_agent is None:
        print(f"[ITER {iteration:2d}] All candidates invalid — skip")
        ensemble_accs.append(best_ensemble_acc)
        continue

    best_agent.name = f"{role_name}_iter{iteration}"
    agent_pool.append(best_agent)
    tried_roles.append(role_name)

    meta.fit(agent_pool, train_images)
    ens_acc, fp, fn = meta.evaluate(agent_pool, train_images)
    ensemble_accs.append(ens_acc)

    if ens_acc > best_ensemble_acc:
        best_ensemble_acc = ens_acc
        marker = "⭐ NEW BEST"
    else:
        marker = ""

    print(f"[ITER {iteration:2d}] Pool={len(agent_pool)} | "
          f"Ensemble={ens_acc:.2%} FP={fp} FN={fn} | Solo best={best_solo_acc:.2%} {marker}")

    weights_str = " | ".join(
        f"{a.name.split('_iter')[0]}={a.accuracy:.2%}" for a in agent_pool
    )
    print(f"         Weights: {weights_str}")

    log.append({
        "iter":         iteration,
        "role":         role_name,
        "pool_size":    len(agent_pool),
        "ensemble_acc": ens_acc,
        "fp":           fp,
        "fn":           fn,
        "best_solo":    best_solo_acc,
        "agent_weights": {a.name: a.accuracy for a in agent_pool},
    })

print("\n" + "=" * 70)
print(f"DONE | Best ensemble: {best_ensemble_acc:.2%} | Pool: {len(agent_pool)} agents")
for a in agent_pool:
    print(f"  {a.name:35s}  acc={a.accuracy:.2%}  weight={a.weight:.3f}")
print("=" * 70)

# ============================================================
# RESULTS
# ============================================================

print("\n[RESULTS] Ensemble accuracy progression:")
for entry in log:
    acc = entry['ensemble_acc']
    bar = "█" * int(acc * 30)
    print(f"  Iter {entry['iter']:2d} [{entry['role']:20s}]: {bar:<30} {acc:.2%}  pool={entry['pool_size']}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

iters = list(range(1, len(ensemble_accs) + 1))
axes[0].plot(iters, ensemble_accs, 'b-o', linewidth=2, markersize=5)
axes[0].axhline(best_ensemble_acc, color='r', linestyle='--',
                label=f'Best: {best_ensemble_acc:.2%}')
axes[0].axhline(0.5, color='gray', linestyle=':', label='Random (50%)')
axes[0].set_xlabel('Iteration')
axes[0].set_ylabel('Ensemble Accuracy')
axes[0].set_title('Multi-Agent Ensemble Convergence')
axes[0].legend()
axes[0].set_ylim([0.4, 1.0])
axes[0].grid(True, alpha=0.3)

names   = [a.name.split('_iter')[0] for a in agent_pool]
weights = [a.accuracy for a in agent_pool]
colors  = ['#4CAF50' if w >= 0.6 else '#FF9800' if w >= 0.5 else '#F44336' for w in weights]
axes[1].barh(names, weights, color=colors, alpha=0.8)
axes[1].axvline(0.5, color='gray', linestyle=':', label='50% baseline')
axes[1].set_xlabel('Agent Accuracy (= weight)')
axes[1].set_title('Agent Pool Weights')
axes[1].legend()
axes[1].set_xlim([0, 1])
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('autocoding_results.png', dpi=100)
print("\n✓ Saved: autocoding_results.png")

with open('autocoding_results.json', 'w') as f:
    json.dump({
        "date": datetime.now().isoformat(),
        "config": {
            "iterations":   NUM_ITERATIONS,
            "samples":      NUM_SAMPLES_PER_CLASS,
            "dataset_size": DATASET_SIZE,
            "n_candidates": N_CANDIDATES,
            "img_size":     IMG_SIZE,
            "model":        MODEL_NAME,
        },
        "best_ensemble_acc": best_ensemble_acc,
        "ensemble_accs":     ensemble_accs,
        "ai_stats":          ai_stats,
        "real_stats":        real_stats,
        "agent_pool": [
            {"name": a.name, "accuracy": a.accuracy, "weight": a.weight, "code": a.code}
            for a in agent_pool
        ],
        "log": log,
    }, f, indent=2)
print("✓ Saved: autocoding_results.json")
