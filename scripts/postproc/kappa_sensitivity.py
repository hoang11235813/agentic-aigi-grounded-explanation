"""Threshold sensitivity of Cohen's kappa: ExplainFake GPT-4o judge vs hand-grade (Holmes rows).
Replicates judge_explainfake_rubric.py R3 rule, then varies the FA cutoff; adds a threshold-free AUC."""
import csv, math, random, sys

def kappa(a, b):
    n = len(a); cats = set(a) | set(b)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po

def auc(scores, labels):  # P(score of a 'wrong' case > score of a 'correct' case), ties = 0.5
    pos = [s for s, l in zip(scores, labels) if l == 1]; neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg: return float("nan")
    w = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return w / (len(pos) * len(neg))

def boot_ci(h, fa, t, B=5000, seed=0):
    rng = random.Random(seed); n = len(h); ks = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        hh = [h[i] for i in idx]; jj = [1 if fa[i] <= t else 0 for i in idx]
        k, _ = kappa(hh, jj)
        if not math.isnan(k): ks.append(k)
    ks.sort(); return ks[int(0.025 * len(ks))], ks[int(0.975 * len(ks))]

for path, bucket in [(sys.argv[1], "A"), (sys.argv[2], "B")]:
    rows = list(csv.DictReader(open(path)))
    for arm in sorted({r["arm"] for r in rows}):
        s = [r for r in rows if r["system"] == "holmes" and r["arm"] == arm
             and r["holmes_grade"] in ("correct", "wrong") and r["Factual_Accuracy"] not in ("", "nan")]
        h = [1 if r["holmes_grade"] == "wrong" else 0 for r in s]
        fa = [float(r["Factual_Accuracy"]) for r in s]
        print(f"\nBucket {bucket} | arm={arm} | n={len(s)} (human-wrong={sum(h)}, human-correct={len(h)-sum(h)})")
        print(f"  mean FA: human-wrong={sum(f for f,x in zip(fa,h) if x)/max(sum(h),1):.2f}  "
              f"human-correct={sum(f for f,x in zip(fa,h) if not x)/max(len(h)-sum(h),1):.2f}")
        for t in (1, 2, 3, 4):
            j = [1 if f <= t else 0 for f in fa]
            k, po = kappa(h, j)
            lo, hi = boot_ci(h, fa, t)
            print(f"  cutoff FA<={t}: judge flags {sum(j):2d} | agree={po:.3f} kappa={k:+.3f}  95% boot CI [{lo:+.2f}, {hi:+.2f}]")
        print(f"  threshold-free AUC (lower FA => 'wrong'): {auc([-f for f in fa], h):.3f}  (0.5 = chance)")
