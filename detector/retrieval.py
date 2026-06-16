"""Deploy-side k-NN example-based channel (Hướng B) — retrieve the labeled reference
images whose B-Free ARTIFACT-embedding is nearest to a new image, for an auditable
example-based explanation ("your image is artifact-closest to these known fakes")
plus a local purity signal the Critic uses as a corroborator.

Pipeline role: B-Free emits a 3840-d penultimate embedding; this module finds the K
nearest labeled neighbours (cosine) in the reference bank and returns:
  - purity      = fraction of the K neighbours that are fake  (local, non-parametric)
  - tightness   = mean neighbour similarity  (loose neighbourhood -> low trust)
  - neighbours  = the actual exemplar stems  (the user can LOOK at them)

Validated: B-Free embedding similarity tracks the GENERATION ARTIFACT, not content
(content-twin gap 0.788) — only B-Free has this; CLIP/UnivFD are content-confounded.
NOT independent of calibration-A (both derive from the SAME B-Free net -> A⊥B false):
B is an exemplar-explanation + corroborator, NOT an independent verifier of A.

Leak control: at validation, exclude the query's own family/stem from the bank
(LOFO / leave-one-out). At deploy a new image is not in the bank, so no exclusion.

  build:  ../../../.venv/bin/python -c "..."  (see experiments/.../build_retrieval.py)
  probe:  ../../../.venv/bin/python detector/retrieval.py probe <stem>
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

DEFAULT_ARTIFACT = Path(__file__).parent / "retrieval_bank.npz"
TIGHT_DEFAULT = 0.70   # mean-sim >= -> "typical"/tight neighbourhood (matches Critic-v2)


class Retriever:
    """Deployable k-NN retriever over the labeled B-Free embedding bank."""

    def __init__(self, emb: np.ndarray, stems: list[str], labels: np.ndarray,
                 families: list[str]):
        if not (len(emb) == len(stems) == len(labels) == len(families)):
            raise ValueError("emb/stems/labels/families must be equal length")
        # store L2-normalized so cosine == dot product
        self.emb = (emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
        self.stems = list(stems)
        self.labels = np.asarray(labels).astype(int)
        self.families = list(families)
        self.n = len(stems)

    def query(self, embedding: np.ndarray, k: int = 10,
              exclude_family: str | None = None, exclude_stems: set[str] | None = None) -> dict:
        q = np.asarray(embedding, dtype=np.float32).ravel()
        q = q / (np.linalg.norm(q) + 1e-8)
        sims = self.emb @ q
        mask = np.ones(self.n, bool)
        if exclude_family is not None:
            mask &= np.array([f != exclude_family for f in self.families])
        if exclude_stems:
            mask &= np.array([s not in exclude_stems for s in self.stems])
        sims = np.where(mask, sims, -2.0)
        if mask.sum() < k:
            k = int(mask.sum())
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        nb_labels = self.labels[top]
        purity = float(nb_labels.mean())
        tightness = float(sims[top].mean())
        neighbours = [{"stem": self.stems[i], "label": int(self.labels[i]),
                       "sim": round(float(sims[i]), 4)} for i in top]
        nearest_fake = [self.stems[i] for i in top if self.labels[i] == 1]
        return {
            "purity": round(purity, 4),
            "k": int(k),
            "lean": "fake" if purity >= 0.5 else "real",
            "tightness": round(tightness, 4),
            "tight": tightness >= TIGHT_DEFAULT,
            "neighbours": neighbours,
            "nearest_fake": nearest_fake,
            "sentence": (
                f"Artifact-closest to {sum(nb_labels)}/{k} known FAKE references "
                f"(neighbourhood similarity {tightness:.2f}{'' if tightness >= TIGHT_DEFAULT else ', LOOSE -> low trust'})."
                if purity >= 0.5 else
                f"Artifact-closest to {k - int(sum(nb_labels))}/{k} known REAL references "
                f"(neighbourhood similarity {tightness:.2f})."
            ),
        }

    def save(self, path: Path = DEFAULT_ARTIFACT) -> None:
        np.savez_compressed(path, emb=self.emb, stems=np.array(self.stems),
                            labels=self.labels, families=np.array(self.families))

    @classmethod
    def load(cls, path: Path = DEFAULT_ARTIFACT) -> "Retriever":
        d = np.load(path, allow_pickle=False)
        return cls(d["emb"], [str(s) for s in d["stems"]], d["labels"],
                   [str(f) for f in d["families"]])


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    r = Retriever.load()
    if cmd == "probe":
        stem = sys.argv[2]
        i = r.stems.index(stem)
        # leave-self-out query (validation-style)
        res = r.query(r.emb[i], k=10, exclude_stems={stem})
        import json
        print(f"query {stem} (label {r.labels[i]}):")
        print(json.dumps({k: v for k, v in res.items() if k != "neighbours"}, indent=1))
        for nb in res["neighbours"]:
            print(f"   {nb['stem']:24s} label={nb['label']} sim={nb['sim']}")
    else:
        sys.exit("usage: retrieval.py probe <stem>")


if __name__ == "__main__":
    main()
