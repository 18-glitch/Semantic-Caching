import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.embeddings import EmbeddingManager

PROJECT_ROOT = Path(__file__).resolve().parent
DEV_PAIRS = PROJECT_ROOT / "data" / "eval" / "dev_pairs.jsonl"
NEAR_KINDS = ("question_near_miss", "paraphrase_near_miss")


def load_pairs():
    if not DEV_PAIRS.exists():
        raise SystemExit(f"Not found: {DEV_PAIRS}. Run build_stream_v2.py first.")
    return [json.loads(l) for l in DEV_PAIRS.read_text(encoding="utf-8").splitlines() if l.strip()]


def cut(text, n=70):
    return text if len(text) <= n else text[:n - 3] + "..."


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    pairs = load_pairs()
    texts = sorted({p["a"] for p in pairs} | {p["b"] for p in pairs})
    embedder = EmbeddingManager()
    vectors = np.asarray(embedder.generate_embedding(texts), dtype=float)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    index = {t: i for i, t in enumerate(texts)}
    for p in pairs:
        p["sim"] = float(vectors[index[p["a"]]] @ vectors[index[p["b"]]])

    print("\n---- similarity by kind of pair ----")
    by_kind = defaultdict(list)
    for p in pairs:
        by_kind[p["kind"]].append(p["sim"])
    print("kind".ljust(24), "n".rjust(4), "min".rjust(6), "p25".rjust(6),
          "median".rjust(7), "p75".rjust(6), "max".rjust(6))
    for kind in sorted(by_kind):
        v = np.array(by_kind[kind])
        print(kind.ljust(24), str(len(v)).rjust(4), f"{v.min():6.2f}",
              f"{np.percentile(v, 25):6.2f}", f"{np.median(v):7.2f}",
              f"{np.percentile(v, 75):6.2f}", f"{v.max():6.2f}")

    pos = np.array([p["sim"] for p in pairs if p["label"] == 1])
    near = np.array([p["sim"] for p in pairs if p["kind"] in NEAR_KINDS])
    other = np.array([p["sim"] for p in pairs if p["kind"] == "other_question"])

    print("\n---- what each threshold would do ----")
    print("threshold  paraphrases matched   near-misses matched   unrelated matched   precision")
    grid = [round(t, 2) for t in np.arange(0.50, 0.995, 0.01)]
    rows = []
    for t in grid:
        tp = int((pos >= t).sum())
        fp_near = int((near >= t).sum())
        fp_other = int((other >= t).sum())
        precision = tp / (tp + fp_near + fp_other) if (tp + fp_near + fp_other) else 1.0
        rows.append((t, tp, fp_near, fp_other, precision))
        if int(round(t * 100)) % 2 == 0:
            print(f"  {t:.2f}     {tp:4d} / {len(pos):3d} ({tp / len(pos):4.0%})"
                  f"     {fp_near:4d} / {len(near):3d} ({fp_near / len(near):4.0%})"
                  f"     {fp_other:4d} / {len(other):3d}        {precision:5.2f}")

    print("\n---- suggested thresholds (from the dev pairs only) ----")
    strict = next((r for r in rows if r[2] == 0 and r[3] == 0), None)
    if strict:
        print(f"zero wrong matches on dev : threshold {strict[0]:.2f} -> "
              f"{strict[1]} / {len(pos)} paraphrases matched ({strict[1] / len(pos):.0%})")
    else:
        print("zero wrong matches on dev : no threshold up to 0.99 achieves it")
    tolerant = next((r for r in rows if r[2] / len(near) <= 0.05 and r[3] == 0), None)
    if tolerant:
        print(f"near-miss matches at most 5%: threshold {tolerant[0]:.2f} -> "
              f"{tolerant[1]} / {len(pos)} paraphrases matched ({tolerant[1] / len(pos):.0%}), "
              f"{tolerant[2]} near-misses matched")

    print("\n---- the 8 highest-scoring pairs that must NOT match ----")
    wrong = sorted([p for p in pairs if p["label"] == 0], key=lambda p: -p["sim"])[:8]
    for p in wrong:
        print(f"{p['sim']:.2f} [{p['kind']}]")
        print("   A:", cut(p["a"]))
        print("   B:", cut(p["b"]))

    print("\n---- the 8 lowest-scoring pairs that SHOULD match ----")
    missed = sorted([p for p in pairs if p["label"] == 1], key=lambda p: p["sim"])[:8]
    for p in missed:
        print(f"{p['sim']:.2f} [{p['kind']}]")
        print("   A:", cut(p["a"]))
        print("   B:", cut(p["b"]))


if __name__ == "__main__":
    main()
