import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

from src.embeddings import EmbeddingManager

PROJECT_ROOT = Path(__file__).resolve().parent
DEV_PAIRS = PROJECT_ROOT / "data" / "eval" / "dev_pairs.jsonl"
CROSS_MODEL = "cross-encoder/quora-distilroberta-base"
SIM_GATE = 0.60  # stage 1: the embedding search must find a candidate at least this similar
NEAR_KINDS = ("question_near_miss", "paraphrase_near_miss")


def load_pairs():
    if not DEV_PAIRS.exists():
        raise SystemExit(f"Not found: {DEV_PAIRS}. Run build_stream_v2.py first.")
    return [json.loads(l) for l in DEV_PAIRS.read_text(encoding="utf-8").splitlines() if l.strip()]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def cut(text, n=70):
    return text if len(text) <= n else text[:n - 3] + "..."


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    pairs = load_pairs()

    # stage 1: bi-encoder similarity
    texts = sorted({p["a"] for p in pairs} | {p["b"] for p in pairs})
    vectors = np.asarray(EmbeddingManager().generate_embedding(texts), dtype=float)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    index = {t: i for i, t in enumerate(texts)}
    for p in pairs:
        p["sim"] = float(vectors[index[p["a"]]] @ vectors[index[p["b"]]])

    # stage 2: cross-encoder, averaged over both orders (it is not symmetric)
    print("loading cross-encoder:", CROSS_MODEL)
    model = CrossEncoder(CROSS_MODEL)
    forward = [(p["a"], p["b"]) for p in pairs]
    backward = [(p["b"], p["a"]) for p in pairs]
    start = time.perf_counter()
    s1 = np.asarray(model.predict(forward, batch_size=32, show_progress_bar=False), dtype=float)
    s2 = np.asarray(model.predict(backward, batch_size=32, show_progress_bar=False), dtype=float)
    elapsed = time.perf_counter() - start
    if min(s1.min(), s2.min()) < 0 or max(s1.max(), s2.max()) > 1:
        s1, s2 = sigmoid(s1), sigmoid(s2)
    ce = (s1 + s2) / 2
    for p, score in zip(pairs, ce):
        p["ce"] = float(score)
    print(f"cross-encoder time: {elapsed / (2 * len(pairs)) * 1000:.1f} ms per pair")

    print("\n---- cross-encoder score by kind of pair ----")
    by_kind = defaultdict(list)
    for p in pairs:
        by_kind[p["kind"]].append(p["ce"])
    print("kind".ljust(24), "n".rjust(4), "min".rjust(6), "p25".rjust(6),
          "median".rjust(7), "p75".rjust(6), "max".rjust(6))
    for kind in sorted(by_kind):
        v = np.array(by_kind[kind])
        print(kind.ljust(24), str(len(v)).rjust(4), f"{v.min():6.2f}",
              f"{np.percentile(v, 25):6.2f}", f"{np.median(v):7.2f}",
              f"{np.percentile(v, 75):6.2f}", f"{v.max():6.2f}")

    sim = np.array([p["sim"] for p in pairs])
    ce = np.array([p["ce"] for p in pairs])
    is_pos = np.array([p["label"] == 1 for p in pairs])
    is_near = np.array([p["kind"] in NEAR_KINDS for p in pairs])
    is_other = np.array([p["kind"] == "other_question" for p in pairs])
    gate = sim >= SIM_GATE
    n_pos, n_near, n_other = int(is_pos.sum()), int(is_near.sum()), int(is_other.sum())

    print(f"\n---- two stages: similarity >= {SIM_GATE:.2f} AND cross-encoder >= threshold ----")
    print("threshold  paraphrases matched   near-misses matched   unrelated matched   precision")
    show = {0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99}
    rows = []
    for t in [round(x, 2) for x in np.arange(0.01, 1.0, 0.01)]:
        matched = gate & (ce >= t)
        tp = int((matched & is_pos).sum())
        fp_near = int((matched & is_near).sum())
        fp_other = int((matched & is_other).sum())
        precision = tp / (tp + fp_near + fp_other) if (tp + fp_near + fp_other) else 1.0
        rows.append((t, tp, fp_near, fp_other, precision))
        if t in show:
            print(f"  {t:.2f}     {tp:4d} / {n_pos:3d} ({tp / n_pos:4.0%})"
                  f"     {fp_near:4d} / {n_near:3d} ({fp_near / n_near:4.0%})"
                  f"     {fp_other:4d} / {n_other:3d}        {precision:5.2f}")

    print("\n---- suggested thresholds (from the dev pairs only) ----")
    strict = next((r for r in rows if r[2] == 0 and r[3] == 0), None)
    if strict:
        print(f"zero wrong matches on dev   : threshold {strict[0]:.2f} -> "
              f"{strict[1]} / {n_pos} paraphrases matched ({strict[1] / n_pos:.0%})")
    else:
        print("zero wrong matches on dev   : no threshold achieves it")
    tolerant = next((r for r in rows if r[2] / n_near <= 0.05 and r[3] == 0), None)
    if tolerant:
        print(f"near-miss matches at most 5%: threshold {tolerant[0]:.2f} -> "
              f"{tolerant[1]} / {n_pos} paraphrases matched ({tolerant[1] / n_pos:.0%}), "
              f"{tolerant[2]} near-misses matched")

    print("\n---- the 8 highest cross-encoder scores among pairs that must NOT match ----")
    wrong = sorted([p for p in pairs if p["label"] == 0], key=lambda p: -p["ce"])[:8]
    for p in wrong:
        print(f"ce {p['ce']:.2f}  sim {p['sim']:.2f} [{p['kind']}]")
        print("   A:", cut(p["a"]))
        print("   B:", cut(p["b"]))

    print("\n---- the 8 lowest cross-encoder scores among pairs that SHOULD match ----")
    missed = sorted([p for p in pairs if p["label"] == 1], key=lambda p: p["ce"])[:8]
    for p in missed:
        print(f"ce {p['ce']:.2f}  sim {p['sim']:.2f} [{p['kind']}]")
        print("   A:", cut(p["a"]))
        print("   B:", cut(p["b"]))


if __name__ == "__main__":
    main()
