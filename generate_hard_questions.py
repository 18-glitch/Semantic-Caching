import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from generate_eval_set import BAD_PHRASES, is_good_chunk, norm, parse_json
from src.llm import LARGE_MODEL, generate
from src.vector_store import VectorStoreManager

PROJECT_ROOT = Path(__file__).resolve().parent
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
EVAL_SET = EVAL_DIR / "eval_set.jsonl"
DRAFT_JSONL = EVAL_DIR / "hard_draft.jsonl"
DRAFT_CSV = EVAL_DIR / "hard_draft.csv"

SEED = 21
N_PAIRS = 70
MIN_SIM, MAX_SIM = 0.55, 0.85   # related, but not near-duplicates
FIRST_ID = 101

SYSTEM = (
    "You write difficult test questions for a question-answering system over machine-learning "
    "research papers. Reply with a single JSON object and nothing else."
)


def load_chunks(store):
    data = store.collection.get(include=["documents", "metadatas", "embeddings"])
    chunks, vectors = [], []
    for chunk_id, text, meta, emb in zip(
        data["ids"], data["documents"], data["metadatas"], data["embeddings"]
    ):
        if not is_good_chunk(text):
            continue
        meta = meta or {}
        chunks.append({
            "id": chunk_id,
            "text": text.strip(),
            "source": meta.get("source", "unknown"),
            "page": int(meta.get("page", 0)),
        })
        vectors.append(emb)
    matrix = np.asarray(vectors, dtype=float)
    matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    return chunks, matrix


def pick_pairs(chunks, matrix, rng):
    order = list(range(len(chunks)))
    rng.shuffle(order)
    used = set()
    pairs = []
    for i in order:
        if i in used:
            continue
        sims = matrix @ matrix[i]
        for j in np.argsort(-sims):
            j = int(j)
            if j == i or j in used:
                continue
            s = float(sims[j])
            if s > MAX_SIM:
                continue
            if s < MIN_SIM:
                break
            if chunks[j]["source"] == chunks[i]["source"]:
                continue  # cross-paper pairs only: they need two documents to answer
            used.update((i, j))
            pairs.append((i, j, s))
            break
        if len(pairs) >= N_PAIRS:
            break
    return pairs


def build_prompt(a, b):
    name_a = a["source"].replace(".pdf", "")
    name_b = b["source"].replace(".pdf", "")
    return (
        f'Passage A (from the paper "{name_a}"):\n"""\n{a["text"]}\n"""\n\n'
        f'Passage B (from the paper "{name_b}"):\n"""\n{b["text"]}\n"""\n\n'
        "Write ONE question that needs information from BOTH passages to answer fully, for "
        "example a comparison, a contrast, or a question about how one idea relates to the other.\n"
        "Rules:\n"
        "- It must read as one natural question, not two questions joined by 'and'.\n"
        "- It must make sense on its own: name the methods or concepts explicitly. Never write "
        "'this paper', 'the passage', 'the text', 'passage A' or 'passage B'.\n"
        "- reference_answer: 2 to 4 sentences, using only facts from the two passages.\n"
        "- why_two_passages: one sentence saying what each passage contributes.\n"
        "- If the passages are not related enough for a natural question, return {\"question\": null}.\n"
        'Return JSON: {"question": "...", "reference_answer": "...", "why_two_passages": "..."}'
    )


def read_rows():
    rows = []
    if DRAFT_JSONL.exists():
        for line in DRAFT_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_csv(rows):
    columns = ["id", "question", "reference_answer", "why_two_passages",
               "sources", "similarity", "keep", "note"]
    with open(DRAFT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for r in rows:
            writer.writerow([
                r["id"], r["question"], r["reference_answer"], r["why_two_passages"],
                "; ".join(r["sources"]), r["similarity"], r.get("keep", "yes"), r.get("note", ""),
            ])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    taken = set()
    if EVAL_SET.exists():
        for line in EVAL_SET.read_text(encoding="utf-8").splitlines():
            if line.strip():
                taken.add(norm(json.loads(line)["question"]))

    store = VectorStoreManager()
    chunks, matrix = load_chunks(store)
    pairs = pick_pairs(chunks, matrix, random.Random(SEED))
    print(f"usable chunks: {len(chunks)} | related cross-paper pairs found: {len(pairs)}")

    rows = read_rows()
    done = {r["task_key"] for r in rows}
    taken |= {norm(r["question"]) for r in rows}
    skipped = defaultdict(int)

    for n, (i, j, sim) in enumerate(pairs, start=1):
        a, b = chunks[i], chunks[j]
        key = f"{a['id']}+{b['id']}"
        if key in done:
            continue

        result = generate(build_prompt(a, b), model=LARGE_MODEL, system=SYSTEM, max_tokens=900)
        if result["error"]:
            skipped["api error"] += 1
            print(f"[{n}/{len(pairs)}] API error: {result['error'][:80]}")
            continue

        obj = parse_json(result["text"])
        question = (obj.get("question") or "").strip() if isinstance(obj, dict) else ""
        answer = (obj.get("reference_answer") or "").strip() if isinstance(obj, dict) else ""
        why = (obj.get("why_two_passages") or "").strip() if isinstance(obj, dict) else ""

        reason = None
        if not question:
            reason = "not related enough"
        elif not answer or not why:
            reason = "missing field"
        elif len(question) < 20 or len(question) > 350:
            reason = "bad length"
        elif any(p in question.lower() for p in BAD_PHRASES + ("passage a", "passage b")):
            reason = "not standalone"
        elif question.count("?") > 1:
            reason = "two questions"
        elif norm(question) in taken:
            reason = "duplicate"
        if reason:
            skipped[reason] += 1
            print(f"[{n}/{len(pairs)}] skipped ({reason})")
            continue

        taken.add(norm(question))
        row = {
            "id": f"q{FIRST_ID + len(rows)}",
            "question": question,
            "reference_answer": answer,
            "why_two_passages": why,
            "sources": [f"{a['source']}:{a['page']}", f"{b['source']}:{b['page']}"],
            "source_chunk_ids": [a["id"], b["id"]],
            "similarity": round(sim, 3),
            "task_key": key,
            "keep": "yes",
            "note": "",
        }
        rows.append(row)
        with open(DRAFT_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        print(f"[{n}/{len(pairs)}] ok | {question[:80]}")

    write_csv(rows)
    print("\n---- summary ----")
    print("questions drafted :", len(rows))
    for reason, count in sorted(skipped.items()):
        print(f"skipped: {reason.ljust(22)}: {count}")
    print("review file       :", DRAFT_CSV)


if __name__ == "__main__":
    main()
