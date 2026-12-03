import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

from src.cache import normalize_query

PROJECT_ROOT = Path(__file__).resolve().parent
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
EVAL_SET = EVAL_DIR / "eval_set.jsonl"
HARD_CSV = EVAL_DIR / "hard_reviewed.csv"
HARD_DRAFT = EVAL_DIR / "hard_draft.jsonl"
SPLIT_FILE = EVAL_DIR / "split.json"
OUT_SET = EVAL_DIR / "eval_set_v2.jsonl"
OUT_SPLIT = EVAL_DIR / "split_router.json"

SEED = 31
DROP_WORDS = {"no", "n", "false", "0", "drop"}


def read_csv(path):
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=encoding, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise SystemExit("Could not read the CSV. Save it as 'CSV UTF-8'.")


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    for path in (EVAL_SET, HARD_CSV, SPLIT_FILE):
        if not path.exists():
            raise SystemExit(f"Not found: {path}")

    old_items = read_jsonl(EVAL_SET)
    old_split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    drafts = {r["id"]: r for r in read_jsonl(HARD_DRAFT)}

    taken_ids = {i["id"] for i in old_items}
    taken_questions = {normalize_query(i["question"]) for i in old_items}

    new_items = []
    warnings = []
    for row in read_csv(HARD_CSV):
        rid = (row.get("id") or "").strip()
        if (row.get("keep") or "").strip().lower() in DROP_WORDS:
            continue
        question = (row.get("question") or "").strip()
        reference = (row.get("reference_answer") or "").strip()

        if not rid or rid in taken_ids:
            warnings.append(f"skipped row with missing or already used id: {rid!r}")
            continue
        if len(question) < 20 or not reference:
            warnings.append(f"{rid}: question or reference answer missing, skipped")
            continue
        if normalize_query(question) in taken_questions:
            warnings.append(f"{rid}: duplicate of an existing question, skipped")
            continue

        draft = drafts.get(rid, {})
        if not draft:
            warnings.append(f"{rid}: not found in hard_draft.jsonl, gold chunk ids empty")
        taken_ids.add(rid)
        taken_questions.add(normalize_query(question))
        new_items.append({
            "id": rid,
            "type": "hard",
            "question": question,
            "reference_answer": reference,
            "paraphrase": "",
            "near_miss": "",
            "sources": [s.strip() for s in (row.get("sources") or "").split(";") if s.strip()],
            "source_chunk_ids": draft.get("source_chunk_ids", []),
        })

    if not new_items:
        raise SystemExit("No usable new questions. Check the keep column.")

    rng = random.Random(SEED)
    new_ids = sorted(i["id"] for i in new_items)
    rng.shuffle(new_ids)
    n_dev = len(new_ids) // 2
    dev = sorted(old_split["dev"] + new_ids[:n_dev])
    test = sorted(old_split["test"] + new_ids[n_dev:])

    all_items = old_items + new_items
    with open(OUT_SET, "w", encoding="utf-8") as f:
        for item in all_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    OUT_SPLIT.write_text(json.dumps({"dev": dev, "test": test}, indent=2), encoding="utf-8")

    type_of = {i["id"]: i["type"] for i in all_items}
    print("old questions       :", len(old_items))
    print("new hard questions  :", len(new_items))
    print("eval set v2         :", len(all_items), dict(Counter(i["type"] for i in all_items)))
    print("router dev          :", len(dev), dict(Counter(type_of[q] for q in dev)))
    print("router test         :", len(test), dict(Counter(type_of[q] for q in test)))
    print("written             :", OUT_SET.name, "and", OUT_SPLIT.name)
    print("(eval_set.jsonl and split.json were not changed)")
    for w in warnings:
        print("warning:", w)


if __name__ == "__main__":
    main()
