import csv
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
REVIEWED_CSV = EVAL_DIR / "eval_reviewed.csv"
DRAFT_JSONL = EVAL_DIR / "eval_draft.jsonl"
OUT_JSONL = EVAL_DIR / "eval_set.jsonl"

TYPES = {"easy", "hard", "off_topic"}
DROP_WORDS = {"no", "n", "false", "0", "drop"}


def read_csv(path):
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=encoding, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise SystemExit("Could not read the CSV. Save it as 'CSV UTF-8' and try again.")


def read_draft(path):
    drafts = {}
    if not path.exists():
        return drafts
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                row = json.loads(line)
                drafts[row["id"]] = row
            except (json.JSONDecodeError, KeyError):
                pass
    return drafts


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if not REVIEWED_CSV.exists():
        print(f"Not found: {REVIEWED_CSV}")
        print("Put your reviewed CSV there (data/eval/eval_reviewed.csv).")
        return

    rows = read_csv(REVIEWED_CSV)
    drafts = read_draft(DRAFT_JSONL)
    if not drafts:
        print("Warning: eval_draft.jsonl not found, so gold chunk ids will be empty.")

    items = []
    seen_ids = set()
    warnings = []
    for row in rows:
        rid = (row.get("id") or "").strip()
        keep = (row.get("keep") or "").strip().lower()
        if keep in DROP_WORDS:
            continue

        qtype = (row.get("type") or "").strip()
        question = (row.get("question") or "").strip()
        reference = (row.get("reference_answer") or "").strip()

        if not rid or rid in seen_ids:
            warnings.append(f"skipped row with missing or duplicate id: {rid!r}")
            continue
        if qtype not in TYPES:
            warnings.append(f"{rid}: unknown type {qtype!r}, skipped")
            continue
        if len(question) < 10:
            warnings.append(f"{rid}: question empty or too short, skipped")
            continue
        if qtype == "off_topic":
            reference = "NOT_IN_DOCUMENTS"
        elif not reference:
            warnings.append(f"{rid}: no reference answer, skipped")
            continue

        draft = drafts.get(rid)
        if draft is None and qtype != "off_topic":
            warnings.append(f"{rid}: not found in eval_draft.jsonl, gold chunk ids empty")

        sources = [s.strip() for s in (row.get("sources") or "").split(";") if s.strip()]
        seen_ids.add(rid)
        items.append({
            "id": rid,
            "type": qtype,
            "question": question,
            "reference_answer": reference,
            "paraphrase": (row.get("paraphrase") or "").strip(),
            "near_miss": (row.get("near_miss") or "").strip(),
            "sources": sources,
            "source_chunk_ids": (draft or {}).get("source_chunk_ids", []),
        })

    if not items:
        print("No usable rows. Check the keep column.")
        return

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("rows in CSV        :", len(rows))
    print("questions kept     :", len(items), dict(Counter(i["type"] for i in items)))
    print("with paraphrase    :", sum(1 for i in items if i["paraphrase"]))
    print("with near-miss     :", sum(1 for i in items if i["near_miss"]))
    print("written to         :", OUT_JSONL)
    for w in warnings:
        print("warning:", w)


if __name__ == "__main__":
    main()
