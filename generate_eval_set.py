import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from src.llm import LARGE_MODEL, generate
from src.vector_store import VectorStoreManager

PROJECT_ROOT = Path(__file__).resolve().parent
OUT_DIR = PROJECT_ROOT / "data" / "eval"
DRAFT_JSONL = OUT_DIR / "eval_draft.jsonl"
DRAFT_CSV = OUT_DIR / "eval_draft.csv"

SEED = 42
EASY_PER_PAPER = 4
HARD_COUNT = 20
MIN_CHARS = 300

BAD_PHRASES = (
    "the passage", "this passage", "the text", "this paper",
    "the paper", "the authors", "the excerpt",
)

# (question, note): the "adjacent" ones may or may not be covered by your PDFs,
# so check them yourself during review
OFF_TOPIC = [
    ("How do I change a flat tire on a car?", ""),
    ("Who won the 2022 FIFA World Cup?", ""),
    ("What is the capital of Australia?", ""),
    ("How many calories are in a banana?", ""),
    ("How do I write a resume for a marketing job?", ""),
    ("What causes thunderstorms?", ""),
    ("How do I train a puppy to sit?", ""),
    ("What is the plot of Hamlet?", ""),
    ("How do I start investing in index funds?", ""),
    ("What is the best way to learn guitar?", ""),
    ("How does a refrigerator work?", ""),
    ("Explain how blockchain consensus works.", ""),
    ("How does the Mamba state space model work?", "adjacent: verify it is not covered"),
    ("How does a diffusion model generate images?", "adjacent: verify it is not covered"),
    ("What is the architecture of AlphaFold?", "adjacent: verify it is not covered"),
]

SYSTEM_PROMPT = (
    "You write test questions for evaluating a question-answering system over "
    "machine-learning research papers. Reply with a single JSON object and nothing else."
)

RULES = (
    "Rules:\n"
    "- The question must make sense on its own to someone who has not seen the text: "
    "name the method or concept explicitly. Never write 'this paper', 'the passage', "
    "'the text' or 'the authors'.\n"
    "- Ask about a concept, method, result or definition, not about formatting or layout.\n"
    "- reference_answer: 1 to 3 sentences, using only facts from the text.\n"
    "- paraphrase: the same question reworded with different vocabulary. Same meaning, "
    "same correct answer.\n"
    "- near_miss: a question worded almost like the original, but with one key term, "
    "number, direction or negation changed, so it asks for something different and the "
    "reference_answer would be wrong for it.\n"
    "- If the text has no usable content, return {\"question\": null}.\n"
    "Return JSON with exactly these keys: question, reference_answer, paraphrase, near_miss."
)


def norm(text):
    return " ".join(text.lower().split())


def is_good_chunk(text):
    t = text.strip()
    if len(t) < MIN_CHARS:
        return False
    plain = sum(ch.isalpha() or ch == " " for ch in t)
    if plain / len(t) < 0.8:
        return False
    low = t.lower()
    if low.count("arxiv") >= 2 or low.count("et al") >= 3:
        return False
    return True


def load_good_chunks(store):
    data = store.collection.get(include=["documents", "metadatas"])
    by_paper = defaultdict(list)
    for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        if is_good_chunk(text):
            meta = meta or {}
            by_paper[meta.get("source", "unknown")].append(
                {"id": chunk_id, "text": text.strip(), "page": meta.get("page", 0)}
            )
    for paper in by_paper:
        by_paper[paper].sort(key=lambda c: (c["page"], c["id"]))
    return by_paper


def build_tasks(by_paper, rng):
    tasks = []
    papers = sorted(by_paper)
    for paper in papers:
        chunks = by_paper[paper]
        for c in rng.sample(chunks, min(EASY_PER_PAPER, len(chunks))):
            tasks.append({"type": "easy", "paper": paper, "chunks": [c]})
    for i in range(HARD_COUNT):
        paper = papers[i % len(papers)]
        chunks = by_paper[paper]
        if len(chunks) < 3:
            continue
        tasks.append({"type": "hard", "paper": paper, "chunks": rng.sample(chunks, 3)})
    for t in tasks:
        t["key"] = t["type"] + "|" + "+".join(c["id"] for c in t["chunks"])
    return tasks


def build_prompt(task):
    paper = task["paper"].replace(".pdf", "")
    if task["type"] == "easy":
        text = task["chunks"][0]["text"]
        header = f'Text from the paper "{paper}":\n"""\n{text}\n"""\n\n'
        ask = "Write ONE question that can be answered using only this text.\n"
    else:
        parts = "\n\n".join(
            f"[{i}] {c['text']}" for i, c in enumerate(task["chunks"], start=1)
        )
        header = f'Texts from the paper "{paper}":\n"""\n{parts}\n"""\n\n'
        ask = (
            "Write ONE question that needs information from at least two of the "
            "numbered texts to answer. If they are not related enough, return "
            "{\"question\": null}.\n"
        )
    return header + ask + RULES


def parse_json(text):
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def clean_field(value):
    return value.strip() if isinstance(value, str) else ""


def validate(obj, seen):
    if not isinstance(obj, dict):
        return None, "bad json"
    question = clean_field(obj.get("question"))
    if not question:
        return None, "no question"
    fields = {
        k: clean_field(obj.get(k))
        for k in ("reference_answer", "paraphrase", "near_miss")
    }
    if not all(fields.values()):
        return None, "missing field"
    if len(question) < 15 or len(question) > 300:
        return None, "bad length"
    if any(p in question.lower() for p in BAD_PHRASES):
        return None, "not standalone"
    if norm(question) in seen:
        return None, "duplicate"
    if norm(fields["paraphrase"]) == norm(question):
        return None, "paraphrase is a copy"
    if norm(fields["near_miss"]) == norm(question):
        return None, "near_miss is a copy"
    return {"question": question, **fields}, None


def read_rows():
    rows = []
    if DRAFT_JSONL.exists():
        for line in DRAFT_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def append_row(row):
    with open(DRAFT_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def write_csv(rows):
    columns = [
        "id", "type", "question", "reference_answer", "paraphrase",
        "near_miss", "sources", "keep", "note",
    ]
    # utf-8-sig so Excel opens it correctly
    with open(DRAFT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for r in rows:
            writer.writerow([
                r["id"], r["type"], r["question"], r["reference_answer"],
                r["paraphrase"], r["near_miss"], "; ".join(r["sources"]),
                r.get("keep", "yes"), r.get("note", ""),
            ])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    store = VectorStoreManager()
    by_paper = load_good_chunks(store)
    if not by_paper:
        print("No usable chunks found. Did ingestion run?")
        return
    print("papers with usable chunks:", len(by_paper))

    tasks = build_tasks(by_paper, random.Random(SEED))
    rows = read_rows()
    done = {r["task_key"] for r in rows}
    seen = {norm(r["question"]) for r in rows}
    stats = defaultdict(int)

    for i, task in enumerate(tasks, start=1):
        if task["key"] in done:
            stats["already done"] += 1
            continue

        result = generate(
            build_prompt(task), model=LARGE_MODEL, system=SYSTEM_PROMPT, max_tokens=900
        )
        if result["error"]:
            stats["api error"] += 1
            print(f"[{i}/{len(tasks)}] {task['type']} {task['paper']}: API error: {result['error'][:80]}")
            continue

        fields, reason = validate(parse_json(result["text"]), seen)
        if fields is None:
            stats["skipped: " + reason] += 1
            print(f"[{i}/{len(tasks)}] {task['type']} {task['paper']}: skipped ({reason})")
            continue

        seen.add(norm(fields["question"]))
        row = {
            "id": f"q{len(rows) + 1:03d}",
            "type": task["type"],
            **fields,
            "sources": [f"{task['paper']}:{c['page']}" for c in task["chunks"]],
            "source_chunk_ids": [c["id"] for c in task["chunks"]],
            "task_key": task["key"],
            "keep": "yes",
            "note": "",
        }
        rows.append(row)
        append_row(row)
        stats["ok"] += 1
        print(f"[{i}/{len(tasks)}] {task['type']} {task['paper']}: ok | {fields['question'][:70]}")

    for j, (question, note) in enumerate(OFF_TOPIC):
        key = f"off_topic|{j}"
        if key in done or norm(question) in seen:
            continue
        row = {
            "id": f"q{len(rows) + 1:03d}",
            "type": "off_topic",
            "question": question,
            "reference_answer": "NOT_IN_DOCUMENTS",
            "paraphrase": "",
            "near_miss": "",
            "sources": [],
            "source_chunk_ids": [],
            "task_key": key,
            "keep": "yes",
            "note": note,
        }
        rows.append(row)
        append_row(row)
        stats["off_topic added"] += 1

    write_csv(rows)

    by_type = defaultdict(int)
    for r in rows:
        by_type[r["type"]] += 1
    print("\n---- summary ----")
    for name, count in sorted(stats.items()):
        print(f"{name.ljust(28)}: {count}")
    print("rows by type:", dict(by_type))
    print("total rows  :", len(rows))
    print("review file :", DRAFT_CSV)


if __name__ == "__main__":
    main()
