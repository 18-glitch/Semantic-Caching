import csv
import json
import sys
from pathlib import Path

from src.cache import normalize_query
from src.llm import LARGE_MODEL, generate

PROJECT_ROOT = Path(__file__).resolve().parent
EVAL_SET = PROJECT_ROOT / "data" / "eval" / "eval_set.jsonl"
OUT_JSONL = PROJECT_ROOT / "data" / "eval" / "variants.jsonl"
OUT_CSV = PROJECT_ROOT / "data" / "eval" / "variants_review.csv"

N_PARAPHRASES = 4
N_NEAR_MISSES = 2

BAD_PHRASES = (
    "the passage", "this passage", "the text", "this paper",
    "the paper", "the authors", "the excerpt",
)

SYSTEM = (
    "You write test queries for a semantic cache. Reply with a single JSON object "
    "and nothing else."
)


def parse_json(text):
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def build_prompt(item):
    wants_near = item["type"] != "off_topic"
    lines = [f"Original question: {item['question']}"]
    if wants_near:
        lines.append(f"Correct answer: {item['reference_answer']}")
    lines.append("")
    lines.append(
        f"Write {N_PARAPHRASES} paraphrases: different ways a real user might ask the SAME "
        "thing. Same meaning, same correct answer. They must differ clearly from the "
        "original and from each other in wording and sentence structure. Include one "
        "short keyword-style query, one casual conversational one, and one more detailed "
        "or formal one. Do not add or drop any requirement of the question."
    )
    if wants_near:
        lines.append(
            f"Write {N_NEAR_MISSES} near-misses: questions that look very similar to the "
            "original (most of the same words) but change one key element (a term, a "
            "number, a direction, a negation, or which method or paper) so that the "
            "correct answer is different. Each must still be a sensible, self-contained "
            "question."
        )
    else:
        lines.append("Return an empty list for near_misses.")
    lines.append(
        "Never write 'this paper', 'the passage', 'the text' or 'the authors'."
    )
    lines.append('Return JSON: {"paraphrases": ["..."], "near_misses": ["..."]}')
    return "\n".join(lines)


def clean_candidates(values, taken):
    out = []
    if not isinstance(values, list):
        return out
    for value in values:
        if not isinstance(value, str):
            continue
        text = value.strip()
        key = normalize_query(text)
        if not key or len(text) < 8 or len(text) > 300:
            continue
        if key in taken:
            continue
        if any(p in text.lower() for p in BAD_PHRASES):
            continue
        taken.add(key)
        out.append(text)
    return out


def verify(item, candidates):
    """One bool per candidate: does it ask for exactly the same information?"""
    if not candidates:
        return []
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(candidates, start=1))
    prompt = (
        f"Original question: {item['question']}\n\n"
        f"Candidate questions:\n{numbered}\n\n"
        "For each candidate, answer true if it asks for exactly the same information as "
        "the original question, so that one answer would fully satisfy both. Answer false "
        "if it asks for something different, even slightly.\n"
        'Return JSON like {"results": [true, false]} with one entry per candidate, in order.'
    )
    result = generate(prompt, model=LARGE_MODEL, system=SYSTEM, max_tokens=300)
    if result["error"]:
        return None
    obj = parse_json(result["text"])
    values = obj.get("results") if isinstance(obj, dict) else None
    if (not isinstance(values, list) or len(values) != len(candidates)
            or not all(isinstance(v, bool) for v in values)):
        return None
    return values


def load_items():
    if not EVAL_SET.exists():
        raise SystemExit(f"Not found: {EVAL_SET}. Run build_eval_set.py first.")
    return [json.loads(l) for l in EVAL_SET.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_done():
    done = {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    return done


def write_csv(rows):
    columns = ["id", "kind", "text", "source", "original_question", "keep"]
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            for kind, key in (("paraphrase", "paraphrases"), ("near_miss", "near_misses")):
                for entry in row[key]:
                    writer.writerow([
                        row["id"], kind, entry["text"], entry["source"],
                        row["question"], "yes",
                    ])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    items = load_items()
    done = load_done()
    print(f"questions: {len(items)} | already done: {len(done)}")

    for i, item in enumerate(items, start=1):
        if item["id"] in done:
            continue

        taken = {normalize_query(item["question"])}
        existing_p = [item["paraphrase"]] if item.get("paraphrase") else []
        existing_n = [item["near_miss"]] if item.get("near_miss") else []
        for text in existing_p + existing_n:
            taken.add(normalize_query(text))

        gen = generate(build_prompt(item), model=LARGE_MODEL, system=SYSTEM, max_tokens=900)
        if gen["error"]:
            print(f"[{i}/{len(items)}] {item['id']}: generation error: {gen['error'][:80]}")
            continue
        obj = parse_json(gen["text"])
        if not isinstance(obj, dict):
            print(f"[{i}/{len(items)}] {item['id']}: unparseable output, will retry on re-run")
            continue

        paras = clean_candidates(obj.get("paraphrases"), taken)[:N_PARAPHRASES]
        if item["type"] == "off_topic":
            near = []
        else:
            near = clean_candidates(obj.get("near_misses"), taken)[:N_NEAR_MISSES]

        candidates = paras + near
        verdicts = verify(item, candidates)
        if verdicts is None:
            print(f"[{i}/{len(items)}] {item['id']}: verification failed, will retry on re-run")
            continue

        kept_p = [{"text": t, "source": "existing"} for t in existing_p]
        kept_n = [{"text": t, "source": "existing"} for t in existing_n]
        dropped = []
        for text, ok in zip(paras, verdicts[:len(paras)]):
            if ok:
                kept_p.append({"text": text, "source": "generated"})
            else:
                dropped.append({"text": text, "kind": "paraphrase", "reason": "checker says different meaning"})
        for text, ok in zip(near, verdicts[len(paras):]):
            if not ok:
                kept_n.append({"text": text, "source": "generated"})
            else:
                dropped.append({"text": text, "kind": "near_miss", "reason": "checker says same meaning"})

        row = {
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "paraphrases": kept_p,
            "near_misses": kept_n,
            "dropped": dropped,
        }
        done[item["id"]] = row
        with open(OUT_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        print(f"[{i}/{len(items)}] {item['id']} {item['type'].ljust(9)} "
              f"paraphrases {len(kept_p)}, near-misses {len(kept_n)}, dropped {len(dropped)}")

    rows = [done[item["id"]] for item in items if item["id"] in done]
    write_csv(rows)

    total_p = sum(len(r["paraphrases"]) for r in rows)
    total_n = sum(len(r["near_misses"]) for r in rows)
    total_d = sum(len(r["dropped"]) for r in rows)
    few_p = [r["id"] for r in rows if len(r["paraphrases"]) < 3]
    print("\n---- summary ----")
    print("questions done       :", len(rows), "of", len(items))
    print("paraphrases kept     :", total_p)
    print("near-misses kept     :", total_n)
    print("dropped by checker   :", total_d)
    print("questions with fewer than 3 paraphrases:", few_p if few_p else "none")
    print("review file          :", OUT_CSV)


if __name__ == "__main__":
    main()