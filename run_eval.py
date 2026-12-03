import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from src.llm import LARGE_MODEL, SMALL_MODEL, generate
from src.rag import answer

PROJECT_ROOT = Path(__file__).resolve().parent
EVAL_SET = PROJECT_ROOT / "data" / "eval" / "eval_set_v2.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"

SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
KEEP_FIELDS = (
    "answer", "status", "error", "retrieved_ids", "retrieval_scores", "sources",
    "input_tokens", "output_tokens", "cost_usd",
    "retrieval_ms", "generation_ms", "latency_ms", "retries",
)

JUDGE_SYSTEM = (
    "You are a strict grader of answers to questions about machine-learning "
    "research papers. Reply with a single JSON object and nothing else."
)


def load_items(limit):
    if not EVAL_SET.exists():
        print(f"Not found: {EVAL_SET}. Run build_eval_set.py first.")
        return []
    items = []
    for line in EVAL_SET.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items[:limit] if limit else items


def parse_json(text):
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def judge(item, candidate):
    if item["type"] == "off_topic":
        reference_part = ""
        task = (
            "The documents do NOT contain the answer to this question. A good answer "
            "says it could not find the information in the documents. Mark 'correct' "
            "if the candidate declines or says it cannot find it. Mark 'incorrect' if "
            "it gives a substantive answer anyway."
        )
    else:
        reference_part = f"Reference answer: {item['reference_answer']}\n\n"
        task = (
            "Compare the candidate answer with the reference answer. 'correct': it "
            "states the same key facts as the reference (extra detail is fine). "
            "'partial': it has some but not all of the key facts. 'incorrect': it "
            "misses or contradicts the key facts, or says it cannot find the information."
        )
    prompt = (
        f"Question: {item['question']}\n\n"
        f"{reference_part}"
        f"Candidate answer: {candidate}\n\n"
        f"{task}\n"
        'Return JSON like {"verdict": "correct", "reason": "one short sentence"}. '
        "The verdict must be one of: correct, partial, incorrect."
    )
    result = generate(prompt, model=LARGE_MODEL, system=JUDGE_SYSTEM, max_tokens=400)
    if result["error"]:
        return "judge_error", result["error"][:120]
    obj = parse_json(result["text"])
    if not isinstance(obj, dict):
        return "judge_error", "unparseable judge output"
    verdict = str(obj.get("verdict", "")).strip().lower()
    if verdict not in SCORES:
        return "judge_error", f"bad verdict: {verdict[:30]}"
    return verdict, str(obj.get("reason", ""))[:200]


def gold_recall(item, record):
    gold = set(item.get("source_chunk_ids") or [])
    if not gold or item["type"] == "off_topic":
        return None
    return len(gold & set(record["retrieved_ids"])) / len(gold)


def read_results(path):
    latest = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    row = json.loads(line)
                    latest[row["id"]] = row
                except (json.JSONDecodeError, KeyError):
                    pass
    return latest


def append_result(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def summarize(results, model):
    records = list(results.values())
    print("\n---- summary ----")
    print("model          :", model)
    print("questions      :", len(records))

    graded_all = [r for r in records if r["verdict"] in SCORES]
    for qtype in ("easy", "hard", "off_topic"):
        recs = [r for r in records if r["type"] == qtype]
        graded = [r for r in recs if r["verdict"] in SCORES]
        if recs:
            print(f"{qtype.ljust(10)} accuracy : {mean(r['score'] for r in graded):.2f}"
                  f"  ({len(graded)} graded of {len(recs)})")
    print(f"overall accuracy: {mean(r['score'] for r in graded_all):.2f}"
          f"  ({len(graded_all)} graded of {len(records)})")

    ok = [r for r in records if r["status"] in ("ok", "no_context")]
    print(f"mean latency   : {mean(r['latency_ms'] for r in ok):.0f} ms")
    print(f"mean cost      : ${mean(r['cost_usd'] for r in ok):.6f}")
    print(f"total cost     : ${sum(r['cost_usd'] for r in records):.6f}")

    recalls = [r["gold_recall"] for r in records if r.get("gold_recall") is not None]
    if recalls:
        print(f"gold chunk retrieved: {mean(recalls):.2f} (share of source chunks in top 5)")

    wrong = [r["id"] for r in records if r["verdict"] == "incorrect"]
    ungraded = [r["id"] for r in records if r["verdict"] not in SCORES]
    print("incorrect      :", wrong if wrong else "none")
    print("not graded     :", ungraded if ungraded else "none")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["large", "small"], default="large")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    parser.add_argument("--top-k", type=int, default=5, help="chunks retrieved per question")
    parser.add_argument("--types", default="easy,hard,off_topic", help="comma list of question types to run")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    items = load_items(args.limit)
    wanted = set(args.types.split(","))
    items = [i for i in items if i["type"] in wanted]
    if not items:
        return

    model = LARGE_MODEL if args.model == "large" else SMALL_MODEL
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.top_k == 5 else f"_k{args.top_k}"
    out_path = RESULTS_DIR / f"eval_{args.model}{suffix}.jsonl"

    results = read_results(out_path)
    done = {rid for rid, r in results.items() if r.get("verdict") in SCORES}
    print(f"model: {model} | questions: {len(items)} | already done: {len(done)}")

    for i, item in enumerate(items, start=1):
        if item["id"] in done:
            continue

        record = answer(item["question"], model=model, top_k=args.top_k, log=False)
        verdict, reason = "no_answer", record["error"] or record["status"]
        if record["answer"]:
            verdict, reason = judge(item, record["answer"])

        row = {
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "reference_answer": item["reference_answer"],
            "model": model,
            "verdict": verdict,
            "score": SCORES.get(verdict),
            "judge_reason": reason,
            "gold_recall": gold_recall(item, record),
        }
        for key in KEEP_FIELDS:
            row[key] = record[key]
        append_result(out_path, row)

        print(
            f"[{i}/{len(items)}] {item['id']} {item['type'].ljust(9)} "
            f"{verdict.ljust(11)} {record['latency_ms']:6.0f} ms  ${record['cost_usd']:.6f}"
        )

    summarize(read_results(out_path), model)
    print("results file   :", out_path)


if __name__ == "__main__":
    main()
