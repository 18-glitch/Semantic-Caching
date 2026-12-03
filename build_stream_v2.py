import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.cache import normalize_query

PROJECT_ROOT = Path(__file__).resolve().parent
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
EVAL_SET = EVAL_DIR / "eval_set.jsonl"
VARIANTS_CSV = EVAL_DIR / "variants_reviewed.csv"
SPLIT_FILE = EVAL_DIR / "split.json"
DEV_PAIRS = EVAL_DIR / "dev_pairs.jsonl"
STREAM_V2 = EVAL_DIR / "stream_v2.jsonl"

SEED = 11
STREAM_LENGTH = 400
ZIPF_S = 1.0
P_ORIGINAL, P_NOISY, P_PARAPHRASE = 0.25, 0.10, 0.50  # the remaining 0.15 are near-misses
OTHER_NEGATIVES_PER_QUESTION = 3
PARA_PARA_PAIRS_PER_QUESTION = 3
PARA_NEAR_PAIRS_PER_QUESTION = 2
DROP_WORDS = {"no", "n", "false", "0", "drop"}


def read_csv(path):
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=encoding, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise SystemExit("Could not read the CSV. Save it as 'CSV UTF-8'.")


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_items():
    if not EVAL_SET.exists():
        raise SystemExit(f"Not found: {EVAL_SET}. Run build_eval_set.py first.")
    items = [json.loads(l) for l in EVAL_SET.read_text(encoding="utf-8").splitlines() if l.strip()]
    return items


def unique(texts, taken):
    out = []
    for text in texts:
        key = normalize_query(text)
        if key and key not in taken:
            taken.add(key)
            out.append(text)
    return out


def load_pools(items):
    pools = {i["id"]: {"paraphrases": [], "near_misses": []} for i in items}
    ids_in_csv = set()
    if VARIANTS_CSV.exists():
        for row in read_csv(VARIANTS_CSV):
            rid = (row.get("id") or "").strip()
            if rid not in pools:
                continue
            ids_in_csv.add(rid)
            if (row.get("keep") or "").strip().lower() in DROP_WORDS:
                continue
            key = {"paraphrase": "paraphrases", "near_miss": "near_misses"}.get(row.get("kind"))
            if key and (row.get("text") or "").strip():
                pools[rid][key].append(row["text"].strip())
    else:
        print(f"Warning: {VARIANTS_CSV.name} not found, using only the reviewed variants in eval_set.jsonl")

    for item in items:
        pool = pools[item["id"]]
        if item["id"] not in ids_in_csv:
            if item.get("paraphrase"):
                pool["paraphrases"].append(item["paraphrase"])
            if item.get("near_miss"):
                pool["near_misses"].append(item["near_miss"])
        taken = {normalize_query(item["question"])}
        pool["paraphrases"] = unique(pool["paraphrases"], taken)
        pool["near_misses"] = unique(pool["near_misses"], taken)
    return pools


def split_ids(items, rng):
    by_type = defaultdict(list)
    for item in items:
        by_type[item["type"]].append(item["id"])
    dev, test = [], []
    for qtype in sorted(by_type):
        ids = sorted(by_type[qtype])
        rng.shuffle(ids)
        n_dev = len(ids) // 2
        dev += ids[:n_dev]
        test += ids[n_dev:]
    return sorted(dev), sorted(test)


def build_dev_pairs(by_id, pools, dev_ids, rng):
    pairs = []

    def add(a, b, label, kind, id_a, id_b):
        pairs.append({"a": a, "b": b, "label": label, "kind": kind, "id_a": id_a, "id_b": id_b})

    for qid in dev_ids:
        question = by_id[qid]["question"]
        paras = pools[qid]["paraphrases"]
        nears = pools[qid]["near_misses"]

        for p in paras:
            add(question, p, 1, "question_paraphrase", qid, qid)
        for n in nears:
            add(question, n, 0, "question_near_miss", qid, f"{qid}#nm")

        if len(paras) >= 2:
            combos = [(a, b) for i, a in enumerate(paras) for b in paras[i + 1:]]
            for a, b in rng.sample(combos, min(PARA_PARA_PAIRS_PER_QUESTION, len(combos))):
                add(a, b, 1, "paraphrase_paraphrase", qid, qid)
        if paras and nears:
            combos = [(p, n) for p in paras for n in nears]
            for p, n in rng.sample(combos, min(PARA_NEAR_PAIRS_PER_QUESTION, len(combos))):
                add(p, n, 0, "paraphrase_near_miss", qid, f"{qid}#nm")

        others = [o for o in dev_ids if o != qid]
        for other in rng.sample(others, min(OTHER_NEGATIVES_PER_QUESTION, len(others))):
            add(question, by_id[other]["question"], 0, "other_question", qid, other)
    return pairs


def noisy(query, rng):
    choice = rng.choice(("lower", "upper", "spaces", "no_punct", "extra_punct"))
    if choice == "lower":
        return query.lower()
    if choice == "upper":
        return query.upper()
    if choice == "spaces":
        return "  ".join(query.split(" "))
    if choice == "no_punct":
        return query.rstrip("?.! ")
    return query.rstrip("?.! ") + "??"


def build_stream(by_id, pools, test_ids, rng):
    order = sorted(test_ids)
    rng.shuffle(order)
    weight = {qid: 1.0 / (rank + 1) ** ZIPF_S for rank, qid in enumerate(order)}

    def pick(candidates):
        return rng.choices(candidates, weights=[weight[q] for q in candidates], k=1)[0]

    with_paraphrase = [q for q in order if pools[q]["paraphrases"]]
    with_near_miss = [q for q in order if pools[q]["near_misses"]]

    stream = []
    for i in range(STREAM_LENGTH):
        r = rng.random()
        if r < P_ORIGINAL:
            variant = "original"
        elif r < P_ORIGINAL + P_NOISY:
            variant = "noisy"
        elif r < P_ORIGINAL + P_NOISY + P_PARAPHRASE:
            variant = "paraphrase"
        else:
            variant = "near_miss"

        if variant == "near_miss" and not with_near_miss:
            variant = "paraphrase"
        if variant == "paraphrase" and not with_paraphrase:
            variant = "original"

        if variant == "near_miss":
            qid = pick(with_near_miss)
        elif variant == "paraphrase":
            qid = pick(with_paraphrase)
        else:
            qid = pick(order)

        question = by_id[qid]["question"]
        pool = pools[qid]
        intent = qid
        if variant == "original":
            query = question
        elif variant == "noisy":
            query = noisy(question, rng)
        elif variant == "paraphrase":
            query = rng.choice(pool["paraphrases"])
        else:
            idx = rng.randrange(len(pool["near_misses"]))
            query = pool["near_misses"][idx]
            intent = f"{qid}#nm{idx}"
        stream.append({"i": i, "base_id": qid, "intent": intent, "variant": variant, "query": query})
    return stream


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    items = load_items()
    by_id = {i["id"]: i for i in items}
    pools = load_pools(items)
    rng = random.Random(SEED)

    dev_ids, test_ids = split_ids(items, rng)
    if not dev_ids or not test_ids:
        raise SystemExit("Split produced an empty dev or test set.")
    SPLIT_FILE.write_text(json.dumps({"dev": dev_ids, "test": test_ids}, indent=2), encoding="utf-8")

    pairs = build_dev_pairs(by_id, pools, dev_ids, rng)
    write_jsonl(DEV_PAIRS, pairs)

    stream = build_stream(by_id, pools, test_ids, rng)
    write_jsonl(STREAM_V2, stream)

    type_of = {i["id"]: i["type"] for i in items}
    print("---- split ----")
    print("dev questions :", len(dev_ids), dict(Counter(type_of[i] for i in dev_ids)))
    print("test questions:", len(test_ids), dict(Counter(type_of[i] for i in test_ids)))

    print("\n---- dev pairs (for tuning the threshold) ----")
    print("total pairs   :", len(pairs), "| positives:", sum(p["label"] for p in pairs),
          "| negatives:", sum(1 - p["label"] for p in pairs))
    for kind, count in sorted(Counter(p["kind"] for p in pairs).items()):
        print(f"  {kind.ljust(24)} {count}")

    print("\n---- test stream ----")
    print("queries       :", len(stream), "over", len({s["base_id"] for s in stream}), "test questions")
    for variant, count in sorted(Counter(s["variant"] for s in stream).items()):
        print(f"  {variant.ljust(12)} {count}")
    distinct = {normalize_query(s["query"]) for s in stream}
    known = {normalize_query(by_id[i]["question"]) for i in test_ids}
    print("distinct query strings:", len(distinct),
          f"(about {len(distinct - known)} need a new LLM answer, the rest are already measured)")
    no_near = [i for i in test_ids if not pools[i]["near_misses"] and type_of[i] != "off_topic"]
    print("test questions without a near-miss:", no_near if no_near else "none")
    print("\nfiles:", SPLIT_FILE.name, DEV_PAIRS.name, STREAM_V2.name)


if __name__ == "__main__":
    main()
