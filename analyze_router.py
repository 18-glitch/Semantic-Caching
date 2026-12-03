import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS = PROJECT_ROOT / "results"
SPLIT_FILE = PROJECT_ROOT / "data" / "eval" / "split.json"

SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
NOT_FOUND_PHRASES = ("could not find", "couldn't find", "cannot find", "can't find", "not find")


def load(path):
    if not path.exists():
        raise SystemExit(f"Not found: {path}. Run run_eval.py for both models first.")
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[row["id"]] = row
    return latest


large = load(RESULTS / "eval_large.jsonl")
small = load(RESULTS / "eval_small.jsonl")


def score(row):
    return SCORES.get(row.get("verdict"), 0.0)


def cost(row):
    return row.get("cost_usd") or 0.0


def refused(row):
    text = (row.get("answer") or "").lower()
    return any(p in text for p in NOT_FOUND_PHRASES)


def top_sim(qid):
    scores = large[qid].get("retrieval_scores") or []
    return max(scores) if scores else 0.0


# ---- policies: each returns (score, cost, calls to the large model) ----
def p_large(q):
    return score(large[q]), cost(large[q]), 1


def p_small(q):
    return score(small[q]), cost(small[q]), 0


def p_cascade(q):
    if refused(small[q]):
        return score(large[q]), cost(small[q]) + cost(large[q]), 1
    return score(small[q]), cost(small[q]), 0


def p_oracle(q):
    if score(small[q]) >= score(large[q]):
        return score(small[q]), cost(small[q]), 0
    return score(large[q]), cost(large[q]), 1


def with_skip(base, bar):
    def policy(q):
        if top_sim(q) < bar:
            # the canned "not found" answer is right only for off-topic questions
            return (1.0 if large[q]["type"] == "off_topic" else 0.0), 0.0, 0
        return base(q)
    return policy


def evaluate(ids, policy):
    total_score = total_cost = calls = 0.0
    for q in ids:
        s, c, l = policy(q)
        total_score += s
        total_cost += c
        calls += l
    n = len(ids)
    return total_score / n, total_cost / n, int(calls)


def table(title, ids, policies):
    print(f"\n---- {title} ({len(ids)} questions) ----")
    print("policy".ljust(28), "accuracy".rjust(9), "mean cost".rjust(11),
          "vs large".rjust(9), "large calls".rjust(12))
    base_cost = evaluate(ids, p_large)[1]
    for name, policy in policies:
        acc, mean_cost, calls = evaluate(ids, policy)
        saving = 1 - mean_cost / base_cost if base_cost else 0.0
        print(name.ljust(28), f"{acc:.2f}".rjust(9), f"${mean_cost:.6f}".rjust(11),
              f"{saving:+.0%}".rjust(9), str(calls).rjust(12))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    dev = [q for q in split["dev"] if q in large and q in small]
    test = [q for q in split["test"] if q in large and q in small]

    # ---- choose the skip bar on dev only ----
    dev_off = sorted(top_sim(q) for q in dev if large[q]["type"] == "off_topic")
    dev_on = sorted(top_sim(q) for q in dev if large[q]["type"] != "off_topic")
    print("top retrieval similarity on DEV questions")
    print(f"  off-topic ({len(dev_off)}): lowest {dev_off[0]:.2f}, highest {dev_off[-1]:.2f}")
    print(f"  on-topic  ({len(dev_on)}): lowest {dev_on[0]:.2f}, highest {dev_on[-1]:.2f}")
    print("\nbar    off-topic skipped   on-topic wrongly skipped")
    chosen = None
    for i in range(30, 71):
        bar = i / 100
        wrong = sum(1 for v in dev_on if v < bar)
        caught = sum(1 for v in dev_off if v < bar)
        if i % 5 == 0:
            print(f"{bar:.2f}   {caught:4d} / {len(dev_off):2d}           {wrong:4d} / {len(dev_on):2d}")
        if wrong == 0:
            chosen = bar
    if chosen is None:
        chosen = 0.30
    print(f"\nchosen skip bar (highest with no on-topic question wrongly skipped on dev): {chosen:.2f}")

    policies = [
        ("always large", p_large),
        ("always small", p_small),
        ("skip + large", with_skip(p_large, chosen)),
        ("skip + small", with_skip(p_small, chosen)),
        ("skip + cascade (small, then large)", with_skip(p_cascade, chosen)),
        ("oracle (cheapest correct model)", p_oracle),
    ]
    table("DEV, used to choose the bar", dev, policies)
    table("TEST, the numbers to report", test, policies)

    skipped = [q for q in test if top_sim(q) < chosen]
    wrong_skips = [q for q in skipped if large[q]["type"] != "off_topic"]
    print(f"\ntest questions skipped: {len(skipped)} (on-topic wrongly skipped: {wrong_skips if wrong_skips else 'none'})")
    refusals = [q for q in test if top_sim(q) >= chosen and refused(small[q])]
    print(f"test questions where the small model refused although retrieval was strong enough: {refusals if refusals else 'none'}")


if __name__ == "__main__":
    main()
