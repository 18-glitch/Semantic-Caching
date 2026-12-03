import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
SPLIT_FILE = PROJECT_ROOT / "data" / "eval" / "split_router.json"

SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
NOT_FOUND_PHRASES = ("could not find", "couldn't find", "cannot find", "can't find", "not find")


def load(path):
    if not path.exists():
        raise SystemExit(f"Not found: {path}")
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[row["id"]] = row
    return latest


# (model, top_k) -> results; top-10 exists for easy and hard questions only
RESULTS = {
    ("large", 5): load(RESULTS_DIR / "eval_large.jsonl"),
    ("small", 5): load(RESULTS_DIR / "eval_small.jsonl"),
    ("large", 10): load(RESULTS_DIR / "eval_large_k10.jsonl"),
    ("small", 10): load(RESULTS_DIR / "eval_small_k10.jsonl"),
}
CONFIGS = list(RESULTS)
TYPE = {q: r["type"] for q, r in RESULTS[("large", 5)].items()}
fallbacks = {"count": 0}


def row(cfg, q):
    r = RESULTS[cfg].get(q)
    if r is None:
        fallbacks["count"] += 1  # off-topic questions were not run at top-10
        r = RESULTS[(cfg[0], 5)][q]
    return r


def score(r):
    return SCORES.get(r.get("verdict"), 0.0)


def cost(r):
    return r.get("cost_usd") or 0.0


def refused(r):
    text = (r.get("answer") or "").lower()
    return any(p in text for p in NOT_FOUND_PHRASES)


def top_sim(q):
    scores = RESULTS[("large", 5)][q].get("retrieval_scores") or []
    return max(scores) if scores else 0.0


# ---- policies: each returns (score, cost, large-model answers used) ----
def fixed(cfg):
    def policy(q):
        r = row(cfg, q)
        return score(r), cost(r), 1 if cfg[0] == "large" else 0
    return policy


def retry_deeper(q):
    a = row(("small", 5), q)
    if refused(a):
        b = row(("small", 10), q)
        return score(b), cost(a) + cost(b), 0
    return score(a), cost(a), 0


def escalate_large(q):
    a = row(("small", 5), q)
    if refused(a):
        b = row(("large", 10), q)
        return score(b), cost(a) + cost(b), 1
    return score(a), cost(a), 0


def oracle(q):
    best = None
    for cfg in CONFIGS:
        r = row(cfg, q)
        key = (-score(r), cost(r))
        if best is None or key < best[0]:
            best = (key, cfg, r)
    _, cfg, r = best
    return score(r), cost(r), 1 if cfg[0] == "large" else 0


def with_skip(base, bar):
    def policy(q):
        if top_sim(q) < bar:
            return (1.0 if TYPE[q] == "off_topic" else 0.0), 0.0, 0
        return base(q)
    return policy


def mean(values):
    return sum(values) / len(values) if values else None


def evaluate(ids, policy):
    scores, costs, large_calls = [], [], 0
    by_type = {}
    for q in ids:
        s, c, l = policy(q)
        scores.append(s)
        costs.append(c)
        large_calls += l
        by_type.setdefault(TYPE[q], []).append(s)
    return {
        "acc": mean(scores), "cost": mean(costs), "large": large_calls,
        "easy": mean(by_type.get("easy", [])), "hard": mean(by_type.get("hard", [])),
    }


def fmt(value):
    return "n/a" if value is None else f"{value:.2f}"


def table(title, ids, policies):
    print(f"\n---- {title} ({len(ids)} questions) ----")
    print("policy".ljust(40), "acc".rjust(5), "easy".rjust(5), "hard".rjust(5),
          "mean cost".rjust(11), "vs large-5".rjust(11), "large".rjust(6))
    base = evaluate(ids, fixed(("large", 5)))["cost"]
    for name, policy in policies:
        m = evaluate(ids, policy)
        saving = 1 - m["cost"] / base if base else 0.0
        print(name.ljust(40), fmt(m["acc"]).rjust(5), fmt(m["easy"]).rjust(5),
              fmt(m["hard"]).rjust(5), f"${m['cost']:.6f}".rjust(11),
              f"{saving:+.0%}".rjust(11), str(m["large"]).rjust(6))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ungraded = [(cfg, q) for cfg, rows in RESULTS.items() for q, r in rows.items()
                if r.get("verdict") not in SCORES]
    if ungraded:
        print("warning: ungraded answers (counted as 0):", ungraded)

    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    have = set(RESULTS[("large", 5)]) & set(RESULTS[("small", 5)])
    dev = [q for q in split["dev"] if q in have]
    test = [q for q in split["test"] if q in have]

    # skip bar: the middle of the gap between off-topic and on-topic retrieval on DEV
    dev_off = sorted(top_sim(q) for q in dev if TYPE[q] == "off_topic")
    dev_on = sorted(top_sim(q) for q in dev if TYPE[q] != "off_topic")
    bar = round((dev_off[-1] + dev_on[0]) / 2, 2)
    print(f"dev top similarity: off-topic up to {dev_off[-1]:.2f}, on-topic from {dev_on[0]:.2f}")
    print(f"skip bar = middle of that gap = {bar:.2f}")

    policies = [
        ("always large, top-5", fixed(("large", 5))),
        ("always small, top-5", fixed(("small", 5))),
        ("always large, top-10", fixed(("large", 10))),
        ("always small, top-10", fixed(("small", 10))),
        ("skip + large, top-5", with_skip(fixed(("large", 5)), bar)),
        ("skip + small, top-5", with_skip(fixed(("small", 5)), bar)),
        ("skip + small, top-10", with_skip(fixed(("small", 10)), bar)),
        ("skip + small-5, retry small-10 on refusal", with_skip(retry_deeper, bar)),
        ("skip + small-5, escalate large-10 on refusal", with_skip(escalate_large, bar)),
        ("skip + oracle (best of 4 configs)", with_skip(oracle, bar)),
    ]
    table("TEST, the numbers to report", test, policies)
    table("DEV", dev, policies)
    table("ALL questions together", sorted(have), policies)

    skipped = [q for q in test if top_sim(q) < bar]
    wrong = [q for q in skipped if TYPE[q] != "off_topic"]
    print(f"\ntest questions skipped: {len(skipped)} (on-topic wrongly skipped: {wrong if wrong else 'none'})")
    print("answers taken from top-5 as a stand-in for missing top-10 (off-topic only):", fallbacks["count"])
    print("acc = overall accuracy | easy / hard = accuracy on those types | large = large-model answers used")


if __name__ == "__main__":
    main()
