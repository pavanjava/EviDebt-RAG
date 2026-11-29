"""Compare final-context rules on the saved DEV episodes (generator calls only).
Rules are fixed in advance (below); the winner is chosen on dev, then used once on D_common.
Usage: python evidebt_rag/dev_eval_context.py --k 5"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.eval import exact_match, f1_score
from evidebt_rag.run import generate

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--generator", default="openai")
a = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent
cfg = yaml.safe_load(open(ROOT / "config.yaml"))
eps = [json.loads(l) for l in open(ROOT / "results/evidebt_rag/dev" / f"{a.generator}_k{a.k}_episodes.jsonl")]


def best_psup(ep):
    """title -> (max p_sup over active obligations, text), in first-seen order."""
    d = {}
    for o in ep["obligations"]:
        for p in o["passages"]:
            if p["title"] not in d or p["p_sup"] > d[p["title"]][0]:
                d[p["title"]] = (p["p_sup"], p["text"])
    return d


def resolved_union(ep):
    src = [o for o in ep["obligations"] if o["resolved"]] or ep["obligations"]
    seen, out = set(), []
    for o in src:
        for p in o["passages"]:
            if p["title"] not in seen:
                seen.add(p["title"]); out.append((p["p_sup"], p["text"]))
    return out


def rule_all(ep):
    return [t for _, t in resolved_union(ep)]


def rule_sup(tau):
    def f(ep):
        ranked = sorted(best_psup(ep).values(), key=lambda x: -x[0])
        kept = [t for s, t in ranked if s >= tau]
        return kept or [t for _, t in ranked[:3]]
    return f


def rule_top(m):
    return lambda ep: [t for _, t in sorted(best_psup(ep).values(), key=lambda x: -x[0])[:m]]


RULES = {"resolved_all (current)": rule_all, "sup>=0.3": rule_sup(0.3), "sup>=0.5": rule_sup(0.5),
         "sup>=0.7": rule_sup(0.7), "top3 by support": rule_top(3), "top5 by support": rule_top(5)}


def prompt(q, texts):
    ctx = "\n".join(f"[{i+1}] {t}" for i, t in enumerate(texts))
    return ("Answer the question using only the passages below. Give a short, direct answer with no "
            f"explanation.\n\nPassages:\n{ctx}\n\nQuestion: {q}\nAnswer:")


def score(rule):
    def one(ep):
        texts = rule(ep)
        ans = generate(a.generator, cfg, prompt(ep["question"], texts))
        return exact_match(ans, ep["gold"]), f1_score(ans, ep["gold"]), len(texts)
    with ThreadPoolExecutor(8) as ex:
        r = list(ex.map(one, eps))
    n = len(r)
    return sum(x[0] for x in r) / n, sum(x[1] for x in r) / n, sum(x[2] for x in r) / n


print(f"dev episodes: {len(eps)}  (generator={a.generator}, k={a.k})")
print(f"{'rule':26}{'EM':>7}{'F1':>7}{'ctx size':>10}")
res = {}
for name, rule in RULES.items():
    em, f1, size = score(rule)
    res[name] = {"em": em, "f1": f1, "ctx": size}
    print(f"{name:26}{em:7.3f}{f1:7.3f}{size:10.1f}")
json.dump(res, open(ROOT / "results/evidebt_rag/dev" / f"{a.generator}_k{a.k}_context_rules.json", "w"), indent=2)
