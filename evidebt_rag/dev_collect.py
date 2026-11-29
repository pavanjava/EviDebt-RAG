"""Run EviDebt-RAG on a DEV set (validation questions 200-299 of the seeded shuffle, disjoint from
D_common) and save each episode with per-passage verifier scores, so that context-selection rules
can be compared offline with only generator calls.  Usage: python evidebt_rag/dev_collect.py --k 5"""
import argparse
import json
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.data import load_pooled_corpus_and_questions
from common.qdrant_index import QdrantIndex
from evidebt_rag.controller import RhoTracker, run_episode
from evidebt_rag.debt import is_resolved
from evidebt_rag.obligations import extract_obligations
from evidebt_rag.verifier import Verifier

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--generator", default="openai")
ap.add_argument("--start", type=int, default=200)
ap.add_argument("--n", type=int, default=100)
a = ap.parse_args()

cfg = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "config.yaml"))
_, questions = load_pooled_corpus_and_questions(cfg["dataset"]["seed"], a.start + a.n)
dev = questions[a.start:a.start + a.n]
index = QdrantIndex(cfg["qdrant"], cfg["embedding"]["model"])
verifier = Verifier(seeds=cfg["sure_rag"]["seeds"])
ed = dict(cfg["evidebt_rag"], retrieve_k=a.k)
rho = RhoTracker(["retrieve", "reformulate", "decompose", "counter_retrieve", "verify"])

out = Path(__file__).resolve().parent.parent / "results" / "evidebt_rag" / "dev"
out.mkdir(parents=True, exist_ok=True)
path = out / f"{a.generator}_k{a.k}_episodes.jsonl"
done = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()

with open(path, "a") as f:
    for q in tqdm(dev, desc="dev episodes"):
        if q["id"] in done:
            continue
        obs = extract_obligations(q["question"], a.generator, cfg)
        obs, traj, outcome = run_episode(q["question"], obs, index.retrieve, verifier, rho, ed, a.generator, cfg)
        rec = []
        for o in obs:
            if not o.get("active", True):
                continue
            probs = verifier.predict(q["question"], o["statement"], o["passages"])
            rec.append({
                "statement": o["statement"], "resolved": bool(is_resolved(o, ed["theta_s"], ed["theta_r"], ed["theta_u"])),
                "s": o["s"], "r": o["r"], "u": o["u"],
                "passages": [{"title": p["title"], "text": p["text"], "p_sup": pr[0], "p_ref": pr[1], "p_neu": pr[2]}
                             for p, pr in zip(o["passages"], probs)],
            })
        f.write(json.dumps({"id": q["id"], "question": q["question"], "gold": q["answer"],
                            "outcome": outcome, "steps": len(traj) - 1, "obligations": rec}) + "\n")
        f.flush()
