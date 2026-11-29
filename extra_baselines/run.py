import argparse
import json
import re
import sys
import time
from pathlib import Path

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.data import load_pooled_corpus_and_questions
from common.eval import exact_match, f1_score
from common.generate import ollama_generate, openai_generate
from common.qdrant_index import QdrantIndex

OUT = Path(__file__).resolve().parent.parent / "results" / "extra_baselines"


def make_llm(gen_name, config):
    def llm(prompt):
        for attempt in range(4):
            try:
                if gen_name == "openai":
                    return openai_generate(prompt, config["generators"]["openai"]["model"])
                c = config["generators"]["ollama"]
                return ollama_generate(prompt, c["model"], c["url"])
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
    return llm


def fmt(passages):
    return "\n".join(f"[{i+1}] {p['text']}" for i, p in enumerate(passages))


def add(passages, new):
    seen = {p["title"] for p in passages}
    return passages + [p for p in new if p["title"] not in seen]


# Each method returns (passages, llm_calls, retrievals); the final answer is written by the
# same prompt for every method (and for Vanilla RAG), so only the retrieval strategy differs.

def ircot(q, retrieve, llm, k, T=4):
    P, thoughts, calls, rets = retrieve(q, k), [], 0, 1
    for _ in range(T):
        t = llm(
            "Answer the question by reasoning one short sentence at a time. If you can already "
            "give the answer, write 'So the answer is: <answer>'.\n\n"
            f"Passages:\n{fmt(P)}\n\nQuestion: {q}\nReasoning so far: {' '.join(thoughts)}\nNext sentence:"
        )
        calls += 1
        t = t.strip().split("\n")[0]
        thoughts.append(t)
        if "answer is" in t.lower():
            break
        P, rets = add(P, retrieve(t, k)), rets + 1
    return P, calls, rets


def itergen(q, retrieve, llm, k, T=2):
    P, calls, rets = retrieve(q, k), 0, 1
    for _ in range(T - 1):
        g = llm(
            "Answer the question using the passages. Think briefly, then give the answer.\n\n"
            f"Passages:\n{fmt(P)}\n\nQuestion: {q}\nAnswer:"
        )
        calls += 1
        P, rets = add(P, retrieve(f"{q} {g}", k)), rets + 1
    return P, calls, rets


def selfask(q, retrieve, llm, k, T=4):
    P, hist, calls, rets = [], "", 0, 0
    for _ in range(T):
        out = llm(
            "Decompose the question into follow-up questions. Reply with exactly one line, either\n"
            "Follow up: <question>\nor, when you can answer,\nSo the final answer is: <answer>\n\n"
            f"Question: {q}\n{hist}Next line:"
        )
        calls += 1
        m = re.match(r"\s*follow[- ]?up:\s*(.+)", out.strip().split("\n")[0], re.I)
        if not m:
            break
        sub = m.group(1).strip()
        ps = retrieve(sub, k)
        rets += 1
        P = add(P, ps)
        ans = llm(
            "Answer using only the passages. Give a short answer.\n\n"
            f"Passages:\n{fmt(ps)}\n\nQuestion: {sub}\nAnswer:"
        )
        calls += 1
        hist += f"Follow up: {sub}\nIntermediate answer: {ans.strip()}\n"
    if not P:
        P, rets = retrieve(q, k), rets + 1
    return P, calls, rets


def react(q, retrieve, llm, k, T=5):
    P, trace, calls, rets = [], "", 0, 0
    for _ in range(T):
        out = llm(
            "Solve the question by alternating Thought and Action. Actions: Search[query] retrieves "
            "passages; Finish[answer] ends. Output exactly one Thought and one Action.\n\n"
            f"Question: {q}\n{trace}Thought:"
        )
        calls += 1
        m = re.search(r"Action:\s*(Search|Finish)\[(.*?)\]", out, re.S | re.I)
        if not m or m.group(1).lower() == "finish":
            break
        qry = m.group(2).strip()
        ps = retrieve(qry, k)
        rets += 1
        P = add(P, ps)
        obs = " ".join(f"{p['title']}: {p['text'][:150]}" for p in ps[:3])
        trace += f"Thought: {out.split('Action:')[0].strip()}\nAction: Search[{qry}]\nObservation: {obs}\n"
    if not P:
        P, rets = retrieve(q, k), rets + 1
    return P, calls, rets


METHODS = {"ircot": ircot, "itergen": itergen, "selfask": selfask, "react": react}


def final_prompt(q, passages):
    return (
        "Answer the question using only the passages below. Give a short, direct answer with no "
        f"explanation.\n\nPassages:\n{fmt(passages)}\n\nQuestion: {q}\nAnswer:"
    )


def run(config, n, methods, generators, ks):
    corpus, questions = load_pooled_corpus_and_questions(config["dataset"]["seed"], n)
    index = QdrantIndex(config["qdrant"], config["embedding"]["model"])
    index.build(corpus)
    for method in methods:
        d = OUT / method
        d.mkdir(parents=True, exist_ok=True)
        for g in generators:
            llm = make_llm(g, config)
            for k in ks:
                f = d / f"{g}_k{k}.jsonl"
                done = {json.loads(l)["id"] for l in open(f)} if f.exists() else set()
                with open(f, "a") as out:
                    for qu in tqdm(questions, desc=f"{method} {g} k={k}"):
                        if qu["id"] in done:
                            continue
                        t0 = time.time()
                        P, calls, rets = METHODS[method](qu["question"], index.retrieve, llm, k)
                        ans = llm(final_prompt(qu["question"], P))
                        out.write(json.dumps({
                            "id": qu["id"], "question": qu["question"], "gold_answer": qu["answer"],
                            "n_passages": len(P), "llm_calls": calls + 1, "retrievals": rets,
                            "seconds": time.time() - t0, "generated_answer": ans,
                            "em": exact_match(ans, qu["answer"]), "f1": f1_score(ans, qu["answer"]),
                        }) + "\n")
                        out.flush()
                rows = [json.loads(l) for l in open(f)]
                mean = lambda key: sum(r[key] for r in rows) / len(rows)
                summary = {"method": method, "generator": g, "k": k, "n": len(rows),
                           **{key: mean(key) for key in ("em", "f1", "llm_calls", "retrievals", "n_passages", "seconds")}}
                json.dump(summary, open(d / f"{g}_k{k}_summary.json", "w"), indent=2)
                print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--generators", nargs="+", default=["openai", "ollama"], choices=["ollama", "openai"])
    ap.add_argument("--k", nargs="+", type=int, default=[5, 10])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "config.yaml"))
    run(cfg, a.n or cfg["dataset"]["d_common_size"], a.methods, a.generators, a.k)
