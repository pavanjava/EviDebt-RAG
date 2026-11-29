"""Results tables + paired bootstrap significance, read straight from the per-question result files.
Writes analysis/stats_report.md and paper/tables_results.tex.  Unfinished runs show as '--'."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
SETTINGS = [
    ("hotpotqa", "gpt-4o-mini", 5), ("hotpotqa", "gpt-4.1", 5),
    ("hotpotqa", "claude-haiku-4-5-20251001", 5), ("hotpotqa", "claude-sonnet-5", 5),
    ("hotpotqa", "gpt-4o-mini", 10), ("2wiki", "gpt-4o-mini", 5), ("2wiki", "gpt-4o-mini", 10),
]
SHORT = {"gpt-4o-mini": "GPT-4o-mini", "gpt-4.1": "GPT-4.1", "claude-haiku-4-5-20251001": "Haiku 4.5", "claude-sonnet-5": "Sonnet 5"}
METHODS = [  # (label, key)
    ("Vanilla RAG", "vanilla_rag"), ("PyRAG", "pyrag"), ("AB-RAG", "ab_rag"), ("SURE-RAG", "sure_rag"),
    ("IRCoT", "extra_baselines/ircot"), ("Iter-RetGen", "extra_baselines/itergen"),
    ("Self-Ask", "extra_baselines/selfask"), ("ReAct", "extra_baselines/react"),
    ("EviDebt-RAG, original context", "evidebt_v1"), ("EviDebt-RAG (ours)", "evidebt_rag"),
]
OURS = "evidebt_rag"
B = 10000
rng = np.random.default_rng(0)


def path(ds, model, key, k):
    if key == "evidebt_v1":  # original context rule, evaluated on gpt-4o-mini / HotpotQA only
        return R / f"evidebt_rag/tier_b/openai_k{k}_round4_newverifier.jsonl" if (ds, model) == ("hotpotqa", "gpt-4o-mini") else None
    tail = "tier_b/" if key == "evidebt_rag" else ""
    if ds == "hotpotqa" and model == "gpt-4o-mini":  # earlier runs live at legacy paths
        if key == "evidebt_rag":
            return R / f"runs/hotpotqa/gpt-4o-mini/evidebt_rag/tier_b/openai_k{k}.jsonl"
        return R / f"{key}/openai_k{k}.jsonl"
    if ds == "2wiki" and key in ("vanilla_rag", "pyrag"):  # first 2Wiki runs, before --model existed
        return R / f"2wiki/{key}/openai_k{k}.jsonl"
    return R / f"runs/{ds}/{model}/{key}/{tail}openai_k{k}.jsonl"


def load(p):
    if p is None or not p.exists():
        return None
    rows = {r["id"]: r for r in map(json.loads, open(p))}
    return rows if len(rows) == 200 else None


def boot_ci(x):
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def diff(a, b):
    d = (a - b)[rng.integers(0, len(a), (B, len(a)))].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return (a - b).mean(), lo, hi, min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))


def summary_cost(ds, model, key, k):
    p = path(ds, model, key, k)
    if p is None:
        return None
    s = p.with_name(p.stem + "_summary.json")
    return json.load(open(s)) if s.exists() else None


def main():
    data, md = {}, []
    for ds, model, k in SETTINGS:
        S = {key: load(path(ds, model, key, k)) for _, key in METHODS}
        data[(ds, model, k)] = S
        ours = S[OURS]
        md.append(f"\n## {ds} | {model} | k={k}\n\n| Method | EM [95% CI] | F1 [95% CI] | EM diff (ours - method) [95% CI] | p |\n|---|---|---|---|---|")
        for label, key in METHODS:
            rows = S[key]
            if rows is None:
                md.append(f"| {label} | -- | | | |")
                continue
            ids = sorted(rows)
            em = np.array([rows[i]["em"] for i in ids], float)
            f1 = np.array([rows[i]["f1"] for i in ids], float)
            e, f = boot_ci(em), boot_ci(f1)
            line = f"| {label} | {em.mean():.3f} [{e[0]:.3f}, {e[1]:.3f}] | {f1.mean():.3f} [{f[0]:.3f}, {f[1]:.3f}] |"
            if key == OURS or ours is None:
                line += " - | - |"
            else:
                d, lo, hi, p = diff(np.array([ours[i]["em"] for i in ids], float), em)
                line += f" {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.3f} |"
            md.append(line)
    (ROOT / "analysis" / "stats_report.md").write_text("\n".join(md))

    def val(S, key, m):
        rows = S[key]
        return None if rows is None else float(np.mean([r[m] for r in rows.values()]))

    def table(title, label, settings, caption):
        cols = [(s, m) for s in settings for m in ("em", "f1")]
        best = {}
        for s, m in cols:
            vs = [val(data[s], key, m) for _, key in METHODS if key != "evidebt_v1"]
            vs = [v for v in vs if v is not None]
            best[(s, m)] = max(vs) if vs else None
        def lab(s):
            if s[0] == "hotpotqa" and s[2] == 5:
                return SHORT[s[1]]
            return f"{'HotpotQA' if s[0] == 'hotpotqa' else '2Wiki'}, {SHORT[s[1]]}, $k{{=}}{s[2]}$"
        head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{lab(s)}}}" for s in settings)
        sub = " & ".join("EM & F1" for _ in settings)
        lines = []
        for label_m, key in METHODS:
            cells = []
            for s, m in cols:
                v = val(data[s], key, m)
                cells.append("--" if v is None else (f"\\textbf{{{v:.3f}}}" if best[(s, m)] is not None and abs(v - best[(s, m)]) < 1e-9 and key != "evidebt_v1" else f"{v:.3f}"))
            if key == "evidebt_v1":
                lines.append("\\midrule")
            lines.append(f"{label_m} & " + " & ".join(cells) + " \\\\")
        return (f"\\begin{{table}}[t]\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{3pt}}\n\\caption{{{caption}}}\\label{{{label}}}\n"
                f"\\begin{{tabular}}{{l{'cc' * len(settings)}}}\\toprule\nMethod & {head} \\\\\n & {sub} \\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")

    hp = [("hotpotqa", m, 5) for m in ("gpt-4o-mini", "gpt-4.1", "claude-haiku-4-5-20251001", "claude-sonnet-5")]
    out = [table("", "tab:main", hp, "HotpotQA (200 questions, $k{=}5$): exact match and F1 for four generators. Best per column in bold; AB-RAG needs token log-probabilities and is not run with Claude. ``Original context'' is the ablation with the earlier final-context rule."),
           table("", "tab:more", [("hotpotqa", "gpt-4o-mini", 10), ("2wiki", "gpt-4o-mini", 5), ("2wiki", "gpt-4o-mini", 10)],
                 "GPT-4o-mini at $k{=}10$ on HotpotQA, and on 2WikiMultiHopQA (200 questions) at $k{=}5$ and $k{=}10$. Best per column in bold.")]

    # significance: ours vs each method, EM, one column per setting
    names = [(l, k) for l, k in METHODS if k not in ("evidebt_rag",)]
    sg = []
    for label_m, key in names:
        cells = []
        for s in SETTINGS:
            S = data[s]
            if S[key] is None or S[OURS] is None:
                cells.append("--"); continue
            ids = sorted(S[OURS])
            d, lo, hi, p = diff(np.array([S[OURS][i]["em"] for i in ids], float), np.array([S[key][i]["em"] for i in ids], float))
            cells.append(f"{d:+.3f}{'*' if p < 0.05 else ''}")
        sg.append(f"{label_m} & " + " & ".join(cells) + " \\\\")
    head = " & ".join(f"{SHORT[s[1]]}{' ' + ('HP' if s[0] == 'hotpotqa' else '2W')} $k{{=}}{s[2]}$" for s in SETTINGS)
    out.append("\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\caption{EM difference (EviDebt-RAG minus method) with paired bootstrap tests over the 200 questions; * marks $p<0.05$ (two-sided, 10{,}000 resamples). Negative values mean the method is ahead. HP: HotpotQA, 2W: 2WikiMultiHopQA.}\\label{tab:sig}\n"
               f"\\begin{{tabular}}{{l{'c' * len(SETTINGS)}}}\\toprule\nMethod & {head} \\\\\\midrule\n" + "\n".join(sg) + "\n\\bottomrule\\end{tabular}\\end{table}\n")

    # cost on GPT-4o-mini / HotpotQA / k=5
    rows = []
    for label_m, key in METHODS:
        c = summary_cost("hotpotqa", "gpt-4o-mini", key, 5)
        if c is None:
            continue
        if key.startswith("extra_baselines"):
            rows.append(f"{label_m} & {c['llm_calls']:.1f} & {c['retrievals']:.1f} & {c['n_passages']:.1f} & {c['seconds']:.1f} \\\\")
        elif key == "evidebt_rag":
            rows.append(f"{label_m} & ({c['avg_steps']:.1f} controller steps) & {c['avg_retrieve']:.1f} & -- & -- \\\\")
    out.append("\\begin{table}[t]\\centering\\small\n\\caption{Cost per question (GPT-4o-mini, HotpotQA, $k{=}5$). For EviDebt-RAG the logged quantity is the number of controller steps, each of which issues at most two LLM calls in addition to obligation extraction and the final answer; retrievals count Retrieve actions only.}\\label{tab:cost}\n"
               "\\begin{tabular}{lcccc}\\toprule\nMethod & LLM calls & Retrievals & Passages & Seconds\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    (ROOT / "paper" / "tables_results.tex").write_text("\n".join(out))
    print("\n".join(md))


if __name__ == "__main__":
    main()
