"""Run any method on any dataset with any API model, without editing its runner.

  python run_on_dataset.py 2wiki vanilla_rag --model gpt-4o-mini --k 5 10
  python run_on_dataset.py hotpotqa evidebt_rag --model claude-haiku-4-5-20251001 --k 5
  python run_on_dataset.py hotpotqa extra_baselines --methods ircot react --model gpt-4.1 --k 5

With --model, results go to results/runs/<dataset>/<model>/<method>/; without it, to the legacy
results/<dataset>/<method>/ (gpt-4o-mini).  Index: Qdrant collection <dataset>_pooled.
"""
import argparse
import importlib
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("dataset", choices=["hotpotqa", "2wiki"])
ap.add_argument("method", choices=["vanilla_rag", "pyrag", "ab_rag", "sure_rag", "evidebt_rag", "extra_baselines"])
ap.add_argument("--n", type=int, default=None)
ap.add_argument("--model", default=None, help="API model name; claude-* routes to Anthropic")
ap.add_argument("--k", nargs="+", type=int, default=[5, 10])
ap.add_argument("--methods", nargs="+", default=["ircot", "itergen", "selfask", "react"])
a = ap.parse_args()

if a.method == "ab_rag" and a.model and a.model.startswith("claude"):
    sys.exit("AB-RAG needs token log-probabilities, which Anthropic models do not expose")

os.environ["EVIDEBT_DATASET"] = a.dataset
cfg = yaml.safe_load(open(ROOT / "config.yaml"))
cfg["qdrant"]["collection"] = f"{a.dataset}_pooled"
if a.model:
    cfg["generators"]["openai"]["model"] = a.model
n = a.n or cfg["dataset"]["d_common_size"]

mod = importlib.import_module(f"{a.method}.run")
out = ROOT / "results" / ("runs/%s/%s" % (a.dataset, a.model) if a.model else a.dataset) / a.method
if a.method == "extra_baselines":
    mod.OUT = out
    mod.run(cfg, n, a.methods, ["openai"], a.k)
else:
    mod.RESULTS_DIR = out / "tier_b" if a.method == "evidebt_rag" else out
    mod.run(cfg, n, ["openai"], a.k)
