#!/bin/bash
# Verifier-based runs one at a time (16GB RAM cannot hold two sets of verifiers).
while pgrep -f "run_on_dataset.py hotpotqa evidebt_rag --model gpt-4o-mini" > /dev/null; do sleep 30; done
run() { echo "=== $(date +%H:%M) $*"; uv run python run_on_dataset.py "$@"; }
run 2wiki ab_rag --model gpt-4o-mini --k 5 10
run hotpotqa evidebt_rag --model gpt-4.1 --k 5
run hotpotqa evidebt_rag --model claude-haiku-4-5-20251001 --k 5
run hotpotqa evidebt_rag --model claude-sonnet-5 --k 5
run 2wiki sure_rag --model gpt-4o-mini --k 5 10
run 2wiki evidebt_rag --model gpt-4o-mini --k 5 10
echo "=== QUEUE DONE $(date +%H:%M)"
