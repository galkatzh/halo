#!/usr/bin/env bash
# Score models on one eval set (mtx.evaluate.run: greedy, thinking off), then compare each later model with the
# first, clip by clip (mtx.evaluate.paired). In Halo's vLLM image:
#   bash scripts/music_transcription/launch/eval_models.sh <eval set> <new output dir> <model>... [-- <run flags>]
# <eval set> is a local JSONL or hf://datasets/<repo>/<file>; each model's results go to <output dir>/<model, / as __>.
set -euo pipefail
mtx_root=$(cd "$(dirname "$0")/.." && pwd)
eval_set=$1 out=$2
shift 2
models=()
while (($#)) && [[ $1 != -- ]]; do
  models+=("$1")
  shift
done
if (($#)); then shift; fi
if ((${#models[@]} == 0)); then
  echo "name at least one model to score" >&2
  exit 2
fi
if [[ -e $out ]]; then
  echo "$out exists: give each run a new output directory, as mtx.evaluate.run resumes a directory it finds" >&2
  exit 2
fi
export PYTHONPATH="$mtx_root${PYTHONPATH:+:$PYTHONPATH}"
for model in "${models[@]}"; do
  python3 -m mtx.evaluate.run --model "$model" --gpus all --tp 1 --eval_set "$eval_set" \
    --output_dir "$out/${model//\//__}" "$@"
done
first=${models[0]//\//__}
for model in "${models[@]:1}"; do
  tag=${model//\//__}
  python3 -m mtx.evaluate.paired --a "$out/$first/generations.jsonl" --b "$out/$tag/generations.jsonl" \
    --a_name "${models[0]}" --b_name "$model" --out_dir "$out/$tag-vs-$first"
done
