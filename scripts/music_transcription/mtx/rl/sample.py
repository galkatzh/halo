"""Sample one RL round: k completions per prompt from the served policy, each scored with `mtx.score.reward`,
written as the round's scored samples, its offline-GRPO rows and its statistics.

In the vLLM image, from the repo root:
  PYTHONPATH=scripts/music_transcription:$PYTHONPATH python3 -m mtx.rl.sample --model <policy checkpoint> \\
      --prompts <round prompts.jsonl> --output_dir <round>/sample --k 8 --temperature 1.0
Resumable: `samples.jsonl` gains one record per finished prompt, and a rerun samples only the rest.

Halo's `rejection_sample.py --output_format offline_grpo` is not used: it scores with a sequence-classification
reward model (`--rm_model_id` is required), asks for the hypotheses of a prompt one request at a time, and drops
answers cut at the token cap; this reward is a reference-based scorer, and a cut answer is a valid negative.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mtx.evaluate.generation import SamplingParams, generate_records, load_jsonl
from mtx.evaluate.serving import add_endpoint_args, open_endpoint_pool
from mtx.rl.groups import build_grpo_rows

SAMPLES_FILE = "samples.jsonl"
GRPO_FILE = "grpo.jsonl"
STATS_FILE = "stats.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_endpoint_args(parser)
    parser.add_argument("--prompts", type=Path, required=True, help="The round's prompt rows (JSONL).")
    parser.add_argument("--output_dir", type=Path, required=True, help="Where samples, rows and stats go.")
    parser.add_argument("--k", type=int, default=8, help="Completions per prompt, the GRPO group (default: 8).")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (default: 1.0).")
    parser.add_argument("--top_p", type=float, default=1.0, help="Nucleus sampling cut (default: 1.0, off).")
    parser.add_argument("--max_tokens", type=int, default=2048, help="Answer budget (default: %(default)s).")
    parser.add_argument(
        "--seed", type=int, help="One sampling seed for every request; vLLM gives a request's k samples seed+i."
    )
    parser.add_argument(
        "--min_reward_std",
        type=float,
        default=1e-3,
        help="A group whose reward std is below this is tied and dropped (default: %(default)s, under one note).",
    )
    parser.add_argument("--keep_tied_groups", action="store_true", help="Keep tied groups (smoke runs).")
    args = parser.parse_args()
    if args.k < 2:
        parser.error("--k must be at least 2: a group of one has no advantage")
    return args


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.prompts)
    params = SamplingParams(args.k, args.temperature, args.top_p, args.max_tokens, args.seed)
    with open_endpoint_pool(args, args.output_dir / "logs") as pool:
        records = generate_records(
            rows, pool.complete, params, args.output_dir / SAMPLES_FILE, max_workers=args.max_workers
        )
    grpo_rows, stats = build_grpo_rows(
        rows, records, min_reward_std=args.min_reward_std, keep_tied_groups=args.keep_tied_groups
    )
    with (args.output_dir / GRPO_FILE).open("w") as f:
        for row in grpo_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats["sampling"] = {
        "k": args.k,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
    }
    (args.output_dir / STATS_FILE).write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
