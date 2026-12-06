"""Score a model on a music-transcription eval set: serve it with vLLM replicas (or use running servers), answer each
clip greedily with thinking off, score with `mtx.score`, and write generations, a JSON report and a per-source table.
`--retry_truncated N` draws an answer that ran out of tokens again, at `--retry_temperature`, up to N times: greedy
decoding can fall into a loop (a held note written again every frame) that sampling leaves.

The base model and a trained one run the same command; `--heuristic` scores the non-LLM baseline instead, and
`--external` an outside audio transcriber's notes (`mtx.evaluate.external`). In the vLLM image, from the repo root
(no installs, no token for public repos):
  PYTHONPATH=scripts/music_transcription:$PYTHONPATH python3 -m mtx.evaluate.run \\
      --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --gpus all --tp 2 \\
      --eval_set hf://datasets/<org>/<repo>/eval/eval-mini.jsonl --output_dir /tmp/mtx-eval/base
`--samples K --temperature T` draws K answers per clip instead, for `mtx.evaluate.vote` to combine; the report
then scores the first. An output directory holds one run: a rerun with the same settings resumes it, other settings
are refused.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from huggingface_hub import hf_hub_download

from mtx.evaluate.external import build_external_completer
from mtx.evaluate.generation import Completer, Completions, SamplingParams, generate_records, load_jsonl
from mtx.evaluate.heuristic import build_heuristic_completer
from mtx.evaluate.report import build_report, format_report
from mtx.evaluate.serving import add_endpoint_args, open_endpoint_pool

HUB_DATASET_PREFIX = "hf://datasets/"
GENERATIONS_FILE = "generations.jsonl"
RUN_FILE = "run.json"
REPORT_JSON = "report.json"
REPORT_TABLE = "report.txt"


def resolve_eval_set(spec: str) -> Path:
    """A local JSONL path, or `hf://datasets/<org>/<name>[@revision]/<file>` downloaded from the Hub."""
    if not spec.startswith(HUB_DATASET_PREFIX):
        return Path(spec)
    parts = spec[len(HUB_DATASET_PREFIX) :].split("/", 2)
    if len(parts) != 3:
        raise ValueError(f"{spec!r} is not {HUB_DATASET_PREFIX}<org>/<name>[@revision]/<file>")
    org, name, filename = parts
    repo, _, revision = f"{org}/{name}".partition("@")
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision or None))


def validate_run_settings(output_dir: Path, settings: dict) -> None:
    """Record `settings` in a fresh output dir; raises ValueError when the dir already holds a run with others."""
    path = output_dir / RUN_FILE
    if path.exists():
        recorded = json.loads(path.read_text())
        if recorded != settings:
            raise ValueError(f"{output_dir} holds a run with other settings ({recorded}); use a new --output_dir")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2) + "\n")


def build_truncation_retry(complete: Completer, *, attempts: int, temperature: float) -> Completer:
    """`complete`, then up to `attempts` draws at `temperature` while the answer runs out of tokens; the first answer
    that finishes is kept, else the last drawn. Every draw's tokens count."""

    def complete_with_retries(row: dict, params: SamplingParams) -> Completions:
        result = complete(row, params)
        tokens = result.completion_tokens
        for _ in range(attempts):
            if result.finish_reasons[0] != "length":
                break
            result = complete(row, replace(params, temperature=temperature))
            tokens += result.completion_tokens
        return replace(result, completion_tokens=tokens)

    return complete_with_retries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = add_endpoint_args(parser)
    target.add_argument("--heuristic", action="store_true", help="Score the non-LLM onset-peak baseline instead.")
    target.add_argument("--external", type=Path, help="Score an outside transcriber's notes JSONL instead.")
    parser.add_argument("--eval_set", required=True, help="Eval JSONL: a local path or hf://datasets/<repo>/<file>.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Where results go (outside the repo).")
    parser.add_argument("--max_tokens", type=int, default=2048, help="Answer budget per clip (default: %(default)s).")
    parser.add_argument("--retry_truncated", type=int, default=0, help="Redraws of an answer cut at --max_tokens.")
    parser.add_argument("--retry_temperature", type=float, default=0.5, help="Temperature of those redraws.")
    parser.add_argument("--samples", type=int, default=1, help="Answers per clip (default: 1, greedy).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature of those answers.")
    parser.add_argument(
        "--limit",
        type=int,
        help="Score N clips spread evenly over the set, so a set ordered by source keeps them all.",
    )
    parser.add_argument("--min_level", type=int, default=1, help="Heuristic: quietest onset cue kept (default: 1).")
    parser.add_argument(
        "--keep_overtones", action="store_true", help="Heuristic: keep cues an overtone interval above a louder one."
    )
    parser.add_argument(
        "--merge_cue_runs",
        action="store_true",
        help="Heuristic: one note for a run of onset cues in consecutive frames, not one per cue.",
    )
    args = parser.parse_args()
    if (args.samples > 1) != (args.temperature > 0):
        parser.error("--samples above 1 needs a --temperature above 0, and a --temperature needs --samples above 1")
    if args.samples > 1 and (args.heuristic or args.external or args.retry_truncated):
        parser.error("--samples samples a served model; --heuristic, --external and --retry_truncated answer once")
    return args


def main() -> None:
    args = parse_args()
    rows = load_jsonl(resolve_eval_set(args.eval_set))
    if args.limit and args.limit < len(rows):
        rows = [rows[i * len(rows) // args.limit] for i in range(args.limit)]
    params = SamplingParams(
        n=args.samples, temperature=args.temperature, top_p=1.0, max_tokens=args.max_tokens, seed=None
    )
    system = args.model or args.base_url or ("heuristic" if args.heuristic else f"external:{args.external}")
    settings = {"system": system, "eval_set": args.eval_set, "n_clips": len(rows), "max_tokens": args.max_tokens}
    if args.heuristic:
        settings |= {"min_level": args.min_level, "drop_overtones": not args.keep_overtones}
        if args.merge_cue_runs:
            settings |= {"merge_cue_runs": True}
    if args.samples > 1:
        settings |= {"samples": args.samples, "temperature": args.temperature}
    if args.retry_truncated:
        settings |= {"retry_truncated": args.retry_truncated, "retry_temperature": args.retry_temperature}
    validate_run_settings(args.output_dir, settings)
    generations = args.output_dir / GENERATIONS_FILE
    if args.heuristic:
        complete = build_heuristic_completer(
            min_level=args.min_level, drop_overtones=not args.keep_overtones, merge_cue_runs=args.merge_cue_runs
        )
        records = generate_records(rows, complete, params, generations, max_workers=1)
    elif args.external:
        records = generate_records(rows, build_external_completer(args.external), params, generations, max_workers=1)
    else:
        with open_endpoint_pool(args, args.output_dir / "logs") as pool:
            complete = pool.complete
            if args.retry_truncated:
                complete = build_truncation_retry(
                    complete, attempts=args.retry_truncated, temperature=args.retry_temperature
                )
            records = generate_records(rows, complete, params, generations, max_workers=args.max_workers)
    report = build_report(records)
    (args.output_dir / REPORT_JSON).write_text(json.dumps({**settings, "report": report}, indent=2) + "\n")
    table = format_report(report, f"{system} on {args.eval_set} ({len(rows)} clips)")
    (args.output_dir / REPORT_TABLE).write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
