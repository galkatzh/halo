"""Score a model, or the classical quantizer, on a sheet-music eval set: rows of `mtx.sheet.rows` (a passage's
stitched notes in, its reference score to grade against), answered greedily with thinking off, graded with
`mtx.sheet.metrics`, written as generations, a JSON report and a per-source table, as `mtx.evaluate.run` does.

In the vLLM image, from the repo root (the base model and a trained one run the same command):
  PYTHONPATH=scripts/music_transcription:$PYTHONPATH python3 -m mtx.sheet.evaluate --model <model> --gpus all \\
      --tp 1 --eval_set <rows.jsonl> --output_dir <dir>
`--quantizer` grades the classical baseline (`mtx.sheet.quantize`) on the same notes instead, on a CPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mtx.evaluate.generation import Completer, Completions, SamplingParams, generate_records, load_jsonl
from mtx.evaluate.report import build_report, format_report
from mtx.evaluate.run import (
    GENERATIONS_FILE,
    REPORT_JSON,
    REPORT_TABLE,
    resolve_eval_set,
    validate_run_settings,
)
from mtx.evaluate.serving import add_endpoint_args, open_endpoint_pool
from mtx.fmt import FPS
from mtx.sheet.metrics import score_sheet, sheet_reward
from mtx.sheet.passages import notes_from_sheet_prompt
from mtx.sheet.quantize import build_quantized_score
from mtx.sheet.score import Key, Meter, Score, decode_score, encode_score

# Per-passage scores averaged over a bucket, in table order.
SHEET_METRICS = (
    "reward",
    "key_score",
    "meter_score",
    "tempo_score",
    "note_f1",
    "aligned_f1",
    "spelling_accuracy",
    "duration_score",
    "bar_position_accuracy",
    "parse_ok",
)
QUANTIZER = "quantizer"
# What the quantizer answers for a passage with no notes at all: a well-formed score with none.
EMPTY_SCORE = Score(Key("C", "major"), Meter(4, 4), 120, ())


def score_sheet_completions(row: dict, completions: Completions) -> dict:
    """The record of one passage: its answers with their grades and RL rewards against the row's reference score."""
    ref = decode_score(row["score"]).score
    scores = [score_sheet(ref, text) for text in completions.texts]
    return {
        "id": row["id"],
        "source": row["source"],
        "kind": row["kind"],
        "n_frames": row["n_frames"],
        "completions": completions.texts,
        "finish_reasons": completions.finish_reasons,
        "completion_tokens": completions.completion_tokens,
        "scores": [s.as_dict() for s in scores],
        "rewards": [sheet_reward(s) for s in scores],
    }


def complete_with_quantizer(row: dict, params: SamplingParams) -> Completions:
    """The classical baseline's score of the notes in the row's prompt, as an answer."""
    notes = notes_from_sheet_prompt(row["prompt"][-1]["content"])
    performed = [(n.onset / FPS, n.offset / FPS, n.pitch) for n in notes]
    text = encode_score(build_quantized_score(performed) if performed else EMPTY_SCORE)
    return Completions([text], ["stop"], 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = add_endpoint_args(parser)
    target.add_argument("--quantizer", action="store_true", help="Grade the classical baseline instead.")
    parser.add_argument("--eval_set", required=True, help="Rows JSONL: a local path or hf://datasets/<repo>/<file>.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Where results go (outside the repo).")
    parser.add_argument(
        "--max_tokens", type=int, default=6144, help="Answer budget per passage (default: %(default)s)."
    )
    parser.add_argument("--limit", type=int, help="Score N passages spread evenly over the set.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_jsonl(resolve_eval_set(args.eval_set))
    if args.limit and args.limit < len(rows):
        rows = [rows[i * len(rows) // args.limit] for i in range(args.limit)]
    params = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=args.max_tokens, seed=None)
    system = QUANTIZER if args.quantizer else (args.model or args.base_url)
    settings = {"system": system, "eval_set": args.eval_set, "n_passages": len(rows), "max_tokens": args.max_tokens}
    validate_run_settings(args.output_dir, settings)
    generations = args.output_dir / GENERATIONS_FILE
    if args.quantizer:
        complete: Completer = complete_with_quantizer
        records = generate_records(
            rows, complete, params, generations, max_workers=1, score_record=score_sheet_completions
        )
    else:
        with open_endpoint_pool(args, args.output_dir / "logs") as pool:
            records = generate_records(
                rows,
                pool.complete,
                params,
                generations,
                max_workers=args.max_workers,
                score_record=score_sheet_completions,
            )
    report = build_report(records, SHEET_METRICS)
    (args.output_dir / REPORT_JSON).write_text(json.dumps({**settings, "report": report}, indent=2) + "\n")
    table = format_report(report, f"{system} on {args.eval_set} ({len(rows)} passages)", SHEET_METRICS)
    (args.output_dir / REPORT_TABLE).write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
