"""Score a model on a sheet-music or chord eval set (rows of `mtx.sheet.rows`), written as generations, a JSON report
and a per-source table, as `mtx.evaluate.run` does. A score is graded with `mtx.sheet.metrics`, and the passage's notes
as a transcription: those the answer writes (one-call rows), or those pass 1 wrote (pass-2 rows, which hold them as
`input_notes`). Chords and key are graded with `mtx.sheet.chords` (rows that hold `chords`).

In the vLLM image, from the repo root (the base model and a trained one run the same command):
  PYTHONPATH=scripts/music_transcription:$PYTHONPATH python3 -m mtx.sheet.evaluate --model <model> --gpus all \\
      --tp 1 --eval_set <rows.jsonl> --output_dir <dir>
`--quantizer NOTES` grades the classical pipeline instead, on a CPU: an outside transcriber's notes per passage
(`mtx.evaluate.external`'s format, e.g. Basic Pitch's), beat-tracked and key-found by `mtx.sheet.quantize`;
`--classical_input` runs the classical method on the notes pass-2 rows hold, so it reads what the model reads: the
quantizer for a score, template matching (`mtx.sheet.chords`) for chords.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mtx import score
from mtx.evaluate.external import build_external_completer
from mtx.evaluate.generation import Completer, Completions, SamplingParams, generate_records, load_jsonl
from mtx.evaluate.report import build_report, format_report
from mtx.evaluate.run import GENERATIONS_FILE, REPORT_JSON, REPORT_TABLE, resolve_eval_set, validate_run_settings
from mtx.evaluate.serving import add_endpoint_args, open_endpoint_pool
from mtx.fmt import FPS, decode_notes
from mtx.sheet.chords import build_template_chords, chord_reward, encode_chord_answer, score_chord_answer
from mtx.sheet.metrics import score_sheet, sheet_reward
from mtx.sheet.passages import encode_sheet_answer, split_sheet_answer
from mtx.sheet.quantize import build_quantized_score
from mtx.sheet.score import Key, Meter, Score, decode_score, encode_score
from mtx.sheet.two_pass import split_engrave_answer

# Per-passage scores averaged over a bucket, in table order.
SHEET_METRICS = (
    "reward",
    "key_score",
    "meter_score",
    "tempo_score",
    "note_f1",
    "aligned_f1",
    "transcription_f1",
    "spelling_accuracy",
    "duration_score",
    "bar_position_accuracy",
    "parse_ok",
)
CHORD_METRICS = ("reward", "chord_majmin", "chord_sevenths", "chord_root", "key_score", "n_chords", "parse_ok")
# The classical pipeline's score of a passage with no notes at all: a well-formed score with none.
EMPTY_SCORE = Score(Key("C", "major"), Meter(4, 4), 120, ())
SHEET_CONTEXT = 32768  # the longest passage prompt is about 16k tokens and its answer about 5k


def score_sheet_completions(row: dict, completions: Completions) -> dict:
    """The record of one passage: its answers with their grades and RL rewards. An answer's score is graded against
    the reference score; the passage's notes against the reference notes (`transcription_f1`)."""
    ref_score = decode_score(row["score"]).score
    ref_notes = decode_notes(row["notes"]).notes
    scores, rewards = [], []
    for text in completions.texts:
        if "input_notes" in row:
            notes_text, score_text = row["input_notes"], split_engrave_answer(text)[1]
        else:
            notes_text, score_text = split_sheet_answer(text)
        graded = score_sheet(ref_score, score_text)
        transcription = score.score_answer(ref_notes, notes_text, row["n_frames"])
        scores.append(graded.as_dict() | {"transcription_f1": transcription.note_f1})
        rewards.append(sheet_reward(graded))
    return {
        "id": row["id"],
        "source": row["source"],
        "kind": row["kind"],
        "n_frames": row["n_frames"],
        "completions": completions.texts,
        "finish_reasons": completions.finish_reasons,
        "completion_tokens": completions.completion_tokens,
        "scores": scores,
        "rewards": rewards,
    }


def score_chord_completions(row: dict, completions: Completions) -> dict:
    """The record of one passage of a chord set: its answers with their grades and RL rewards."""
    tonic, mode = row["key"].split()
    ref = [tuple(s) for s in row["chords"]]
    scores = [score_chord_answer(Key(tonic, mode), ref, text) for text in completions.texts]
    return {
        "id": row["id"],
        "source": row["source"],
        "kind": row["kind"],
        "n_frames": row["n_frames"],
        "completions": completions.texts,
        "finish_reasons": completions.finish_reasons,
        "completion_tokens": completions.completion_tokens,
        "scores": scores,
        "rewards": [chord_reward(s) for s in scores],
    }


def complete_with_templates(row: dict, params: SamplingParams) -> Completions:
    """A `Completer` answering each passage of a chord set as the classical method does, from the notes it holds."""
    key, segments = build_template_chords(decode_notes(row["input_notes"], row["n_frames"]).notes, row["n_frames"])
    return Completions([encode_chord_answer(key, segments)], ["stop"], 0)


def build_quantizer_completer(notes_path: Path | None) -> Completer:
    """A `Completer` answering each passage as the classical pipeline does: the quantizer's score of a transcriber's
    notes, read from `notes_path` (after them, as one-call answers are written) or, with none, from the row."""
    transcribe = build_external_completer(notes_path) if notes_path else None

    def complete(row: dict, params: SamplingParams) -> Completions:
        text = transcribe(row, params).texts[0] if transcribe else row["input_notes"]
        notes = decode_notes(text, row["n_frames"]).notes
        performed = [(n.onset / FPS, n.offset / FPS, n.pitch) for n in notes]
        score_text = encode_score(build_quantized_score(performed) if performed else EMPTY_SCORE)
        return Completions([encode_sheet_answer(notes, score_text) if transcribe else score_text], ["stop"], 0)

    return complete


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = add_endpoint_args(parser)
    target.add_argument("--quantizer", type=Path, metavar="NOTES", help="Grade the classical pipeline on these notes.")
    target.add_argument(
        "--classical_input", action="store_true", help="Grade the classical method on the notes pass-2 rows hold."
    )
    parser.set_defaults(max_model_len=SHEET_CONTEXT)
    parser.add_argument("--eval_set", required=True, help="Rows JSONL: a local path or hf://datasets/<repo>/<file>.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Where results go (outside the repo).")
    parser.add_argument("--max_tokens", type=int, default=8192, help="Answer budget (default: %(default)s).")
    parser.add_argument("--limit", type=int, help="Score N passages spread evenly over the set.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_jsonl(resolve_eval_set(args.eval_set))
    if args.limit and args.limit < len(rows):
        rows = [rows[i * len(rows) // args.limit] for i in range(args.limit)]
    params = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=args.max_tokens, seed=None)
    chords = "chords" in rows[0]
    scorer, metrics = (score_chord_completions, CHORD_METRICS) if chords else (score_sheet_completions, SHEET_METRICS)
    classical = args.quantizer or args.classical_input
    system = f"classical:{args.quantizer or 'input'}" if classical else (args.model or args.base_url)
    settings = {"system": system, "eval_set": args.eval_set, "n_passages": len(rows), "max_tokens": args.max_tokens}
    validate_run_settings(args.output_dir, settings)
    generations = args.output_dir / GENERATIONS_FILE
    if classical:
        complete = complete_with_templates if chords else build_quantizer_completer(args.quantizer)
        records = generate_records(rows, complete, params, generations, max_workers=1, score_record=scorer)
    else:
        with open_endpoint_pool(args, args.output_dir / "logs") as pool:
            records = generate_records(
                rows,
                pool.complete,
                params,
                generations,
                max_workers=args.max_workers,
                score_record=scorer,
            )
    report = build_report(records, metrics)
    (args.output_dir / REPORT_JSON).write_text(json.dumps({**settings, "report": report}, indent=2) + "\n")
    table = format_report(report, f"{system} on {args.eval_set} ({len(rows)} passages)", metrics)
    (args.output_dir / REPORT_TABLE).write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
