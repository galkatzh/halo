"""The general-regression check: whether training on transcription cost the model elsewhere. GSM8K and MMLU rows
(`mtx.evaluate.general_sets`) are answered greedily with thinking off, then on, each scored by its exact answer;
`compare` pairs a trained model's answers with the base model's and bootstraps the accuracy difference.

In the vLLM image, from the repo root (both models run the same command):
  PYTHONPATH=scripts/music_transcription:$PYTHONPATH python3 -m mtx.evaluate.general run --model <model> \\
      --gpus all --tp 1 --sets_dir <run>/data/general --output_root <run>/eval/<tag>
  ... python3 -m mtx.evaluate.general compare --base_root <run>/eval/<base tag> --trained_root <run>/eval/<tag> \\
      --output_dir <run>/eval/<tag>/general-vs-<base tag>
Each thinking mode writes its own `general-think-<mode>` directory and resumes like `mtx.evaluate.run`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path

from mtx.evaluate.generation import Completions, SamplingParams, generate_records, load_jsonl
from mtx.evaluate.run import GENERATIONS_FILE, REPORT_JSON, REPORT_TABLE, RUN_FILE, validate_run_settings
from mtx.evaluate.serving import add_endpoint_args, open_endpoint_pool

BENCHMARKS = ("gsm8k", "mmlu")
CHOICE_LETTERS = "ABCD"
SETS_MANIFEST = "manifest.json"
# The template's `enable_thinking` per mode: off is the mode the model was trained and is evaluated in, on is the
# template's default. One served model answers both.
THINKING_MODES = {"off": False, "on": True}
# Answer budget per mode and benchmark; with thinking on it holds the reasoning too.
ANSWER_TOKENS = {"off": {"gsm8k": 2048, "mmlu": 1024}, "on": {"gsm8k": 8192, "mmlu": 8192}}
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
COMPARISON_JSON = "comparison.json"
COMPARISON_TABLE = "comparison.txt"
_THINK_END = "</think>"
_NUMBER = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?|-?\$?\.\d+")
# "Answer: 42", "**Answer:** 42", "The answer is 42": the word, then a colon or "is"; the last one in the text counts.
_ANSWER_CUE = re.compile(r"(?i:answer)\**\s*(?:(?i:is)\s*[:：]?|[:：])\**\s*(.*)")
_CUED_LETTER = re.compile(r"^[*(\[<]*([A-D])[)\]>]*(?![A-Za-z0-9])")  # B, (B), **B**, [B], <B>
_BARE_LETTER = re.compile(r"^\W*([A-D])\W*$")


def strip_reasoning(text: str) -> str:
    """The answer after the reasoning block, when the text holds one."""
    return text.rsplit(_THINK_END, 1)[1] if _THINK_END in text else text


def normalize_number(text: str) -> str | None:
    """`"$1,234.50"` -> `"1234.5"`: one canonical string per value, or None when `text` is no number."""
    cleaned = text.replace("$", "").replace(",", "").rstrip(".")
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    return format(value.normalize(), "f") if value.is_finite() else None


def extract_number(text: str) -> str | None:
    """GSM8K: the first number after the last answer cue, else the last number in the answer; normalized."""
    answer = strip_reasoning(text)
    cues = _ANSWER_CUE.findall(answer)
    for candidate in ([cues[-1]] if cues else []) + [answer]:
        numbers = _NUMBER.findall(candidate)
        if numbers:
            return normalize_number(numbers[0] if candidate is not answer else numbers[-1])
    return None


def extract_choice(text: str) -> str | None:
    """MMLU: the letter after the last answer cue, else an answer that is one letter alone; None otherwise."""
    answer = strip_reasoning(text)
    for cue in reversed(_ANSWER_CUE.findall(answer)):
        if m := _CUED_LETTER.match(cue.strip()):
            return m.group(1)
    if m := _BARE_LETTER.match(answer.strip()):
        return m.group(1)
    return None


EXTRACTORS = {"gsm8k": extract_number, "mmlu": extract_choice}


def is_correct(record: dict) -> bool:
    """Whether a record's answer, read again with the current extractor, matches its reference."""
    extracted = EXTRACTORS[record["benchmark"]](record["completion"])
    return extracted is not None and extracted == record["answer"]


def score_general(row: dict, completions: Completions) -> dict:
    """The record of one item: the answer, what was read off it and whether it matches the reference."""
    text = completions.texts[0]
    extracted = EXTRACTORS[row["benchmark"]](text)
    return {
        "id": row["id"],
        "benchmark": row["benchmark"],
        "subject": row["subject"],
        "completion": text,
        "finish_reason": completions.finish_reasons[0],
        "completion_tokens": completions.completion_tokens,
        "extracted": extracted,
        "answer": row["answer"],
        "correct": extracted is not None and extracted == row["answer"],
    }


def summarize(records: Sequence[dict]) -> dict:
    """Accuracy of one benchmark's records, with the shares of answers with nothing to read and of answers cut."""
    if not records:
        raise ValueError("no records to summarize")
    n = len(records)
    return {
        "n": n,
        "accuracy": sum(r["correct"] for r in records) / n,
        "no_answer": sum(r["extracted"] is None for r in records) / n,
        "truncated": sum(r["finish_reason"] == "length" for r in records) / n,
        "mean_completion_tokens": sum(r["completion_tokens"] for r in records) / n,
    }


def bootstrap_difference(base: Sequence[bool], trained: Sequence[bool], *, resamples: int, seed: int) -> dict:
    """Trained minus base accuracy over paired items, with a 95% percentile interval from resampling the items."""
    if len(base) != len(trained) or not base:
        raise ValueError(f"paired samples differ in size or are empty: {len(base)} vs {len(trained)}")
    diffs = [int(t) - int(b) for b, t in zip(base, trained, strict=True)]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    return {
        "n": n,
        "base": sum(base) / n,
        "trained": sum(trained) / n,
        "delta": sum(diffs) / n,
        "ci_low": means[int(0.025 * resamples)],
        "ci_high": means[int(0.975 * resamples) - 1],
        "base_only": diffs.count(-1),
        "trained_only": diffs.count(1),
    }


def compare_records(base: Sequence[dict], trained: Sequence[dict], *, resamples: int, seed: int) -> dict:
    """`bootstrap_difference` of two runs over the same items, their answers read again with the current extractor;
    raises when they answered different items."""
    base_by_id = {r["id"]: is_correct(r) for r in base}
    trained_by_id = {r["id"]: is_correct(r) for r in trained}
    if base_by_id.keys() != trained_by_id.keys():
        raise ValueError(f"the runs answered different items: {sorted(base_by_id.keys() ^ trained_by_id.keys())[:5]}")
    ids = sorted(base_by_id)
    return bootstrap_difference(
        [base_by_id[i] for i in ids], [trained_by_id[i] for i in ids], resamples=resamples, seed=seed
    )


def resolve_mode_dir(root: Path, mode: str) -> Path:
    return root / f"general-think-{mode}"


def format_table(rows: dict[str, dict], columns: Sequence[str], title: str) -> str:
    width = max(len(name) for name in rows)
    lines = [title, f"{'':<{width}}  " + "  ".join(f"{c:>14}" for c in columns)]
    for name, values in rows.items():
        cells = [f"{values[c]:>14d}" if isinstance(values[c], int) else f"{values[c]:>14.4f}" for c in columns]
        lines.append(f"{name:<{width}}  " + "  ".join(cells))
    return "\n".join(lines)


def load_sets(sets_dir: Path, limit: int | None) -> dict[str, list[dict]]:
    """Each benchmark's rows; `limit` keeps that many spread evenly over a set, for a smoke run."""
    sets = {}
    for benchmark in BENCHMARKS:
        rows = load_jsonl(sets_dir / f"{benchmark}.jsonl")
        if limit and limit < len(rows):
            rows = [rows[i * len(rows) // limit] for i in range(limit)]
        sets[benchmark] = rows
    return sets


def run(args: argparse.Namespace) -> None:
    sets = load_sets(args.sets_dir, args.limit)
    manifest = json.loads((args.sets_dir / SETS_MANIFEST).read_text())
    pending = [m for m in args.thinking if not (resolve_mode_dir(args.output_root, m) / REPORT_JSON).exists()]
    for mode in sorted(set(args.thinking) - set(pending)):
        print(f"skip: thinking {mode} has its report", flush=True)
    if not pending:
        return
    system = args.model or args.base_url
    with open_endpoint_pool(args, args.output_root / "logs") as pool:
        for mode in pending:
            out = resolve_mode_dir(args.output_root, mode)
            settings = {
                "system": system,
                "sets": manifest,
                "n_items": {b: len(rows) for b, rows in sets.items()},
                "enable_thinking": THINKING_MODES[mode],
                "max_tokens": ANSWER_TOKENS[mode],
            }
            validate_run_settings(out, settings)
            report = {}
            for benchmark, rows in sets.items():
                budget = ANSWER_TOKENS[mode][benchmark]
                params = SamplingParams(1, 0.0, 1.0, budget, None, enable_thinking=THINKING_MODES[mode])
                records = generate_records(
                    rows,
                    pool.complete,
                    params,
                    out / benchmark / GENERATIONS_FILE,
                    max_workers=args.max_workers,
                    score_record=score_general,
                )
                report[benchmark] = summarize(records)
            (out / REPORT_JSON).write_text(json.dumps({**settings, "report": report}, indent=2) + "\n")
            columns = ("n", "accuracy", "no_answer", "truncated", "mean_completion_tokens")
            table = format_table(report, columns, f"{system}, thinking {mode}")
            (out / REPORT_TABLE).write_text(table + "\n")
            print(table, flush=True)


def compare(args: argparse.Namespace) -> None:
    rows, details = {}, {}
    for mode in args.thinking:
        base_dir, trained_dir = resolve_mode_dir(args.base_root, mode), resolve_mode_dir(args.trained_root, mode)
        base_run, trained_run = (json.loads((d / RUN_FILE).read_text()) for d in (base_dir, trained_dir))
        if {k: v for k, v in base_run.items() if k != "system"} != {
            k: v for k, v in trained_run.items() if k != "system"
        }:
            raise ValueError(f"{base_dir} and {trained_dir} ran with different settings; compare like with like")
        for benchmark in BENCHMARKS:
            base, trained = (load_jsonl(d / benchmark / GENERATIONS_FILE) for d in (base_dir, trained_dir))
            result = compare_records(base, trained, resamples=args.resamples, seed=args.seed)
            rows[f"{benchmark} thinking {mode}"] = result
        details[mode] = {"base": base_run["system"], "trained": trained_run["system"]}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"systems": details, "resamples": args.resamples, "seed": args.seed, "comparison": rows}
    (args.output_dir / COMPARISON_JSON).write_text(json.dumps(payload, indent=2) + "\n")
    columns = ("n", "base", "trained", "delta", "ci_low", "ci_high", "base_only", "trained_only")
    table = format_table(rows, columns, f"trained {args.trained_root.name} vs base {args.base_root.name}")
    (args.output_dir / COMPARISON_TABLE).write_text(table + "\n")
    print(table, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="Answer and score every benchmark in each thinking mode.")
    add_endpoint_args(p)
    p.add_argument("--sets_dir", type=Path, required=True, help="mtx.evaluate.general_sets output.")
    p.add_argument("--output_root", type=Path, required=True, help="Gets one general-think-<mode> dir per mode.")
    p.add_argument("--thinking", nargs="+", choices=sorted(THINKING_MODES), default=list(THINKING_MODES))
    p.add_argument("--limit", type=int, help="Items per benchmark, spread over the set (smoke runs).")
    p = sub.add_parser("compare", help="Paired bootstrap of a trained model's accuracy against the base model's.")
    p.add_argument("--base_root", type=Path, required=True)
    p.add_argument("--trained_root", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--thinking", nargs="+", choices=sorted(THINKING_MODES), default=list(THINKING_MODES))
    p.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    p.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    {"run": run, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
