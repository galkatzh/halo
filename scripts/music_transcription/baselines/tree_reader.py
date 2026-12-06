"""A non-LLM reader of the prompt: gradient-boosted trees keep or drop the note-start candidates of
`mtx.evaluate.start_candidates`, and a second model sets each kept note's duration. It trains on `--n_train` seeded
clips of a build's train split, keeps the threshold with the best mean note F1 on the build's val split, and scores that
split (`val/`) and `--test_set` (`test/`) at it, as `mtx.evaluate.run` writes a run. It needs scikit-learn, which the
data environment (`requirements-data.txt`) holds through librosa; 1.9.1 made the committed results.

    PYTHONPATH=scripts/music_transcription python scripts/music_transcription/baselines/tree_reader.py \\
        --build_dir <clips/train-v1-bpnote> --output_dir <dir> [--test_set <eval JSONL>]
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sklearn
from mtx import fmt
from mtx.evaluate.generation import Completions, load_jsonl, score_completions
from mtx.evaluate.report import build_report, format_report, format_sweep
from mtx.evaluate.run import GENERATIONS_FILE, REPORT_JSON, REPORT_TABLE, RUN_FILE, resolve_eval_set
from mtx.evaluate.start_candidates import (
    Candidate,
    build_features,
    build_peak_grid,
    decode_candidates,
    find_candidates,
    label_candidates,
)
from mtx.evaluate.vote import SWEEP_JSON, SWEEP_TABLE
from mtx.train.convert import build_prompt_row, iter_clips, validate_clip
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

THRESHOLDS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)
# Both models' trees; early stopping holds out a tenth of the training rows.
TREE_PARAMS = {
    "learning_rate": 0.08,
    "max_leaf_nodes": 63,
    "min_samples_leaf": 40,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 30,
}


@dataclass(frozen=True, slots=True)
class ClipCandidates:
    candidates: list[Candidate]
    features: np.ndarray
    labels: np.ndarray  # 1 at the candidate a reference note matches
    durations: np.ndarray  # that note's duration in frames, 0 elsewhere


def read_clip(row: dict) -> ClipCandidates:
    """The candidates of an eval row's prompt, with their features and their labels against its target."""
    grid = build_peak_grid(row["prompt"][-1]["content"], row["n_frames"])
    candidates = find_candidates(grid)
    labels, durations = label_candidates(candidates, fmt.decode_notes(row["target"], row["n_frames"]).notes)
    return ClipCandidates(candidates, build_features(grid, candidates), labels, durations)


def load_build_rows(build_dir: Path, split: str, n: int | None = None, seed: int = 0) -> list[dict]:
    """A split of a clip build as eval rows (`build_prompt_row`), or `n` of its clips drawn with `seed`, in build
    order; raises ValueError on a clip `validate_clip` refuses."""
    clips = list(iter_clips(build_dir, split))
    if n is not None:
        clips = [clips[i] for i in sorted(np.random.default_rng(seed).choice(len(clips), n, replace=False))]
    return [build_prompt_row(clip, validate_clip(clip)) for clip in clips]


def find_features_version(row: dict) -> str | None:
    """The features version whose `fmt.build_prompt` gives the row's prompt; None when none does."""
    prompt = row["prompt"][-1]["content"]
    frames_text = fmt.encode_frames(fmt.frames_from_prompt(prompt))
    return next((v for v in fmt.INPUTS if fmt.build_prompt(frames_text, row["n_frames"], v) == prompt), None)


def fit_reader(
    clips: Sequence[ClipCandidates], seed: int
) -> tuple[HistGradientBoostingClassifier, HistGradientBoostingRegressor]:
    """The start classifier, on every candidate, and the duration regressor, on log(1 + frames) of the labelled ones."""
    features = np.concatenate([c.features for c in clips])
    labels = np.concatenate([c.labels for c in clips])
    durations = np.concatenate([c.durations for c in clips])
    starts = HistGradientBoostingClassifier(max_iter=600, l2_regularization=1.0, random_state=seed, **TREE_PARAMS)
    starts.fit(features, labels)
    matched = labels == 1
    lengths = HistGradientBoostingRegressor(max_iter=400, random_state=seed, **TREE_PARAMS)
    lengths.fit(features[matched], np.log1p(durations[matched]))
    return starts, lengths


def predict_clips(
    clips: Sequence[ClipCandidates], starts: HistGradientBoostingClassifier, lengths: HistGradientBoostingRegressor
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per clip, each candidate's probability of starting a note and its predicted duration in frames."""
    features = np.concatenate([c.features for c in clips])
    bounds = np.cumsum([len(c.candidates) for c in clips])[:-1]
    prob = np.split(starts.predict_proba(features)[:, 1], bounds)
    durations = np.split(np.expm1(lengths.predict(features)), bounds)
    return list(zip(prob, durations, strict=True))


def build_records(
    rows: Sequence[dict],
    clips: Sequence[ClipCandidates],
    predictions: Sequence[tuple[np.ndarray, np.ndarray]],
    threshold: float,
) -> list[dict]:
    records = []
    for row, clip, (prob, durations) in zip(rows, clips, predictions, strict=True):
        notes = decode_candidates(clip.candidates, prob, durations, threshold, row["n_frames"])
        records.append(score_completions(row, Completions([fmt.encode_notes(notes)], ["stop"], 0)))
    return records


def save_run(output_dir: Path, settings: dict, records: Sequence[dict], clips: Sequence[ClipCandidates]) -> None:
    """Write a run directory as `mtx.evaluate.run` does; the report also counts the reference notes some candidate
    matches, the most the reader can find."""
    output_dir.mkdir(parents=True)
    (output_dir / RUN_FILE).write_text(json.dumps(settings, indent=2) + "\n")
    with (output_dir / GENERATIONS_FILE).open("w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = build_report(records)
    reachable = {
        "matched": int(sum(c.labels.sum() for c in clips)),
        "all": sum(r["scores"][0]["n_ref"] for r in records),
    }
    (output_dir / REPORT_JSON).write_text(
        json.dumps({**settings, "reachable_notes": reachable, "report": report}, indent=2) + "\n"
    )
    title = f"tree reader on {settings['eval_set']} ({len(records)} clips), threshold {settings['threshold']}"
    table = format_report(report, title)
    (output_dir / REPORT_TABLE).write_text(table + "\n")
    print(table, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build_dir", type=Path, required=True, help="A clip build with train and val splits.")
    parser.add_argument("--output_dir", type=Path, required=True, help="A new directory for val/ and test/.")
    parser.add_argument("--test_set", help="Eval JSONL scored once at the chosen threshold: a path or hf://datasets/.")
    parser.add_argument("--n_train", type=int, default=10_000, help="Train clips drawn (default: %(default)s).")
    parser.add_argument("--seed", type=int, default=0, help="Seeds the draw and both models (default: %(default)s).")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} exists: give a new --output_dir")
    return args


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    train = load_build_rows(args.build_dir, "train", args.n_train, args.seed)
    val = load_build_rows(args.build_dir, "val")
    test = load_jsonl(resolve_eval_set(args.test_set)) if args.test_set else []
    versions = {find_features_version(row) for row in (*train, *val, *test)}
    if len(versions) != 1 or None in versions:
        raise ValueError(f"the prompts are in features versions {versions} (None: none): the reader reads one")
    train_clips = [read_clip(row) for row in train]
    starts, lengths = fit_reader(train_clips, args.seed)
    n_candidates = sum(len(c.candidates) for c in train_clips)
    print(
        f"{len(train)} train clips, {n_candidates} candidates; {starts.n_iter_} and {lengths.n_iter_} iterations, "
        f"{time.monotonic() - started:.0f}s",
        flush=True,
    )
    val_clips = [read_clip(row) for row in val]
    val_predictions = predict_clips(val_clips, starts, lengths)
    sweep = {t: build_records(val, val_clips, val_predictions, t) for t in THRESHOLDS}
    overall = {t: build_report(records)["overall"] for t, records in sweep.items()}
    threshold = max(THRESHOLDS, key=lambda t: overall[t]["note_f1"])
    settings = {
        "system": "tree-reader",
        "build": args.build_dir.name,
        "features_version": versions.pop(),
        "n_train": len(train),
        "seed": args.seed,
        "threshold": threshold,
        "start_iterations": int(starts.n_iter_),
        "duration_iterations": int(lengths.n_iter_),
        "scikit_learn": sklearn.__version__,
    }
    val_dir = args.output_dir / "val"
    save_run(
        val_dir,
        settings | {"eval_set": f"{args.build_dir.name}/val", "n_clips": len(val)},
        sweep[threshold],
        val_clips,
    )
    title = f"tree reader on {args.build_dir.name}/val ({len(val)} clips), by threshold"
    (val_dir / SWEEP_JSON).write_text(json.dumps(overall, indent=2) + "\n")
    (val_dir / SWEEP_TABLE).write_text(format_sweep(overall, title, "threshold") + "\n")
    if test:
        test_clips = [read_clip(row) for row in test]
        records = build_records(test, test_clips, predict_clips(test_clips, starts, lengths), threshold)
        save_run(
            args.output_dir / "test", settings | {"eval_set": args.test_set, "n_clips": len(test)}, records, test_clips
        )
    print(f"done in {time.monotonic() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
