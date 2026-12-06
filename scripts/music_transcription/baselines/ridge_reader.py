"""A closed-form ridge reader of frame features (`baselines/frame_features.py`): each frame with its two neighbours on
either side, standardized, maps linearly to the 88-key frame and onset rolls, which a peak picker decodes into notes.
It fits on a sample of train clips, takes the penalty by held-out MSE and the decoding thresholds by held-out note F1 on
the last HELD_OUT_CLIPS of them, and writes each eval list's notes for `mtx.evaluate.run --external`, with its choices
in `ridge.json`. From the repo root:

    PYTHONPATH=scripts/music_transcription python scripts/music_transcription/baselines/ridge_reader.py \\
        --train <train sample.npz> --train_build <clip build> --apply <eval clips.npz> <out dir> [--apply ...]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from baselines.frame_features import load_frames
from mtx import fmt
from mtx.score import score_notes

CONTEXT_FRAMES = 2
KEYS = fmt.MIDI_MAX - fmt.MIDI_MIN + 1
HELD_OUT_CLIPS = 500
PENALTIES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0)  # per fit frame
ONSET_THRESHOLDS = (0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
FRAME_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
FIT_CHUNK_CLIPS = 64  # clips per accumulation of the normal equations


@dataclass(frozen=True, slots=True)
class RidgeSystem:
    """The standardized normal equations of the fit frames, eigendecomposed so each penalty solves cheaply."""

    mean: np.ndarray
    scale: np.ndarray
    target_mean: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    projected: np.ndarray  # eigenvectors.T @ the standardized X^T y
    n_frames: int

    def solve(self, penalty: float) -> np.ndarray:
        """Weights `[dim, 2 * KEYS]` under the ridge penalty `penalty * n_frames`."""
        return self.eigenvectors @ (self.projected / (self.eigenvalues + penalty * self.n_frames)[:, None])

    def predict(self, weights: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """`[n_frames, 2 * KEYS]`: one clip's frame roll then onset roll."""
        return ((stack_context(frames) - self.mean) / self.scale) @ weights + self.target_mean


def stack_context(frames: np.ndarray) -> np.ndarray:
    """`[n, (2 * CONTEXT_FRAMES + 1) * dim]` float32: each frame with its neighbours, the clip's edges repeated."""
    x = np.asarray(frames, dtype=np.float32)
    padded = np.concatenate([np.repeat(x[:1], CONTEXT_FRAMES, 0), x, np.repeat(x[-1:], CONTEXT_FRAMES, 0)])
    return np.concatenate([padded[i : i + len(x)] for i in range(2 * CONTEXT_FRAMES + 1)], axis=1)


def build_target_rolls(notes: Sequence[fmt.Note], n_frames: int) -> np.ndarray:
    """`[n_frames, 2 * KEYS]` of 0 and 1: where each note sounds, then the frame it starts in."""
    rolls = np.zeros((n_frames, 2 * KEYS), dtype=np.float32)
    for note in notes:
        rolls[note.onset : note.offset, note.pitch - fmt.MIDI_MIN] = 1.0
        rolls[note.onset, KEYS + note.pitch - fmt.MIDI_MIN] = 1.0
    return rolls


def build_ridge_system(frames: np.ndarray, rolls: np.ndarray) -> RidgeSystem:
    """The system of clips `frames` [clips, n, dim] fitting their target `rolls` [clips, n, 2 * KEYS]."""
    dim = stack_context(frames[0]).shape[1]
    xtx, xty = np.zeros((dim, dim)), np.zeros((dim, rolls.shape[2]))
    x_sum, y_sum, n = np.zeros(dim), np.zeros(rolls.shape[2]), 0
    for first in range(0, len(frames), FIT_CHUNK_CLIPS):
        x = np.concatenate([stack_context(f) for f in frames[first : first + FIT_CHUNK_CLIPS]]).astype(np.float64)
        y = rolls[first : first + FIT_CHUNK_CLIPS].reshape(-1, rolls.shape[2]).astype(np.float64)
        xtx += x.T @ x
        xty += x.T @ y
        x_sum += x.sum(0)
        y_sum += y.sum(0)
        n += len(x)
    mean = x_sum / n
    scale = np.sqrt(np.maximum(np.diag(xtx) / n - mean**2, 0)) + 1e-6
    eigenvalues, eigenvectors = np.linalg.eigh((xtx - n * np.outer(mean, mean)) / np.outer(scale, scale))
    projected = eigenvectors.T @ ((xty - np.outer(mean, y_sum)) / scale[:, None])
    return RidgeSystem(mean, scale, y_sum / n, eigenvalues, eigenvectors, projected, n)


def decode_rolls(prediction: np.ndarray, onset_threshold: float, frame_threshold: float, rise: bool) -> list[fmt.Note]:
    """Notes from predicted rolls: one at each local maximum of the onset roll at or above `onset_threshold` (with
    `rise`, also where the frame roll first reaches `frame_threshold` with no such peak within a frame), lasting until
    the frame roll drops below `frame_threshold` or the pitch starts again."""
    frame, onset = prediction[:, :KEYS], prediction[:, KEYS:]
    n = len(frame)
    before = np.vstack([np.full((1, KEYS), -np.inf), onset[:-1]])
    after = np.vstack([onset[1:], np.full((1, KEYS), -np.inf)])
    starts = (onset >= onset_threshold) & (onset >= before) & (onset > after)
    active = frame >= frame_threshold
    if rise:
        none = np.zeros((1, KEYS), dtype=bool)
        was_active = np.vstack([none, active[:-1]])
        near_start = starts | np.vstack([starts[1:], none]) | np.vstack([none, starts[:-1]])
        starts |= active & ~was_active & ~near_start
    stops = ~active | starts
    next_stop = np.empty((n, KEYS), dtype=np.int64)
    following = np.full(KEYS, n)
    for t in range(n - 1, -1, -1):
        next_stop[t] = following
        following = np.where(stops[t], t, following)
    return [
        fmt.Note(int(t), int(key) + fmt.MIDI_MIN, int(max(t + 1, next_stop[t, key])))
        for t, key in zip(*np.nonzero(starts), strict=True)
    ]


def choose_penalty(
    system: RidgeSystem, frames: np.ndarray, rolls: np.ndarray
) -> tuple[float, list[np.ndarray], dict[str, float]]:
    """(penalty, its predictions of `frames`, the MSE against `rolls` of every penalty); the first lowest MSE wins."""
    best, best_predictions, mse = PENALTIES[0], [], {}
    for penalty in PENALTIES:
        weights = system.solve(penalty)
        predictions = [system.predict(weights, f) for f in frames]
        mse[penalty] = float(np.mean([np.mean((p - r) ** 2) for p, r in zip(predictions, rolls, strict=True)]))
        if not best_predictions or mse[penalty] < mse[best]:
            best, best_predictions = penalty, predictions
    return best, best_predictions, {f"{penalty:g}": error for penalty, error in mse.items()}


def choose_decoding(predictions: Sequence[np.ndarray], references: Sequence[list[fmt.Note]]) -> list[tuple]:
    """Every (mean note F1, onset threshold, frame threshold, rise) of the grid, best first: ties go to the higher
    thresholds, then to rise."""
    grid = []
    for onset_threshold, frame_threshold, rise in itertools.product(ONSET_THRESHOLDS, FRAME_THRESHOLDS, (False, True)):
        f1 = np.mean(
            [
                score_notes(ref, decode_rolls(p, onset_threshold, frame_threshold, rise), len(p)).note_f1
                for p, ref in zip(predictions, references, strict=True)
            ]
        )
        grid.append((float(f1), onset_threshold, frame_threshold, rise))
    return sorted(grid, reverse=True)


def read_train_notes(build_dir: Path, ids: Sequence[str]) -> list[list[fmt.Note]]:
    """The target notes of the clips `ids` of `build_dir`'s train split, in that order; raises KeyError for a clip the
    split lacks."""
    wanted, targets = set(ids), {}
    for shard in sorted((build_dir / "train").glob("part-*.parquet")):
        for row in pq.read_table(shard, columns=["clip_id", "n_frames", "target"]).to_pylist():
            if row["clip_id"] in wanted:
                targets[row["clip_id"]] = fmt.decode_notes(row["target"], row["n_frames"]).notes
    if missing := wanted - targets.keys():
        raise KeyError(f"{len(missing)} training clips are not in {build_dir}/train, e.g. {sorted(missing)[:3]}")
    return [targets[i] for i in ids]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True, help="frames of the train sample, fit clips first")
    parser.add_argument("--train_build", type=Path, required=True, help="the clip build the sample was drawn from")
    parser.add_argument(
        "--apply",
        nargs=2,
        action="append",
        type=Path,
        required=True,
        metavar=("FRAMES", "OUT_DIR"),
        help="frames of eval clips, and where their notes.jsonl and ridge.json go",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    ids, frames, source = load_frames(args.train)
    if len(ids) <= HELD_OUT_CLIPS:
        raise ValueError(f"{args.train} has {len(ids)} clips; the fit needs more than the {HELD_OUT_CLIPS} held out")
    notes = read_train_notes(args.train_build, ids)
    rolls = np.stack([build_target_rolls(clip_notes, frames.shape[1]) for clip_notes in notes])
    fit = len(ids) - HELD_OUT_CLIPS
    system = build_ridge_system(frames[:fit], rolls[:fit])
    print(
        f"{args.train.stem}: {system.n_frames} fit frames of dim {len(system.mean)}, {time.perf_counter() - start:.0f} s"
    )
    penalty, held_out, mse = choose_penalty(system, frames[fit:], rolls[fit:])
    grid = choose_decoding(held_out, notes[fit:])
    held_out_f1, onset_threshold, frame_threshold, rise = grid[0]
    print(
        f"penalty {penalty:g}, thresholds {onset_threshold} {frame_threshold} rise {rise}: held-out F1 {held_out_f1:.4f}"
    )
    weights = system.solve(penalty)
    choices = {
        "feature": args.train.stem,
        "source": source,
        "dim": len(system.mean),
        "train_clips": len(ids),
        "fit_clips": fit,
        "held_out_clips": HELD_OUT_CLIPS,
        "fit_frames": system.n_frames,
        "held_out_mse": mse,
        "penalty_per_frame": penalty,
        "onset_threshold": onset_threshold,
        "frame_threshold": frame_threshold,
        "rise": rise,
        "held_out_note_f1": held_out_f1,
        "decoding_top5": grid[:5],
        "fit_seconds": round(time.perf_counter() - start),
    }
    for path, out in args.apply:
        eval_ids, eval_frames, eval_source = load_frames(path)
        if eval_source != source:
            raise ValueError(f"{path} holds {eval_source!r}, the fit read {source!r}")
        if shared := set(eval_ids) & set(ids):
            raise ValueError(f"{len(shared)} clips of {path} are training clips, e.g. {sorted(shared)[:3]}")
        out.mkdir(parents=True, exist_ok=True)
        with (out / "notes.jsonl").open("w") as f:
            for clip_id, clip_frames in zip(eval_ids, eval_frames, strict=True):
                found = decode_rolls(system.predict(weights, clip_frames), onset_threshold, frame_threshold, rise)
                events = [[n.onset / fmt.FPS, n.offset / fmt.FPS, n.pitch] for n in found]
                f.write(json.dumps({"id": clip_id, "notes": events}) + "\n")
        (out / "ridge.json").write_text(json.dumps(choices | {"clips": len(eval_ids)}, indent=2) + "\n")
        print(f"{len(eval_ids)} clips -> {out / 'notes.jsonl'}")


if __name__ == "__main__":
    main()
