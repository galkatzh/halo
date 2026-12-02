"""Label/audio alignment check of a clip table, using a naive transcriber that reads only the prompt's peaks.

A note starts at each peak marked `+` and lasts while that pitch stays among the frame's peaks. Its note F1 per
source and effects tier says how much of the task the features already give away. The constant-offset check:
for every reference note, the lag from its onset frame to the nearest cued peak of its pitch (within
`MAX_LAG` frames); with labels aligned to the audio, the histogram peaks at 0 and the mean lag stays near 0.

    python -m mtx.data.alignment <build dir> [--split train] [--limit 2000]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from mtx.fmt import Note, Peak, decode_notes, frames_from_prompt
from mtx.score import score_notes

COLUMNS = ["source", "split", "render", "prompt", "target", "n_frames"]
MAX_LAG = 3


def build_heuristic_notes(frames: dict[int, list[Peak]], n_frames: int, max_gap: int = 1) -> list[Note]:
    """Notes from onset-marked peaks, each held until its pitch is missing for more than `max_gap` frames."""
    present: dict[int, set[int]] = defaultdict(set)
    onsets = []
    for t, peaks in frames.items():
        for p in peaks:
            present[p.pitch].add(t)
            if p.onset:
                onsets.append((t, p.pitch))
    notes = []
    for t, pitch in sorted(onsets):
        end, gap = t + 1, 0
        while end < n_frames and gap <= max_gap:
            gap = 0 if end in present[pitch] else gap + 1
            end += 1
        notes.append(Note(t, pitch, max(t + 1, end - gap)))
    # A repeated onset of a held pitch ends the earlier note.
    by_pitch: dict[int, list[Note]] = defaultdict(list)
    for n in notes:
        by_pitch[n.pitch].append(n)
    out = []
    for group in by_pitch.values():
        for a, b in zip(group, group[1:] + [None], strict=True):
            out.append(Note(a.onset, a.pitch, min(a.offset, b.onset)) if b is not None and b.onset < a.offset else a)
    return sorted(out)


def measure_onset_lags(frames: dict[int, list[Peak]], ref: list[Note]) -> list[int]:
    """Per reference note with a cued peak of its pitch within `MAX_LAG` frames, the signed lag to the nearest one."""
    cues: dict[int, list[int]] = defaultdict(list)
    for t, peaks in frames.items():
        for p in peaks:
            if p.onset:
                cues[p.pitch].append(t)
    lags = []
    for n in ref:
        near = [t - n.onset for t in cues.get(n.pitch, []) if abs(t - n.onset) <= MAX_LAG]
        if near:
            lags.append(min(near, key=lambda lag: (abs(lag), lag)))
    return lags


def resolve_group(row: dict) -> str:
    tier = json.loads(row["render"])["effects_tier"] if row["render"] else "clean"
    return f"{row['source']}/{tier}"


def score_rows(rows: list[dict]) -> dict[str, dict]:
    """Per source/tier: mean naive-transcriber scores and the onset-lag histogram with its mode and mean."""
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    lags: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        n_frames = row["n_frames"]
        ref = decode_notes(row["target"], n_frames).notes
        frames = frames_from_prompt(row["prompt"])
        s = score_notes(ref, build_heuristic_notes(frames, n_frames), n_frames)
        group = resolve_group(row)
        for k in ("note_f1", "note_precision", "note_recall", "note_offset_f1", "frame_f1"):
            acc[group][k].append(getattr(s, k))
        lags[group] += measure_onset_lags(frames, ref)
    report = {}
    for name, metrics in sorted(acc.items()):
        hist = np.bincount(np.array(lags[name], dtype=int) + MAX_LAG, minlength=2 * MAX_LAG + 1)
        report[name] = {
            "clips": len(metrics["note_f1"]),
            **{k: round(float(np.mean(v)), 4) for k, v in metrics.items()},
            "onset_lag_hist": {f"{lag:+d}": int(c) for lag, c in zip(range(-MAX_LAG, MAX_LAG + 1), hist, strict=True)},
            "onset_lag_mode": int(np.argmax(hist)) - MAX_LAG,
            "onset_lag_mean": round(float(np.mean(lags[name])), 3) if lags[name] else None,
        }
    return report


def load_rows(build_dir: Path, split: str, limit: int) -> list[dict]:
    rows: list[dict] = []
    for path in sorted((build_dir / split).glob("part-*.parquet")):
        rows.extend(pq.read_table(path, columns=COLUMNS).to_pylist())
        if len(rows) >= limit:
            break
    return rows[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=2000)
    args = parser.parse_args()
    report = score_rows(load_rows(args.build_dir, args.split, args.limit))
    for name, r in report.items():
        print(
            f"{name:40s} n={r['clips']:5d} note_f1={r['note_f1']:.3f} P={r['note_precision']:.3f} "
            f"R={r['note_recall']:.3f} frame_f1={r['frame_f1']:.3f} lag mode={r['onset_lag_mode']:+d} "
            f"mean={r['onset_lag_mean']}"
        )


if __name__ == "__main__":
    main()
