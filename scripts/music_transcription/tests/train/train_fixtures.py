"""A small clip build made with `mtx.fmt`, shaped like the data agent's: <split>/part-*.parquet and eval_sets.json.

Each clip's peaks come straight from its notes (a peak per held frame, an onset cue at the note's first frame, a
quieter overtone two octaves up), so the onset-peak heuristic transcribes it exactly.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from mtx import fmt

MTX_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = MTX_ROOT.parents[1]
FAKE_VLLM = Path(__file__).with_name("fake_vllm_server.py")
OVERTONE = 24


def build_clip(rng: random.Random, clip_id: str, *, piece_id: str, split: str, source: str, kind: str) -> dict:
    n_frames = 150
    pitches = rng.sample(range(40, 64), 6)
    onsets = sorted(rng.sample(range(0, n_frames - 30), 6))
    notes = [fmt.Note(t, p, t + rng.randint(3, 25)) for t, p in zip(onsets, pitches, strict=True)]
    frames: dict[int, list[fmt.Peak]] = {}
    for n in notes:
        for t in range(n.onset, n.offset):
            cue = t == n.onset
            frames.setdefault(t, []).append(fmt.Peak(n.pitch, 7 if cue else 5, cue))
            frames[t].append(fmt.Peak(n.pitch + OVERTONE, 4 if cue else 3, cue))
    prompt = fmt.build_prompt(fmt.encode_frames(frames), n_frames)
    target = fmt.encode_notes(notes)
    return {
        "clip_id": clip_id,
        "source": source,
        "kind": kind,
        "piece_id": piece_id,
        "split": split,
        "license": "CC-BY-4.0",
        "n_frames": n_frames,
        "features_version": fmt.FORMAT_VERSION,
        "prompt": prompt,
        "target": target,
        "prompt_tokens": len(prompt) // 3,
        "target_tokens": len(target) // 2,
        "audio_flac": b"not read by the converter",
    }


def write_clip_build(build_dir: Path, clips: list[dict], eval_sets: dict[str, list[str]]) -> Path:
    for split in {c["split"] for c in clips}:
        rows = [c for c in clips if c["split"] == split]
        (build_dir / split).mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), build_dir / split / "part-00000.parquet")
    (build_dir / "eval_sets.json").write_text(json.dumps(eval_sets))
    return build_dir


def build_fake_clips(seed: int = 0) -> tuple[list[dict], dict[str, list[str]]]:
    """Train: 6 pieces of 3 clips over two sources; val and test: 2 pieces each; eval sets over val and test."""
    rng = random.Random(seed)
    clips = []
    layout = [("train", 6, 3), ("val", 2, 2), ("test", 2, 3)]
    for split, n_pieces, n_clips in layout:
        for p in range(n_pieces):
            source, kind = ("maestro", "real") if p % 2 == 0 else ("synth-midi", "synthetic")
            for c in range(n_clips):
                clip_id = f"{split}-{p}-{c}"
                clips.append(
                    build_clip(rng, clip_id, piece_id=f"{split}-piece-{p}", split=split, source=source, kind=kind)
                )
    held_out = [c["clip_id"] for c in clips if c["split"] != "train"]
    return clips, {"eval-mini": held_out[::2], "eval-full": held_out}
