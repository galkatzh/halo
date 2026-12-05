"""Whole recordings as the note task reads them: every 5 s window of a performance from its start, with the features
and target notes a clip of that window would have, so a model transcribes the recording window by window and
`mtx.evaluate.pieces` stitches and scores it. Takes the performances of a real source's split whose recording no
build in `--exclude` holds a clip of (a render of the same MIDI may have been).

    python -m mtx.data.recordings --source maestro --split test --exclude train-v1 dev-v1 train-v1-sample \\
        --out <dir> [--data-root DIR] [--max-pieces N] [--workers N] [--seed 0]

Writes `<out>/windows.jsonl`, eval rows (`mtx.evaluate.run`) that also name their piece and window, and
`<out>/pieces.jsonl`, per performance its window count, frames and whole reference notes.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from multiprocessing import get_context
from pathlib import Path

import pyarrow.parquet as pq

from mtx.data import sources as _sources  # noqa: F401  (registers every source)
from mtx.data.audio import SAMPLE_RATE, pcm16_to_float
from mtx.data.clips import build_window_pcm, load_real_window
from mtx.data.effects import sample_chain
from mtx.data.features import resolve_n_frames
from mtx.data.mix import DEFAULT_WINDOW_S
from mtx.data.note_model import MODEL_FILE, build_note_frames_text, load_note_model
from mtx.data.paths import resolve_data_root
from mtx.data.refeature import WORKER_PEAK_GB
from mtx.data.resources import resolve_workers
from mtx.data.seeding import build_rng, resolve_seed
from mtx.data.sources.base import Piece, SourceBase, build_source
from mtx.data.windows import resolve_duration
from mtx.fmt import NOTE_MODEL_VERSION, build_messages, encode_notes, notes_from_seconds

_worker: dict = {}


def load_built_pieces(build_dirs: Iterable[Path], source: str) -> set[str]:
    """Ids of the pieces of `source` that finished builds hold a clip of; raises for a directory with no clip table."""
    built = set()
    for build_dir in build_dirs:
        parts = sorted(build_dir.glob("*/part-*.parquet"))
        if not parts:
            raise FileNotFoundError(f"{build_dir} holds no clip table")
        for part in parts:
            table = pq.read_table(part, columns=["source", "piece_id"]).to_pylist()
            built.update(r["piece_id"] for r in table if r["source"] == source)
    return built


def find_unheard_pieces(source: SourceBase, split: str, built: set[str]) -> list[Piece]:
    """The pieces of `split` not in `built`, in id order; raises when the source has none."""
    pieces = [p for p in source.list_pieces() if p.split == split and p.piece_id not in built]
    if not pieces:
        raise ValueError(f"{source.name} has no {split} piece outside the excluded builds; fetch more recordings")
    return sorted(pieces, key=lambda p: p.piece_id)


def build_window_row(piece: Piece, events: list[tuple[float, float, int]], start_s: float, seed: int, session) -> dict:
    """The eval row of the window of `piece` from `start_s`, as a clean clip of seed `seed` gets it: the same lead,
    peak normalization and features, and the same target notes. It is the row `mtx.train.convert` writes for such a
    clip, less the id."""
    n_frames = resolve_n_frames(DEFAULT_WINDOW_S)
    audio, lead = load_real_window(piece.audio_path, start_s, DEFAULT_WINDOW_S, SAMPLE_RATE)
    chain = sample_chain("clean", build_rng(seed, "effects"), None)
    pcm = build_window_pcm(audio, SAMPLE_RATE, chain, None, lead, DEFAULT_WINDOW_S)
    frames_text = build_note_frames_text(pcm16_to_float(pcm), SAMPLE_RATE, n_frames, session)
    return {
        "source": piece.source,
        "kind": "real",
        "n_frames": n_frames,
        "prompt": build_messages(frames_text, n_frames, features_version=NOTE_MODEL_VERSION),
        "target": encode_notes(notes_from_seconds(events, start_s, n_frames)),
    }


def build_recording(piece: Piece, source: SourceBase, seed: int, session) -> tuple[dict, list[dict]]:
    """A performance's record (window count, frames, whole reference notes) and its window rows, in order; a
    window's normalization is drawn from `seed` and its id."""
    tracks = source.load_tracks(piece)
    events = [(n.onset_s, n.offset_s, n.pitch) for t in tracks if not t.is_drum for n in t.notes]
    duration = piece.duration_s if piece.duration_s is not None else resolve_duration(tracks)
    n_windows = math.ceil(duration / DEFAULT_WINDOW_S)
    rows = [
        {
            "id": window_id,
            **build_window_row(piece, events, k * DEFAULT_WINDOW_S, resolve_seed(seed, window_id), session),
        }
        | {"piece_id": piece.piece_id, "window": k}
        for k, window_id in ((k, f"{piece.piece_id}#{k}") for k in range(n_windows))
    ]
    n_frames = n_windows * resolve_n_frames(DEFAULT_WINDOW_S)
    record = {
        "piece_id": piece.piece_id,
        "source": piece.source,
        "n_windows": n_windows,
        "n_frames": n_frames,
        "duration_s": duration,
        "license": piece.license,
        "meta": piece.meta,
        "notes": encode_notes(notes_from_seconds(events, 0.0, n_frames)),
    }
    return record, rows


def _init_worker(source_name: str, split: str, raw_root: str, model_path: str, seed: int) -> None:
    source = build_source(source_name, Path(raw_root), {split: 1})
    _worker.update(source=source, seed=seed, session=load_note_model(Path(model_path)))


def _run_piece(piece: Piece) -> tuple[dict, list[dict]]:
    return build_recording(piece, _worker["source"], _worker["seed"], _worker["session"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="a real-audio source, e.g. maestro")
    parser.add_argument("--split", default="test")
    parser.add_argument("--exclude", nargs="+", default=[], help="builds under <data-root>/clips whose pieces to skip")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="defaults to $MTX_DATA_ROOT")
    parser.add_argument("--max-pieces", type=int, help="the first N unheard pieces by id")
    parser.add_argument("--workers", type=int, help="default: what free memory and the CPU quota allow")
    parser.add_argument("--seed", type=int, default=0, help="seed of the windows' peak normalization")
    args = parser.parse_args()
    data_root = resolve_data_root(args.data_root)
    raw_root = data_root / "raw"
    source = build_source(args.source, raw_root, {args.split: 1})
    if source.kind != "real":
        parser.error(f"{args.source} renders MIDI; whole recordings come from a real-audio source")
    built = load_built_pieces((data_root / "clips" / name for name in args.exclude), args.source)
    pieces = find_unheard_pieces(source, args.split, built)[: args.max_pieces]
    model_path = raw_root / "basic-pitch" / MODEL_FILE
    workers = min(resolve_workers(args.workers, WORKER_PEAK_GB), len(pieces))
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        get_context("spawn").Pool(
            workers, _init_worker, (args.source, args.split, str(raw_root), str(model_path), args.seed)
        ) as pool,
        (args.out / "pieces.jsonl").open("w") as pieces_file,
        (args.out / "windows.jsonl").open("w") as windows_file,
    ):
        for record, rows in pool.imap(_run_piece, pieces):
            pieces_file.write(json.dumps(record) + "\n")
            windows_file.writelines(json.dumps(r) + "\n" for r in rows)
    hours = sum(p.duration_s or 0.0 for p in pieces) / 3600
    print(f"{len(pieces)} {args.source} {args.split} recordings ({hours:.2f} h) -> {args.out}")


if __name__ == "__main__":
    main()
