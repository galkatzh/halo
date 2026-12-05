"""Build clip-table shards: plan a mix's clips, keep one shard's pieces, build them in parallel, write parquet.

    python -m mtx.data.build --mix mtx/data/mixes/dev-v1.json --data-root $MTX_DATA_ROOT \\
        [--shard 0 --num-shards 1] [--workers N | --max-memory-gb G] [--tokenizer PATH_OR_REPO] [--rooms DIR]

Writes `<data-root>/clips/<mix name>/<split>/part-<shard>.parquet` and `meta/shard-<shard>.json`. Shards split by
piece, so every clip of a piece is built by one shard; the output is the same for any `--workers`. Without
`--workers` the pool is as large as free memory (or `--max-memory-gb`) and the CPU quota allow. Workers build from
the parent's piece lists, so files added under the data root while a build runs cannot move a clip to another piece.
A mix's `exclude` builds must be finished: their clips' windows are read before planning.
Then run `python -m mtx.data.finalize <build dir>` for the eval sets, the overlap report and `metadata.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from mtx.data import sources as _sources  # noqa: F401  (registers every source)
from mtx.data.clips import CLIP_SCHEMA, BuildContext, ClipJob, build_clip, resolve_piece_slot
from mtx.data.mix import Mix, load_mix
from mtx.data.paths import resolve_data_root
from mtx.data.resources import resolve_workers
from mtx.data.rooms import load_room_bank
from mtx.data.seeding import build_rng
from mtx.data.sources.base import Piece, SourceBase, Split, build_source
from mtx.data.synth.fluid import FluidRenderer
from mtx.data.synth.soundfonts import require_soundfonts
from mtx.data.tokens import TOKENIZER_REPO, load_tokenizer
from mtx.fmt import FORMAT_VERSION

ROW_GROUP = 64
ROOMS_DEFAULT = Path("rooms") / "rooms-v1"
# Peak RSS of one build worker without SoundFonts (librosa, tokenizer, sources, one clip in flight): about 0.5 GB
# measured with the GM SoundFonts, so this leaves headroom. A SoundFont adds up to its file size while a track
# renders with it: a piano preset pulls in nearly all of a piano SoundFont (Salamander: 1.6 GB peak, 1.78 estimated).
WORKER_BASE_GB = 0.6
# A worker is replaced after this many tasks, so memory a task leaves behind cannot accumulate.
TASKS_PER_WORKER = 25

_worker_ctx: BuildContext | None = None


@dataclass(frozen=True)
class BuildPaths:
    data_root: Path
    mix: Path
    tokenizer: str
    rooms: Path

    @property
    def raw_root(self) -> Path:
        return self.data_root / "raw"


def build_sources(mix: Mix, raw_root: Path) -> dict[str, SourceBase]:
    return {name: build_source(name, raw_root, sm.clips, **sm.options) for name, sm in mix.sources.items()}


def build_piece_lists(mix: Mix, sources: dict[str, SourceBase]) -> dict[tuple[str, Split], list[Piece]]:
    """Per (source, split) asked for, its pieces in a seeded order; raises if a split has none."""
    out = {}
    for name, sm in sorted(mix.sources.items()):
        pieces = sources[name].list_pieces()
        for split, n in sorted(sm.clips.items()):
            if n <= 0:
                continue
            subset = [p for p in pieces if p.split == split]
            if not subset:
                raise ValueError(f"source {name!r} has no {split} pieces; drop the split from the mix or fetch data")
            order = build_rng(mix.seed, "pieces", name, split).permutation(len(subset))
            out[(name, split)] = [subset[i] for i in order]
    return out


def plan_tasks(
    mix: Mix, pieces: dict[tuple[str, Split], list[Piece]], shard: int, num_shards: int
) -> list[list[ClipJob]]:
    """This shard's work, one task per piece (`resolve_piece_slot`): the jobs that share its parsed notes."""
    by_piece: dict[tuple[str, Split, int], list[ClipJob]] = {}
    for (name, split), plist in sorted(pieces.items()):
        n = mix.sources[name].clips[split]
        for i in range(n):
            piece_index, _ = resolve_piece_slot(i, n, len(plist))
            if piece_index % num_shards == shard:
                by_piece.setdefault((name, split, piece_index), []).append(ClipJob(name, split, i))
    return [by_piece[k] for k in sorted(by_piece)]


def build_plan(paths: BuildPaths) -> tuple[Mix, dict[tuple[str, Split], list[Piece]]]:
    """The mix and its piece lists: all the planning needs, without the heavy assets."""
    mix = load_mix(paths.mix)
    return mix, build_piece_lists(mix, build_sources(mix, paths.raw_root))


def resolve_worker_peak_gb(paths: BuildPaths) -> float:
    """Expected peak RSS of one worker of the mix: the base plus its largest SoundFont."""
    mix = load_mix(paths.mix)
    if not mix.uses_fluidsynth:
        return WORKER_BASE_GB
    soundfonts = require_soundfonts(paths.raw_root, mix.soundfonts).values()
    return WORKER_BASE_GB + max(sf.path.stat().st_size for sf in soundfonts) / 2**30


def load_built_windows(build_dirs: Iterable[Path]) -> dict[str, list[tuple[float, float]]]:
    """Piece id -> (start, end) in the piece's seconds of every clip of finished builds; raises for a directory
    with no clip table. An augmented clip's window is in its stretched render's time, so it is scaled back."""
    windows: dict[str, list[tuple[float, float]]] = {}
    for build_dir in build_dirs:
        parts = sorted(build_dir.glob("*/part-*.parquet"))
        if not parts:
            raise FileNotFoundError(f"{build_dir} holds no clip table: build it before a mix that excludes it")
        for part in parts:
            columns = ["piece_id", "window_start_s", "duration_s", "render"]
            for r in pq.read_table(part, columns=columns).to_pylist():
                stretch = json.loads(r["render"]).get("augment", {}).get("stretch", 1.0) if r["render"] else 1.0
                start = r["window_start_s"] / stretch
                windows.setdefault(r["piece_id"], []).append((start, start + r["duration_s"] / stretch))
    return windows


def build_context(
    paths: BuildPaths,
    mix: Mix,
    pieces: dict[tuple[str, Split], list[Piece]],
    excluded: dict[str, list[tuple[float, float]]],
) -> BuildContext:
    """Load a worker's sources, tokenizer, SoundFont presets (if the mix renders with them) and room bank."""
    return BuildContext(
        mix=mix,
        sources=build_sources(mix, paths.raw_root),
        pieces=pieces,
        excluded=excluded,
        tokenizer=load_tokenizer(paths.tokenizer),
        fluid=FluidRenderer(require_soundfonts(paths.raw_root, mix.soundfonts)) if mix.uses_fluidsynth else None,
        rooms=load_room_bank(paths.rooms) if mix.uses_effects else None,
    )


def _init_worker(
    paths: BuildPaths,
    mix: Mix,
    pieces: dict[tuple[str, Split], list[Piece]],
    excluded: dict[str, list[tuple[float, float]]],
) -> None:
    global _worker_ctx
    _worker_ctx = build_context(paths, mix, pieces, excluded)


def build_task(ctx: BuildContext, jobs: Sequence[ClipJob]) -> list[dict]:
    """The rows of one task's jobs; a job that would repeat a clip yields none."""
    return [row for job in jobs if (row := build_clip(ctx, job)) is not None]


def _read_peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _run_task(jobs: Sequence[ClipJob]) -> tuple[list[dict], float]:
    """A task's rows and the worker's peak RSS so far."""
    if _worker_ctx is None:
        raise RuntimeError("worker context missing: _run_task runs only in a pool started with _init_worker")
    return build_task(_worker_ctx, jobs), _read_peak_rss_mb()


class _ShardWriter:
    """Parquet writers per split, written to a temporary name and moved into place on close."""

    def __init__(self, out_dir: Path, shard: int) -> None:
        self.out_dir, self.shard = out_dir, shard
        self.writers: dict[str, pq.ParquetWriter] = {}
        self.buffers: dict[str, list[dict]] = {}

    def _path(self, split: str) -> Path:
        return self.out_dir / split / f"part-{self.shard:05d}.parquet"

    def add(self, row: dict) -> None:
        buf = self.buffers.setdefault(row["split"], [])
        buf.append(row)
        if len(buf) >= ROW_GROUP:
            self._flush(row["split"])

    def _flush(self, split: str) -> None:
        rows = self.buffers.pop(split, [])
        if not rows:
            return
        if split not in self.writers:
            path = self._path(split)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.writers[split] = pq.ParquetWriter(str(path) + ".tmp", CLIP_SCHEMA, compression="zstd")
        self.writers[split].write_table(pa.Table.from_pylist(rows, schema=CLIP_SCHEMA))

    def close(self) -> None:
        for split in list(self.buffers):
            self._flush(split)
        for split, writer in self.writers.items():
            writer.close()
            os.replace(str(self._path(split)) + ".tmp", self._path(split))


def run_shard(paths: BuildPaths, shard: int, num_shards: int, workers: int) -> dict:
    """Build one shard into `<data-root>/clips/<mix name>/` and return its summary (also saved under `meta/`)."""
    started = time.time()
    mix, pieces = build_plan(paths)
    tasks = plan_tasks(mix, pieces, shard, num_shards)
    out_dir = paths.data_root / "clips" / mix.name
    excluded = load_built_windows(paths.data_root / "clips" / name for name in mix.exclude)
    writer = _ShardWriter(out_dir, shard)
    counts: Counter[str] = Counter()
    tokens: dict[str, list[int]] = {"prompt": [], "target": []}
    if workers <= 1:
        ctx = build_context(paths, mix, pieces, excluded)
        results = ((build_task(ctx, jobs), _read_peak_rss_mb()) for jobs in tasks)
        pool = None
    else:
        pool = get_context("spawn").Pool(
            workers,
            initializer=_init_worker,
            initargs=(paths, mix, pieces, excluded),
            maxtasksperchild=TASKS_PER_WORKER,
        )
        results = pool.imap(_run_task, tasks)
    worker_peak_mb = 0.0
    for rows, peak_mb in results:
        worker_peak_mb = max(worker_peak_mb, peak_mb)
        for row in rows:
            writer.add(row)
            tier = json.loads(row["render"])["effects_tier"] if row["render"] else "clean"
            counts[f"{row['source']}/{row['split']}/{tier}"] += 1
            tokens["prompt"].append(row["prompt_tokens"])
            tokens["target"].append(row["target_tokens"])
    if pool is not None:
        pool.close()
        pool.join()
    writer.close()
    elapsed = time.time() - started
    summary = {
        "shard": shard,
        "num_shards": num_shards,
        "workers": workers,
        "clips": sum(counts.values()),
        "counts": dict(sorted(counts.items())),
        "elapsed_s": round(elapsed, 1),
        "clips_per_s": round(sum(counts.values()) / elapsed, 3),
        "worker_peak_rss_mb": round(worker_peak_mb),
        "parent_peak_rss_mb": round(_read_peak_rss_mb()),
        "prompt_tokens_max": max(tokens["prompt"], default=0),
        "target_tokens_max": max(tokens["target"], default=0),
        "format_version": FORMAT_VERSION,
        "features": mix.features.as_dict(),
        "tokenizer": paths.tokenizer,
        "mix": mix.as_dict(),
    }
    meta = out_dir / "meta" / f"shard-{shard:05d}.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mix", type=Path, required=True, help="a mix JSON (mtx/data/mixes/)")
    parser.add_argument("--data-root", type=Path, help="defaults to $MTX_DATA_ROOT")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, help="pool size; default: what memory and CPUs allow")
    parser.add_argument("--max-memory-gb", type=float, help="memory the pool may use; default: what is free")
    parser.add_argument("--tokenizer", default=TOKENIZER_REPO, help="tokenizer.json, its directory, or a Hub repo")
    parser.add_argument("--rooms", type=Path, help=f"room bank directory; defaults to <data-root>/{ROOMS_DEFAULT}")
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error("need 0 <= --shard < --num-shards")
    data_root = resolve_data_root(args.data_root)
    paths = BuildPaths(data_root, args.mix, args.tokenizer, args.rooms or data_root / ROOMS_DEFAULT)
    workers = resolve_workers(args.workers, resolve_worker_peak_gb(paths), args.max_memory_gb)
    summary = run_shard(paths, args.shard, args.num_shards, workers)
    keys = (
        "shard",
        "workers",
        "clips",
        "elapsed_s",
        "clips_per_s",
        "worker_peak_rss_mb",
        "parent_peak_rss_mb",
        "counts",
    )
    print(json.dumps({k: summary[k] for k in keys}, indent=2))


if __name__ == "__main__":
    main()
