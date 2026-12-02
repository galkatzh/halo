"""Re-render a finished build's prompts with the note-model front end, keeping every clip, its audio, notes and target,
so two front ends are compared on identical clips.

    python -m mtx.data.refeature <build dir> [--out DIR] [--data-root DIR] [--tokenizer SRC] [--workers N]

Writes `<out>/<split>/part-*.parquet` (default `<build dir>-bpnote`) with new `prompt`, `prompt_tokens` and
`features_version`, copies the eval sets, the reports and `meta/`, and records both front ends in `metadata.json`.
The output appears only once complete.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from mtx.data.audio import decode_flac
from mtx.data.clips import CLIP_SCHEMA
from mtx.data.note_model import MODEL_FILE, NOTE_MODEL, NoteModelConfig, build_note_frames_text, load_note_model
from mtx.data.paths import resolve_data_root
from mtx.data.resources import resolve_workers
from mtx.data.slim import REPORT_FILES, REQUIRED_FILES
from mtx.data.tokens import PROMPT_BUDGET, TOKENIZER_REPO, count_tokens, load_tokenizer
from mtx.fmt import NOTE_MODEL_VERSION, build_prompt

METADATA_FILE = "metadata.json"
WORKER_PEAK_GB = 0.6

_worker: dict = {}


def _init_worker(model_path: str, tokenizer: str, cfg: NoteModelConfig) -> None:
    _worker.update(session=load_note_model(Path(model_path)), tokenizer=load_tokenizer(tokenizer), cfg=cfg)


def refeature_rows(rows: list[dict], session, tokenizer, cfg: NoteModelConfig) -> list[dict]:
    """The rows with their prompt rebuilt from their own audio by the note-model front end."""
    prompts = []
    for row in rows:
        audio, sr = decode_flac(row["audio_flac"])
        frames_text = build_note_frames_text(audio, sr, row["n_frames"], session, cfg)
        prompts.append(build_prompt(frames_text, row["n_frames"], NOTE_MODEL_VERSION))
    return [
        row | {"prompt": prompt, "prompt_tokens": n, "features_version": NOTE_MODEL_VERSION}
        for row, prompt, n in zip(rows, prompts, count_tokens(tokenizer, prompts), strict=True)
    ]


def _run_row_group(task: tuple[str, int]) -> pa.Table:
    shard, group = task
    rows = pq.ParquetFile(shard).read_row_group(group).to_pylist()
    w = _worker
    return pa.Table.from_pylist(refeature_rows(rows, w["session"], w["tokenizer"], w["cfg"]), schema=CLIP_SCHEMA)


def save_refeatured_build(
    build_dir: Path, out: Path, model_path: Path, tokenizer: str, cfg: NoteModelConfig, workers: int
) -> dict:
    """Write the refeatured copy of `build_dir` to `out` (which must not exist); returns its metadata."""
    if out.exists():
        raise FileExistsError(f"{out} exists; remove it or pass another --out")
    missing = [f for f in (*REQUIRED_FILES, METADATA_FILE) if not (build_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{build_dir} lacks {missing}; run python -m mtx.data.finalize on it first")
    shards = sorted(build_dir.glob("*/part-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no <split>/part-*.parquet shards under {build_dir}")
    source = json.loads((build_dir / METADATA_FILE).read_text())
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tokens = []
    with get_context("spawn").Pool(workers, _init_worker, (str(model_path), tokenizer, cfg)) as pool:
        for shard in shards:
            dst = tmp / shard.relative_to(build_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tasks = [(str(shard), g) for g in range(pq.ParquetFile(shard).num_row_groups)]
            with pq.ParquetWriter(dst, CLIP_SCHEMA, compression="zstd") as writer:
                for table in pool.imap(_run_row_group, tasks):
                    writer.write_table(table)
                    tokens.extend(table.column("prompt_tokens").to_pylist())
    for name in (*REQUIRED_FILES, *REPORT_FILES):
        if name != METADATA_FILE and (build_dir / name).is_file():
            shutil.copy2(build_dir / name, tmp / name)
    if (build_dir / "meta").is_dir():
        shutil.copytree(build_dir / "meta", tmp / "meta")
    metadata = source | {
        "build": out.name,
        "format_version": NOTE_MODEL_VERSION,
        "features": cfg.as_dict(),
        "tokenizer": tokenizer,
        "refeatured_from": {k: source.get(k) for k in ("build", "format_version", "features")},
        "prompt_tokens": {
            "mean": round(float(np.mean(tokens)), 1),
            "p95": int(np.percentile(tokens, 95)),
            "max": max(tokens),
            "within_budget": round(float(np.mean(np.array(tokens) <= PROMPT_BUDGET)), 4),
        },
    }
    (tmp / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n")
    os.replace(tmp, out)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--out", type=Path, help="default: <build dir>-bpnote")
    parser.add_argument("--data-root", type=Path, help=f"holds raw/basic-pitch/{MODEL_FILE}; default $MTX_DATA_ROOT")
    parser.add_argument("--tokenizer", default=TOKENIZER_REPO, help="tokenizer.json, its directory, or a Hub repo")
    parser.add_argument("--top-k", type=int, default=NOTE_MODEL.top_k)
    parser.add_argument("--note-floor", type=float, default=NOTE_MODEL.note_floor)
    parser.add_argument("--onset-threshold", type=float, default=NOTE_MODEL.onset_threshold)
    parser.add_argument("--workers", type=int, help="default: what free memory and the CPU quota allow")
    args = parser.parse_args()
    build_dir = args.build_dir.resolve()
    out = (args.out or build_dir.with_name(build_dir.name + "-bpnote")).resolve()
    model_path = resolve_data_root(args.data_root) / "raw" / "basic-pitch" / MODEL_FILE
    if not model_path.is_file():
        raise FileNotFoundError(f"{model_path} is missing; fetch it with `python -m mtx.data.download basic-pitch`")
    cfg = replace(NOTE_MODEL, top_k=args.top_k, note_floor=args.note_floor, onset_threshold=args.onset_threshold)
    workers = resolve_workers(args.workers, WORKER_PEAK_GB)
    metadata = save_refeatured_build(build_dir, out, model_path, args.tokenizer, cfg, workers)
    print(f"{out}: prompt tokens {metadata['prompt_tokens']}")


if __name__ == "__main__":
    main()
