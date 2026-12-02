"""Fetch MAESTRO v3 recordings one performance at a time from the 108 GB zip, by HTTP range requests.

A local build fetches a few performances per split, a cloud build all of them:

    python -m mtx.data.maestro_audio --data-root $MTX_DATA_ROOT --split test --count 20 [--split train ...]
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import fsspec

from mtx.data.paths import resolve_data_root
from mtx.data.seeding import build_rng
from mtx.data.sources.base import Split
from mtx.data.sources.maestro import AUDIO_DIR, SPLITS_BY_NAME, load_maestro_rows

MAESTRO_ZIP_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip"
_ZIP_ROOT = "maestro-v3.0.0/"
_RANGE_BLOCK = 1 << 24


def fetch_maestro_audio(raw_root: Path, split: Split, count: int | None, seed: int = 0) -> list[Path]:
    """Download `count` random performances of `split` (all with None) from the full zip by range requests."""
    rows = [r for r in load_maestro_rows(raw_root) if SPLITS_BY_NAME[r["split"]] == split]
    order = build_rng("maestro-audio", split, seed).permutation(len(rows))
    chosen = [rows[i] for i in order[: count if count is not None else len(rows)]]
    out_dir = raw_root / AUDIO_DIR
    fetched = []
    with fsspec.open(MAESTRO_ZIP_URL, "rb", block_size=_RANGE_BLOCK) as remote, zipfile.ZipFile(remote) as zf:
        for row in chosen:
            dest = out_dir / row["audio_filename"]
            if not dest.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                part = dest.with_name(dest.name + ".part")
                with zf.open(_ZIP_ROOT + row["audio_filename"]) as src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst, _RANGE_BLOCK)
                part.replace(dest)
            fetched.append(dest)
    return fetched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, help="defaults to $MTX_DATA_ROOT")
    parser.add_argument("--split", action="append", choices=sorted(SPLITS_BY_NAME.values()), required=True)
    parser.add_argument("--count", type=int, action="append", help="performances per --split (omit for all)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    counts = args.count or [None] * len(args.split)
    if len(counts) != len(args.split):
        parser.error("give --count once per --split, or not at all")
    raw_root = resolve_data_root(args.data_root) / "raw"
    for split, count in zip(args.split, counts, strict=True):
        paths = fetch_maestro_audio(raw_root, split, count, args.seed)
        print(f"{split}: {len(paths)} performances in {raw_root / AUDIO_DIR}")


if __name__ == "__main__":
    main()
