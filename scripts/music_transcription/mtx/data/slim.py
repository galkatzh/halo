"""Slim copy of a finished build for training: every column but `audio_flac`, in the build's own layout.

    python -m mtx.data.slim <build dir> [--out DIR] [--name NAME]

Writes `<out>/<split>/part-*.parquet` (default `<build dir>-slim`) and copies `eval_sets.json`, the reports and
`meta/`, then prints the size and the `modal volume put` command that uploads the copy as `/clips/<name>` (default:
the build's name) to the Volume `$MTX_MODAL_VOLUME` (default `mtx-runs`). The output appears only once complete.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
from pathlib import Path

import pyarrow.parquet as pq

DROPPED_COLUMN = "audio_flac"
REQUIRED_FILES = ("eval_sets.json",)
REPORT_FILES = ("metadata.json", "overlap.json", "alignment.json")
VOLUME_ENV = "MTX_MODAL_VOLUME"
DEFAULT_VOLUME = "mtx-runs"


def save_slim_shard(src: Path, dst: Path) -> int:
    """Copy one parquet shard without `DROPPED_COLUMN`, row group by row group; returns its row count."""
    reader = pq.ParquetFile(src)
    schema = reader.schema_arrow
    if DROPPED_COLUMN not in schema.names:
        raise ValueError(f"{src} has no {DROPPED_COLUMN!r} column: is it already slim?")
    schema = schema.remove(schema.get_field_index(DROPPED_COLUMN))
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with pq.ParquetWriter(dst, schema, compression="zstd") as writer:
        for i in range(reader.num_row_groups):
            table = reader.read_row_group(i, columns=schema.names)
            writer.write_table(table)
            rows += table.num_rows
    return rows


def save_slim_build(build_dir: Path, out: Path) -> int:
    """Write the slim copy of `build_dir` to `out` (which must not exist); returns its clip count."""
    if out.exists():
        raise FileExistsError(f"{out} exists; remove it or pass another --out")
    missing = [f for f in REQUIRED_FILES if not (build_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{build_dir} lacks {missing}; run python -m mtx.data.finalize on it first")
    shards = sorted(build_dir.glob("*/part-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no <split>/part-*.parquet shards under {build_dir}")
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    clips = sum(save_slim_shard(src, tmp / src.relative_to(build_dir)) for src in shards)
    for name in (*REQUIRED_FILES, *REPORT_FILES):
        if (build_dir / name).is_file():
            shutil.copy2(build_dir / name, tmp / name)
    if (build_dir / "meta").is_dir():
        shutil.copytree(build_dir / "meta", tmp / "meta")
    os.replace(tmp, out)
    return clips


def resolve_upload_command(local: Path, name: str) -> str:
    volume = os.environ.get(VOLUME_ENV, DEFAULT_VOLUME)
    return shlex.join(["modal", "volume", "put", volume, str(local), f"/clips/{name}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--out", type=Path, help="default: <build dir>-slim")
    parser.add_argument("--name", help="build name on the Volume; default: the build directory's name")
    args = parser.parse_args()
    build_dir = args.build_dir.resolve()
    out = (args.out or build_dir.with_name(build_dir.name + "-slim")).resolve()
    clips = save_slim_build(build_dir, out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    full = sum(p.stat().st_size for p in build_dir.glob("*/part-*.parquet"))
    print(
        f"{clips} clips -> {out}: {size / 2**20:.1f} MiB ({size / clips * 1e4 / 2**20:.1f} MiB per 10k clips; "
        f"the shards with audio: {full / 2**20:.1f} MiB)"
    )
    print(resolve_upload_command(out, args.name or build_dir.name))


if __name__ == "__main__":
    main()
