"""Audio for an outside transcriber: the clips of an eval set, or whole recordings, as WAV files with an index
(`{"id", "wav"}` per line) that `baselines/run_basic_pitch.py` reads. Its notes are scored by `mtx.evaluate.run
--external` (clips) or `mtx.evaluate.pieces --external` (recordings).

    python -m mtx.data.export_audio clips --build_dir <clip build with audio> --eval_set <name> --out <dir>
    python -m mtx.data.export_audio recordings --recordings <mtx.data.recordings output> --out <dir> \\
        [--data-root DIR]
`clips` also writes `reference.jsonl`, each clip's reference notes in seconds: scored as an outside transcriber, they
must reach 1.0, which checks the export.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

from mtx.data import sources as _sources  # noqa: F401  (registers every source)
from mtx.data.audio import decode_flac
from mtx.data.paths import resolve_data_root
from mtx.data.sources.base import build_source

INDEX_FILE = "index.jsonl"
REFERENCE_FILE = "reference.jsonl"


def export_clips(build_dir: Path, eval_set: str, out: Path) -> int:
    """One 16-bit WAV per clip of `eval_set`, in the set's order, with the index and the reference notes (drums left
    out, as targets leave them); returns the clip count. Raises KeyError for a clip the build lacks."""
    ids = json.loads((build_dir / "eval_sets.json").read_text())[eval_set]
    wanted = set(ids)
    rows = {}
    for shard in sorted(build_dir.glob("*/part-*.parquet")):
        table = pq.read_table(shard, columns=["clip_id", "audio_flac", "notes"])
        rows.update((r["clip_id"], r) for r in table.to_pylist() if r["clip_id"] in wanted)
    if missing := wanted - rows.keys():
        raise KeyError(f"{len(missing)} clips of {eval_set} are not in {build_dir}, e.g. {sorted(missing)[:3]}")
    (out / "wav").mkdir(parents=True, exist_ok=True)
    with (out / INDEX_FILE).open("w") as index, (out / REFERENCE_FILE).open("w") as reference:
        for i, clip_id in enumerate(ids):
            audio, sr = decode_flac(rows[clip_id]["audio_flac"])
            wav = out / "wav" / f"{i:05d}.wav"
            sf.write(wav, audio, sr, subtype="PCM_16")
            index.write(json.dumps({"id": clip_id, "wav": str(wav)}) + "\n")
            notes = [[n["onset_s"], n["offset_s"], n["pitch"]] for n in rows[clip_id]["notes"] if not n["is_drum"]]
            reference.write(json.dumps({"id": clip_id, "notes": notes}) + "\n")
    return len(ids)


def export_recordings(recordings_dir: Path, raw_root: Path, out: Path) -> int:
    """The index of the recordings `mtx.data.recordings` cut into windows, pointing at each source file as it is;
    returns the recording count. Raises KeyError for a recording its source no longer lists."""
    records = [json.loads(line) for line in (recordings_dir / "pieces.jsonl").open()]
    pieces = {}
    for name in sorted({r["source"] for r in records}):
        pieces[name] = {p.piece_id: p for p in build_source(name, raw_root, {"test": 1}).list_pieces()}
    out.mkdir(parents=True, exist_ok=True)
    with (out / INDEX_FILE).open("w") as index:
        for record in records:
            piece = pieces[record["source"]].get(record["piece_id"])
            if piece is None:
                raise KeyError(
                    f"{record['source']} no longer lists {record['piece_id']}: is {raw_root} the data root?"
                )
            index.write(json.dumps({"id": record["piece_id"], "wav": str(piece.audio_path)}) + "\n")
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    clips = sub.add_parser("clips", help="the clips of an eval set of a clip build that keeps its audio")
    clips.add_argument("--build_dir", type=Path, required=True)
    clips.add_argument("--eval_set", required=True)
    recordings = sub.add_parser("recordings", help="whole recordings, as mtx.data.recordings chose them")
    recordings.add_argument("--recordings", type=Path, required=True)
    recordings.add_argument("--data-root", type=Path, help="defaults to $MTX_DATA_ROOT")
    for p in (clips, recordings):
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "clips":
        n = export_clips(args.build_dir, args.eval_set, args.out)
    else:
        n = export_recordings(args.recordings, resolve_data_root(args.data_root) / "raw", args.out)
    print(f"{n} {args.mode} -> {args.out / INDEX_FILE}")


if __name__ == "__main__":
    main()
