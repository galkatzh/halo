"""Clip table -> the datasets of one run: SFT conversations, the RL prompt pool and the frozen eval sets, as JSONL.

Every prompt and target is checked against `mtx.fmt` before it is written, so a build made with another text format
fails here instead of training on it. Train clips of a hashed share of pieces go to the RL pool instead of SFT.
Besides the build's frozen sets, every clip of a split in SPLIT_EVAL_SETS forms an eval set named after the split.
`--eval_only` converts a build that holds no train split (an eval set built apart) into its eval sets alone.
Run: PYTHONPATH=scripts/music_transcription python -m mtx.train.convert --build_dir <clips/build> --out_dir <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow.parquet as pq

from mtx import fmt

CLIP_COLUMNS = (
    "clip_id",
    "source",
    "kind",
    "piece_id",
    "split",
    "license",
    "n_frames",
    "features_version",
    "prompt",
    "target",
    "prompt_tokens",
    "target_tokens",
)
SPLITS = ("train", "val", "test")
# Splits whose every clip is an eval set of the split's name: val, which nothing trains on, picks checkpoints.
SPLIT_EVAL_SETS = ("val",)
EVAL_SETS_FILE = "eval_sets.json"
SFT_FILE = "sft.jsonl"
RL_PROMPTS_FILE = "rl_prompts.jsonl"
EVAL_DIR = "eval"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True, slots=True)
class Filters:
    max_prompt_tokens: int  # SFT and RL rows only; eval sets keep every clip
    max_target_tokens: int
    rl_fraction: float  # share of train pieces held out of SFT for RL prompts


def iter_clips(build_dir: Path, split: str) -> Iterator[dict]:
    """Rows of one split, shard by shard, without the audio. A split with no directory yields nothing."""
    for shard in sorted((build_dir / split).glob("part-*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(columns=list(CLIP_COLUMNS)):
            yield from batch.to_pylist()


def validate_clip(clip: dict) -> str:
    """The clip's `<frames>` body; raises ValueError when its prompt or target is not what `mtx.fmt` builds now."""
    cid, version = clip["clip_id"], clip["features_version"]
    if version not in fmt.INPUTS:
        raise ValueError(f"{cid}: features_version {version!r}, this code reads {sorted(fmt.INPUTS)}")
    frames_text = fmt.encode_frames(fmt.frames_from_prompt(clip["prompt"]))
    if fmt.build_prompt(frames_text, clip["n_frames"], version) != clip["prompt"]:
        raise ValueError(f"{cid}: the prompt differs from fmt.build_prompt of its own frames; rebuild the clips")
    parsed = fmt.decode_notes(clip["target"], clip["n_frames"])
    if parsed.n_bad_lines or fmt.encode_notes(parsed.notes) != clip["target"]:
        raise ValueError(f"{cid}: the target is not fmt.encode_notes output for {clip['n_frames']} frames")
    return frames_text


def build_sft_row(clip: dict, frames_text: str) -> dict:
    messages = fmt.build_messages(
        frames_text, clip["n_frames"], clip["target"], features_version=clip["features_version"]
    )
    return {"messages": messages}


def build_prompt_row(clip: dict, frames_text: str) -> dict:
    """A row the sampler and the eval read: the chat prompt plus what the scorer needs."""
    return {
        "id": clip["clip_id"],
        "source": clip["source"],
        "kind": clip["kind"],
        "n_frames": clip["n_frames"],
        "prompt": fmt.build_messages(frames_text, clip["n_frames"], features_version=clip["features_version"]),
        "target": clip["target"],
    }


def is_rl_piece(piece_id: str, fraction: float) -> bool:
    """Stable across runs and machines, so a piece and all its clips land on one side."""
    digest = hashlib.sha256(piece_id.encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < fraction


def load_eval_sets(path: Path) -> dict[str, list[str]]:
    """`{set name: [clip_id, ...]}`; raises on any other shape, or on a set named like a split eval set."""
    sets = json.loads(path.read_text())
    if not isinstance(sets, dict) or not all(
        isinstance(ids, list) and all(isinstance(i, str) for i in ids) for ids in sets.values()
    ):
        raise ValueError(f"{path} must map each eval set name to a list of clip ids")
    clash = sorted(set(sets) & set(SPLIT_EVAL_SETS))
    if clash:
        raise ValueError(f"{path} names eval sets {clash}, which convert builds from whole splits: rename them")
    return sets


def _is_within_budget(clip: dict, filters: Filters) -> bool:
    return clip["prompt_tokens"] <= filters.max_prompt_tokens and clip["target_tokens"] <= filters.max_target_tokens


def _write_jsonl_line(f, row: dict) -> None:
    f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_eval_set(out_dir: Path, name: str, rows: list[dict]) -> dict[str, int]:
    """Write `eval/<name>.jsonl`; returns its clip count per source, as the manifest records it."""
    with (out_dir / EVAL_DIR / f"{name}.jsonl").open("w") as f:
        for row in rows:
            _write_jsonl_line(f, row)
    return dict(Counter(row["source"] for row in rows))


def convert_build(build_dir: Path, out_dir: Path, filters: Filters, *, eval_only: bool = False) -> dict:
    """Write `sft.jsonl`, `rl_prompts.jsonl`, `eval/<set>.jsonl`, then `manifest.json`, which marks a finished run;
    with `eval_only`, the eval sets and the manifest alone.

    Raises ValueError when an eval clip sits in the train split, an eval id is missing from the build, a clip fails
    `validate_clip`, the clips mix features versions, no SFT row results, or an `eval_only` build has train clips.
    Returns the manifest.
    """
    eval_sets = load_eval_sets(build_dir / EVAL_SETS_FILE)
    wanted = {cid for ids in eval_sets.values() for cid in ids}
    counts: dict[str, Counter] = defaultdict(Counter)
    versions = set()
    eval_rows = {}
    split_sets: dict[str, list[str]] = defaultdict(list)
    (out_dir / EVAL_DIR).mkdir(parents=True, exist_ok=True)
    (out_dir / MANIFEST_FILE).unlink(missing_ok=True)
    with ExitStack() as files:
        sft = None if eval_only else files.enter_context((out_dir / SFT_FILE).open("w"))
        rl = None if eval_only else files.enter_context((out_dir / RL_PROMPTS_FILE).open("w"))
        for split in SPLITS:
            for clip in iter_clips(build_dir, split):
                if clip["split"] != split:
                    raise ValueError(f"{clip['clip_id']}: split column {clip['split']!r} in the {split}/ shards")
                if eval_only and split == "train":
                    raise ValueError(f"{build_dir} has train clips: convert it without --eval_only")
                in_eval = clip["clip_id"] in wanted
                if split == "train" and in_eval:
                    raise ValueError(f"{clip['clip_id']} is both an eval clip and a train clip")
                if split in SPLIT_EVAL_SETS:
                    split_sets[split].append(clip["clip_id"])
                    in_eval = True
                if split != "train" and not in_eval:
                    continue
                frames_text = validate_clip(clip)
                versions.add(clip["features_version"])
                if len(versions) > 1:
                    raise ValueError(f"{build_dir} mixes features versions {sorted(versions)}: rebuild it with one")
                if in_eval:
                    eval_rows[clip["clip_id"]] = build_prompt_row(clip, frames_text)
                elif not _is_within_budget(clip, filters):
                    counts["dropped_over_budget"][clip["source"]] += 1
                elif is_rl_piece(clip["piece_id"], filters.rl_fraction):
                    _write_jsonl_line(rl, build_prompt_row(clip, frames_text))
                    counts["rl"][clip["source"]] += 1
                else:
                    _write_jsonl_line(sft, build_sft_row(clip, frames_text))
                    counts["sft"][clip["source"]] += 1
    missing = sorted(wanted - eval_rows.keys())
    if missing:
        raise ValueError(f"{len(missing)} eval clip ids are not in {build_dir}'s val/test shards, e.g. {missing[:3]}")
    if not eval_only and not counts["sft"]:
        raise ValueError(f"no SFT rows from {build_dir}: its train split is empty or every clip is over budget")

    eval_sets.update((split, sorted(ids)) for split, ids in split_sets.items())
    eval_counts = {
        name: _write_eval_set(out_dir, name, [eval_rows[cid] for cid in ids]) for name, ids in eval_sets.items()
    }
    manifest = {
        "format_version": versions.pop(),
        "build": build_dir.name,
        "filters": asdict(filters),
        "counts": {name: dict(c) for name, c in counts.items()},
        "eval_sets": eval_counts,
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def add_split_eval_sets(build_dir: Path, out_dir: Path) -> list[str]:
    """Into a finished conversion of `build_dir`, write the split eval sets its manifest lacks and record them there,
    leaving every other dataset as it is; returns the names added. Raises ValueError when `out_dir` was converted
    from another build or the split's clips have another features version."""
    manifest = json.loads((out_dir / MANIFEST_FILE).read_text())
    if manifest["build"] != build_dir.name:
        raise ValueError(f"{out_dir} was converted from build {manifest['build']!r}, not {build_dir.name!r}")
    added = []
    for split in SPLIT_EVAL_SETS:
        if split in manifest["eval_sets"]:
            continue
        rows = []
        for clip in iter_clips(build_dir, split):
            frames_text = validate_clip(clip)
            if clip["features_version"] != manifest["format_version"]:
                raise ValueError(
                    f"{clip['clip_id']}: features_version {clip['features_version']!r}, the run's datasets are "
                    f"{manifest['format_version']!r}"
                )
            rows.append(build_prompt_row(clip, frames_text))
        if rows:
            manifest["eval_sets"][split] = _write_eval_set(out_dir, split, sorted(rows, key=lambda r: r["id"]))
            added.append(split)
    if added:
        (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build_dir", type=Path, required=True, help="A clip build: <split>/part-*.parquet shards.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Directory the JSONL datasets are written to.")
    parser.add_argument(
        "--max_prompt_tokens",
        type=int,
        default=7168,
        help="Longest prompt kept for SFT and RL, in Nemotron tokens (default: %(default)s).",
    )
    parser.add_argument(
        "--max_target_tokens",
        type=int,
        default=2048,
        help="Longest target kept for SFT and RL; also the sampler's answer budget (default: %(default)s).",
    )
    parser.add_argument(
        "--rl_fraction",
        type=float,
        default=0.05,
        help="Share of train pieces whose clips form the RL prompt pool instead of SFT rows (default: %(default)s).",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Convert a build with no train split (an eval set built apart) into its eval sets alone.",
    )
    parser.add_argument(
        "--add_split_eval_sets",
        action="store_true",
        help="On a finished conversion, only add the split eval sets its manifest lacks (SPLIT_EVAL_SETS).",
    )
    args = parser.parse_args()
    if args.add_split_eval_sets:
        added = add_split_eval_sets(args.build_dir, args.out_dir)
        print(f"added eval sets {added} to {args.out_dir}" if added else f"skip: {args.out_dir} is converted")
        return
    filters = Filters(args.max_prompt_tokens, args.max_target_tokens, args.rl_fraction)
    manifest = convert_build(args.build_dir, args.out_dir, filters, eval_only=args.eval_only)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
