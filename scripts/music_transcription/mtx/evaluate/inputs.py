"""What clip builds' prompts show the model on one eval set: prompt tokens, and each reference note by what the text holds
at its pitch within a frame of its onset (`mtx.evaluate.errors.resolve_evidence`). Builds refeatured from one another
(`mtx.data.refeature`) hold the same clips and targets, so this compares their front ends on identical notes.

    python -m mtx.evaluate.inputs --build <name>=<clip build dir> ... --eval_set <eval set | val> --output_dir <dir>
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from mtx import fmt
from mtx.evaluate.errors import EVIDENCE_KINDS, resolve_evidence
from mtx.train.convert import EVAL_SETS_FILE, SPLIT_EVAL_SETS, SPLITS, iter_clips, load_eval_sets


def load_eval_clips(build_dir: Path, eval_set: str) -> list[dict]:
    """The clips of `eval_set` as `mtx.train.convert` forms it: a set of the build's `eval_sets.json`, in its order,
    or every clip of a split in `SPLIT_EVAL_SETS`, by id. Raises KeyError for a set or a clip the build lacks."""
    if eval_set in SPLIT_EVAL_SETS:
        return sorted(iter_clips(build_dir, eval_set), key=lambda c: c["clip_id"])
    ids = load_eval_sets(build_dir / EVAL_SETS_FILE)[eval_set]
    wanted = set(ids)
    held_out = [split for split in SPLITS if split != "train"]
    clips = {c["clip_id"]: c for split in held_out for c in iter_clips(build_dir, split) if c["clip_id"] in wanted}
    if missing := wanted - clips.keys():
        raise KeyError(f"{len(missing)} clips of {eval_set} are not in {build_dir}, e.g. {sorted(missing)[:3]}")
    return [clips[i] for i in ids]


def _share(evidence: Counter, kinds: Sequence[str]) -> float:
    """The share of the counted notes whose evidence is one of `kinds`; 1.0 for no notes, as `feature_sweep` has it."""
    n_ref = sum(evidence.values())
    return sum(evidence[k] for k in kinds) / n_ref if n_ref else 1.0


def measure_clips(clips: Sequence[dict]) -> dict:
    """Prompt tokens (median, mean, max) and the reference notes by `EVIDENCE_KINDS`, with the shares whose pitch the
    text holds near the onset (`visible`) and holds there with a start mark (`start_marked`): over all notes, and
    as the mean of each clip's share (`*_clip_mean`, the measure of `mtx.data.feature_sweep`)."""
    per_clip = []
    for clip in clips:
        frames = fmt.frames_from_prompt(clip["prompt"])
        ref = fmt.decode_notes(clip["target"], clip["n_frames"]).notes
        per_clip.append(Counter(resolve_evidence(frames, n) for n in ref))
    evidence = sum(per_clip, Counter())
    seen, marked = EVIDENCE_KINDS[:2], EVIDENCE_KINDS[:1]
    tokens = [c["prompt_tokens"] for c in clips]
    return {
        "clips": len(clips),
        "prompt_tokens_median": statistics.median(tokens),
        "prompt_tokens_mean": statistics.fmean(tokens),
        "prompt_tokens_max": max(tokens),
        "reference_notes": sum(evidence.values()),
        "evidence": {kind: evidence[kind] for kind in EVIDENCE_KINDS},
        "visible": _share(evidence, seen),
        "start_marked": _share(evidence, marked),
        "visible_clip_mean": statistics.fmean(_share(c, seen) for c in per_clip),
        "start_marked_clip_mean": statistics.fmean(_share(c, marked) for c in per_clip),
    }


def compare_inputs(builds: Mapping[str, Sequence[dict]]) -> dict:
    """`measure_clips` per build, overall and per source. Raises ValueError when the builds hold different clips or
    targets, or a build mixes features versions."""
    first_name, first = next(iter(builds.items()))
    targets = {c["clip_id"]: c["target"] for c in first}
    out = {}
    for name, clips in builds.items():
        if {c["clip_id"]: c["target"] for c in clips} != targets:
            raise ValueError(f"{name} and {first_name} hold different clips or targets: compare refeatured builds")
        versions = sorted({c["features_version"] for c in clips})
        if len(versions) != 1:
            raise ValueError(f"{name} mixes features versions {versions}")
        by_source = defaultdict(list)
        for clip in clips:
            by_source[clip["source"]].append(clip)
        out[name] = {
            "features_version": versions[0],
            "overall": measure_clips(clips),
            "by_source": {source: measure_clips(rows) for source, rows in sorted(by_source.items())},
        }
    return out


def _format_row(label: str, cells: Sequence[object]) -> str:
    return f"{label:<48}" + "".join(f"{c:>18}" for c in cells)


def format_inputs(result: dict, eval_set: str) -> str:
    """A plain-text table of `compare_inputs`, one column per build."""
    names = list(result)
    overall = [result[n]["overall"] for n in names]
    lines = [
        f"{eval_set}: {overall[0]['clips']} clips, {overall[0]['reference_notes']} reference notes in every build",
        _format_row("", names),
        _format_row("features version", [result[n]["features_version"] for n in names]),
        _format_row("prompt tokens, median", [m["prompt_tokens_median"] for m in overall]),
        _format_row("prompt tokens, mean", [f"{m['prompt_tokens_mean']:.1f}" for m in overall]),
        _format_row("prompt tokens, max", [m["prompt_tokens_max"] for m in overall]),
        "reference notes, by the text at their pitch within a frame of their onset",
    ]
    for kind in EVIDENCE_KINDS:
        lines.append(_format_row(f"  {kind}", [m["evidence"][kind] for m in overall]))
    lines.append(_format_row("  share visible", [f"{m['visible']:.4f}" for m in overall]))
    lines.append(_format_row("  share with a start mark", [f"{m['start_marked']:.4f}" for m in overall]))
    lines.append(_format_row("  share visible, mean over clips", [f"{m['visible_clip_mean']:.4f}" for m in overall]))
    lines.append(
        _format_row(
            "  share with a start mark, mean over clips", [f"{m['start_marked_clip_mean']:.4f}" for m in overall]
        )
    )
    lines.append("visible / with a start mark, per source, over all notes")
    for source, m in result[names[0]]["by_source"].items():
        per_build = [result[n]["by_source"][source] for n in names]
        cells = [f"{b['visible']:.3f} / {b['start_marked']:.3f}" for b in per_build]
        lines.append(_format_row(f"  {source} ({m['clips']} clips, {m['reference_notes']} notes)", cells))
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--build", action="append", required=True, help="<name>=<clip build dir>; give it once per build."
    )
    parser.add_argument("--eval_set", required=True, help="A set of the builds' eval_sets.json, or a split: val.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Where inputs.json and inputs.txt go.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    builds, dirs = {}, {}
    for spec in args.build:
        name, sep, path = spec.partition("=")
        if not sep:
            raise SystemExit(f"--build takes <name>=<clip build dir>, got {spec!r}")
        dirs[name] = Path(path)
        builds[name] = load_eval_clips(dirs[name], args.eval_set)
    result = compare_inputs(builds)
    record = {"eval_set": args.eval_set, "builds": {n: dirs[n].name for n in builds}, "inputs": result}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "inputs.json").write_text(json.dumps(record, indent=2) + "\n")
    table = format_inputs(result, args.eval_set)
    (args.output_dir / "inputs.txt").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
