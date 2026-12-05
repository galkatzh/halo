"""Whole recordings scored as one transcription each: a model's window answers over `mtx.data.recordings` rows,
stitched in the recording's frames, and an outside transcriber's notes of the whole recording, against the reference
notes. The headline is the mean over recordings; the paired bootstrap is over recordings. Standard library only.

    python -m mtx.evaluate.pieces --recordings <dir> --generations <eval dir>/generations.jsonl \\
        [--external NAME=NOTES.jsonl ...] --out_dir <dir>
`--external` takes `{"id": <piece id>, "notes": [[onset_s, offset_s, pitch], ...]}` per recording, as
`mtx.evaluate.external` reads an outside transcriber's notes.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

from mtx.evaluate.generation import load_jsonl
from mtx.fmt import Note, decode_notes, notes_from_seconds
from mtx.score import score_notes
from mtx.sheet.two_pass import stitch_window_notes

MODEL_SYSTEM = "model"
METRICS = ("note_f1", "note_precision", "note_recall", "note_offset_f1", "frame_f1")
BOOTSTRAP_SAMPLES = 10_000


def stitch_answers(recordings: Sequence[dict], windows: Sequence[dict], answers: Mapping[str, str]) -> dict:
    """Piece id -> the notes of its window answers in the recording's frames; raises when a window has no answer."""
    by_piece: dict[str, dict[int, str]] = {}
    for row in windows:
        if row["id"] not in answers:
            raise KeyError(f"no answer for window {row['id']}")
        by_piece.setdefault(row["piece_id"], {})[row["window"]] = answers[row["id"]]
    out = {}
    for rec in recordings:
        texts = by_piece.get(rec["piece_id"], {})
        if sorted(texts) != list(range(rec["n_windows"])):
            raise KeyError(f"{rec['piece_id']}: windows {sorted(texts)} of {rec['n_windows']}")
        n_frames = rec["n_frames"] // rec["n_windows"]
        out[rec["piece_id"]] = stitch_window_notes([decode_notes(texts[k], n_frames).notes for k in sorted(texts)])
    return out


def resolve_external_notes(recordings: Sequence[dict], external: Sequence[dict]) -> dict[str, list[Note]]:
    """Piece id -> an outside transcriber's notes of the recording, in its frames; raises for a missing recording."""
    by_id = {r["id"]: r["notes"] for r in external}
    missing = [rec["piece_id"] for rec in recordings if rec["piece_id"] not in by_id]
    if missing:
        raise KeyError(f"the external notes miss {len(missing)} recordings, e.g. {missing[:3]}")
    return {
        rec["piece_id"]: notes_from_seconds([tuple(n) for n in by_id[rec["piece_id"]]], 0.0, rec["n_frames"])
        for rec in recordings
    }


def score_recordings(recordings: Sequence[dict], systems: Mapping[str, Mapping[str, list[Note]]]) -> list[dict]:
    """Per recording, each system's scores against the reference notes."""
    out = []
    for rec in recordings:
        ref = decode_notes(rec["notes"], rec["n_frames"]).notes
        scores = {
            name: score_notes(ref, notes[rec["piece_id"]], rec["n_frames"]).as_dict()
            for name, notes in systems.items()
        }
        out.append(
            {"piece_id": rec["piece_id"], "duration_s": rec["duration_s"], "meta": rec["meta"], "scores": scores}
        )
    return out


def bootstrap_difference(diffs: Sequence[float], seed: int = 0) -> tuple[float, float, float]:
    """Mean of paired differences and its 95% percentile-bootstrap interval."""
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(BOOTSTRAP_SAMPLES))
    return sum(diffs) / n, means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1]


def build_piece_report(scored: Sequence[dict]) -> dict:
    """Means over recordings per system, and the model minus each other system, paired over recordings."""
    systems = list(scored[0]["scores"])
    means = {s: {m: sum(r["scores"][s][m] for r in scored) / len(scored) for m in METRICS} for s in systems}
    paired = {
        other: {
            m: dict(
                zip(
                    ("mean", "low", "high"),
                    bootstrap_difference([r["scores"][MODEL_SYSTEM][m] - r["scores"][other][m] for r in scored]),
                    strict=True,
                )
            )
            for m in METRICS
        }
        for other in systems
        if other != MODEL_SYSTEM
    }
    return {
        "recordings": len(scored),
        "hours": sum(r["duration_s"] for r in scored) / 3600,
        "means": means,
        "paired": paired,
    }


def format_piece_report(report: dict) -> str:
    lines = [f"{report['recordings']} recordings, {report['hours']:.2f} h; means over recordings"]
    lines.append(f"{'system':<14}" + "".join(f"{m:>16}" for m in METRICS))
    for system, means in report["means"].items():
        lines.append(f"{system:<14}" + "".join(f"{means[m]:>16.4f}" for m in METRICS))
    for other, diffs in report["paired"].items():
        lines.append(f"{MODEL_SYSTEM} minus {other} (95% CI, paired over recordings)")
        lines.extend(f"  {m:<16} {d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]" for m, d in diffs.items())
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", type=Path, required=True, help="the output directory of mtx.data.recordings")
    parser.add_argument(
        "--generations", type=Path, required=True, help="mtx.evaluate.run's generations over its windows"
    )
    parser.add_argument("--external", action="append", default=[], help="NAME=NOTES.jsonl of an outside transcriber")
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()
    recordings = load_jsonl(args.recordings / "pieces.jsonl")
    windows = load_jsonl(args.recordings / "windows.jsonl")
    answers = {r["id"]: r["completions"][0] for r in load_jsonl(args.generations)}
    systems = {MODEL_SYSTEM: stitch_answers(recordings, windows, answers)}
    for spec in args.external:
        name, _, path = spec.partition("=")
        if not path or name == MODEL_SYSTEM:
            parser.error(f"--external takes NAME=PATH with a name other than {MODEL_SYSTEM!r}, not {spec!r}")
        systems[name] = resolve_external_notes(recordings, load_jsonl(Path(path)))
    scored = score_recordings(recordings, systems)
    report = build_piece_report(scored)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "recordings.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in scored)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out_dir / "report.txt").write_text(format_piece_report(report) + "\n")
    print(format_piece_report(report))


if __name__ == "__main__":
    main()
