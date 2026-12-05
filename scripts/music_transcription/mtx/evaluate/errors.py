"""Where transcribers go wrong, note by note, on one eval set: each false note by its kind, each missed note by what the
input showed at its pitch, which of the input's start cues each system keeps, and recall on notes that tempt a
decoder to drop them. Systems are `mtx.evaluate.run` generations, scored on their first completion.

    python -m mtx.evaluate.errors --eval_set <eval JSONL> --system <name>=<generations.jsonl> ... --output_dir <dir>
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from mtx import fmt
from mtx.evaluate.generation import load_jsonl
from mtx.evaluate.run import resolve_eval_set
from mtx.score import resolve_note_matches, score_notes

# Semitones from a note up to its 2nd, 3rd, 4th, 5th, 6th and 8th partials.
PARTIAL_INTERVALS = (12, 19, 24, 28, 31, 36)
NEAR_ONSET_FRAMES = 3  # a false note this close to a same-pitch reference onset has a start 80 to 120 ms off
ECHO_FRAMES = 12  # a false note this soon after a same-pitch reference note ends is read as its echo
RESTRIKE_GAP_FRAMES = 2  # a note restruck this soon after the same pitch ends is a repeated note
# A clip's audio starts abruptly, so sound ringing from before it can look like a start in its first frames.
EDGE_FRAMES = 3
ONE_FRAME_ANSWER_NOTES = 5  # an answer of this many notes or more, every one a frame long, is counted apart
CUE_FRAMES = 1  # a cue and a note of one pitch this many frames apart or less belong together: the onset tolerance
FALSE_NOTE_KINDS = (
    "second start of one note",
    "start 80 to 120 ms off",
    "restart inside a held note",
    "echo after a note ended",
    "partial of a sounding note",
    "octave below a sounding note",
    "1 or 2 semitones off",
    "other",
)
EVIDENCE_KINDS = ("start cue", "pitch heard, no start cue", "nothing at that pitch")
HARD_NOTE_KINDS = ("on a partial of a sounding note", "restruck within 80 ms")


def _is_sounding(note: fmt.Note, frame: int, *, early: int) -> bool:
    return note.onset - early <= frame < note.offset


def resolve_false_note_kind(note: fmt.Note, ref: Sequence[fmt.Note], ref_matched: Sequence[bool]) -> str:
    """The first kind in `FALSE_NOTE_KINDS` an unmatched estimated note fits, given the reference notes and which of
    them some estimated note matched."""
    same = [(i, r) for i, r in enumerate(ref) if r.pitch == note.pitch]
    near = [i for i, r in same if abs(r.onset - note.onset) <= NEAR_ONSET_FRAMES]
    if near:
        return FALSE_NOTE_KINDS[0] if any(ref_matched[i] for i in near) else FALSE_NOTE_KINDS[1]
    if any(r.onset < note.onset < r.offset for _, r in same):
        return FALSE_NOTE_KINDS[2]
    if any(r.offset <= note.onset < r.offset + ECHO_FRAMES for _, r in same):
        return FALSE_NOTE_KINDS[3]
    sounding = [r for r in ref if _is_sounding(r, note.onset, early=2)]
    if any(note.pitch - r.pitch in PARTIAL_INTERVALS for r in sounding):
        return FALSE_NOTE_KINDS[4]
    if any(r.pitch - note.pitch == 12 for r in sounding):
        return FALSE_NOTE_KINDS[5]
    if any(abs(r.pitch - note.pitch) in (1, 2) for r in sounding):
        return FALSE_NOTE_KINDS[6]
    return FALSE_NOTE_KINDS[7]


def resolve_evidence(frames: Mapping[int, Sequence[fmt.Peak]], note: fmt.Note) -> str:
    """What the input shows at a reference note's pitch within `CUE_FRAMES` of its onset, as an `EVIDENCE_KINDS`."""
    peaks = [
        p
        for t in range(note.onset - CUE_FRAMES, note.onset + CUE_FRAMES + 1)
        for p in frames.get(t, ())
        if p.pitch == note.pitch
    ]
    if not peaks:
        return EVIDENCE_KINDS[2]
    return EVIDENCE_KINDS[0] if any(p.onset for p in peaks) else EVIDENCE_KINDS[1]


def find_cue_starts(frames: Mapping[int, Sequence[fmt.Peak]]) -> list[tuple[int, int]]:
    """`(frame, pitch)` of each run of start cues in consecutive frames at one pitch: the run's first frame."""
    cues = {(t, p.pitch) for t, peaks in frames.items() for p in peaks if p.onset}
    return sorted((t, pitch) for t, pitch in cues if (t - 1, pitch) not in cues)


def resolve_hard_note_kinds(note: fmt.Note, ref: Sequence[fmt.Note]) -> list[str]:
    """The `HARD_NOTE_KINDS` a reference note belongs to: it sits on a partial of another reference note sounding at
    its onset, or its pitch was released at most `RESTRIKE_GAP_FRAMES` before it."""
    others = [r for r in ref if r is not note]
    kinds = []
    if any(note.pitch - r.pitch in PARTIAL_INTERVALS and _is_sounding(r, note.onset, early=2) for r in others):
        kinds.append(HARD_NOTE_KINDS[0])
    if any(
        r.pitch == note.pitch and r.onset < note.onset and 0 <= note.onset - r.offset <= RESTRIKE_GAP_FRAMES
        for r in others
    ):
        kinds.append(HARD_NOTE_KINDS[1])
    return kinds


def _has_note_near(notes: Sequence[fmt.Note], frame: int, pitch: int) -> bool:
    return any(n.pitch == pitch and abs(n.onset - frame) <= CUE_FRAMES for n in notes)


def _as_plain(counts: dict) -> dict:
    return {k: dict(v) if isinstance(v, Counter) else v for k, v in counts.items()}


def analyze_errors(rows: Sequence[dict], systems: Mapping[str, Sequence[dict]]) -> dict:
    """Counts over every clip of `rows` (eval rows with prompt and target) for each system's generations. Raises
    ValueError when a system lacks a clip."""
    by_system = {}
    for name, records in systems.items():
        by_id = {r["id"]: r for r in records}
        missing = [row["id"] for row in rows if row["id"] not in by_id]
        if missing:
            raise ValueError(f"{name} has no answer for {len(missing)} clips, e.g. {missing[:3]}")
        by_system[name] = by_id
    inputs = {"reference notes": 0, "evidence": Counter(), "cue starts": Counter(), "hard notes": Counter()}
    out = {
        name: {
            "notes": 0,
            "matched": 0,
            "answers of one-frame notes": 0,
            "note F1 past the edge": 0.0,
            "false notes": Counter(),
            "missed notes": Counter(),
            "cues kept": Counter(),
            "notes off any cue": Counter(),
            "hard notes found": Counter(),
        }
        for name in systems
    }
    for row in rows:
        n_frames = row["n_frames"]
        ref = fmt.decode_notes(row["target"], n_frames).notes
        frames = fmt.frames_from_prompt(row["prompt"][-1]["content"])
        evidence = [resolve_evidence(frames, r) for r in ref]
        hard = [resolve_hard_note_kinds(r, ref) for r in ref]
        cue_starts = [(t, pitch, _has_note_near(ref, t, pitch)) for t, pitch in find_cue_starts(frames)]
        inputs["reference notes"] += len(ref)
        inputs["evidence"].update(evidence)
        inputs["cue starts"].update("real" if real else "false" for *_, real in cue_starts)
        inputs["hard notes"].update(k for kinds in hard for k in kinds)
        for name, by_id in by_system.items():
            est = fmt.decode_notes(by_id[row["id"]]["completions"][0], n_frames).notes
            pairs = resolve_note_matches(ref, est, with_offset=False)
            ref_matched = [False] * len(ref)
            est_matched = [False] * len(est)
            for i, j in pairs:
                ref_matched[i] = est_matched[j] = True
            s = out[name]
            s["notes"] += len(est)
            s["matched"] += len(pairs)
            past_edge = [n for n in ref if n.onset >= EDGE_FRAMES], [n for n in est if n.onset >= EDGE_FRAMES]
            s["note F1 past the edge"] += score_notes(*past_edge, n_frames).note_f1 / len(rows)
            s["answers of one-frame notes"] += len(est) >= ONE_FRAME_ANSWER_NOTES and all(
                e.offset - e.onset == 1 for e in est
            )
            s["false notes"].update(
                resolve_false_note_kind(e, ref, ref_matched) for e, m in zip(est, est_matched, strict=True) if not m
            )
            s["missed notes"].update(ev for ev, m in zip(evidence, ref_matched, strict=True) if not m)
            s["hard notes found"].update(k for kinds, m in zip(hard, ref_matched, strict=True) if m for k in kinds)
            for t, pitch, real in cue_starts:
                kept = _has_note_near(est, t, pitch)
                s["cues kept"][f"{'real' if real else 'false'} cue, {'kept' if kept else 'dropped'}"] += 1
            for e, m in zip(est, est_matched, strict=True):
                on_cue = any(
                    p.pitch == e.pitch and p.onset
                    for t in range(e.onset - CUE_FRAMES, e.onset + CUE_FRAMES + 1)
                    for p in frames.get(t, ())
                )
                if not on_cue:
                    s["notes off any cue"]["matched" if m else "false"] += 1
    return {"clips": len(rows), "input": _as_plain(inputs), "systems": {n: _as_plain(s) for n, s in out.items()}}


def _format_row(label: str, cells: Sequence[object]) -> str:
    return f"{label:<44}" + "".join(f"{c:>16}" for c in cells)


def format_errors(result: dict) -> str:
    """A plain-text table of `analyze_errors`' counts."""
    names = list(result["systems"])
    inputs = result["input"]
    n_ref = inputs["reference notes"]
    lines = [f"{result['clips']} clips, {n_ref} reference notes", "", "The input"]
    for kind in EVIDENCE_KINDS:
        lines.append(_format_row(f"  reference notes: {kind}", [inputs["evidence"].get(kind, 0)]))
    for kind in ("real", "false"):
        lines.append(_format_row(f"  start cues: {kind}", [inputs["cue starts"].get(kind, 0)]))
    lines += ["", _format_row("", names)]
    systems = result["systems"]
    lines.append(_format_row("notes written", [systems[n]["notes"] for n in names]))
    lines.append(_format_row("matched", [systems[n]["matched"] for n in names]))
    lines.append(
        _format_row(
            f"note F1, notes in frames 0 to {EDGE_FRAMES - 1} left out",
            [f"{systems[n]['note F1 past the edge']:.4f}" for n in names],
        )
    )
    lines.append(
        _format_row(
            f"answers of {ONE_FRAME_ANSWER_NOTES}+ notes, all one frame",
            [systems[n]["answers of one-frame notes"] for n in names],
        )
    )
    lines.append("false notes")
    for kind in FALSE_NOTE_KINDS:
        lines.append(_format_row(f"  {kind}", [systems[n]["false notes"].get(kind, 0) for n in names]))
    lines.append("missed reference notes, by the input at their onset")
    for kind in EVIDENCE_KINDS:
        lines.append(_format_row(f"  {kind}", [systems[n]["missed notes"].get(kind, 0) for n in names]))
    lines.append("start cues")
    for kind in ("real cue, kept", "real cue, dropped", "false cue, kept", "false cue, dropped"):
        lines.append(_format_row(f"  {kind}", [systems[n]["cues kept"].get(kind, 0) for n in names]))
    lines.append("notes with no start cue within a frame")
    for kind in ("matched", "false"):
        lines.append(_format_row(f"  {kind}", [systems[n]["notes off any cue"].get(kind, 0) for n in names]))
    lines.append("hard reference notes found")
    for kind in HARD_NOTE_KINDS:
        total = inputs["hard notes"].get(kind, 0)
        lines.append(
            _format_row(f"  {kind} (of {total})", [systems[n]["hard notes found"].get(kind, 0) for n in names])
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval_set", required=True, help="Eval JSONL: a local path or hf://datasets/<repo>/<file>.")
    parser.add_argument(
        "--system", action="append", required=True, help="<name>=<generations.jsonl>; give it once per system."
    )
    parser.add_argument("--output_dir", type=Path, required=True, help="Where errors.json and errors.txt go.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    systems = {}
    for spec in args.system:
        name, sep, path = spec.partition("=")
        if not sep:
            raise SystemExit(f"--system takes <name>=<generations.jsonl>, got {spec!r}")
        systems[name] = load_jsonl(Path(path))
    result = analyze_errors(load_jsonl(resolve_eval_set(args.eval_set)), systems)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "errors.json").write_text(json.dumps(result, indent=2) + "\n")
    table = format_errors(result)
    (args.output_dir / "errors.txt").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
