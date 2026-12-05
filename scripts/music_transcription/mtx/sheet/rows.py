"""Rows of the sheet tasks from a passage set: SFT conversations for train, prompt rows (prompt plus what the grader
needs) for eval. SFT rows can take a sample of note-task SFT rows (`--replay`), so training a new task keeps the old.

    python -m mtx.sheet.rows one-call --passages <set>/<split>/passages.jsonl --out FILE [--sft]
    python -m mtx.sheet.rows windows --passages P --out FILE [--answers GENERATIONS]   # pass 1: each 5 s window
    python -m mtx.sheet.rows engrave --passages P --windows GENERATIONS --out FILE [--sft]   # pass 2: the score
    python -m mtx.sheet.rows chords --passages P --windows GENERATIONS --out FILE [--sft]    # pass 2: the chords
`engrave` and `chords` read pass 1's answers, a note eval's generations over the `windows` rows of the same passages;
`windows --answers` turns those answers into note-task SFT rows (the model's own answers, to replay). Pass 2's prompt
writes its notes as MIDI numbers, or by name grouped by onset (`--note_layout names`).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import get_args

from mtx.evaluate.generation import load_jsonl
from mtx.fmt import decode_notes, encode_notes
from mtx.sheet.chords import build_chord_messages, encode_chord_answer
from mtx.sheet.passages import build_sheet_messages, encode_sheet_answer
from mtx.sheet.score import decode_score
from mtx.sheet.two_pass import (
    WINDOW_FRAMES,
    WINDOW_ID,
    NoteLayout,
    build_engrave_messages,
    build_window_messages,
    cut_window_notes,
    encode_engrave_answer,
    resolve_passage_notes,
    split_window_frames,
)


def build_sheet_row(passage: dict, *, sft: bool) -> dict:
    """A one-call SFT conversation, or a prompt row (prompt plus reference notes and score)."""
    if sft:
        answer = encode_sheet_answer(decode_notes(passage["notes"]).notes, passage["score"])
        return {"messages": build_sheet_messages(passage["frames"], passage["n_frames"], answer)}
    return {
        "id": passage["id"],
        "source": passage["source"],
        "kind": passage["kind"],
        "n_frames": passage["n_frames"],
        "prompt": build_sheet_messages(passage["frames"], passage["n_frames"]),
        "notes": passage["notes"],
        "score": passage["score"],
    }


def build_window_rows(passage: dict, answers: dict[str, str] | None = None) -> list[dict]:
    """Pass-1 rows of a passage, one per window: prompt rows graded as the note task against the window's notes, or,
    with `answers`, SFT conversations whose targets are those answers."""
    notes = decode_notes(passage["notes"]).notes
    rows = []
    for k, frames in enumerate(split_window_frames(passage["frames"])):
        window_id = WINDOW_ID.format(passage=passage["id"], k=k)
        if answers is not None:
            rows.append(
                {"messages": [*build_window_messages(frames), {"role": "assistant", "content": answers[window_id]}]}
            )
            continue
        rows.append(
            {
                "id": window_id,
                "source": passage["source"],
                "kind": passage["kind"],
                "n_frames": WINDOW_FRAMES,
                "prompt": build_window_messages(frames),
                "target": encode_notes(cut_window_notes(notes, k)),
            }
        )
    return rows


def build_engrave_row(
    passage: dict, window_answers: dict[str, str], *, sft: bool, layout: NoteLayout = "numbers"
) -> dict:
    """A pass-2 SFT conversation, or a prompt row (prompt, the notes read, and the reference notes and score), its
    notes written in `layout`.
    Raises when pass 1 answered no window of the passage, or when an SFT passage has no bar grid."""
    notes = resolve_passage_notes(passage["id"], window_answers)
    if sft:
        if passage.get("bars") is None:
            raise ValueError(f"{passage['id']} has no bar grid: add it with mtx.sheet.build --add_labels")
        answer = encode_engrave_answer(notes, passage["bars"], passage["score"])
        return {"messages": build_engrave_messages(notes, passage["n_frames"], answer, layout)}
    return {
        "id": passage["id"],
        "source": passage["source"],
        "kind": passage["kind"],
        "n_frames": passage["n_frames"],
        "prompt": build_engrave_messages(notes, passage["n_frames"], layout=layout),
        "input_notes": encode_notes(notes),
        "notes": passage["notes"],
        "score": passage["score"],
    }


def build_chord_row(
    passage: dict, window_answers: dict[str, str], *, sft: bool, layout: NoteLayout = "numbers"
) -> dict:
    """A chord SFT conversation, or a prompt row (prompt, the notes read, the reference key and chords), its notes
    written in `layout`. The key is the reference score's."""
    notes = resolve_passage_notes(passage["id"], window_answers)
    key = decode_score(passage["score"]).score.key
    if sft:
        answer = encode_chord_answer(key, map(tuple, passage["chords"]))
        return {"messages": build_chord_messages(notes, passage["n_frames"], answer, layout)}
    return {
        "id": passage["id"],
        "source": passage["source"],
        "kind": passage["kind"],
        "n_frames": passage["n_frames"],
        "prompt": build_chord_messages(notes, passage["n_frames"], layout=layout),
        "input_notes": encode_notes(notes),
        "key": str(key),
        "chords": passage["chords"],
    }


def load_window_answers(path: Path) -> dict[str, str]:
    """`{window id: answer}` from a note eval's generations (its first answer per window)."""
    return {r["id"]: r["completions"][0] for r in load_jsonl(path)}


def sample_replay_rows(path: Path, n: int, seed: int) -> list[dict]:
    """`n` conversations drawn without replacement from an SFT rows file; raises when it holds fewer."""
    rows = load_jsonl(path)
    if n > len(rows):
        raise ValueError(f"{path} holds {len(rows)} rows, not {n}")
    return [{"messages": r["messages"]} for r in random.Random(seed).sample(rows, n)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tasks = parser.add_subparsers(dest="task", required=True)
    for name in ("one-call", "windows", "engrave", "chords"):
        p = tasks.add_parser(name)
        p.add_argument("--passages", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if name in ("engrave", "chords"):
            p.add_argument("--windows", type=Path, required=True, help="pass 1's generations over the windows rows")
            p.add_argument("--note_layout", choices=get_args(NoteLayout), default="numbers", help="how the notes read")
        if name == "windows":
            p.add_argument("--answers", type=Path, help="pass 1's generations: write them as SFT targets")
        else:
            p.add_argument("--sft", action="store_true", help="write SFT conversations instead of prompt rows")
            p.add_argument("--replay", type=Path, help="note-task SFT rows to mix in (with --sft)")
            p.add_argument("--replay_rows", type=int, default=0, help="how many of them")
            p.add_argument("--seed", type=int, default=0, help="seed of the replay sample and the shuffle")
    args = parser.parse_args()
    replay = getattr(args, "replay", None)
    if bool(replay) != bool(getattr(args, "replay_rows", 0)) or (replay and not args.sft):
        parser.error("--replay and --replay_rows go together, and only with --sft")
    passages = load_jsonl(args.passages)
    if args.task == "one-call":
        rows = [build_sheet_row(p, sft=args.sft) for p in passages]
    elif args.task == "windows":
        answers = load_window_answers(args.answers) if args.answers else None
        rows = [row for p in passages for row in build_window_rows(p, answers)]
    elif args.task == "engrave":
        answers = load_window_answers(args.windows)
        rows = [build_engrave_row(p, answers, sft=args.sft, layout=args.note_layout) for p in passages]
    else:
        answers = load_window_answers(args.windows)
        rows = [
            build_chord_row(p, answers, sft=args.sft, layout=args.note_layout) for p in passages if p.get("chords")
        ]
    n_task = len(rows)
    if replay:
        rows += sample_replay_rows(replay, args.replay_rows, args.seed)
        random.Random(args.seed).shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{n_task} {args.task} rows + {len(rows) - n_task} replayed -> {args.out}")


if __name__ == "__main__":
    main()
