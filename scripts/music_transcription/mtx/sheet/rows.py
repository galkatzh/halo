"""Rows of the sheet tasks from a passage set: SFT conversations for train, prompt rows (prompt plus what the grader
needs) for eval. SFT rows can take a sample of note-task SFT rows (`--replay`), so training a new task keeps the old.

    python -m mtx.sheet.rows one-call --passages <set>/<split>/passages.jsonl --out FILE [--sft]
    python -m mtx.sheet.rows windows --passages P --out FILE      # pass 1: the note task on each 5 s window
    python -m mtx.sheet.rows engrave --passages P --windows GENERATIONS --out FILE [--sft]   # pass 2
`engrave` reads pass 1's answers, a note eval's generations over the `windows` rows of the same passages.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from mtx.evaluate.generation import load_jsonl
from mtx.fmt import decode_notes, encode_notes
from mtx.sheet.passages import build_sheet_messages, encode_sheet_answer
from mtx.sheet.two_pass import (
    PASSAGE_WINDOWS,
    WINDOW_FRAMES,
    build_engrave_messages,
    build_window_messages,
    cut_window_notes,
    encode_engrave_answer,
    split_window_frames,
    stitch_window_notes,
)

WINDOW_ID = "{passage}#{k}"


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


def build_window_rows(passage: dict) -> list[dict]:
    """Pass-1 prompt rows of a passage, one per window, graded as the note task against the window's notes."""
    notes = decode_notes(passage["notes"]).notes
    return [
        {
            "id": WINDOW_ID.format(passage=passage["id"], k=k),
            "source": passage["source"],
            "kind": passage["kind"],
            "n_frames": WINDOW_FRAMES,
            "prompt": build_window_messages(frames),
            "target": encode_notes(cut_window_notes(notes, k)),
        }
        for k, frames in enumerate(split_window_frames(passage["frames"]))
    ]


def build_engrave_row(passage: dict, window_answers: dict[str, str], *, sft: bool) -> dict:
    """A pass-2 SFT conversation, or a prompt row (prompt, the notes read, and the reference notes and score).
    Raises when pass 1 answered no window of the passage, or when an SFT passage has no bar grid."""
    windows = []
    for k in range(PASSAGE_WINDOWS):
        window_id = WINDOW_ID.format(passage=passage["id"], k=k)
        if window_id not in window_answers:
            raise KeyError(f"pass 1 has no answer for {window_id}")
        windows.append(decode_notes(window_answers[window_id], WINDOW_FRAMES).notes)
    notes = stitch_window_notes(windows)
    if sft:
        if passage.get("bars") is None:
            raise ValueError(f"{passage['id']} has no bar grid: add it with mtx.sheet.build --add_bars")
        answer = encode_engrave_answer(notes, passage["bars"], passage["score"])
        return {"messages": build_engrave_messages(notes, passage["n_frames"], answer)}
    return {
        "id": passage["id"],
        "source": passage["source"],
        "kind": passage["kind"],
        "n_frames": passage["n_frames"],
        "prompt": build_engrave_messages(notes, passage["n_frames"]),
        "input_notes": encode_notes(notes),
        "notes": passage["notes"],
        "score": passage["score"],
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
    for name in ("one-call", "windows", "engrave"):
        p = tasks.add_parser(name)
        p.add_argument("--passages", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if name == "engrave":
            p.add_argument("--windows", type=Path, required=True, help="pass 1's generations over the windows rows")
        if name != "windows":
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
        rows = [row for p in passages for row in build_window_rows(p)]
    else:
        answers = load_window_answers(args.windows)
        rows = [build_engrave_row(p, answers, sft=args.sft) for p in passages]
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
