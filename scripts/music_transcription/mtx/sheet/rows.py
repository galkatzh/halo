"""Step-2 rows of a passage set: each passage's window answers stitched into one note list, as the prompt that asks
for its score, plus the reference score; SFT conversations for train, prompt rows for eval and RL.

    python -m mtx.sheet.rows --passages <set>/<split>/passages.jsonl --out FILE (--generations FILE | --oracle) [--sft]

`--generations` reads the note model's answers to the windows (the `generations.jsonl` of `mtx.evaluate.run`);
`--oracle` uses the windows' reference notes instead, the upper bound on what step 1 can hand over.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mtx.fmt import Note, decode_notes
from mtx.sheet.passages import build_sheet_messages, stitch_window_notes


def load_window_answers(path: Path) -> dict[str, list[Note]]:
    """Window id -> the notes of its first answer; an answer that does not parse counts as no notes."""
    answers = {}
    with path.open() as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                answers[record["id"]] = decode_notes(record["completions"][0], record["n_frames"]).notes
    return answers


def build_passage_notes(passage: dict, answers: dict[str, list[Note]] | None) -> list[Note]:
    """The stitched notes of a passage: from the window answers, or (None) its reference notes."""
    if answers is None:
        return decode_notes(passage["oracle_notes"]).notes
    missing = [w for w in passage["windows"] if w not in answers]
    if missing:
        raise KeyError(f"passage {passage['id']}: no answer for windows {missing}")
    return stitch_window_notes([answers[w] for w in passage["windows"]])


def build_sheet_row(passage: dict, notes: list[Note], *, sft: bool) -> dict:
    """An SFT conversation, or a prompt row (what the eval and the sampler read: prompt plus reference score)."""
    if sft:
        return {"messages": build_sheet_messages(notes, passage["n_frames"], passage["score"])}
    return {
        "id": passage["id"],
        "source": passage["source"],
        "kind": passage["kind"],
        "n_frames": passage["n_frames"],
        "prompt": build_sheet_messages(notes, passage["n_frames"]),
        "score": passage["score"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--passages", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    notes_from = parser.add_mutually_exclusive_group(required=True)
    notes_from.add_argument("--generations", type=Path, help="step-1 answers to the passages' windows")
    notes_from.add_argument("--oracle", action="store_true", help="the windows' reference notes instead")
    parser.add_argument("--sft", action="store_true", help="write SFT conversations instead of prompt rows")
    args = parser.parse_args()
    answers = None if args.oracle else load_window_answers(args.generations)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.passages.open() as src, args.out.open("w") as dst:
        for line in src:
            if line.strip():
                passage = json.loads(line)
                row = build_sheet_row(passage, build_passage_notes(passage, answers), sft=args.sft)
                dst.write(json.dumps(row) + "\n")
                n += 1
    print(f"{n} rows -> {args.out}")


if __name__ == "__main__":
    main()
