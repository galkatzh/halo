"""Rows of the one-call sheet task from a passage set: SFT conversations (features in; notes, then score, out) for
train, prompt rows (prompt plus reference notes and score) for eval. SFT rows can take a sample of note-task SFT rows
(`--replay`), so training the new task keeps the old one.

    python -m mtx.sheet.rows --passages <set>/<split>/passages.jsonl --out FILE [--sft [--replay FILE --replay_rows N]]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from mtx.evaluate.generation import load_jsonl
from mtx.fmt import decode_notes
from mtx.sheet.passages import build_sheet_messages, encode_sheet_answer


def build_sheet_row(passage: dict, *, sft: bool) -> dict:
    """An SFT conversation, or a prompt row (what the eval reads: prompt plus reference notes and score)."""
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


def sample_replay_rows(path: Path, n: int, seed: int) -> list[dict]:
    """`n` conversations drawn without replacement from an SFT rows file; raises when it holds fewer."""
    rows = load_jsonl(path)
    if n > len(rows):
        raise ValueError(f"{path} holds {len(rows)} rows, not {n}")
    return [{"messages": r["messages"]} for r in random.Random(seed).sample(rows, n)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--passages", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sft", action="store_true", help="write SFT conversations instead of prompt rows")
    parser.add_argument("--replay", type=Path, help="note-task SFT rows to mix in (with --sft)")
    parser.add_argument("--replay_rows", type=int, default=0, help="how many of them")
    parser.add_argument("--seed", type=int, default=0, help="seed of the replay sample and the shuffle")
    args = parser.parse_args()
    if bool(args.replay) != bool(args.replay_rows) or (args.replay and not args.sft):
        parser.error("--replay and --replay_rows go together, and only with --sft")
    rows = [build_sheet_row(p, sft=args.sft) for p in load_jsonl(args.passages)]
    n_sheet = len(rows)
    if args.replay:
        rows += sample_replay_rows(args.replay, args.replay_rows, args.seed)
        random.Random(args.seed).shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{n_sheet} sheet rows + {len(rows) - n_sheet} replayed -> {args.out}")


if __name__ == "__main__":
    main()
