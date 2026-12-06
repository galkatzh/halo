"""One answer per clip from several sampled ones (`mtx.evaluate.run --samples`): a note is kept when at least
`--min_votes` answers write it (same pitch, onsets at most `ONSET_SPREAD_FRAMES` apart, one note per answer), at the
median onset and offset of the answers that do. `--greedy` keeps a greedy run's answer instead and adds only the
agreed notes it lacks. `--sweep` scores every threshold, to choose one on a validation set.

    python -m mtx.evaluate.vote --eval_set <eval JSONL> --generations <run>/generations.jsonl \\
        [--greedy <greedy run>/generations.jsonl] --output_dir <dir> (--min_votes M | --sweep)
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from mtx import fmt
from mtx.evaluate.generation import Completions, load_jsonl, score_completions
from mtx.evaluate.report import build_report, format_report
from mtx.evaluate.run import GENERATIONS_FILE, REPORT_JSON, REPORT_TABLE, resolve_eval_set, validate_run_settings

# Two answers' notes are one note when their onsets lie this many frames apart or fewer: the scorer's 50 ms onset
# tolerance on the 40 ms grid lets each sit one frame either side of the reference.
ONSET_SPREAD_FRAMES = 2
# An agreed note the greedy answer already holds: same pitch, onset within the scorer's one frame.
SAME_NOTE_FRAMES = 1
SWEEP_JSON = "sweep.json"
SWEEP_TABLE = "sweep.txt"


def vote_notes(answers: Sequence[Sequence[fmt.Note]], min_votes: int) -> list[fmt.Note]:
    """The notes at least `min_votes` of `answers` write, each at the median onset and offset of its voters."""
    by_pitch = defaultdict(list)
    for k, notes in enumerate(answers):
        for n in notes:
            by_pitch[n.pitch].append((n.onset, n.offset, k))
    kept = []
    for pitch, notes in by_pitch.items():
        notes.sort()
        used = [False] * len(notes)
        for i, (first_onset, _, _) in enumerate(notes):
            if used[i]:
                continue
            voters, cluster = set(), []
            for j in range(i, len(notes)):
                onset, offset, k = notes[j]
                if onset > first_onset + ONSET_SPREAD_FRAMES:
                    break
                if not used[j] and k not in voters:
                    used[j] = True
                    voters.add(k)
                    cluster.append((onset, offset))
            if len(cluster) >= min_votes:
                onset = statistics.median_low(o for o, _ in cluster)
                offset = max(onset + 1, statistics.median_low(off for _, off in cluster))
                kept.append(fmt.Note(onset, pitch, offset))
    return sorted(kept, key=lambda n: (n.onset, n.pitch))


def add_agreed_notes(
    base: Sequence[fmt.Note], answers: Sequence[Sequence[fmt.Note]], min_votes: int
) -> list[fmt.Note]:
    """`base` plus the notes at least `min_votes` of `answers` write that `base` holds no note for."""
    agreed = vote_notes(answers, min_votes)
    new = [
        n for n in agreed if not any(b.pitch == n.pitch and abs(b.onset - n.onset) <= SAME_NOTE_FRAMES for b in base)
    ]
    return sorted([*base, *new], key=lambda n: (n.onset, n.pitch))


def build_voted_records(
    rows: Sequence[dict], generations: Sequence[dict], min_votes: int, greedy: Sequence[dict] | None = None
) -> list[dict]:
    """Each row's record (`score_completions`) of its one voted answer, built on its `greedy` answer when given;
    raises when a row has no generation."""
    by_id = {g["id"]: g for g in generations}
    greedy_by_id = {g["id"]: g for g in greedy or ()}
    records = []
    for row in rows:
        g = by_id[row["id"]]
        answers = [fmt.decode_notes(text, row["n_frames"]).notes for text in g["completions"]]
        if greedy is None:
            notes = vote_notes(answers, min_votes)
        else:
            base = fmt.decode_notes(greedy_by_id[row["id"]]["completions"][0], row["n_frames"]).notes
            notes = add_agreed_notes(base, answers, min_votes)
        text = fmt.encode_notes(notes)
        records.append(score_completions(row, Completions([text], ["voted"], g["completion_tokens"])))
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval_set", required=True, help="Eval JSONL: a local path or hf://datasets/<repo>/<file>.")
    parser.add_argument("--generations", type=Path, required=True, help="A sampled run's generations.jsonl.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Where results go (outside the repo).")
    parser.add_argument("--greedy", type=Path, help="A greedy run's generations.jsonl: its answers plus agreed notes.")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--min_votes", type=int, help="Answers that must write a note for it to be kept.")
    choice.add_argument("--sweep", action="store_true", help="Score every threshold from 1 to the answer count.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generations = load_jsonl(args.generations)
    ids = {g["id"] for g in generations}
    rows = [row for row in load_jsonl(resolve_eval_set(args.eval_set)) if row["id"] in ids]
    if len(rows) != len(ids):
        raise ValueError(f"{len(ids) - len(rows)} generations have no row in {args.eval_set}")
    n_answers = {len(g["completions"]) for g in generations}
    if len(n_answers) != 1:
        raise ValueError(f"clips hold different answer counts {sorted(n_answers)}: was the sampled run finished?")
    k = n_answers.pop()
    greedy = load_jsonl(args.greedy) if args.greedy else None
    title = f"{args.generations} on {args.eval_set} ({len(rows)} clips, {k} answers each)"
    if greedy is not None:
        title += f", added to {args.greedy}"
    if args.sweep:
        sweep = {
            m: build_report(build_voted_records(rows, generations, m, greedy))["overall"] for m in range(1, k + 1)
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / SWEEP_JSON).write_text(json.dumps(sweep, indent=2) + "\n")
        metrics = ("reward", "note_f1", "note_precision", "note_recall", "note_offset_f1", "frame_f1")
        lines = [title, f"{'min_votes':>9}  " + "  ".join(f"{m:>14}" for m in metrics)]
        lines += [f"{m:>9}  " + "  ".join(f"{b[c]:>14.4f}" for c in metrics) for m, b in sweep.items()]
        (args.output_dir / SWEEP_TABLE).write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    if not 1 <= args.min_votes <= k:
        raise ValueError(f"--min_votes {args.min_votes} is outside 1..{k}, the answers each clip holds")
    settings = {"generations": str(args.generations), "eval_set": args.eval_set, "n_clips": len(rows)}
    settings |= {"answers": k, "min_votes": args.min_votes}
    if args.greedy:
        settings |= {"greedy": str(args.greedy)}
    validate_run_settings(args.output_dir, settings)
    records = build_voted_records(rows, generations, args.min_votes, greedy)
    with (args.output_dir / GENERATIONS_FILE).open("w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = build_report(records)
    (args.output_dir / REPORT_JSON).write_text(json.dumps({**settings, "report": report}, indent=2) + "\n")
    table = format_report(report, f"{title}, kept at {args.min_votes} votes")
    (args.output_dir / REPORT_TABLE).write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
