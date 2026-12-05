"""Two systems scored on the same clips (`mtx.evaluate.run` generations), compared clip by clip: per metric, the mean
of B minus A with its paired bootstrap interval and the clips where B scores higher or lower.

    python -m mtx.evaluate.paired --a <generations.jsonl> --b <generations.jsonl> [--a_name A] [--b_name B] \\
        [--out_dir DIR]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from mtx.evaluate.bootstrap import bootstrap_mean_difference
from mtx.evaluate.generation import load_jsonl
from mtx.evaluate.report import MEAN_METRICS

METRICS = tuple(m for m in MEAN_METRICS if m != "parse_ok")


def read_clip_metric(record: dict, metric: str) -> float:
    """A record's score on `metric` at its first completion, as `mtx.evaluate.report` reads it."""
    return record["rewards"][0] if metric == "reward" else float(record["scores"][0][metric])


def compare_runs(a: Sequence[dict], b: Sequence[dict], metrics: Sequence[str] = METRICS) -> dict:
    """Per metric, A's and B's means, B minus A with its 95% interval, and the clips B scores higher and lower on.
    Raises ValueError when the runs scored different clips."""
    a_by_id, b_by_id = {r["id"]: r for r in a}, {r["id"]: r for r in b}
    if a_by_id.keys() != b_by_id.keys():
        differ = sorted(a_by_id.keys() ^ b_by_id.keys())
        raise ValueError(f"the runs scored different clips: {len(differ)} ids differ, e.g. {differ[:3]}")
    ids = sorted(a_by_id)
    out = {"n": len(ids), "metrics": {}}
    for metric in metrics:
        a_values = [read_clip_metric(a_by_id[i], metric) for i in ids]
        b_values = [read_clip_metric(b_by_id[i], metric) for i in ids]
        diffs = [y - x for x, y in zip(a_values, b_values, strict=True)]
        mean, low, high = bootstrap_mean_difference(diffs)
        out["metrics"][metric] = {
            "a": sum(a_values) / len(ids),
            "b": sum(b_values) / len(ids),
            "diff": mean,
            "low": low,
            "high": high,
            "b_higher": sum(d > 0 for d in diffs),
            "b_lower": sum(d < 0 for d in diffs),
        }
    return out


def format_comparison(comparison: dict, a_name: str, b_name: str) -> str:
    lines = [f"{b_name} minus {a_name}, paired over {comparison['n']} clips (95% bootstrap interval)"]
    header = ("metric", "A", "B", "diff", "low", "high", "B higher", "B lower")
    lines.append(f"A = {a_name}, B = {b_name}")
    lines.append(f"{header[0]:<16}" + "".join(f"{h:>14}" for h in header[1:]))
    for metric, m in comparison["metrics"].items():
        values = (m["a"], m["b"], m["diff"], m["low"], m["high"])
        cells = "".join(f"{v:>14.4f}" for v in values) + f"{m['b_higher']:>14d}{m['b_lower']:>14d}"
        lines.append(f"{metric:<16}" + cells)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, required=True, help="generations.jsonl of the reference system")
    parser.add_argument("--b", type=Path, required=True, help="generations.jsonl of the system compared with it")
    parser.add_argument("--a_name", default="A")
    parser.add_argument("--b_name", default="B")
    parser.add_argument("--out_dir", type=Path, help="also write comparison.json and comparison.txt there")
    args = parser.parse_args()
    comparison = compare_runs(load_jsonl(args.a), load_jsonl(args.b))
    table = format_comparison(comparison, args.a_name, args.b_name)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        names = {"a": args.a_name, "b": args.b_name, "a_path": str(args.a), "b_path": str(args.b)}
        (args.out_dir / "comparison.json").write_text(json.dumps(names | comparison, indent=2) + "\n")
        (args.out_dir / "comparison.txt").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
