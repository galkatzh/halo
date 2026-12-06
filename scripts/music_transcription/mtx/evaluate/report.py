"""Transcription metrics over scored records, overall, per kind (real/synthetic) and per source, as JSON and a table.

Each clip counts once (the mean of its per-clip scores, as mir_eval results are reported per piece); a record with
several completions is read at its first.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

# Per-clip scores averaged over a bucket, in table order.
MEAN_METRICS = (
    "reward",
    "note_f1",
    "note_precision",
    "note_recall",
    "note_offset_f1",
    "frame_f1",
    "parse_ok",
)


def build_bucket(records: Sequence[dict], metrics: Sequence[str] = MEAN_METRICS) -> dict:
    """Mean `metrics` of one group of records, plus the share of bad answer lines and of answers cut at the cap."""
    scores = [r["scores"][0] for r in records]
    lines = sum(s["n_lines"] for s in scores)
    bucket = {"n": len(records)}
    for key in metrics:
        values = [r["rewards"][0] for r in records] if key == "reward" else [float(s[key]) for s in scores]
        bucket[key] = sum(values) / len(values)
    bucket["bad_line_rate"] = sum(s["n_bad_lines"] for s in scores) / lines if lines else 0.0
    bucket["truncated"] = sum(r["finish_reasons"][0] == "length" for r in records) / len(records)
    return bucket


def build_report(records: Sequence[dict], metrics: Sequence[str] = MEAN_METRICS) -> dict:
    """`{"overall": bucket, "by_kind": {kind: bucket}, "by_source": {source: bucket}}`; raises on no records."""
    if not records:
        raise ValueError("no records to report")
    by_kind, by_source = defaultdict(list), defaultdict(list)
    for r in records:
        by_kind[r["kind"]].append(r)
        by_source[r["source"]].append(r)
    return {
        "overall": build_bucket(records, metrics),
        "by_kind": {k: build_bucket(v, metrics) for k, v in sorted(by_kind.items())},
        "by_source": {k: build_bucket(v, metrics) for k, v in sorted(by_source.items())},
    }


def format_report(report: dict, title: str, metrics: Sequence[str] = MEAN_METRICS) -> str:
    """A fixed-width table: one line per source, then per kind, then overall."""
    columns = ("n", *metrics, "bad_line_rate", "truncated")
    rows = [(f"source:{k}", b) for k, b in report["by_source"].items()]
    rows += [(f"kind:{k}", b) for k, b in report["by_kind"].items()]
    rows.append(("overall", report["overall"]))
    width = max(len(name) for name, _ in rows)
    header = f"{'':<{width}}  " + "  ".join(f"{c:>14}" for c in columns)
    lines = [title, header]
    for name, bucket in rows:
        cells = [f"{bucket['n']:>14d}"] + [f"{bucket[c]:>14.4f}" for c in columns[1:]]
        lines.append(f"{name:<{width}}  " + "  ".join(cells))
    return "\n".join(lines)


def format_sweep(sweep: Mapping[object, dict], title: str, setting: str) -> str:
    """A fixed-width table of overall buckets, one line per value of `setting`, `parse_ok` left out."""
    metrics = [m for m in MEAN_METRICS if m != "parse_ok"]
    lines = [title, f"{setting}  " + "  ".join(f"{m:>14}" for m in metrics)]
    for value, bucket in sweep.items():
        lines.append(f"{value!s:>{len(setting)}}  " + "  ".join(f"{bucket[m]:>14.4f}" for m in metrics))
    return "\n".join(lines)
