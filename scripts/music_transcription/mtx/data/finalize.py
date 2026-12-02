"""Finish a build: frozen eval sets, the overlap report, the label-alignment check and `metadata.json`.

    python -m mtx.data.finalize <build dir> [--eval-mini 200] [--eval-full 1800] [--real-weight 2] [--seed 0]

Writes into the build directory:
- `eval_sets.json`: `{"eval-mini": [clip_id, ...], "eval-full": [...]}`, test clips stratified by source (shares
  by weight: `--real-weight` for real-audio sources, 1 for synthetic ones; a source short of clips leaves its share
  to the others; within a source, round-robin over pieces); eval-mini is drawn from eval-full with the same
  weights. An existing file is kept, since eval sets are frozen, once its ids check out.
- `overlap.json` (`mtx.data.overlap`), `alignment.json` (`mtx.data.alignment` on test and a train sample).
- `metadata.json`: format, DSP parameters, mix, clip counts, token statistics, licenses, eval sets, verdicts.
Exits 1 when the overlap check finds test/val clips duplicating train (the build must not be released).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from mtx.data.alignment import load_rows, score_rows
from mtx.data.feature_sweep import PROMPT_BUDGET, TARGET_BUDGET
from mtx.data.overlap import build_fingerprint, build_report, iter_rows
from mtx.data.seeding import resolve_seed

SUMMARY_COLUMNS = [
    "clip_id",
    "source",
    "kind",
    "piece_id",
    "split",
    "license",
    "render",
    "prompt_tokens",
    "target_tokens",
]
EVAL_SPLIT = "test"


def select_stratified(rows: list[dict], n: int, seed: int, real_weight: float = 1.0) -> list[str]:
    """Up to `n` clip ids, shares per source by weight (`real_weight` for real audio, else 1); within a source one
    clip per piece in turn, in seeded order."""
    by_source: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_source[r["source"]][r["piece_id"]].append(r["clip_id"])
    ordered: dict[str, list[str]] = {}
    for source, pieces in by_source.items():
        queues = [sorted(ids, key=lambda c: resolve_seed(seed, c)) for _, ids in sorted(pieces.items())]
        queues.sort(key=lambda q: resolve_seed(seed, q[0]))
        ordered[source] = [q[i] for i in range(max(map(len, queues))) for q in queues if i < len(q)]
    weights = {r["source"]: real_weight if r["kind"] == "real" else 1.0 for r in rows}
    quota: dict[str, int] = {}
    remaining, weight_left = n, sum(weights.values())
    for source in sorted(ordered, key=lambda s: (len(ordered[s]) / weights[s], s)):
        quota[source] = min(len(ordered[source]), round(remaining * weights[source] / weight_left))
        remaining -= quota[source]
        weight_left -= weights[source]
    return sorted(c for source, ids in ordered.items() for c in ids[: quota[source]])


def build_eval_sets(rows: list[dict], n_mini: int, n_full: int, seed: int, real_weight: float) -> dict[str, list[str]]:
    test = [r for r in rows if r["split"] == EVAL_SPLIT]
    full = select_stratified(test, n_full, seed, real_weight)
    chosen = set(full)
    mini = select_stratified([r for r in test if r["clip_id"] in chosen], n_mini, seed, real_weight)
    return {"eval-mini": mini, "eval-full": full}


def load_eval_sets(path: Path, clip_ids: set[str]) -> dict[str, list[str]]:
    """A frozen eval-set file; raises if it names clips the build does not have."""
    sets = json.loads(path.read_text())
    missing = {name: len(set(ids) - clip_ids) for name, ids in sets.items() if set(ids) - clip_ids}
    if missing:
        raise ValueError(f"{path} names clips missing from the build: {missing}; rebuild or move the file away")
    return sets


def summarize_tokens(rows: list[dict]) -> dict:
    prompt = np.array([r["prompt_tokens"] for r in rows])
    target = np.array([r["target_tokens"] for r in rows])
    return {
        "prompt_p50": int(np.percentile(prompt, 50)),
        "prompt_p95": int(np.percentile(prompt, 95)),
        "prompt_max": int(prompt.max()),
        "prompt_within_budget": round(float(np.mean(prompt <= PROMPT_BUDGET)), 4),
        "target_p50": int(np.percentile(target, 50)),
        "target_p95": int(np.percentile(target, 95)),
        "target_max": int(target.max()),
        "target_within_budget": round(float(np.mean(target <= TARGET_BUDGET)), 4),
    }


def build_metadata(build_dir: Path, rows: list[dict], eval_sets: dict, overlap: dict) -> dict:
    shards = [json.loads(p.read_text()) for p in sorted((build_dir / "meta").glob("shard-*.json"))]
    if not shards:
        raise FileNotFoundError(f"no shard summaries under {build_dir / 'meta'}; is this a build directory?")
    first = shards[0]
    counts: Counter[str] = Counter()
    for r in rows:
        tier = json.loads(r["render"])["effects_tier"] if r["render"] else "clean"
        counts[f"{r['source']}/{r['split']}/{tier}"] += 1
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)
    return {
        "build": build_dir.name,
        "format_version": first["format_version"],
        "features": first["features"],
        "window_s": first["mix"]["window_s"],
        "tokenizer": first["tokenizer"],
        "mix": first["mix"],
        "clips": len(rows),
        "clips_by_split": dict(sorted(Counter(r["split"] for r in rows).items())),
        "clips_by_source_split_tier": dict(sorted(counts.items())),
        "sources": {
            s: {
                "kind": rs[0]["kind"],
                "licenses": sorted({r["license"] for r in rs}),
                "clips": len(rs),
                "pieces": len({r["piece_id"] for r in rs}),
                "tokens": summarize_tokens(rs),
            }
            for s, rs in sorted(by_source.items())
        },
        "tokens": summarize_tokens(rows),
        "eval_sets": {name: len(ids) for name, ids in eval_sets.items()},
        "eval_sets_by_source": {
            name: dict(sorted(Counter(i.split(":", 1)[0] for i in ids).items())) for name, ids in eval_sets.items()
        },
        "overlap_clean": overlap["clean"],
        "shards": [{k: v for k, v in s.items() if k not in ("mix", "features")} for s in shards],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--eval-mini", type=int, default=200)
    parser.add_argument("--eval-full", type=int, default=1800)
    parser.add_argument(
        "--real-weight", type=float, default=2.0, help="eval share of a real source vs a synthetic one"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alignment-limit", type=int, default=2000, help="clips per split in the alignment check")
    parser.add_argument("--overlap-threshold", type=float, default=0.5)
    args = parser.parse_args()
    d = args.build_dir
    rows = [
        r
        for path in sorted(d.glob("*/part-*.parquet"))
        for r in pq.read_table(path, columns=SUMMARY_COLUMNS).to_pylist()
    ]
    sets_path = d / "eval_sets.json"
    if sets_path.exists():
        eval_sets = load_eval_sets(sets_path, {r["clip_id"] for r in rows})
    else:
        eval_sets = build_eval_sets(rows, args.eval_mini, args.eval_full, args.seed, args.real_weight)
        sets_path.write_text(json.dumps(eval_sets, indent=1) + "\n")
    overlap = build_report([build_fingerprint(r) for r in iter_rows([d])], args.overlap_threshold)
    (d / "overlap.json").write_text(json.dumps(overlap, indent=2) + "\n")
    alignment = {
        split: score_rows(load_rows(d, split, args.alignment_limit))
        for split in ("train", EVAL_SPLIT)
        if (d / split).is_dir()
    }
    (d / "alignment.json").write_text(json.dumps(alignment, indent=2) + "\n")
    metadata = build_metadata(d, rows, eval_sets, overlap)
    (d / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        json.dumps(
            {k: metadata[k] for k in ("clips", "clips_by_split", "tokens", "eval_sets", "overlap_clean")}, indent=2
        )
    )
    sys.exit(0 if overlap["clean"] else 1)


if __name__ == "__main__":
    main()
