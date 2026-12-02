"""Choose the DSP parameters: re-render a build's prompts from its stored audio for a grid of settings.

Each clip's audio is cropped to every `--window-s` (from its start) and turned into prompts for every combination
of `--top-k`, `--floor-db` and `--onset-rise-db`. Per setting: prompt and answer token percentiles (budget: ~95%
of prompts <= 6,000 and answers <= 1,500 tokens), prompt tokens per second of audio, the share of reference notes
whose pitch is among the peaks at its onset (what the model can see) and has a cue there, the note F1 of the naive
transcriber of `mtx.data.alignment`, and the note P/R/F1 of the eval's non-LLM baseline (`mtx.evaluate.heuristic`
with `mtx.evaluate.run`'s defaults), all means over clips.

    python -m mtx.data.feature_sweep <build dir> --split train --limit 600 --top-k 4 6 8 --window-s 5 4 \\
        --tokenizer PATH --out sweep.json
    python -m mtx.data.feature_sweep <build dir> --eval-set eval-mini --floor-db -40 -30 ...
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from mtx.data.alignment import build_heuristic_notes
from mtx.data.audio import decode_flac
from mtx.data.features import FEATURES, FeatureConfig, build_peaks, build_spectrograms, resolve_n_frames
from mtx.data.mix import DEFAULT_WINDOW_S
from mtx.data.resources import resolve_workers
from mtx.data.tokens import TOKENIZER_REPO, count_tokens, load_tokenizer
from mtx.evaluate.heuristic import build_heuristic_answer
from mtx.fmt import FPS, Note, Peak, build_prompt, encode_frames, encode_notes, notes_from_seconds
from mtx.score import score_answer, score_notes

COLUMNS = ["clip_id", "source", "audio_flac", "notes"]
PROMPT_BUDGET = 6000
TARGET_BUDGET = 1500
WORKER_PEAK_GB = 0.8
# Frames around a reference onset in which a peak (or a cue) counts as visible.
VISIBLE_FRAMES = (-1, 1)
# The eval baseline as `mtx.evaluate.run --heuristic` scores it by default.
HEURISTIC = {"min_level": 1, "drop_overtones": True}
QUALITY = ("visible", "cued", "note_f1", "heuristic_precision", "heuristic_recall", "heuristic_f1")

_tokenizer = None


def _init_worker(tokenizer: str) -> None:
    global _tokenizer
    _tokenizer = load_tokenizer(tokenizer)


def measure_visibility(frames: dict[int, list[Peak]], ref: list[Note]) -> tuple[float, float]:
    """Shares of reference notes with a peak, and with a cued peak, at their pitch near their onset frame."""
    if not ref:
        return 1.0, 1.0
    seen = cued = 0
    for n in ref:
        near = [
            p for t in range(n.onset + VISIBLE_FRAMES[0], n.onset + VISIBLE_FRAMES[1] + 1) for p in frames.get(t, [])
        ]
        hits = [p for p in near if p.pitch == n.pitch]
        seen += bool(hits)
        cued += any(p.onset for p in hits)
    return seen / len(ref), cued / len(ref)


def sweep_clip(row: dict, configs: list[FeatureConfig], windows: list[float]) -> list[dict]:
    """One result per (window, config): token counts, visibility and naive-transcriber F1 of the clip."""
    audio = decode_flac(row["audio_flac"])[0]
    events = [(n["onset_s"], n["offset_s"], n["pitch"]) for n in row["notes"] if not n["is_drum"]]
    lowest = min(cfg.floor_db for cfg in configs)
    out = []
    for window_s in windows:
        n_frames = resolve_n_frames(window_s)
        crop = audio[: int(round(window_s * FEATURES.sample_rate))]
        pitch_db, onset_db = build_spectrograms(crop, n_frames, replace(configs[0], floor_db=lowest))
        ref = notes_from_seconds(events, 0.0, n_frames)
        target_tokens = count_tokens(_tokenizer, [encode_notes(ref)])[0]
        for cfg in configs:
            frames = build_peaks(np.maximum(pitch_db, cfg.floor_db), np.maximum(onset_db, cfg.floor_db), cfg)
            prompt = build_prompt(encode_frames(frames), n_frames)
            seen, cued = measure_visibility(frames, ref)
            est = build_heuristic_notes(frames, n_frames)
            baseline = score_answer(ref, build_heuristic_answer(prompt, n_frames, **HEURISTIC), n_frames)
            out.append(
                {
                    "window_s": window_s,
                    "top_k": cfg.top_k,
                    "floor_db": cfg.floor_db,
                    "onset_rise_db": cfg.onset_rise_db,
                    "source": row["source"],
                    "prompt_tokens": count_tokens(_tokenizer, [prompt])[0],
                    "target_tokens": target_tokens,
                    "visible": seen,
                    "cued": cued,
                    "note_f1": score_notes(ref, est, n_frames).note_f1,
                    "heuristic_precision": baseline.note_precision,
                    "heuristic_recall": baseline.note_recall,
                    "heuristic_f1": baseline.note_f1,
                }
            )
    return out


def _sweep_clip(args: tuple[dict, list[FeatureConfig], list[float]]) -> list[dict]:
    return sweep_clip(*args)


def summarize(results: list[dict]) -> list[dict]:
    """Per setting, over all clips and per source: token percentiles, budget shares and mean quality."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in results:
        key = (r["window_s"], r["top_k"], r["floor_db"], r["onset_rise_db"])
        groups[key].append(r)
    out = []
    for (window_s, top_k, floor_db, rise_db), rows in sorted(groups.items()):
        by_source: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_source[r["source"]].append(r)
        out.append(
            {
                "window_s": window_s,
                "top_k": top_k,
                "floor_db": floor_db,
                "onset_rise_db": rise_db,
                **_stats(rows),
                "sources": {s: _stats(rs) for s, rs in sorted(by_source.items())},
            }
        )
    return out


def _stats(rows: list[dict]) -> dict:
    prompt = np.array([r["prompt_tokens"] for r in rows])
    target = np.array([r["target_tokens"] for r in rows])
    return {
        "clips": len(rows),
        "prompt_p50": int(np.percentile(prompt, 50)),
        "prompt_p95": int(np.percentile(prompt, 95)),
        "prompt_within_budget": round(float(np.mean(prompt <= PROMPT_BUDGET)), 3),
        "target_p50": int(np.percentile(target, 50)),
        "target_p95": int(np.percentile(target, 95)),
        "target_within_budget": round(float(np.mean(target <= TARGET_BUDGET)), 3),
        "prompt_tokens_per_s": round(float(np.mean(prompt)) / rows[0]["window_s"], 1),
        **{k: round(float(np.mean([r[k] for r in rows])), 3) for k in QUALITY},
    }


def load_sample(build_dir: Path, split: str, limit: int, seed: int) -> list[dict]:
    """Up to `limit` rows of a split, drawn evenly across its shards."""
    rows = [
        r
        for path in sorted((build_dir / split).glob("part-*.parquet"))
        for r in pq.read_table(path, columns=COLUMNS).to_pylist()
    ]
    order = np.random.default_rng(seed).permutation(len(rows))[:limit]
    return [rows[i] for i in sorted(order)]


def load_eval_set(build_dir: Path, name: str) -> list[dict]:
    """The rows of eval set `name` of the build's `eval_sets.json`."""
    ids = set(json.loads((build_dir / "eval_sets.json").read_text())[name])
    return [
        r
        for path in sorted(build_dir.glob("*/part-*.parquet"))
        for r in pq.read_table(path, columns=COLUMNS).to_pylist()
        if r["clip_id"] in ids
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--split", action="append", help="splits to sample (default: all three)")
    parser.add_argument("--eval-set", help="sweep the clips of this eval set instead of split samples")
    parser.add_argument("--limit", type=int, default=600, help="clips per split")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, nargs="+", default=[FEATURES.top_k])
    parser.add_argument("--floor-db", type=float, nargs="+", default=[FEATURES.floor_db])
    parser.add_argument("--onset-rise-db", type=float, nargs="+", default=[FEATURES.onset_rise_db])
    parser.add_argument("--window-s", type=float, nargs="+", default=[DEFAULT_WINDOW_S])
    parser.add_argument("--tokenizer", default=TOKENIZER_REPO)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-memory-gb", type=float)
    parser.add_argument("--out", type=Path, help="write the summary JSON here")
    args = parser.parse_args()
    configs = [
        replace(FEATURES, top_k=k, floor_db=f, onset_rise_db=r)
        for k, f, r in itertools.product(args.top_k, args.floor_db, args.onset_rise_db)
    ]
    if args.eval_set:
        rows = load_eval_set(args.build_dir, args.eval_set)
    else:
        rows = [
            r
            for split in args.split or ["train", "val", "test"]
            for r in load_sample(args.build_dir, split, args.limit, args.seed)
        ]
    workers = resolve_workers(args.workers, WORKER_PEAK_GB, args.max_memory_gb)
    tasks = [(row, configs, args.window_s) for row in rows]
    with get_context("spawn").Pool(workers, _init_worker, (args.tokenizer,), maxtasksperchild=200) as pool:
        results = [r for clip in pool.imap(_sweep_clip, tasks, chunksize=4) for r in clip]
    summary = summarize(results)
    for s in summary:
        print(
            f"window={s['window_s']:4.1f}s ({int(s['window_s'] * FPS)} frames) K={s['top_k']} floor={s['floor_db']:5.1f} "
            f"rise={s['onset_rise_db']:4.1f} | prompt p50={s['prompt_p50']:5d} p95={s['prompt_p95']:5d} "
            f"per s={s['prompt_tokens_per_s']:6.1f} <=budget {s['prompt_within_budget']:.2f} | answer p95="
            f"{s['target_p95']:5d} | visible={s['visible']:.3f} cued={s['cued']:.3f} naive f1={s['note_f1']:.3f} "
            f"| heuristic P={s['heuristic_precision']:.3f} R={s['heuristic_recall']:.3f} F1={s['heuristic_f1']:.3f}"
        )
    if args.out:
        args.out.write_text(json.dumps({"clips": len(rows), "settings": summary}, indent=2) + "\n")


if __name__ == "__main__":
    main()
