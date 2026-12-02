"""The feature sweep re-renders a built clip's prompt exactly and scores it against its pitched notes only."""

import json
from dataclasses import replace

from mtx.data import build, feature_sweep
from mtx.data.clips import BuildContext, ClipJob, build_clip
from mtx.data.features import FEATURES
from mtx.data.mix import load_mix
from mtx.fmt import Note, Peak


def _built_clip_with_drums(tmp_path, tokenizer) -> dict:
    mix_path = tmp_path / "mix.json"
    mix_path.write_text(
        json.dumps(
            {
                "name": "t",
                "seed": 0,
                "renderers": {"pitched": {"fm": 1}, "drums": {"drumkit": 1}},
                "sources": {"synth-procedural": {"clips": {"train": 12}}},
            }
        )
    )
    mix = load_mix(mix_path)
    sources = build.build_sources(mix, tmp_path / "raw")
    ctx = BuildContext(mix, sources, build.build_piece_lists(mix, sources), tokenizer, None, None)
    rows = (build_clip(ctx, ClipJob("synth-procedural", "train", i)) for i in range(12))
    return next(r for r in rows if any(n["is_drum"] and n["onset_s"] >= 0 for n in r["notes"]))


def test_sweep_matches_the_build_and_ignores_drums(tmp_path, tokenizer, tokenizer_source):
    row = _built_clip_with_drums(tmp_path, tokenizer)
    feature_sweep._init_worker(tokenizer_source)
    lean = replace(FEATURES, top_k=3)
    full, small = feature_sweep.sweep_clip(row, [FEATURES, lean], [row["duration_s"]])
    assert full["prompt_tokens"] == row["prompt_tokens"] and full["target_tokens"] == row["target_tokens"]
    assert small["prompt_tokens"] < full["prompt_tokens"]
    pitched = {**row, "notes": [n for n in row["notes"] if not n["is_drum"]]}
    assert feature_sweep.sweep_clip(pitched, [FEATURES], [row["duration_s"]]) == [full]


def test_visibility_counts_cues_near_onsets_and_cues_away_from_them():
    ref = [Note(10, 60, 20), Note(30, 64, 40)]
    frames = {
        10: [Peak(60, 5, False)],
        11: [Peak(60, 5, True), Peak(72, 3, True)],  # 60 cued a frame late; 72 is a cued overtone
        30: [Peak(64, 4, True)],
    }
    assert feature_sweep.measure_visibility(frames, ref) == {
        "visible": 1.0,
        "cued": 1.0,
        "cued_exact": 0.5,
        "cue_precision": 2 / 3,
    }
