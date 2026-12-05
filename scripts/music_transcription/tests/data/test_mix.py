"""A mix's `features` section sets the DSP parameters its clips are built with."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from mtx.data import build
from mtx.data.clips import BuildContext, ClipJob, build_clip
from mtx.data.features import FEATURES
from mtx.data.mix import load_mix
from mtx.fmt import frames_from_prompt


def _write_mix(tmp_path: Path, features: dict | None) -> Path:
    mix = {
        "name": "t",
        "seed": 0,
        "renderers": {"pitched": {"additive": 1}, "drums": {"drumkit": 1}},
        "sources": {"synth-procedural": {"clips": {"train": 4}}},
    }
    if features is not None:
        mix["features"] = features
    path = tmp_path / "mix.json"
    path.write_text(json.dumps(mix))
    return path


def test_features_override_the_defaults(tmp_path):
    mix = load_mix(_write_mix(tmp_path, {"top_k": 6, "floor_db": -30}))
    assert mix.features == replace(FEATURES, top_k=6, floor_db=-30.0)
    assert mix.as_dict()["features"]["top_k"] == 6
    assert load_mix(_write_mix(tmp_path, None)).features == FEATURES


@pytest.mark.parametrize("features", [{"sample_rate": 8000}, {"top_kk": 4}])
def test_fixed_or_unknown_features_raise(tmp_path, features):
    with pytest.raises(ValueError, match="features"):
        load_mix(_write_mix(tmp_path, features))


def test_clips_are_built_with_the_mix_features(tmp_path, tokenizer):
    def peaks_per_frame(features: dict | None) -> int:
        mix = load_mix(_write_mix(tmp_path, features))
        sources = build.build_sources(mix, tmp_path / "raw")
        ctx = BuildContext(mix, sources, build.build_piece_lists(mix, sources), tokenizer, None, None)
        frames = frames_from_prompt(build_clip(ctx, ClipJob("synth-procedural", "train", 2))["prompt"])
        return max(len(peaks) for peaks in frames.values())

    assert peaks_per_frame({"top_k": 2}) == 2
    assert peaks_per_frame(None) > 2


def test_a_mix_names_the_builds_it_excludes(tmp_path):
    path = tmp_path / "mix.json"
    path.write_text(json.dumps({"name": "fresh", "seed": 2, "exclude": ["train-v1"], "sources": {}}))
    assert load_mix(path).exclude == ("train-v1",)
    path.write_text(json.dumps({"name": "plain", "seed": 2, "sources": {}}))
    assert load_mix(path).exclude == ()
