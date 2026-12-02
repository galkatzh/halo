"""Clip build -> run datasets: rows as fmt builds them, splits kept apart, bad builds refused."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

import pytest
from mtx import fmt
from mtx.evaluate.generation import load_jsonl
from mtx.train.convert import (
    EVAL_DIR,
    MANIFEST_FILE,
    RL_PROMPTS_FILE,
    SFT_FILE,
    Filters,
    convert_build,
    is_rl_piece,
    validate_clip,
)
from train_fixtures import build_clip, build_fake_clips, write_clip_build

KEEP_ALL = Filters(max_prompt_tokens=10**6, max_target_tokens=10**6, rl_fraction=0.0)


def test_sft_rows_are_fmt_messages_with_the_target(clip_build: Path, tmp_path: Path):
    out = tmp_path / "data"
    manifest = convert_build(clip_build, out, KEEP_ALL)
    clips, _ = build_fake_clips()
    train = [c for c in clips if c["split"] == "train"]
    rows = load_jsonl(out / SFT_FILE)
    expected = [
        {"messages": fmt.build_messages(fmt.encode_frames(fmt.frames_from_prompt(c["prompt"])), 150, c["target"])}
        for c in train
    ]
    assert rows == expected
    assert rows[0]["messages"][0]["content"] == train[0]["prompt"]
    assert manifest["counts"]["sft"] == {"maestro": 9, "synth-midi": 9}
    assert json.loads((out / MANIFEST_FILE).read_text()) == manifest


def test_eval_sets_keep_their_order_and_carry_what_the_scorer_needs(clip_build: Path, tmp_path: Path):
    out = tmp_path / "data"
    convert_build(clip_build, out, KEEP_ALL)
    clips, eval_sets = build_fake_clips()
    by_id = {c["clip_id"]: c for c in clips}
    for name, ids in eval_sets.items():
        rows = load_jsonl(out / EVAL_DIR / f"{name}.jsonl")
        assert [r["id"] for r in rows] == ids
        for row in rows:
            clip = by_id[row["id"]]
            assert row["target"] == clip["target"] and row["n_frames"] == clip["n_frames"]
            assert row["prompt"] == fmt.build_messages(fmt.encode_frames(fmt.frames_from_prompt(clip["prompt"])), 150)
            assert (row["source"], row["kind"]) == (clip["source"], clip["kind"])


def test_rl_pool_takes_whole_pieces(clip_build: Path, tmp_path: Path):
    out = tmp_path / "data"
    manifest = convert_build(clip_build, out, replace(KEEP_ALL, rl_fraction=0.5))
    rl_ids = {r["id"] for r in load_jsonl(out / RL_PROMPTS_FILE)}
    clips, _ = build_fake_clips()
    train = [c for c in clips if c["split"] == "train"]
    assert rl_ids == {c["clip_id"] for c in train if is_rl_piece(c["piece_id"], 0.5)}
    assert 0 < len(rl_ids) < len(train)
    assert sum(manifest["counts"]["sft"].values()) + len(rl_ids) == len(train)


def test_rl_share_follows_the_fraction():
    share = sum(is_rl_piece(f"piece-{i}", 0.2) for i in range(5000)) / 5000
    assert 0.18 < share < 0.22


def test_over_budget_train_clips_are_dropped_but_eval_clips_kept(clip_build: Path, tmp_path: Path):
    out = tmp_path / "data"
    clips, eval_sets = build_fake_clips()
    longest = max(c["prompt_tokens"] for c in clips if c["split"] == "train")
    shortest = min(c["prompt_tokens"] for c in clips)
    manifest = convert_build(clip_build, out, replace(KEEP_ALL, max_prompt_tokens=longest - 1))
    assert sum(manifest["counts"]["dropped_over_budget"].values()) >= 1
    convert_build(clip_build, out, replace(KEEP_ALL, max_prompt_tokens=shortest))
    assert len(load_jsonl(out / EVAL_DIR / "eval-full.jsonl")) == len(eval_sets["eval-full"])


def test_an_eval_clip_in_train_is_refused(tmp_path: Path):
    clips, eval_sets = build_fake_clips()
    eval_sets["eval-mini"].append(next(c["clip_id"] for c in clips if c["split"] == "train"))
    build = write_clip_build(tmp_path / "build", clips, eval_sets)
    with pytest.raises(ValueError, match="both an eval clip and a train clip"):
        convert_build(build, tmp_path / "data", KEEP_ALL)
    assert not (tmp_path / "data" / MANIFEST_FILE).exists()


def test_a_missing_eval_clip_is_refused_and_a_stale_manifest_removed(clip_build: Path, tmp_path: Path):
    out = tmp_path / "data"
    convert_build(clip_build, out, KEEP_ALL)
    clips, eval_sets = build_fake_clips()
    eval_sets["eval-full"].append("no-such-clip")
    build = write_clip_build(tmp_path / "build2", clips, eval_sets)
    with pytest.raises(ValueError, match="eval clip ids are not in"):
        convert_build(build, out, KEEP_ALL)
    assert not (out / MANIFEST_FILE).exists()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("features_version", "cqtpk-v0", "features_version"),
        ("prompt", None, "differs from fmt.build_prompt"),
        ("target", None, "not fmt.encode_notes output"),
    ],
)
def test_validate_clip_refuses_what_fmt_would_not_build(field: str, value: str | None, message: str):
    clip = build_clip(random.Random(1), "c", piece_id="p", split="train", source="s", kind="real")
    if field == "prompt":
        value = clip["prompt"].replace("Transcribe", "Please transcribe")
    elif field == "target":
        value = "\n".join(reversed(clip["target"].splitlines()))
    with pytest.raises(ValueError, match=message):
        validate_clip({**clip, field: value})


def test_validate_clip_returns_the_frames_body():
    clip = build_clip(random.Random(2), "c", piece_id="p", split="train", source="s", kind="real")
    frames_text = validate_clip(clip)
    assert fmt.build_prompt(frames_text, clip["n_frames"]) == clip["prompt"]


def _as_note_model_clip(clip: dict) -> dict:
    """The clip with its frames written as a note-model (`bpnote-v1`) prompt."""
    frames_text = fmt.encode_frames(fmt.frames_from_prompt(clip["prompt"]))
    prompt = fmt.build_prompt(frames_text, clip["n_frames"], fmt.NOTE_MODEL_VERSION)
    return {**clip, "prompt": prompt, "features_version": fmt.NOTE_MODEL_VERSION}


def test_a_note_model_build_converts_with_its_own_prompt_text(tmp_path: Path):
    clips, eval_sets = build_fake_clips()
    build = write_clip_build(tmp_path / "build", [_as_note_model_clip(c) for c in clips], eval_sets)
    manifest = convert_build(build, tmp_path / "data", KEEP_ALL)
    assert manifest["format_version"] == fmt.NOTE_MODEL_VERSION
    prompt = load_jsonl(tmp_path / "data" / SFT_FILE)[0]["messages"][0]["content"]
    assert "Basic Pitch" in prompt and "constant-Q" not in prompt
    # The CQT prompt text on note-model frames is a prompt this version would not build.
    with pytest.raises(ValueError, match="differs from fmt.build_prompt"):
        validate_clip({**clips[0], "features_version": fmt.NOTE_MODEL_VERSION})


def test_a_build_mixing_features_versions_is_refused(tmp_path: Path):
    clips, eval_sets = build_fake_clips()
    clips[0] = _as_note_model_clip(clips[0])
    build = write_clip_build(tmp_path / "build", clips, eval_sets)
    with pytest.raises(ValueError, match="mixes features versions"):
        convert_build(build, tmp_path / "data", KEEP_ALL)
