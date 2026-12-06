"""The input comparison counts what each build's prompts show of the same reference notes."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from mtx import fmt
from mtx.evaluate.inputs import compare_inputs, load_eval_clips, main
from train_fixtures import OVERTONE, build_fake_clips, write_clip_build


def _refeature(clip: dict, tokens: int) -> dict:
    """The clip as a front end would show it that hears a maestro note without its start and hears nothing of a
    synth-midi note but its overtone."""
    frames = fmt.frames_from_prompt(clip["prompt"])
    if clip["source"] == "maestro":
        frames = {t: [replace(p, onset=False) for p in peaks] for t, peaks in frames.items()}
    else:
        lowest_overtone = min(n.pitch for n in fmt.decode_notes(clip["target"]).notes) + OVERTONE
        frames = {t: [p for p in peaks if p.pitch >= lowest_overtone] for t, peaks in frames.items()}
    prompt = fmt.build_prompt(fmt.encode_frames(frames), clip["n_frames"], fmt.NOTE_MODEL_VERSION)
    return clip | {"prompt": prompt, "prompt_tokens": tokens, "features_version": fmt.NOTE_MODEL_VERSION}


def _write_builds(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    clips, eval_sets = build_fake_clips()
    # Maestro clips keep half their notes, so a share over notes differs from a mean over clips.
    for clip in clips:
        if clip["source"] == "maestro":
            clip["target"] = fmt.encode_notes(fmt.decode_notes(clip["target"]).notes[:3])
    order = {cid: i for i, cid in enumerate(eval_sets["eval-mini"])}
    refeatured = [_refeature(c, 1 + order.get(c["clip_id"], 0)) for c in clips]
    cqt = write_clip_build(tmp_path / "cqt", clips, eval_sets)
    notes = write_clip_build(tmp_path / "notes", refeatured, eval_sets)
    return cqt, notes, eval_sets["eval-mini"]


def test_shares_over_notes_and_over_clips_on_one_eval_set(tmp_path):
    cqt, notes, ids = _write_builds(tmp_path)
    assert [c["clip_id"] for c in load_eval_clips(notes, "eval-mini")] == ids
    main(
        [
            "--build",
            f"peaks={cqt}",
            "--build",
            f"notes={notes}",
            "--eval_set",
            "eval-mini",
            "--output_dir",
            str(tmp_path / "out"),
        ]
    )
    record = json.loads((tmp_path / "out" / "inputs.json").read_text())
    assert record["builds"] == {"peaks": "cqt", "notes": "notes"}
    peaks, heard = (record["inputs"][n]["overall"] for n in ("peaks", "notes"))
    n_maestro = sum(c["source"] == "maestro" for c in load_eval_clips(cqt, "eval-mini"))
    n_synth = len(ids) - n_maestro
    assert peaks["reference_notes"] == heard["reference_notes"] == 3 * n_maestro + 6 * n_synth
    assert peaks["evidence"] == {
        "start cue": peaks["reference_notes"],
        "pitch heard, no start cue": 0,
        "nothing at that pitch": 0,
    }
    assert (peaks["visible"], peaks["start_marked"]) == (1.0, 1.0)
    assert heard["evidence"] == {
        "start cue": 0,
        "pitch heard, no start cue": 3 * n_maestro,
        "nothing at that pitch": 6 * n_synth,
    }
    assert heard["visible"] == pytest.approx(3 * n_maestro / (3 * n_maestro + 6 * n_synth))
    assert heard["visible_clip_mean"] == pytest.approx(n_maestro / len(ids))
    assert heard["start_marked"] == heard["start_marked_clip_mean"] == 0.0
    assert (heard["prompt_tokens_median"], heard["prompt_tokens_max"]) == ((len(ids) + 1) / 2, len(ids))
    assert record["inputs"]["notes"]["by_source"]["maestro"]["visible"] == 1.0


def test_split_eval_set_holds_every_clip_of_the_split(tmp_path):
    cqt, _, _ = _write_builds(tmp_path)
    val = load_eval_clips(cqt, "val")
    assert [c["clip_id"] for c in val] == sorted(c["clip_id"] for c in build_fake_clips()[0] if c["split"] == "val")


def test_builds_with_other_clips_or_targets_are_refused(tmp_path):
    cqt, notes, _ = _write_builds(tmp_path)
    peaks, heard = load_eval_clips(cqt, "eval-mini"), load_eval_clips(notes, "eval-mini")
    with pytest.raises(ValueError, match="different clips or targets"):
        compare_inputs({"peaks": peaks, "notes": [heard[0] | {"target": "1 60 2"}, *heard[1:]]})
    with pytest.raises(ValueError, match="different clips or targets"):
        compare_inputs({"peaks": peaks, "notes": heard[1:]})
