"""The tree reader's note-start candidates, their features and labels on hand-written prompts, the notes kept ones
make, and the reader trained and scored end to end on the fake build."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from mtx import fmt
from mtx.evaluate.start_candidates import (
    FEATURES,
    MAX_GAP_FRAMES,
    Candidate,
    build_features,
    build_peak_grid,
    decode_candidates,
    find_candidates,
    label_candidates,
)
from mtx.train.convert import build_prompt_row, iter_clips, validate_clip
from train_fixtures import MTX_ROOT

N = fmt.Note
# C4 starts at 0 and is cued again at 2 inside the same run; after a gap at 4 it restarts cued at 5, with E4 and its
# own octave C5, cued and quieter, beside it.
FRAMES = "0|60c\n1|60d\n2|60D\n3|60d\n5|60E64b72C\n6|60e64b"


def _grid(frames: str, n_frames: int = 10):
    return build_peak_grid(fmt.build_prompt(frames, n_frames, fmt.NOTE_MODEL_VERSION), n_frames)


def test_candidates_are_run_starts_of_peaks_and_of_cues_by_pitch_then_onset():
    candidates = find_candidates(_grid(FRAMES))
    assert candidates == [
        Candidate(0, 60, 4, False),
        Candidate(2, 60, 4, True),
        Candidate(5, 60, 7, True),
        Candidate(5, 64, 7, False),
        Candidate(5, 72, 6, True),
    ]


def test_features_read_the_peaks_around_each_candidate():
    grid = _grid(FRAMES)
    rows = [dict(zip(FEATURES, row, strict=True)) for row in build_features(grid, find_candidates(grid))]
    first, recued, restart, _, octave = rows
    assert (first["edge"], first["is_run_start"], first["gap_before"]) == (1, 1, 1)
    assert first["since_cand"] == first["since_cue"] == MAX_GAP_FRAMES
    assert (recued["lvl0"], recued["cue_lvl"], recued["is_run_start"], recued["cue_run"]) == (4, 4, 0, 1)
    # Its run ends at 4, before the next candidate at 5: 2 frames either way.
    assert (recued["since_cand"], recued["prev_cand_lvl"], recued["seg_len"], recued["run_left"]) == (2, 3, 2, 2)
    assert (restart["gap_before"], restart["since_cue"], restart["frame_n"], restart["chord_cues"]) == (2, 3, 3, 2)
    assert (restart["pitch_rank"], restart["ch12_lvl"], restart["ch12_cue"]) == (0, 3, 1)
    assert (octave["par12_lvl"], octave["par12_cue"], octave["parent_cue_louder"], octave["pitch_rank"]) == (
        5,
        1,
        1,
        1,
    )


def test_each_reference_note_labels_its_closest_free_candidate_then_a_cued_one():
    candidates = find_candidates(_grid(FRAMES))
    # The first C4 lies a frame from both early candidates: the cued one at 2 takes it. G4 has no candidate.
    labels, durations = label_candidates(candidates, [N(1, 60, 4), N(5, 60, 9), N(6, 64, 7), N(8, 67, 9)])
    assert labels.tolist() == [0, 1, 1, 1, 0]
    assert durations.tolist() == [0, 2, 4, 2, 0]
    # Two notes a frame apart: the first takes the candidate at 0, the second the one left at 2.
    labels, _ = label_candidates(candidates, [N(0, 60, 1), N(1, 60, 4)])
    assert labels.tolist() == [1, 1, 0, 0, 0]


def test_kept_candidates_become_notes_cut_at_the_next_kept_start():
    candidates = find_candidates(_grid(FRAMES))
    prob = [0.9, 0.8, 0.6, 0.2, 0.5]
    durations = [10.0, 0.3, 3.6, 1.0, 1.0]
    notes = decode_candidates(candidates, prob, durations, 0.5, 10)
    assert notes == [N(0, 60, 2), N(2, 60, 3), N(5, 60, 9), N(5, 72, 6)]
    assert decode_candidates(candidates, prob, durations, 0.95, 10) == []
    # Two kept starts a frame apart: only the likelier stays, and holds on to the clip's end.
    adjacent = find_candidates(_grid("0|60c\n1|60D\n2|60d"))
    assert decode_candidates(adjacent, [0.6, 0.9], [40.0, 40.0], 0.5, 10) == [N(1, 60, 10)]


@pytest.mark.usefixtures("mtx_pythonpath")
def test_reader_trains_on_the_build_and_scores_its_val_split_and_a_test_set(clip_build: Path, tmp_path: Path):
    pytest.importorskip("sklearn")
    test_set = tmp_path / "test.jsonl"
    rows = [build_prompt_row(clip, validate_clip(clip)) for clip in iter_clips(clip_build, "test")]
    test_set.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "reader"
    command = [sys.executable, str(MTX_ROOT / "baselines" / "tree_reader.py"), "--build_dir", str(clip_build)]
    command += ["--output_dir", str(out), "--test_set", str(test_set), "--n_train", "12"]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=300)
    assert result.returncode == 0, result.stderr
    # Each fake note has a cued peak and a quieter cued octave above it: the trees learn to drop the octave.
    for split, n_clips in (("val", 4), ("test", 6)):
        report = json.loads((out / split / "report.json").read_text())
        assert (report["n_train"], report["n_clips"], report["features_version"]) == (12, n_clips, fmt.FORMAT_VERSION)
        assert report["report"]["overall"]["note_f1"] == 1.0
        assert report["reachable_notes"]["matched"] == report["reachable_notes"]["all"]
        assert len((out / split / "generations.jsonl").read_text().splitlines()) == n_clips
    sweep = json.loads((out / "val" / "sweep.json").read_text())
    threshold = json.loads((out / "val" / "run.json").read_text())["threshold"]
    assert sweep[str(threshold)]["note_f1"] == max(b["note_f1"] for b in sweep.values())
    assert subprocess.run(command, capture_output=True, check=False, timeout=300).returncode != 0
