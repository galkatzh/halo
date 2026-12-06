"""The ridge reader of frame features: frames pooled onto the 40 ms grid, target rolls from notes, the ridge solve,
and predicted rolls decoded into notes with thresholds chosen on held-out clips."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from baselines.frame_features import load_frames, pool_max, pool_mean, save_frames
from baselines.ridge_reader import (
    KEYS,
    build_ridge_system,
    build_target_rolls,
    choose_decoding,
    decode_rolls,
    read_train_notes,
    stack_context,
)
from mtx import fmt

N = fmt.Note
C4 = 60 - fmt.MIDI_MIN  # its key in a roll


def test_encoder_frames_average_onto_the_grid_within_half_a_frame():
    hidden = np.arange(12, dtype=np.float32)[:, None] * np.array([1.0, -1.0], dtype=np.float32)
    # 20 ms encoder frames centred on 10, 30, 50, ... ms: grid frame 0 (0 ms) takes the first, frame 1 (40 ms) the
    # ones at 30 and 50 ms, and so on.
    assert pool_mean(hidden, 0.02, 6)[:, 0].tolist() == [0.0, 1.5, 3.5, 5.5, 7.5, 9.5]
    # Past the encoder's last frame, a grid frame takes the nearest.
    assert pool_mean(hidden[:2], 0.02, 4)[3].tolist() == [1.0, -1.0]


def test_model_frames_pool_to_the_max_of_those_nearest_each_grid_frame():
    activations = np.array([[0.1], [0.7], [0.3], [0.9], [0.5]], dtype=np.float32)
    # -0.03 s and 0.2 s round to frames -1 and 5, outside a 3-frame clip; 0.03 s and 0.05 s both round to frame 1.
    times = np.array([-0.03, 0.01, 0.03, 0.05, 0.2])
    assert pool_max(activations, times, 3)[:, 0].tolist() == pytest.approx([0.7, 0.9, 0.0])


def test_a_frames_file_keeps_its_ids_order_and_source_in_float16(tmp_path: Path):
    frames = np.random.default_rng(0).random((2, 3, 4))
    save_frames(tmp_path / "f.npz", ["b", "a"], frames, "encoder@commit hidden_states[6]")
    ids, loaded, source = load_frames(tmp_path / "f.npz")
    assert (ids, source) == (["b", "a"], "encoder@commit hidden_states[6]")
    assert loaded.dtype == np.float16 and np.allclose(loaded, frames, atol=1e-3)


def test_target_rolls_mark_where_notes_sound_then_where_they_start():
    rolls = build_target_rolls([N(2, fmt.MIDI_MIN, 5), N(4, fmt.MIDI_MAX, 6), N(4, 60, 5)], 6)
    frame, onset = rolls[:, :KEYS], rolls[:, KEYS:]
    assert rolls.shape == (6, 2 * 88)
    assert np.flatnonzero(frame[:, 0]).tolist() == [2, 3, 4]
    assert np.flatnonzero(frame[:, KEYS - 1]).tolist() == [4, 5]
    assert frame.sum() == 6
    assert np.argwhere(onset).tolist() == [[2, 0], [4, C4], [4, KEYS - 1]]


def test_each_frame_sees_two_neighbours_on_each_side_with_the_clip_edges_repeated():
    assert stack_context(np.array([[1.0], [2.0], [3.0]])).tolist() == [
        [1, 1, 1, 2, 3],
        [1, 1, 2, 3, 3],
        [1, 2, 3, 3, 3],
    ]


def test_the_ridge_solves_the_standardized_normal_equations_of_frames_with_their_neighbours():
    rng = np.random.default_rng(0)
    frames = rng.normal(size=(80, 10, 3)).astype(np.float32)
    true = rng.normal(size=(15, 2 * KEYS))
    rolls = np.stack([stack_context(f) @ true + 0.5 for f in frames])
    system = build_ridge_system(frames[:70], rolls[:70])  # more clips than one accumulation chunk
    assert system.n_frames == 700
    # A vanishing penalty recovers the map exactly on clips the fit never saw.
    assert np.allclose(system.predict(system.solve(1e-9), frames[75]), rolls[75], atol=1e-4)
    # Any penalty is the closed form on standardized frames, scaled by the frame count.
    x = np.concatenate([(stack_context(f) - system.mean) / system.scale for f in frames[:70]])
    y = rolls[:70].reshape(-1, 2 * KEYS)
    direct = np.linalg.solve(x.T @ x + 0.1 * len(x) * np.eye(15), x.T @ (y - y.mean(0)))
    assert np.allclose(system.solve(0.1), direct)
    # A heavy one leaves every prediction at the mean target.
    assert np.allclose(system.predict(system.solve(1e6), frames[75]), y.mean(0), atol=1e-3)


def test_onset_peaks_become_notes_that_last_while_the_frame_roll_holds():
    prediction = np.zeros((10, 2 * KEYS))
    prediction[2:7, C4] = 0.9
    prediction[[1, 2, 3], KEYS + C4] = [0.3, 0.6, 0.4]  # one peak, at frame 2
    prediction[5, KEYS + C4] = 0.5  # struck again while it sounds
    prediction[8, KEYS + C4] = 0.2  # a peak below the threshold
    prediction[9, KEYS + C4 + 2] = 0.4  # a peak in the last frame with no frame activation: one frame long
    assert decode_rolls(prediction, 0.25, 0.5, rise=False) == [N(2, 60, 5), N(5, 60, 7), N(9, 62, 10)]


def test_rise_adds_notes_where_the_frame_roll_starts_with_no_onset_peak_within_a_frame():
    prediction = np.zeros((10, 2 * KEYS))
    prediction[3:6, C4] = 0.9  # sounds with no onset peak
    prediction[0:2, C4 + 1] = 0.9
    prediction[1, KEYS + C4 + 1] = 0.5  # its onset peak comes a frame after it starts sounding
    assert decode_rolls(prediction, 0.25, 0.5, rise=False) == [N(1, 61, 2)]
    assert decode_rolls(prediction, 0.25, 0.5, rise=True) == [N(1, 61, 2), N(3, 60, 6)]


def test_decoding_is_chosen_by_note_f1_with_ties_going_to_the_higher_thresholds():
    prediction = np.zeros((10, 2 * KEYS))
    prediction[2:6, C4] = 0.9
    prediction[2, KEYS + C4] = 0.45
    prediction[7, KEYS + C4 + 4] = 0.35  # a false start that only onset thresholds above 0.35 leave out
    grid = choose_decoding([prediction], [[N(2, 60, 6)]])
    f1 = {(t_on, t_frame, rise): f1 for f1, t_on, t_frame, rise in grid}
    assert f1[(0.3, 0.8, True)] == pytest.approx(2 / 3)
    assert f1[(0.4, 0.8, False)] == f1[(0.4, 0.1, False)] == 1.0
    assert f1[(0.5, 0.8, False)] == 0.0  # above the true peak, only rise finds the note
    assert grid[0] == (1.0, 0.5, 0.8, True)


def test_train_notes_come_from_the_targets_of_the_build_in_the_sample_order(clip_build: Path):
    notes = read_train_notes(clip_build, ["train-1-0", "train-0-2"])
    rows = {r["clip_id"]: r for r in pq.read_table(clip_build / "train").to_pylist()}
    assert notes == [
        fmt.decode_notes(rows[i]["target"], rows[i]["n_frames"]).notes for i in ("train-1-0", "train-0-2")
    ]
    with pytest.raises(KeyError, match="1 training clips are not in"):
        read_train_notes(clip_build, ["train-1-0", "val-0-0"])
