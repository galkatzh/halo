"""The onset cue: as built it lands a frame late for an onset past a frame's centre; half a hop of shift fixes it."""

from dataclasses import replace

import numpy as np
import pytest
from mtx.data.audio import SAMPLE_RATE
from mtx.data.features import FEATURES, build_peaks, build_spectrograms, resolve_n_frames
from mtx.fmt import FPS

N_FRAMES = resolve_n_frames(5.0)
A4 = 69


def _cue_frames(onset_frame: float, shift: float) -> list[int]:
    t = np.arange(N_FRAMES * SAMPLE_RATE // FPS) / SAMPLE_RATE
    lag = t - onset_frame / FPS
    tone = np.where(lag >= 0, np.sin(2 * np.pi * 440.0 * lag) * np.exp(-2.0 * lag), 0.0).astype(np.float32)
    cfg = replace(FEATURES, floor_db=-30.0, onset_shift_hops=shift)
    frames = build_peaks(*build_spectrograms(tone, N_FRAMES, cfg), cfg)
    return sorted(t for t, peaks in frames.items() for p in peaks if p.onset and p.pitch == A4)


@pytest.mark.parametrize("onset_frame", [49.7, 49.9])
def test_an_onset_before_a_frame_centre_is_cued_on_its_frame(onset_frame):
    assert _cue_frames(onset_frame, 0.0) == _cue_frames(onset_frame, 0.5) == [50]


@pytest.mark.parametrize("onset_frame", [50.2, 50.4])
def test_an_onset_past_a_frame_centre_is_cued_late_unless_shifted(onset_frame):
    assert _cue_frames(onset_frame, 0.0) == [51]
    assert _cue_frames(onset_frame, 0.5) == [50]
