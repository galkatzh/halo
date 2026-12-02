"""Rendering a window: track balance, the normalized span and which windows a stretched render may use."""

import numpy as np
import pytest
from mtx.data.audio import SAMPLE_RATE
from mtx.data.effects import apply_chain
from mtx.data.sources.base import NoteEvent, Track
from mtx.data.synth.mixdown import PREROLL_S, render_window
from mtx.data.windows import find_window_starts

START_S = 10.0
WINDOW_S = 5.0
LEAD = int(PREROLL_S * SAMPLE_RATE)


def _track(*spans: tuple[float, float], pitch: int = 60) -> Track:
    return Track(0, False, tuple(NoteEvent(on, off, pitch, 90, 0, False) for on, off in spans))


def _render(tracks: list[Track], family: str = "additive", seed: int = 0) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    return render_window(tracks, START_S, WINDOW_S, SAMPLE_RATE, rng, {family: 1.0}, {"drumkit": 1.0}, None)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("family", ["subtractive", "wavetable"])
def test_a_track_playing_in_the_preroll_does_not_drown_the_window(family, seed):
    # A note held through the pre-roll whose release rings into the window, and a melody in the window.
    held = _track((START_S - 1.9, START_S - 0.05), pitch=48)
    melody = _track(*((START_S + 1.0 + i, START_S + 1.5 + i) for i in range(4)), pitch=72)
    audio, records = _render([held, melody], family, seed)
    assert [r["track"] for r in records] == [0, 1]
    window = apply_chain(audio, SAMPLE_RATE, [{"name": "normalize", "params": {"peak_db": -1.0}}], None, LEAD)[LEAD:]
    assert np.abs(window).max() == pytest.approx(10 ** (-1.0 / 20), rel=1e-4)
    melody_part = window[int(1.0 * SAMPLE_RATE) :]
    assert np.abs(melody_part).max() > 0.5 * np.abs(window).max()


def test_normalize_ignores_a_louder_preroll():
    x = np.concatenate([np.full(LEAD, 0.9), np.full(SAMPLE_RATE, 0.01)])
    y = apply_chain(x, SAMPLE_RATE, [{"name": "normalize", "params": {"peak_db": -6.0}}], None, LEAD)
    assert np.abs(y[LEAD:]).max() == pytest.approx(10 ** (-6.0 / 20), rel=1e-4)


def test_a_track_whose_notes_end_before_the_buffer_is_not_rendered():
    tail_only = _track((START_S - PREROLL_S - 1.0, START_S - PREROLL_S - 0.1), pitch=48)
    melody = _track((START_S + 1.0, START_S + 2.0), pitch=72)
    _, records = _render([tail_only, melody])
    assert [r["track"] for r in records] == [1]


def test_windows_keep_an_onset_in_the_span_a_stretched_render_covers():
    late = [_track((4.6, 4.9))]  # one onset in the last 0.4 s of the only window
    rng = np.random.default_rng(0)
    assert find_window_starts(late, 5.0, WINDOW_S, rng) == [0.0]
    assert find_window_starts(late, 5.0, WINDOW_S, rng, onset_span_s=WINDOW_S / 1.2) == []
