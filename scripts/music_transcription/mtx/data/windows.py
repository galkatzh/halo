"""Which windows of a piece become clips: a grid with a random phase, kept where pitched notes start."""

from __future__ import annotations

import numpy as np

from mtx.data.sources.base import Track
from mtx.fmt import MIDI_MAX, MIDI_MIN


def resolve_duration(tracks: list[Track]) -> float:
    """End of the last note of a MIDI piece, in seconds."""
    return max((n.offset_s for t in tracks for n in t.notes), default=0.0)


def find_window_starts(
    tracks: list[Track],
    duration_s: float,
    window_s: float,
    rng: np.random.Generator,
    min_onsets: int = 1,
    onset_span_s: float | None = None,
) -> list[float]:
    """Window starts, in random order: every `window_s` from a random phase, each holding `min_onsets` pitched
    onsets in its first `onset_span_s` (default: all of it).

    A piece shorter than one window yields one window at 0, padded at the end.
    """
    onsets = np.array(
        sorted(n.onset_s for t in tracks if not t.is_drum for n in t.notes if MIDI_MIN <= n.pitch <= MIDI_MAX)
    )
    if duration_s <= window_s:
        candidates = [0.0]
    else:
        phase = float(rng.uniform(0.0, min(window_s, duration_s - window_s)))
        candidates = list(np.arange(phase, duration_s - window_s + 1e-9, window_s))
    span = window_s if onset_span_s is None else onset_span_s
    counts = np.searchsorted(onsets, np.array(candidates) + span) - np.searchsorted(onsets, candidates)
    kept = [round(float(s), 4) for s, c in zip(candidates, counts, strict=True) if c >= min_onsets]
    return [kept[i] for i in rng.permutation(len(kept))]
