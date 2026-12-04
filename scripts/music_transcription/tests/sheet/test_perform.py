"""Performances: notes trace to their score notes, follow the tempo map within the jitter, and never overlap a repeat."""

from fractions import Fraction

import numpy as np
import pytest
from mtx.sheet.compose import compose_piece
from mtx.sheet.perform import MAX_CHORD_SPREAD_S, MAX_ONSET_JITTER_S, MIN_NOTE_S, perform_piece
from mtx.sheet.score import quarter_onset
from mtx.sheet.tempo_map import resolve_time_s


def test_resolve_time_interpolates_and_extends_past_the_end():
    times = (0.0, 0.5, 1.5)
    assert resolve_time_s(times, Fraction(1, 2)) == pytest.approx(0.25)
    assert resolve_time_s(times, 1.5) == pytest.approx(1.0)
    assert resolve_time_s(times, 3) == pytest.approx(2.5)  # the last quarter's length continues


def test_performed_notes_trace_to_their_score_notes_and_follow_the_tempo_map():
    for i in range(40):
        piece = compose_piece(f"perf-{i}", 12)
        perf = perform_piece(piece, np.random.default_rng(i))
        assert len(perf.quarter_times_s) == int(piece.end_q) + 1
        assert len(perf.tracks) == len(piece.parts)
        for part, track in zip(piece.parts, perf.tracks, strict=True):
            assert (track.name, track.program, track.is_drum) == (part.name, part.program, False)
            assert len(track.notes) == len(part.notes)
            for note, played in zip(part.notes, track.notes, strict=True):
                assert played.pitch == note.pitch and played.program == part.program
                expected = resolve_time_s(perf.quarter_times_s, quarter_onset(note, piece.meter))
                assert abs(played.onset_s - expected) <= MAX_ONSET_JITTER_S + MAX_CHORD_SPREAD_S + 1e-9
                assert played.offset_s > played.onset_s and 1 <= played.velocity <= 127


def test_the_stated_tempo_is_the_median_and_the_end_slows_down():
    for i in range(20):
        piece = compose_piece(f"tempo-{i}", 16)
        seconds = np.diff(perform_piece(piece, np.random.default_rng(i)).quarter_times_s)
        assert 60.0 / np.median(seconds) == pytest.approx(piece.tempo_qpm, rel=1e-3)
        assert seconds[-1] > np.median(seconds)  # the final ritardando
        assert seconds.max() / seconds.min() < 1.6  # drift, rubato and ritardando stay musical


def test_a_pitch_never_sounds_twice_at_once():
    for i in range(30):
        perf = perform_piece(compose_piece(f"repeat-{i}", 12), np.random.default_rng(i))
        by_pitch: dict[int, list[tuple[float, float]]] = {}
        for track in perf.tracks:
            for n in track.notes:
                by_pitch.setdefault(n.pitch, []).append((n.onset_s, n.offset_s))
        for spans in by_pitch.values():
            spans.sort()
            for (_, end), (start, _) in zip(spans, spans[1:], strict=False):
                assert end <= start


def test_articulation_shortens_notes_and_the_rng_decides_everything():
    piece = compose_piece("articulate", 12)
    a = perform_piece(piece, np.random.default_rng(7))
    assert a == perform_piece(piece, np.random.default_rng(7))
    assert a != perform_piece(piece, np.random.default_rng(8))
    for track in a.tracks:
        assert all(n.offset_s - n.onset_s >= min(MIN_NOTE_S, 0.02) for n in track.notes)
