"""Composed pieces: deterministic, notes in their bars on the grid, one sound per pitch, keys the notes state."""

from fractions import Fraction

import numpy as np
from mtx.sheet.compose import (
    ACCOMPANIMENTS,
    BASS_STYLES,
    GRID,
    METERS,
    MODE_WEIGHTS,
    PROGRESSIONS,
    SCALES,
    compose_piece,
)
from mtx.sheet.score import MODES, decode_score, encode_score, quarter_onset, tonic_pc

# Krumhansl-Kessler key profiles, C major and C minor, for checking that a piece's notes state its key.
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _ranked_keys(piece) -> list[tuple[int, str]]:
    """(tonic pitch class, mode) of the 24 keys, best match of the piece's duration-weighted pitch classes first."""
    hist = np.zeros(12)
    for n in piece.score.notes:
        hist[n.pitch % 12] += float(n.duration)
    scored = [
        (float(np.corrcoef(hist, np.roll(profile, t))[0, 1]), t, mode)
        for mode, profile in (("major", KK_MAJOR), ("minor", KK_MINOR))
        for t in range(12)
    ]
    return [(t, mode) for _, t, mode in sorted(scored, reverse=True)]


def test_maps_keyed_by_mode_and_meter_cover_them():
    assert set(MODE_WEIGHTS) == set(SCALES) == set(PROGRESSIONS) == set(MODES)
    assert set(ACCOMPANIMENTS) == set(BASS_STYLES) == set(METERS)


def test_compose_is_deterministic_in_the_piece_id():
    assert compose_piece("piece-a", 8) == compose_piece("piece-a", 8)
    assert compose_piece("piece-a", 8) != compose_piece("piece-b", 8)


def test_notes_sit_in_their_bars_on_the_grid_and_round_trip_through_text():
    for i in range(60):
        piece = compose_piece(f"grid-{i}", 12)
        score = piece.score
        assert score.notes, i
        for n in score.notes:
            assert 1 <= n.bar <= 12 and 0 <= n.pos < piece.meter.bar_quarters
            assert (n.pos / GRID).denominator == 1 and (n.duration / GRID).denominator == 1 and n.duration > 0
            assert quarter_onset(n, piece.meter) + n.duration <= 12 * piece.meter.bar_quarters
            assert 21 <= n.pitch <= 108
        lo, hi = METERS[piece.meter][1]
        assert lo <= piece.tempo_qpm <= hi
        assert piece.phrase_ends_q[-1] == 12 * piece.meter.bar_quarters == piece.end_q
        parsed = decode_score(encode_score(score))
        assert parsed.ok and parsed.n_bad_lines == 0 and parsed.score == score


def test_no_two_notes_of_one_pitch_sound_at_once():
    for i in range(60):
        piece = compose_piece(f"overlap-{i}", 12)
        spans: dict[int, list[tuple[Fraction, Fraction]]] = {}
        for part in piece.parts:
            for n in part.notes:
                onset = quarter_onset(n, piece.meter)
                spans.setdefault(n.pitch, []).append((onset, onset + n.duration))
        for pitch, ranges in spans.items():
            ranges.sort()
            for (_, end), (start, _) in zip(ranges, ranges[1:], strict=False):
                assert end <= start, (i, pitch)


def test_notes_state_the_key_and_minor_raises_its_leading_tone():
    n, top1, top2 = 200, 0, 0
    for i in range(n):
        piece = compose_piece(f"key-{i}", 16)
        truth = (tonic_pc(piece.key), piece.key.mode)
        ranked = _ranked_keys(piece)
        top1 += ranked[0] == truth
        top2 += truth in ranked[:2]
        melody = next(p for p in piece.parts if p.name == "melody")
        assert melody.notes[-1].pitch % 12 == truth[0]  # the closing authentic cadence lands on the tonic
        if piece.key.mode == "minor":
            leading = (truth[0] + 11) % 12
            assert any(note.pitch % 12 == leading for note in piece.score.notes)
    # Measured 85% and 98% on 300 pieces; a key profile confuses some keys with their dominant or relative.
    assert top1 / n >= 0.75 and top2 / n >= 0.94


def test_parts_cover_the_meters_and_textures_drawn():
    meters, part_counts = set(), set()
    for i in range(120):
        piece = compose_piece(f"spread-{i}", 8)
        meters.add(piece.meter)
        part_counts.add(len(piece.parts))
        assert piece.parts[0].name == "melody"
    assert meters == set(METERS)
    assert {1, 2, 3, 4} <= part_counts
