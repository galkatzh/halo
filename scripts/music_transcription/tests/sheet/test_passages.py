"""Passages: the reference score of a performed stretch, stitched window notes and the score prompt."""

from fractions import Fraction

import pytest
from mtx.fmt import Note, decode_notes
from mtx.sheet.passages import (
    build_sheet_messages,
    cut_passage_score,
    resolve_quarter_at,
    resolve_seconds_at,
    stitch_window_notes,
)
from mtx.sheet.score import Key, Meter, build_score, place_note


def _steady(qpm: float, n_quarters: int) -> tuple[float, ...]:
    return tuple(i * 60.0 / qpm for i in range(n_quarters + 1))


def test_time_maps_invert_each_other_on_an_uneven_performance():
    times = (0.0, 0.5, 1.1, 1.6, 2.4)
    for q in (Fraction(0), Fraction(1, 3), Fraction(5, 2), Fraction(7, 2)):
        assert resolve_quarter_at(resolve_seconds_at(q, times), times) == pytest.approx(float(q))


def test_cut_passage_keeps_the_notes_played_inside_and_renumbers_bars():
    key, meter = Key("G", "major"), Meter(3, 4)
    # One quarter note per beat for 12 bars at 90 qpm: quarter i is played at i * 2/3 s.
    notes = [place_note(Fraction(i), Fraction(1), 67, key, meter) for i in range(36)]
    score = build_score(key, meter, 90, notes)
    passage = cut_passage_score(score, _steady(90, 36), start_s=5.0, duration_s=6.0)
    # 5.0 s is quarter 7.5, so the first note inside is quarter 8 (bar 3, position 2), the last quarter 16.
    assert passage.tempo_qpm == 90
    assert len(passage.notes) == 9
    first = passage.notes[0]
    assert (first.bar, first.pos) == (1, Fraction(2))
    assert (passage.notes[-1].bar, passage.notes[-1].pos) == (4, Fraction(1))


def test_cut_passage_measures_the_tempo_the_stretch_is_played_at():
    key, meter = Key("C", "major"), Meter(4, 4)
    score = build_score(key, meter, 120, [place_note(Fraction(i), Fraction(1), 60, key, meter) for i in range(64)])
    slower = _steady(100, 64)  # written 120, played 100
    assert cut_passage_score(score, slower, 2.0, 20.0).tempo_qpm == 100


def test_stitch_shifts_each_window_by_its_frames():
    windows = [[Note(3, 60, 125)], [], [Note(0, 64, 10), Note(124, 67, 125)]]
    assert stitch_window_notes(windows, 125) == [Note(3, 60, 125), Note(250, 64, 260), Note(374, 67, 375)]


def test_sheet_prompt_carries_the_notes_and_the_target():
    notes = [Note(3, 60, 20), Note(250, 64, 260)]
    messages = build_sheet_messages(notes, 500, target="key C major")
    prompt = messages[0]["content"]
    body = prompt[prompt.index("<notes>\n") + len("<notes>\n") : prompt.rindex("\n</notes>")]
    assert decode_notes(body).notes == notes
    assert "20 s of music" in prompt and "multiple of 125" in prompt
    assert messages[1] == {"role": "assistant", "content": "key C major"}
