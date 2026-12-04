"""Passages: the reference score of a performed stretch, and the one-call prompt and answer over it."""

from fractions import Fraction

import pytest
from mtx.fmt import Note, decode_notes, frames_from_prompt
from mtx.sheet.passages import (
    PASSAGE_FRAMES,
    build_sheet_messages,
    cut_passage_score,
    encode_sheet_answer,
    split_sheet_answer,
)
from mtx.sheet.score import Key, Meter, build_score, place_note
from mtx.sheet.tempo_map import resolve_quarter_at, resolve_time_s


def _steady(qpm: float, n_quarters: int) -> tuple[float, ...]:
    return tuple(i * 60.0 / qpm for i in range(n_quarters + 1))


def test_time_maps_invert_each_other_on_an_uneven_performance():
    times = (0.0, 0.5, 1.1, 1.6, 2.4)
    for q in (Fraction(0), Fraction(1, 3), Fraction(5, 2), Fraction(7, 2)):
        assert resolve_quarter_at(times, resolve_time_s(times, q)) == pytest.approx(float(q))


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


def test_sheet_prompt_carries_the_features_and_the_target():
    messages = build_sheet_messages("0|60I\n499|64c", target="<notes>\nnone\n</notes>\nkey C major")
    prompt = messages[0]["content"]
    assert {t: [p.pitch for p in peaks] for t, peaks in frames_from_prompt(prompt).items()} == {0: [60], 499: [64]}
    assert f"{PASSAGE_FRAMES} frames in total" in prompt and "Basic Pitch" in prompt and "`key <tonic>" in prompt
    assert messages[1] == {"role": "assistant", "content": "<notes>\nnone\n</notes>\nkey C major"}


def test_an_answer_splits_into_its_notes_and_its_score():
    notes = [Note(3, 60, 20), Note(250, 64, 260)]
    answer = encode_sheet_answer(notes, "key C major\nmeter 4/4\ntempo 120\n1 0 C4:1")
    notes_text, score_text = split_sheet_answer(answer)
    assert decode_notes(notes_text).notes == notes
    assert score_text.strip() == "key C major\nmeter 4/4\ntempo 120\n1 0 C4:1"
    # No closed notes block: the whole answer is read as the score, and no notes were written.
    assert split_sheet_answer("key C major\nmeter 4/4") == ("", "key C major\nmeter 4/4")
    assert split_sheet_answer("<notes>\n3 60 20\nkey C major") == ("", "<notes>\n3 60 20\nkey C major")
