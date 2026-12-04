"""Grades of a written score: partial credit for near keys, meters and tempi, and alignment that forgives a wrong
downbeat, bar count or metrical level only in the aligned grades."""

import math
from dataclasses import replace
from fractions import Fraction

import pytest
from mtx.sheet.metrics import (
    SHEET_REWARD_WEIGHTS,
    score_key,
    score_meter,
    score_scores,
    score_sheet,
    score_tempo,
    sheet_reward,
)
from mtx.sheet.score import Key, Meter, Score, ScoreNote, build_score, encode_score, place_note, quarter_onset

KEY = Key("D", "major")
FOUR = Meter(4, 4)


def _reference() -> Score:
    """Two bars of D major in 4/4: a bass line in halves, a melody in quarters and eighths."""
    notes = [place_note(Fraction(q), Fraction(2), p, KEY, FOUR) for q, p in ((0, 38), (2, 45), (4, 43), (6, 45))]
    melody = [(0, 1, 66), (1, 1, 69), (2, "1/2", 67), ("5/2", "1/2", 66), (3, 1, 64), (4, 2, 62), (6, 2, 61)]
    notes += [place_note(Fraction(q), Fraction(d), p, KEY, FOUR) for q, d, p in melody]
    return build_score(KEY, FOUR, 96, notes)


def _moved(score: Score, *, scale: Fraction = Fraction(1), shift: Fraction = Fraction(0), **header) -> Score:
    """`score` with every onset at scale * q + shift quarters and lengths scaled, re-barred in its meter."""
    meter = header.get("meter", score.meter)
    notes = [
        place_note(quarter_onset(n, score.meter) * scale + shift, n.duration * scale, n.pitch, score.key, meter)
        for n in score.notes
    ]
    return build_score(header.get("key", score.key), meter, header.get("tempo_qpm", score.tempo_qpm), notes)


def test_a_perfect_answer_scores_one_everywhere():
    ref = _reference()
    s = score_sheet(ref, encode_score(ref))
    assert s.parse_ok and s.n_bad_lines == 0
    grades = [s.key_score, s.meter_score, s.tempo_score, s.note_f1, s.aligned_f1]
    grades += [s.spelling_accuracy, s.duration_accuracy, s.duration_score, s.bar_position_accuracy]
    assert grades == [1.0] * 9
    assert sheet_reward(s) == pytest.approx(1.0)


def test_reward_weights_sum_to_one():
    assert sum(SHEET_REWARD_WEIGHTS.values()) == pytest.approx(1.0)


def test_doubled_tempo_and_positions_get_aligned_but_not_strict_credit():
    ref = _reference()
    doubled = _moved(ref, scale=Fraction(2), tempo_qpm=2 * ref.tempo_qpm)
    s = score_sheet(ref, encode_score(doubled))
    assert s.aligned_f1 == 1.0 and s.alignment_scale == 0.5
    assert s.note_f1 < 0.5
    assert s.tempo_score == 0.5
    assert s.duration_accuracy == 1.0  # lengths compare after the same scaling


def test_a_bar_shift_costs_only_the_strict_grade():
    ref = _reference()
    s = score_scores(ref, _moved(ref, shift=Fraction(8)))
    assert s.note_f1 == 0.0
    assert (s.aligned_f1, s.alignment_offset_q, s.bar_position_accuracy) == (1.0, -8.0, 1.0)


def test_a_wrong_downbeat_loses_bar_positions():
    ref = _reference()
    s = score_scores(ref, _moved(ref, shift=Fraction(1)))
    assert s.aligned_f1 == 1.0
    assert s.bar_position_accuracy == 0.0
    assert s.note_f1 < 0.5


@pytest.mark.parametrize(
    ("ref", "est", "grade"),
    [
        (Key("C", "major"), Key("C", "major"), 1.0),
        (Key("F#", "major"), Key("Gb", "major"), 1.0),  # enharmonic
        (Key("C", "major"), Key("G", "major"), 0.5),  # dominant
        (Key("C", "major"), Key("F", "major"), 0.0),  # subdominant: not a MIREX fifth
        (Key("C", "major"), Key("A", "minor"), 0.3),  # relative
        (Key("A", "minor"), Key("C", "major"), 0.3),
        (Key("C", "major"), Key("C", "minor"), 0.2),  # parallel
        (Key("C", "major"), Key("E", "minor"), 0.0),
    ],
)
def test_key_grade_is_the_mirex_weighted_score(ref, est, grade):
    assert score_key(ref, est) == grade


@pytest.mark.parametrize(
    ("ref", "est", "grade"),
    [
        (Meter(4, 4), Meter(4, 4), 1.0),
        (Meter(4, 4), Meter(2, 4), 0.5),
        (Meter(6, 8), Meter(12, 8), 0.5),
        (Meter(3, 4), Meter(6, 8), 0.25),
        (Meter(4, 4), Meter(2, 2), 0.25),
        (Meter(4, 4), Meter(3, 4), 0.0),
        (Meter(6, 8), Meter(2, 4), 0.0),
    ],
)
def test_meter_grade_credits_shared_beats_then_shared_bar_length(ref, est, grade):
    assert score_meter(ref, est) == grade


@pytest.mark.parametrize(("est", "grade"), [(100, 1.0), (104, 1.0), (105, 0.0), (200, 0.5), (51, 0.5), (150, 0.0)])
def test_tempo_grade_allows_four_percent_and_a_metrical_level(est, grade):
    assert score_tempo(100, est) == grade


def test_enharmonic_spelling_and_halved_lengths_cost_only_their_own_grades():
    ref = _reference()
    respelled = [
        replace(n, spelling="Gb4") if n.spelling == "F#4" else replace(n, duration=n.duration / 2) for n in ref.notes
    ]
    s = score_scores(ref, Score(ref.key, ref.meter, ref.tempo_qpm, tuple(respelled)))
    n_sharp = sum(n.spelling == "F#4" for n in ref.notes)
    assert s.note_f1 == 1.0
    assert s.spelling_accuracy == pytest.approx(1 - n_sharp / len(ref.notes))
    assert s.duration_accuracy == pytest.approx(n_sharp / len(ref.notes))
    assert s.duration_score == pytest.approx((n_sharp + 0.5 * (len(ref.notes) - n_sharp)) / len(ref.notes))


def test_missing_and_extra_notes_lower_recall_and_precision():
    ref = _reference()
    kept = ref.notes[2:]
    extra = [ScoreNote(1, Fraction(1, 2), 80, "G#5", Fraction(1, 2))]
    s = score_scores(ref, Score(ref.key, ref.meter, ref.tempo_qpm, tuple(sorted(kept + tuple(extra)))))
    assert s.note_recall == pytest.approx(len(kept) / len(ref.notes))
    assert s.note_precision == pytest.approx(len(kept) / (len(kept) + 1))


def test_an_answer_that_does_not_parse_scores_zero():
    ref = _reference()
    s = score_sheet(ref, "1 0 D4:1\n2 0 E4:1")  # no header
    assert not s.parse_ok and s.n_ref == len(ref.notes)
    assert sheet_reward(s) == 0.0


def test_bad_lines_scale_the_reward_down():
    ref = _reference()
    clean = sheet_reward(score_sheet(ref, encode_score(ref)))
    text = encode_score(ref) + "\n9 0 X9:1"
    s = score_sheet(ref, text)
    assert s.n_bad_lines == 1
    assert sheet_reward(s) == pytest.approx(clean * (1 - 1 / s.n_lines))


def test_onsets_differing_by_a_triplet_against_a_sixteenth_do_not_match():
    ref = build_score(KEY, FOUR, 96, [place_note(Fraction(1, 4), Fraction(1, 4), 62, KEY, FOUR)])
    est = build_score(KEY, FOUR, 96, [place_note(Fraction(1, 3), Fraction(1, 4), 62, KEY, FOUR)])
    assert score_scores(ref, est).note_f1 == 0.0
    assert math.isclose(score_scores(ref, ref).note_f1, 1.0)
