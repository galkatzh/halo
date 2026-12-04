"""The score text format: spelling, key signatures, placement in bars and the round trip through text."""

from fractions import Fraction

import pytest
from mtx.sheet.score import (
    Key,
    Meter,
    ScoreNote,
    build_score,
    decode_score,
    encode_score,
    key_fifths,
    key_from_fifths,
    place_note,
    spell_pitch,
    spelling_to_midi,
)


@pytest.mark.parametrize(
    ("spelling", "midi"), [("C4", 60), ("A0", 21), ("C8", 108), ("B#3", 60), ("Cb4", 59), ("F##4", 67), ("Ebb4", 62)]
)
def test_spelling_to_midi(spelling, midi):
    assert spelling_to_midi(spelling) == midi


@pytest.mark.parametrize(
    ("key", "fifths"),
    [
        (Key("C", "major"), 0),
        (Key("D", "major"), 2),
        (Key("F#", "major"), 6),
        (Key("Cb", "major"), -7),
        (Key("A", "minor"), 0),
        (Key("F", "minor"), -4),
        (Key("C#", "minor"), 4),
    ],
)
def test_key_fifths(key, fifths):
    assert key_fifths(key) == fifths


@pytest.mark.parametrize(
    ("pitch", "key", "spelling"),
    [
        (66, Key("D", "major"), "F#4"),
        (66, Key("Db", "major"), "Gb4"),
        (68, Key("A", "minor"), "G#4"),  # raised 7th
        (66, Key("A", "minor"), "F#4"),  # raised 6th
        (70, Key("A", "minor"), "Bb4"),  # Neapolitan b2
        (63, Key("C", "major"), "Eb4"),  # b3
        (66, Key("C", "major"), "F#4"),  # #4
        (60, Key("C#", "minor"), "B#3"),  # raised 7th across the octave line
        (59, Key("Gb", "major"), "Cb4"),
    ],
)
def test_spell_pitch_follows_the_key(pitch, key, spelling):
    assert spell_pitch(pitch, key) == spelling
    assert spelling_to_midi(spelling) == pitch


def test_every_pitch_spells_in_every_key_with_at_most_a_double_accidental():
    tonics = ["Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#", "G#", "D#", "A#"]
    for tonic in tonics:
        for mode in ("major", "minor"):
            key = Key(tonic, mode)
            if abs(key_fifths(key)) > 7:
                continue
            for pitch in range(21, 109):
                assert spelling_to_midi(spell_pitch(pitch, key)) == pitch


def test_place_note_puts_a_note_in_its_bar():
    six_eight = Meter(6, 8)
    note = place_note(Fraction(7, 2), Fraction(1, 2), 62, Key("D", "major"), six_eight)
    assert (note.bar, note.pos, note.spelling) == (2, Fraction(1, 2), "D4")


def test_score_round_trips_through_text():
    key, meter = Key("Bb", "major"), Meter(3, 4)
    notes = [
        ScoreNote(1, Fraction(0), 46, "Bb2", Fraction(3)),
        ScoreNote(1, Fraction(0), 62, "D4", Fraction(1)),
        ScoreNote(1, Fraction(1), 63, "Eb4", Fraction(1, 2)),
        ScoreNote(1, Fraction(3, 2), 65, "F4", Fraction(1, 3)),
        ScoreNote(2, Fraction(0), 70, "Bb4", Fraction(5, 2)),
    ]
    score = build_score(key, meter, 96, notes)
    text = encode_score(score)
    assert text.splitlines()[:5] == ["key Bb major", "meter 3/4", "tempo 96", "1 0 Bb2:3 D4:1", "1 1 Eb4:1/2"]
    parsed = decode_score(text)
    assert parsed.ok and parsed.n_bad_lines == 0
    assert parsed.score == score


def test_decode_is_lenient_but_counts_bad_lines():
    text = "<think>x</think>\n```\nkey G major\nmeter 4/4\ntempo 120\n1 0 G4:1 B4:1\n1 5 A4:1\n2 0 H4:1\n```"
    parsed = decode_score(text)
    # Position 5 lies past a 4/4 bar and H is no letter: both lines are dropped and counted.
    assert parsed.ok and parsed.n_bad_lines == 2
    assert [n.spelling for n in parsed.score.notes] == ["G4", "B4"]


def test_decode_without_a_header_is_not_ok():
    parsed = decode_score("key G major\ntempo 120\n1 0 G4:1")
    assert parsed.score is None and not parsed.ok


def test_decode_rejects_a_key_past_seven_accidentals_and_a_conflicting_header():
    parsed = decode_score("key G# major\nkey C major\nmeter 4/4\ntempo 90\ntempo 91\n1 0 C4:1")
    assert parsed.ok and parsed.n_bad_lines == 2
    assert parsed.score.key == Key("C", "major") and parsed.score.tempo_qpm == 90


def test_key_from_fifths_inverts_key_fifths():
    for mode in ("major", "minor"):
        for fifths in range(-7, 8):
            assert key_fifths(key_from_fifths(fifths, mode)) == fifths
    assert key_from_fifths(2, "major") == Key("D", "major")
    assert key_from_fifths(-4, "minor") == Key("F", "minor")
    with pytest.raises(ValueError, match="at most 7"):
        key_from_fifths(8, "major")


@pytest.mark.parametrize(
    ("meter", "beat"),
    [
        (Meter(6, 8), Fraction(3, 2)),
        (Meter(12, 8), Fraction(3, 2)),
        (Meter(3, 4), 1),
        (Meter(2, 2), 2),
        (Meter(3, 8), Fraction(1, 2)),
    ],
)
def test_beat_quarters_groups_compound_meters_in_dotted_quarters(meter, beat):
    assert meter.beat_quarters == beat
