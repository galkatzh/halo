"""The classical baseline recovers key, meter, tempo and notes from clean performances of simple scores, and the
GuitarSet reference reads key, meter, tempo and bars from the annotations."""

import random
from fractions import Fraction

import numpy as np
import pytest
from mtx.sheet.guitarset import build_guitarset_score
from mtx.sheet.metrics import score_scores
from mtx.sheet.quantize import (
    build_quantized_score,
    estimate_key,
    quantize_to_beats,
    resolve_beat_positions,
)
from mtx.sheet.score import Key, Meter, Score, build_score, place_note, quarter_onset, tonic_pc

# Root of the chord of each bar, in semitones above the tonic: I IV V I.
PROGRESSION = (0, 5, 7, 0)


def _chord(key: Key, root: int) -> list[int]:
    """Pitch classes of the triad on `root`: major in a major key; minor in a minor one, but V (raised 7th)."""
    third = 4 if key.mode == "major" or root == 7 else 3
    return [(tonic_pc(key) + root + x) % 12 for x in (0, third, 7)]


def _compose(key: Key, meter: Meter, qpm: int, bars: int, seed: int) -> Score:
    """Bass on the downbeat, chords on the other beats, a stepwise melody: the accompaniment patterns of 4/4,
    3/4 (waltz) and 6/8 (bass on both dotted quarters, arpeggiated eighths)."""
    rng = random.Random(seed)
    steps = (0, 2, 4, 5, 7, 9, 11) if key.mode == "major" else (0, 2, 3, 5, 7, 8, 11)
    melody = [p for p in range(62, 80) if (p - tonic_pc(key)) % 12 in steps]
    idx = len(melody) // 2
    notes = []
    for bar in range(bars):
        t0 = bar * meter.bar_quarters
        root = PROGRESSION[bar % len(PROGRESSION)]
        chord = _chord(key, root)
        bass = 36 + (tonic_pc(key) + root) % 12
        if meter == Meter(6, 8):
            notes += [place_note(t0, Fraction(3, 2), bass, key, meter)]
            notes += [place_note(t0 + Fraction(3, 2), Fraction(3, 2), bass + 7, key, meter)]
            notes += [
                place_note(t0 + Fraction(i, 2), Fraction(1, 2), 64 + (chord[i % 3] - 64) % 12, key, meter)
                for i in range(6)
            ]
            rhythm = [Fraction(1), Fraction(1, 2), Fraction(1), Fraction(1, 2)]
        else:
            beats = meter.numerator
            notes += [place_note(t0, Fraction(2 if beats == 4 else 1), bass, key, meter)]
            if beats == 4:
                notes += [place_note(t0 + 2, Fraction(2), bass + 7, key, meter)]
            off_beats = (1, 3) if beats == 4 else (1, 2)
            notes += [
                place_note(t0 + b, Fraction(1), 52 + (pc - 52) % 12, key, meter) for b in off_beats for pc in chord
            ]
            rhythm = rng.choice([[Fraction(1)] * beats, [Fraction(1, 2)] * 2 + [Fraction(1)] * (beats - 1)])
        q = Fraction(0)
        for d in rhythm:
            idx = min(len(melody) - 1, max(0, idx + rng.choice((-2, -1, 1, 2))))
            notes.append(place_note(t0 + q, d, melody[idx] + 12, key, meter))
            q += d
    return build_score(key, meter, qpm, notes)


def _perform(score: Score, seed: int) -> list[tuple[float, float, int]]:
    """Onsets at the score's tempo with 10 ms jitter; notes sound 90% of their written length."""
    rng = random.Random(seed)
    spq = 60 / score.tempo_qpm
    out = []
    for n in score.notes:
        onset = max(0.0, float(quarter_onset(n, score.meter)) * spq + rng.gauss(0, 0.01))
        out.append((onset, onset + 0.9 * float(n.duration) * spq, n.pitch))
    return out


@pytest.mark.parametrize(
    ("key", "meter", "qpm"),
    [
        (Key("D", "major"), Meter(4, 4), 100),
        (Key("Bb", "major"), Meter(4, 4), 132),
        (Key("G", "minor"), Meter(3, 4), 120),
        (Key("E", "major"), Meter(3, 4), 90),
        (Key("E", "minor"), Meter(6, 8), 90),
        (Key("F", "major"), Meter(6, 8), 120),
        (Key("A", "minor"), Meter(6, 8), 108),
    ],
)
def test_baseline_recovers_key_meter_tempo_and_notes(key, meter, qpm):
    ref = _compose(key, meter, qpm, 8, seed=qpm)
    est = build_quantized_score(_perform(ref, seed=qpm))
    s = score_scores(ref, est)
    assert (est.key, est.meter) == (key, meter)
    assert s.tempo_score == 1.0
    assert s.note_f1 >= 0.95 and s.bar_position_accuracy >= 0.95


def test_quantize_to_beats_reproduces_a_score_from_its_own_beats():
    key, meter = Key("A", "major"), Meter(3, 4)
    ref = _compose(key, meter, 120, 4, seed=1)
    beats = np.arange(0, 20) * 0.5  # 120 qpm
    performed = [
        (float(quarter_onset(n, meter)) * 0.5, float(quarter_onset(n, meter) + n.duration) * 0.5, n.pitch)
        for n in ref.notes
    ]
    est = quantize_to_beats(performed, beats, meter, 0, key, 120)
    assert est.notes == ref.notes


def test_bars_count_from_the_bar_of_the_first_note():
    key, meter = Key("C", "major"), Meter(4, 4)
    beats = np.arange(0, 16) * 0.5
    # A first note on beat 6 (bar 2, third beat): it opens bar 1 at position 2.
    est = quantize_to_beats([(3.0, 3.45, 60), (4.0, 4.9, 64)], beats, meter, 0, key, 120)
    assert [(n.bar, n.pos, n.duration) for n in est.notes] == [
        (1, Fraction(2), Fraction(1)),
        (2, Fraction(0), Fraction(2)),
    ]


@pytest.mark.parametrize(
    ("steps", "tonic", "key"),
    [((0, 2, 4, 5, 7, 9, 11), 0, Key("C", "major")), ((0, 2, 3, 5, 7, 8, 11), 9, Key("A", "minor"))],
)
def test_key_profile_finds_the_tonic_of_a_scale_with_its_triad_held(steps, tonic, key):
    notes = [(float(i), float(i) + 0.4, 60 + tonic + s) for i, s in enumerate(steps)]
    notes += [(8.0, 12.0, 48 + tonic + s) for s in (steps[0], steps[2], steps[4])]
    assert estimate_key(notes) == key


def test_beat_positions_extrapolate_past_both_ends():
    beats = np.array([1.0, 1.5, 2.0])
    assert resolve_beat_positions(np.array([0.5, 1.25, 2.5]), beats).tolist() == [-1.0, 0.5, 3.0]


def _jams(notes: list[tuple[float, float, float]]) -> dict:
    """A GuitarSet-shaped JAMS document: 4/4 at 120 bpm from 0 s, key Eb major, the given (time, duration, midi)."""
    beats = [
        {
            "time": 0.5 * i,
            "duration": 0.0,
            "value": {"position": i % 4 + 1, "measure": i // 4 + 1, "num_beats": 4, "beat_units": 4},
        }
        for i in range(24)
    ]
    data = [{"time": t, "duration": d, "value": v} for t, d, v in notes]
    return {
        "annotations": [
            {"namespace": "note_midi", "data": data},
            {"namespace": "beat_position", "data": beats},
            {"namespace": "tempo", "data": [{"time": 0.0, "duration": 12.0, "value": 120.0}]},
            {"namespace": "key_mode", "data": [{"time": 0.0, "duration": 12.0, "value": "Eb:major"}]},
        ]
    }


def test_guitarset_reference_reads_key_meter_tempo_and_bars_of_an_excerpt():
    # Onsets a little off the grid; pitches as fractional MIDI values, as the annotations hold them.
    doc = _jams([(2.02, 0.45, 63.2), (2.27, 0.2, 66.1), (4.01, 1.8, 58.0), (9.0, 0.5, 70.0)])
    score = build_guitarset_score(doc, 2.0, 8.0)  # starts on bar 2's downbeat; the 9 s note lies past the end
    assert (score.key, score.meter, score.tempo_qpm) == (Key("Eb", "major"), Meter(4, 4), 120)
    got = [(n.bar, n.pos, n.spelling, n.duration) for n in score.notes]
    assert got == [
        (1, Fraction(0), "Eb4", Fraction(1)),
        (1, Fraction(1, 2), "Gb4", Fraction(1, 2)),
        (2, Fraction(0), "Bb3", Fraction(4)),
    ]
