"""Tonal pieces with exact score labels, drawn from a piece id: key, meter, tempo, phrases, chords and parts.

Every label is audible in the notes: a functional progression that ends its phrases in cadences states the key, and
meter-specific accompaniment with chord tones on strong beats states the meter. Positions and lengths are quarter
notes on a grid of twelfths (sixteenths and eighth triplets).
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise

import numpy as np

from mtx.data.seeding import build_rng
from mtx.fmt import MIDI_MAX, MIDI_MIN
from mtx.sheet.score import (
    Key,
    Meter,
    Mode,
    Score,
    ScoreNote,
    build_score,
    key_from_fifths,
    place_note,
    quarter_onset,
    tonic_pc,
)

GRID = Fraction(1, 12)  # every position and length is a multiple of this many quarters
MAX_KEY_FIFTHS = 6
MODE_WEIGHTS: dict[Mode, float] = {"major": 0.6, "minor": 0.4}
# Meter -> (weight, quarter-note tempo range).
METERS: dict[Meter, tuple[float, tuple[int, int]]] = {
    Meter(4, 4): (0.35, (60, 150)),
    Meter(3, 4): (0.25, (72, 176)),
    Meter(2, 4): (0.15, (60, 132)),
    Meter(6, 8): (0.25, (66, 150)),
}
SCALES: dict[Mode, tuple[int, ...]] = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}
LEADING_TONE = 11  # semitones above the tonic; minor raises its 7th to it in V
# Scale degree (0 = tonic) -> the degrees a progression may move to, with weights. Minor's 6 is the subtonic VII.
PROGRESSIONS: dict[Mode, dict[int, tuple[tuple[int, ...], tuple[float, ...]]]] = {
    "major": {
        0: ((3, 4, 5, 1, 2), (3, 3, 2, 2, 0.5)),
        1: ((4, 6), (4, 1)),
        2: ((5, 3), (2, 1)),
        3: ((4, 0, 1), (3, 2, 1)),
        4: ((0, 5), (4, 1)),
        5: ((1, 3, 4), (2, 2, 1)),
        6: ((0,), (1,)),
    },
    "minor": {
        0: ((3, 4, 5, 1, 2, 6), (3, 3, 2, 1, 1, 1)),
        1: ((4,), (1,)),
        2: ((5, 3), (2, 1)),
        3: ((4, 0, 1), (3, 2, 1)),
        4: ((0, 5), (4, 1)),
        5: ((1, 3, 4), (2, 2, 1)),
        6: ((2,), (1,)),
    },
}
PREDOMINANTS = (1, 3)  # ii and IV lead into a cadence's V
# Melody rhythm cells in quarters: one beat, or two beats starting on a strong beat; simple and compound meters.
SIMPLE_BEAT_CELLS: dict[str, tuple[tuple[Fraction, ...], ...]] = {
    "plain": ((Fraction(1),),),
    "eighths": ((Fraction(1, 2), Fraction(1, 2)),),
    "sixteenths": (
        (Fraction(1, 4),) * 4,
        (Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)),
        (Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)),
    ),
    "dotted": ((Fraction(3, 4), Fraction(1, 4)),),
    "triplet": ((Fraction(1, 3),) * 3,),
}
SIMPLE_PAIR_CELLS: dict[str, tuple[Fraction, ...]] = {
    "long": (Fraction(2),),
    "dotted": (Fraction(3, 2), Fraction(1, 2)),
    "syncopated": (Fraction(1, 2), Fraction(1), Fraction(1, 2)),
}
COMPOUND_BEAT_CELLS: dict[str, tuple[tuple[Fraction, ...], ...]] = {
    "plain": ((Fraction(3, 2),),),
    "eighths": ((Fraction(1), Fraction(1, 2)), (Fraction(1, 2),) * 3),
    "sixteenths": ((Fraction(1, 4), Fraction(1, 4), Fraction(1, 2), Fraction(1, 2)),),
    "dotted": ((Fraction(3, 4), Fraction(1, 4), Fraction(1, 2)),),
}
COMPOUND_PAIR_CELLS: dict[str, tuple[Fraction, ...]] = {
    "long": (Fraction(3),),
    "dotted": (Fraction(2), Fraction(1)),
    "syncopated": (Fraction(1, 2), Fraction(1), Fraction(1), Fraction(1, 2)),
}
# Accompaniment textures by meter; "waltz" and "oompah" play their own bass on the strong beats.
ACCOMPANIMENTS: dict[Meter, tuple[str, ...]] = {
    Meter(4, 4): ("held", "beats", "arpeggio", "alberti", "oompah"),
    Meter(3, 4): ("held", "beats", "arpeggio", "waltz", "waltz"),
    Meter(2, 4): ("held", "beats", "arpeggio", "alberti", "oompah"),
    Meter(6, 8): ("held", "beats", "arpeggio", "broken", "broken"),
}
SELF_BASSED = ("waltz", "oompah")
BASS_STYLES: dict[Meter, tuple[str, ...]] = {
    Meter(4, 4): ("held", "beats", "root_fifth", "walking", "octaves"),
    Meter(3, 4): ("held", "beats", "root_fifth"),
    Meter(2, 4): ("held", "beats", "root_fifth", "walking", "octaves"),
    Meter(6, 8): ("held", "beats", "root_fifth"),
}
# GM programs by role; a solo piece plays every part on one keyboard program.
SOLO_PROGRAMS = (0, 0, 0, 0, 1, 4, 6, 19, 24, 46)
ENSEMBLE_PROGRAMS: dict[str, tuple[int, ...]] = {
    "melody": (0, 11, 24, 40, 56, 65, 68, 71, 73),
    "bass": (0, 32, 33, 42, 43, 58, 70),
    "accompaniment": (0, 4, 6, 19, 24, 25, 46, 48),
    "counter": (0, 41, 42, 60, 71),
}
SOLO_PROBABILITY = 0.5
FAST_QPM = 116  # above this tempo, sixteenth-note figures thin out


@dataclass(frozen=True, slots=True)
class Part:
    name: str  # role: melody, bass, accompaniment, counter; or a voice of a real score
    program: int  # GM program the renderer plays it with
    notes: tuple[ScoreNote, ...]


@dataclass(frozen=True, slots=True)
class HarmonySpan:
    """One chord of a piece's progression: where it holds, in quarters from the start of bar 1, and its tones."""

    start_q: Fraction
    end_q: Fraction
    tones: tuple[int, ...]  # pitch classes, root first


@dataclass(frozen=True, slots=True)
class ComposedPiece:
    key: Key
    meter: Meter
    tempo_qpm: int
    parts: tuple[Part, ...]
    phrase_ends_q: tuple[Fraction, ...] = ()  # where phrases end in cadences, for the performer's ritardando
    harmony: tuple[HarmonySpan, ...] = ()  # the progression the parts were written over; none for a corpus piece

    @property
    def score(self) -> Score:
        return build_score(self.key, self.meter, self.tempo_qpm, (n for p in self.parts for n in p.notes))

    @property
    def end_q(self) -> Fraction:
        """When the last note ends, in quarters from the start of bar 1."""
        return max(quarter_onset(n, self.meter) + n.duration for p in self.parts for n in p.notes)


@dataclass(frozen=True, slots=True)
class _Event:
    onset_q: Fraction
    duration: Fraction
    pitch: int


def _choose(rng: np.random.Generator, options: Sequence, weights: Sequence[float] | None = None):
    p = None if weights is None else np.asarray(weights, dtype=float) / float(np.sum(weights))
    return options[int(rng.choice(len(options), p=p))]


def _strong_step_q(meter: Meter) -> Fraction:
    """Distance between the strong beats a bass marks: half bars in 4/4 and 6/8, whole bars in 3/4, beats in 2/4."""
    if meter.numerator == 4 or (meter.denominator == 8 and meter.numerator == 6):
        return meter.bar_quarters / 2
    return meter.bar_quarters if meter.numerator == 3 else meter.beat_quarters


def _chord_tones(key: Key, degree: int, seventh: bool) -> tuple[int, ...]:
    scale = list(SCALES[key.mode])
    if key.mode == "minor" and degree == 4:
        scale[6] = LEADING_TONE
    size = 4 if seventh else 3
    return tuple((tonic_pc(key) + scale[(degree + 2 * i) % 7]) % 12 for i in range(size))


def _scale_pcs(key: Key, chord: HarmonySpan) -> set[int]:
    """The key's scale, with minor's 7th raised over a chord that holds the leading tone."""
    tonic = tonic_pc(key)
    pcs = {(tonic + s) % 12 for s in SCALES[key.mode]}
    if key.mode == "minor" and (tonic + LEADING_TONE) % 12 in chord.tones:
        pcs = (pcs - {(tonic + 10) % 12}) | {(tonic + LEADING_TONE) % 12}
    return pcs


def _phrase_lengths(rng: np.random.Generator, n_bars: int) -> list[int]:
    lengths, left = [], n_bars
    while left > 0:
        length = min(left, 8 if left >= 8 and rng.random() < 0.6 else 4)
        lengths.append(length)
        left -= length
    return lengths


def _next_degree(rng: np.random.Generator, mode: Mode, degree: int) -> int:
    options, weights = PROGRESSIONS[mode][degree]
    return int(_choose(rng, options, weights))


def _harmony(
    rng: np.random.Generator, key: Key, meter: Meter, n_bars: int
) -> tuple[list[HarmonySpan], list[Fraction]]:
    """Chords bar by bar, phrase by phrase: half cadences close antecedents, authentic ones the rest and the end."""
    bar_q = meter.bar_quarters
    split_p = float(rng.uniform(0.0, 0.5)) if meter in (Meter(4, 4), Meter(6, 8)) else 0.0
    seventh_p = float(rng.uniform(0.0, 0.6))
    chords: list[HarmonySpan] = []
    phrase_ends: list[Fraction] = []
    lengths = _phrase_lengths(rng, n_bars)
    bar, degree = 0, 0
    for k, length in enumerate(lengths):
        authentic = k == len(lengths) - 1 or k % 2 == 1
        plan: list[list[int]] = []
        for i in range(length):
            if i == length - 1:
                plan.append([0 if authentic else 4])
            elif i == length - 2 and authentic:
                plan.append([int(_choose(rng, PREDOMINANTS)), 4] if rng.random() < split_p else [4])
            elif i == 0 and k == 0:
                plan.append([0])
            else:
                first = _next_degree(rng, key.mode, degree)
                plan.append([first, _next_degree(rng, key.mode, first)] if rng.random() < split_p else [first])
            degree = plan[-1][-1]
        for degrees in plan:
            start = bar * bar_q
            step = bar_q / len(degrees)
            for j, d in enumerate(degrees):
                seventh = d == 4 and rng.random() < seventh_p
                chords.append(HarmonySpan(start + j * step, start + (j + 1) * step, _chord_tones(key, d, seventh)))
            bar += 1
        phrase_ends.append(bar * bar_q)
    return chords, phrase_ends


def _chord_at(chords: Sequence[HarmonySpan], t: Fraction) -> HarmonySpan:
    for c in chords:
        if c.start_q <= t < c.end_q:
            return c
    return chords[-1]


def _nearest(
    rng: np.random.Generator, prev: int, pcs: set[int] | Sequence[int], low: int, high: int, leap_p: float
) -> int:
    """A pitch of `pcs` in [low, high], drawn with weight falling off with its distance from `prev`."""
    pitches = np.array([p for p in range(low, high + 1) if p % 12 in set(pcs)])
    scale = 6.0 if rng.random() < leap_p else 2.0
    w = np.exp(-np.abs(pitches - prev) / scale) * np.where(pitches == prev, 0.4, 1.0)
    return int(pitches[rng.choice(len(pitches), p=w / w.sum())])


def _melody_rhythm(
    rng: np.random.Generator, meter: Meter, tempo_qpm: int, n_bars: int, phrase_ends: Sequence[Fraction]
) -> list[tuple[Fraction, Fraction]]:
    """(onset, length) of every melody note; each phrase closes on a long note."""
    compound = meter.beat_quarters == Fraction(3, 2)
    beat_cells = COMPOUND_BEAT_CELLS if compound else SIMPLE_BEAT_CELLS
    pair_cells = COMPOUND_PAIR_CELLS if compound else SIMPLE_PAIR_CELLS
    names = list(beat_cells)
    weights = np.array([float(rng.uniform(0.5, 3.0)) for _ in names])
    for i, name in enumerate(names):
        if name == "triplet":
            weights[i] *= float(rng.random() < 0.3)
        if name == "dotted":
            weights[i] *= float(rng.uniform(0.0, 1.0))
        if name == "sixteenths" and tempo_qpm > FAST_QPM:
            weights[i] *= 0.2
    pair_p = float(rng.uniform(0.0, 0.35))
    pair_names = list(pair_cells)
    pair_weights = [1.0, float(rng.uniform(0.0, 1.5)), float(rng.uniform(0.0, 1.5))]
    beat_q, bar_q = meter.beat_quarters, meter.bar_quarters
    beats = int(bar_q / beat_q)
    ends = set(phrase_ends)
    out: list[tuple[Fraction, Fraction]] = []
    for bar in range(n_bars):
        start = bar * bar_q
        if start + bar_q in ends:
            held_from = 0 if rng.random() < 0.5 or beats < 2 else 1
            for b in range(held_from):
                t = start + b * beat_q
                for d in _choose(rng, beat_cells[_choose(rng, names, weights)]):
                    out.append((t, d))
                    t += d
            out.append((start + held_from * beat_q, bar_q - held_from * beat_q))
            continue
        b = 0
        while b < beats:
            t = start + b * beat_q
            if b % 2 == 0 and b + 2 <= beats and rng.random() < pair_p:
                cell, b = pair_cells[_choose(rng, pair_names, pair_weights)], b + 2
            else:
                cell, b = _choose(rng, beat_cells[_choose(rng, names, weights)]), b + 1
            for d in cell:
                out.append((t, d))
                t += d
    return out


def _melody(
    rng: np.random.Generator,
    key: Key,
    meter: Meter,
    tempo_qpm: int,
    chords: Sequence[HarmonySpan],
    phrase_ends: Sequence[Fraction],
) -> list[_Event]:
    n_bars = int(phrase_ends[-1] / meter.bar_quarters)
    rhythm = _melody_rhythm(rng, meter, tempo_qpm, n_bars, phrase_ends)
    low = int(rng.integers(57, 70))
    high = low + int(rng.integers(14, 22))
    leap_p = float(rng.uniform(0.05, 0.3))
    rest_p = float(rng.uniform(0.0, 0.15))
    tie_p = float(rng.uniform(0.0, 0.3))
    beat_q, bar_q = meter.beat_quarters, meter.bar_quarters
    cadences = {e: k == len(phrase_ends) - 1 or k % 2 == 1 for k, e in enumerate(phrase_ends)}  # end -> authentic
    tonic = tonic_pc(key)
    events: list[_Event] = []
    prev = (low + high) // 2
    for onset, length in rhythm:
        chord = _chord_at(chords, onset)
        end = onset + length
        if end in cadences:
            pcs = {tonic} if cadences[end] else set(chord.tones)
        elif (onset % bar_q) % beat_q == 0 or rng.random() < 0.3:
            pcs = set(chord.tones)
        else:
            if rng.random() < rest_p:
                continue
            pcs = _scale_pcs(key, chord)
        prev = _nearest(rng, prev, pcs, low, high, leap_p)
        events.append(_Event(onset, length, prev))
    # A tie carries the last note of a bar over the bar line in place of the next bar's first note.
    tied: list[_Event] = []
    for e in events:
        last = tied[-1] if tied else None
        if (
            last is not None
            and e.onset_q % bar_q == 0
            and last.onset_q + last.duration == e.onset_q
            and e.onset_q not in cadences
            and e.onset_q + e.duration not in cadences
            and rng.random() < tie_p
        ):
            tied[-1] = replace(last, duration=last.duration + e.duration)
        else:
            tied.append(e)
    return tied


def _bass_line(
    rng: np.random.Generator, key: Key, meter: Meter, chords: Sequence[HarmonySpan], style: str, low: int
) -> list[_Event]:
    step = Fraction(1, 2) if style == "octaves" else Fraction(1) if style == "walking" else _strong_step_q(meter)
    high = low + 16
    events: list[_Event] = []
    prev = low + 7
    for ci, chord in enumerate(chords):
        nxt = chords[ci + 1] if ci + 1 < len(chords) else chord
        positions = [chord.start_q] if style == "held" else []
        if style != "held":
            t = chord.start_q
            while t < chord.end_q:
                positions.append(t)
                t += step
        root = _nearest(rng, prev, {chord.tones[0]}, low, high, 0.0)
        for i, t in enumerate(positions):
            end = positions[i + 1] if i + 1 < len(positions) else chord.end_q
            if i == 0 or style in ("held", "beats"):
                pitch = root
            elif style == "root_fifth":
                pitch = _nearest(rng, root, {chord.tones[2]}, low, high, 0.0) if i % 2 else root
            elif style == "octaves":
                pitch = root + 12 if i % 2 and root + 12 <= MIDI_MAX else root
            elif i == len(positions) - 1:  # walking: approach the next root by step
                target = _nearest(rng, root, {nxt.tones[0]}, low, high, 0.0)
                pitch = _nearest(rng, target, _scale_pcs(key, chord) - {target % 12}, low, high, 0.0)
            else:
                pitch = _nearest(rng, prev, set(chord.tones) | _scale_pcs(key, chord), low, high, 0.0)
            events.append(_Event(t, end - t, pitch))
            prev = pitch
    return events


def _voicing(chord: HarmonySpan, low: int, size: int, center: int) -> list[int]:
    """`size` chord tones stacked upward from the chord tone at or above `low` that keeps the voicing near `center`."""
    best: list[int] = []
    for start in range(low, low + 12):
        if start % 12 not in chord.tones:
            continue
        stack = [p for p in range(start, start + 36) if p % 12 in chord.tones][:size]
        if not best or abs(np.mean(stack) - center) < abs(np.mean(best) - center):
            best = stack
    return [min(p, MIDI_MAX) for p in best]


def _accompaniment(
    rng: np.random.Generator, meter: Meter, tempo_qpm: int, chords: Sequence[HarmonySpan], texture: str, low: int
) -> list[_Event]:
    beat_q, bar_q = meter.beat_quarters, meter.bar_quarters
    size = 3 if texture in ("alberti", "broken") else int(rng.integers(3, 5))
    sixteenths = meter.denominator == 4 and tempo_qpm <= FAST_QPM and rng.random() < 0.4
    figure_q = Fraction(1, 4) if sixteenths else Fraction(1, 2)
    arpeggio = _choose(rng, ["up", "updown"])
    bass_low = max(MIDI_MIN, low - 15)
    center = low + 6
    events: list[_Event] = []
    for chord in chords:
        voicing = _voicing(chord, low, size, center)
        center = int(np.mean(voicing))
        if texture == "held":
            events += [_Event(chord.start_q, chord.end_q - chord.start_q, p) for p in voicing]
        elif texture == "beats":
            t = chord.start_q
            while t < chord.end_q:
                events += [_Event(t, beat_q, p) for p in voicing]
                t += beat_q
        elif texture in ("arpeggio", "alberti", "broken"):
            if texture == "alberti":
                cycle = [voicing[0], voicing[2], voicing[1], voicing[2]]
            elif texture == "broken":
                cycle = [voicing[0], voicing[1], voicing[2], voicing[1], voicing[2], voicing[1]]
            else:
                tones = voicing + [p + 12 for p in voicing if p + 12 <= MIDI_MAX]
                cycle = tones if arpeggio == "up" else tones + tones[-2:0:-1]
            t, i = chord.start_q, 0
            while t < chord.end_q:
                events.append(_Event(t, figure_q, cycle[i % len(cycle)]))
                t, i = t + figure_q, i + 1
        else:  # waltz, oompah: bass on the strong beats, the chord on the others
            root = [p for p in range(bass_low, bass_low + 12) if p % 12 == chord.tones[0]][0]
            t = chord.start_q
            while t < chord.end_q:
                on_strong = (t % bar_q) % (bar_q if texture == "waltz" else 2 * beat_q) == 0
                if on_strong:
                    events.append(_Event(t, beat_q, root))
                else:
                    events += [_Event(t, beat_q, p) for p in voicing]
                t += beat_q
    return events


def _counter(rng: np.random.Generator, chords: Sequence[HarmonySpan], low: int) -> list[_Event]:
    events: list[_Event] = []
    prev = low + 7
    for chord in chords:
        pcs = {chord.tones[3]} if len(chord.tones) > 3 else {chord.tones[1]}
        halves = rng.random() < 0.4 and (chord.end_q - chord.start_q) >= 2
        bounds = [chord.start_q, chord.end_q]
        if halves:
            bounds.insert(1, chord.start_q + (chord.end_q - chord.start_q) / 2)
        for a, b in pairwise(bounds):
            prev = _nearest(rng, prev, pcs if a == chord.start_q else set(chord.tones), low, low + 14, 0.0)
            events.append(_Event(a, b - a, prev))
    return events


def resolve_part_collisions(parts: Sequence[Part], meter: Meter) -> tuple[Part, ...]:
    """Parts where no two notes of one pitch sound at once: a note that repeats an earlier part's pitch at the same
    onset is dropped, and every note is cut at the next onset of its pitch in any part."""
    seen: set[tuple[Fraction, int]] = set()
    kept: list[list[ScoreNote]] = []
    for part in parts:
        notes = []
        for n in part.notes:
            key = (quarter_onset(n, meter), n.pitch)
            if key not in seen:
                seen.add(key)
                notes.append(n)
        kept.append(notes)
    onsets: dict[int, list[Fraction]] = {}
    for notes in kept:
        for n in notes:
            onsets.setdefault(n.pitch, []).append(quarter_onset(n, meter))
    for times in onsets.values():
        times.sort()
    out = []
    for part, notes in zip(parts, kept, strict=True):
        trimmed = []
        for n in notes:
            onset = quarter_onset(n, meter)
            times = onsets[n.pitch]
            i = bisect_right(times, onset)
            trimmed.append(replace(n, duration=min(n.duration, times[i] - onset)) if i < len(times) else n)
        out.append(replace(part, notes=tuple(sorted(trimmed))))
    return tuple(out)


def _programs(rng: np.random.Generator, roles: Sequence[str]) -> dict[str, int]:
    if rng.random() < SOLO_PROBABILITY:
        program = int(_choose(rng, SOLO_PROGRAMS))
        return dict.fromkeys(roles, program)
    return {role: int(_choose(rng, ENSEMBLE_PROGRAMS[role])) for role in roles}


def _to_notes(events: Sequence[_Event], key: Key, meter: Meter, end_q: Fraction) -> tuple[ScoreNote, ...]:
    notes = []
    for e in events:
        if e.onset_q >= end_q or not MIDI_MIN <= e.pitch <= MIDI_MAX:
            continue
        notes.append(place_note(e.onset_q, min(e.duration, end_q - e.onset_q), e.pitch, key, meter))
    return tuple(sorted(set(notes)))


def compose_piece(piece_id: str, n_bars: int) -> ComposedPiece:
    """A piece of `n_bars` bars, deterministic in `piece_id`; its score is exactly what its parts play."""
    if n_bars < 1:
        raise ValueError(f"a piece needs at least one bar, not {n_bars}")
    rng = build_rng("sheet-compose", piece_id)
    fifths = np.arange(-MAX_KEY_FIFTHS, MAX_KEY_FIFTHS + 1)
    key = key_from_fifths(
        int(_choose(rng, fifths, np.exp(-np.abs(fifths) / 3.0))),
        _choose(rng, list(MODE_WEIGHTS), list(MODE_WEIGHTS.values())),
    )
    meters = list(METERS)
    meter = _choose(rng, meters, [METERS[m][0] for m in meters])
    lo, hi = METERS[meter][1]
    tempo = int(rng.integers(lo, hi + 1))
    chords, phrase_ends = _harmony(rng, key, meter, n_bars)
    end_q = phrase_ends[-1]
    events = {"melody": _melody(rng, key, meter, tempo, chords, phrase_ends)}
    texture = _choose(rng, ACCOMPANIMENTS[meter]) if rng.random() < 0.8 else None
    if texture is not None:
        low = int(rng.integers(48, 58))
        events["accompaniment"] = _accompaniment(rng, meter, tempo, chords, texture, low)
    if texture not in SELF_BASSED and rng.random() < 0.75:
        style = _choose(rng, BASS_STYLES[meter])
        events["bass"] = _bass_line(rng, key, meter, chords, style, int(rng.integers(33, 41)))
    if rng.random() < 0.2:
        events["counter"] = _counter(rng, chords, int(rng.integers(55, 62)))
    programs = _programs(rng, list(events))
    parts = [Part(role, programs[role], _to_notes(ev, key, meter, end_q)) for role, ev in events.items()]
    parts = resolve_part_collisions([p for p in parts if p.notes], meter)
    return ComposedPiece(key, meter, tempo, parts, tuple(phrase_ends), tuple(chords))
