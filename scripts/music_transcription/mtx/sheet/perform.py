"""A human-like performance of a composed piece: tempo curve, timing jitter, chord spread, articulation, pedal, dynamics.

Track i plays part i, and its note j performs the part's note j, so every performed note traces back to its label.
The stated tempo is the median of the performed tempo curve.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise

import numpy as np

from mtx.data.sources.base import NoteEvent, Track
from mtx.sheet.compose import ComposedPiece
from mtx.sheet.score import Meter, ScoreNote, quarter_onset

MAX_ONSET_JITTER_S = 0.03  # a chord's timing error is clipped to this
MAX_CHORD_SPREAD_S = 0.03  # the last note of a chord starts at most this long after its first
MIN_NOTE_S = 0.04
REPEAT_GAP_S = 0.005  # a note ends at least this long before its pitch sounds again
KEYBOARD_PROGRAMS = range(8)  # GM pianos, the parts a sustain pedal lengthens
# Fraction of the written length a note sounds, by articulation, and how often a part draws each.
ARTICULATIONS = {"legato": ((0.92, 1.0), 0.35), "normal": ((0.75, 0.9), 0.45), "staccato": ((0.35, 0.6), 0.2)}


@dataclass(frozen=True, slots=True)
class Performance:
    tracks: list[Track]  # one per part, seconds from 0, no drums
    quarter_times_s: tuple[float, ...]  # performed time of quarter i (i = 0 .. total quarters), linear in between


def resolve_time_s(quarter_times_s: tuple[float, ...], q: Fraction | float) -> float:
    """The performed time of position `q` (quarters from the start of bar 1); past the end the last quarter's
    duration continues."""
    last = len(quarter_times_s) - 1
    i = min(max(int(math.floor(q)), 0), last - 1)
    return quarter_times_s[i] + (float(q) - i) * (quarter_times_s[i + 1] - quarter_times_s[i])


def resolve_quarter_at(quarter_times_s: tuple[float, ...], t_s: float) -> float:
    """The score position, in quarter notes, performed at `t_s`; linear between the performed quarters and
    extrapolated at the first or last quarter's pace outside them."""
    i = min(max(bisect.bisect_right(quarter_times_s, t_s) - 1, 0), len(quarter_times_s) - 2)
    t0, t1 = quarter_times_s[i], quarter_times_s[i + 1]
    return i + (t_s - t0) / (t1 - t0)


def _smooth_noise(rng: np.random.Generator, n: int, width: int) -> np.ndarray:
    """Zero-mean noise of unit standard deviation that varies over about `width` samples."""
    kernel = np.exp(-0.5 * (np.arange(-3 * width, 3 * width + 1) / width) ** 2)
    smooth = np.convolve(rng.normal(size=n + len(kernel) - 1), kernel, mode="valid")
    return (smooth - smooth.mean()) / max(float(smooth.std()), 1e-9)


def _quarter_times(piece: ComposedPiece, rng: np.random.Generator) -> tuple[float, ...]:
    n = max(1, math.ceil(piece.end_q))
    x = np.arange(n) + 0.5
    speed = 1.0 + float(rng.uniform(0.0, 0.03)) * _smooth_noise(rng, n, 6)
    ends = [float(e) for e in piece.phrase_ends_q] or [float(n)]
    starts = [0.0, *ends[:-1]]
    for k, (a, b) in enumerate(zip(starts, ends, strict=True)):
        inside = (x >= a) & (x < b)
        speed[inside] *= 1.0 + float(rng.uniform(-0.03, 0.03)) * np.sin(np.pi * (x[inside] - a) / (b - a))
        final = k == len(ends) - 1
        depth = float(rng.uniform(0.05, 0.2) if final else rng.uniform(0.0, 0.08))
        span = float(rng.uniform(1.0, 3.0))
        slowing = (x > b - span) & (x < b)
        speed[slowing] /= 1.0 + depth * (x[slowing] - (b - span)) / span
    speed /= np.median(speed)
    seconds = 60.0 / (piece.tempo_qpm * speed)
    return tuple(float(t) for t in np.concatenate([[0.0], np.cumsum(seconds)]))


def _pedal_changes(meter: Meter, end_q: Fraction) -> list[Fraction]:
    """Where a pedalling pianist lifts: every bar line, and mid-bar in 4/4."""
    step = meter.bar_quarters / 2 if meter.numerator == 4 else meter.bar_quarters
    return [step * (i + 1) for i in range(math.ceil(end_q / step))]


def _velocity(note: ScoreNote, meter: Meter, base: float, accent: float, arch: float, phrase_x: float) -> float:
    metric = accent if note.pos == 0 else accent / 2 if note.pos % meter.beat_quarters == 0 else -2.0
    return base + metric + arch * math.sin(math.pi * phrase_x)


def _perform_part(
    piece: ComposedPiece,
    part_index: int,
    times: tuple[float, ...],
    rng: np.random.Generator,
    style: dict[str, float],
) -> list[NoteEvent]:
    part = piece.parts[part_index]
    meter = piece.meter
    articulation = str(rng.choice(list(ARTICULATIONS), p=[w for _, w in ARTICULATIONS.values()]))
    ratio_lo, ratio_hi = ARTICULATIONS[articulation][0]
    pedal = part.program in KEYBOARD_PROGRAMS and style["pedal"] > 0
    changes = _pedal_changes(meter, piece.end_q) if pedal else []
    base = float(rng.uniform(70, 100) if part_index == 0 else rng.uniform(45, 80))
    ends = list(piece.phrase_ends_q) or [piece.end_q]
    chords: dict[Fraction, list[int]] = {}
    for j, n in enumerate(part.notes):
        chords.setdefault(quarter_onset(n, meter), []).append(j)
    shifts = [0.0] * len(part.notes)
    for members in chords.values():
        jitter = float(np.clip(rng.normal(0.0, style["jitter_s"]), -MAX_ONSET_JITTER_S, MAX_ONSET_JITTER_S))
        by_pitch = sorted(members, key=lambda j: part.notes[j].pitch)
        for rank, j in enumerate(by_pitch):
            if style["rolled"] > 0:
                spread = style["spread_s"] * rank / max(1, len(by_pitch) - 1)
            else:
                spread = float(rng.uniform(0.0, style["spread_s"]))
            shifts[j] = jitter + spread
    events = []
    for j, n in enumerate(part.notes):
        onset_q = quarter_onset(n, meter)
        onset = max(0.0, resolve_time_s(times, onset_q) + shifts[j])
        sounding = n.duration * Fraction(float(rng.uniform(ratio_lo, ratio_hi))).limit_denominator(1000)
        offset = resolve_time_s(times, onset_q + sounding) + shifts[j]
        if pedal:
            lift = next((c for c in changes if c > onset_q), None)
            if lift is not None:
                offset = max(offset, resolve_time_s(times, lift))
        offset = max(offset, onset + MIN_NOTE_S)
        phrase_end = next((e for e in ends if e > onset_q), ends[-1])
        phrase_start = max([e for e in ends if e <= onset_q], default=Fraction(0))
        phrase_x = float((onset_q - phrase_start) / max(phrase_end - phrase_start, Fraction(1)))
        vel = _velocity(n, meter, base, style["accent"], style["arch"], phrase_x) + float(rng.normal(0.0, 4.0))
        events.append(NoteEvent(onset, offset, n.pitch, int(np.clip(round(vel), 1, 127)), part.program, False))
    return events


def _separate_repeats(tracks: list[list[NoteEvent]]) -> list[list[NoteEvent]]:
    """End every note before the next onset of its pitch in any track, keeping each track's note order."""
    by_pitch: dict[int, list[tuple[float, int, int]]] = {}
    for t, notes in enumerate(tracks):
        for j, n in enumerate(notes):
            by_pitch.setdefault(n.pitch, []).append((n.onset_s, t, j))
    out = [list(notes) for notes in tracks]
    for entries in by_pitch.values():
        entries.sort()
        for (_, t, j), (next_onset, _, _) in pairwise(entries):
            n = out[t][j]
            if n.offset_s > next_onset - REPEAT_GAP_S:
                out[t][j] = replace(n, offset_s=max(n.onset_s + 0.02, next_onset - REPEAT_GAP_S))
    return out


def perform_piece(piece: ComposedPiece, rng: np.random.Generator) -> Performance:
    """A performance of every part of `piece`; random choices come from `rng` alone."""
    times = _quarter_times(piece, rng)
    style = {
        "jitter_s": float(rng.uniform(0.003, 0.015)),
        "spread_s": float(rng.uniform(0.0, MAX_CHORD_SPREAD_S)),
        "rolled": float(rng.random() < 0.5),
        "pedal": float(rng.random() < 0.4),
        "accent": float(rng.uniform(4.0, 14.0)),
        "arch": float(rng.uniform(0.0, 15.0)),
    }
    performed = [_perform_part(piece, i, times, rng, style) for i in range(len(piece.parts))]
    performed = _separate_repeats(performed)
    tracks = [
        Track(part.program, False, tuple(notes), part.name) for part, notes in zip(piece.parts, performed, strict=True)
    ]
    return Performance(tracks, times)
