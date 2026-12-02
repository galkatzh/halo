"""Procedural music, train split only: random keys, scales, progressions, textures, tempi and articulation.

Each piece is a pure function of its `piece_id`, so any shard regenerates it identically.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from mtx.data.seeding import build_rng
from mtx.data.sources.base import NoteEvent, Piece, SourceBase, Track

PROCEDURAL_LICENSE = "CC0-1.0"
PIECE_DURATION_S = 14.0
SCALES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "pentatonic_major": (0, 2, 4, 7, 9),
    "pentatonic_minor": (0, 3, 5, 7, 10),
    "blues": (0, 3, 5, 6, 7, 10),
    "whole_tone": (0, 2, 4, 6, 8, 10),
    "chromatic": tuple(range(12)),
}
_SCALE_WEIGHTS = (6, 5, 2, 2, 2, 1, 1, 2, 2, 1, 0.5, 0.5)
# Probability that a piece carries each texture; at least one pitched texture is always drawn.
ROLE_PROBS = {"melody": 0.7, "bass": 0.6, "chords": 0.5, "arpeggio": 0.4, "counter": 0.2, "cloud": 0.1, "drums": 0.3}
# GM program ranges each texture draws its program from (renderers that read programs use them).
ROLE_PROGRAMS = {
    "melody": (0, 7, 24, 31, 40, 47, 56, 87),
    "bass": (32, 39),
    "chords": (0, 7, 16, 23, 24, 31, 48, 55, 88, 95),
    "arpeggio": (0, 15, 24, 31, 45, 46),
    "counter": (40, 47, 56, 71),
    "cloud": (0, 15, 88, 103),
}
_MELODY_STEPS = (0, 1, -1, 2, -2, 3, -3, 4, -4, 7, -7)
_MELODY_STEP_PROBS = (0.08, 0.25, 0.25, 0.1, 0.1, 0.04, 0.04, 0.04, 0.04, 0.03, 0.03)
# Pitched onsets per second a piece may hold, drawn per piece; denser pieces are thinned at random.
NOTE_RATE = (1.5, 16.0)
_GM_DRUMS = {"kick": 36, "snare": 38, "closed_hat": 42, "open_hat": 46, "ride": 51, "crash": 49, "tom": 45}


@dataclass(frozen=True, slots=True)
class _Context:
    tonic: int
    scale: tuple[int, ...]
    beat_s: float
    beats_per_bar: int
    progression: tuple[int, ...]  # scale-degree root per bar
    duration_s: float


def _scale_pitches(ctx: _Context, low: int, high: int) -> np.ndarray:
    return np.array([p for p in range(low, high + 1) if (p - ctx.tonic) % 12 in ctx.scale])


def _chord_pitches(ctx: _Context, degree: int, size: int, low: int, high: int) -> list[int]:
    """Stack every other scale step from `degree`, voiced upward from the first root at or above `low`."""
    n = len(ctx.scale)
    classes = [(ctx.tonic + ctx.scale[(degree + 2 * i) % n]) % 12 for i in range(size)]
    root = low + (classes[0] - low) % 12
    out, current = [root], root
    for pc in classes[1:]:
        current = current + 1 + (pc - current - 1) % 12
        out.append(current)
    return [p for p in out if p <= high]


def _program(role: str, rng: np.random.Generator) -> int:
    ranges = ROLE_PROGRAMS[role]
    pairs = list(zip(ranges[::2], ranges[1::2], strict=True))
    lo, hi = pairs[rng.integers(len(pairs))]
    return int(rng.integers(lo, hi + 1))


def _rhythm(rng: np.random.Generator, ctx: _Context, subdivisions: tuple[float, ...], rest_p: float) -> list[float]:
    """Onset times (s): each beat is split into a subdivision drawn per bar; some onsets become rests."""
    onsets, t = [], 0.0
    while t < ctx.duration_s:
        step = ctx.beat_s / subdivisions[rng.integers(len(subdivisions))]
        for _ in range(int(round(ctx.beats_per_bar * ctx.beat_s / step))):
            if rng.random() >= rest_p:
                onsets.append(t)
            t += step
    return [o for o in onsets if o < ctx.duration_s]


def _bar_degree(ctx: _Context, t: float) -> int:
    bar = int(t // (ctx.beat_s * ctx.beats_per_bar))
    return ctx.progression[bar % len(ctx.progression)]


def _melody(rng: np.random.Generator, ctx: _Context, low: int, high: int, slow: bool) -> list[tuple[float, int]]:
    pitches = _scale_pitches(ctx, low, high)
    subs = (1, 2) if slow else (1, 2, 2, 3, 4)
    idx = int(rng.integers(len(pitches)))
    out = []
    for t in _rhythm(rng, ctx, subs, rest_p=float(rng.uniform(0.0, 0.3))):
        step = int(rng.choice(_MELODY_STEPS, p=_MELODY_STEP_PROBS))
        idx = int(np.clip(idx + step, 0, len(pitches) - 1))
        out.append((t, int(pitches[idx])))
    return out


def _bass(rng: np.random.Generator, ctx: _Context, low: int) -> list[tuple[float, int]]:
    style = rng.choice(["root", "root_fifth", "walking", "octaves"])
    out = []
    for i, t in enumerate(_rhythm(rng, ctx, (1, 1, 2), rest_p=0.05)):
        chord = _chord_pitches(ctx, _bar_degree(ctx, t), 3, low, low + 24)
        if style == "root_fifth":
            p = chord[0] if i % 2 == 0 else chord[-1]
        elif style == "walking":
            p = int(rng.choice(chord + [chord[0] + 2, chord[0] + 12]))
        elif style == "octaves":
            p = chord[0] + 12 * (i % 2)
        else:
            p = chord[0]
        out.append((t, p))
    return out


def _chords(rng: np.random.Generator, ctx: _Context, low: int) -> list[tuple[float, int]]:
    size = int(rng.integers(3, 6))
    out = []
    for t in _rhythm(rng, ctx, (0.5, 1, 1, 2), rest_p=0.1):
        out.extend((t, p) for p in _chord_pitches(ctx, _bar_degree(ctx, t), size, low, low + 30))
    return out


def _arpeggio(rng: np.random.Generator, ctx: _Context, low: int) -> list[tuple[float, int]]:
    pattern = rng.choice(["up", "down", "updown", "random"])
    span = int(rng.integers(1, 4))
    out = []
    for i, t in enumerate(_rhythm(rng, ctx, (2, 3, 4), rest_p=0.02)):
        base = _chord_pitches(ctx, _bar_degree(ctx, t), 3, low, low + 12)
        tones = [p + 12 * o for o in range(span) for p in base]
        if pattern == "up":
            p = tones[i % len(tones)]
        elif pattern == "down":
            p = tones[-1 - i % len(tones)]
        elif pattern == "updown":
            cycle = tones + tones[-2:0:-1]
            p = cycle[i % len(cycle)]
        else:
            p = int(rng.choice(tones))
        out.append((t, p))
    return out


def _cloud(rng: np.random.Generator, ctx: _Context) -> list[tuple[float, int]]:
    """Atonal notes anywhere in the piano range, so the extremes and non-scale pitches are covered."""
    n = int(rng.poisson(ctx.duration_s * rng.uniform(1.0, 6.0)))
    lo = int(rng.integers(21, 80))
    hi = int(rng.integers(lo + 12, 109))
    return sorted((float(rng.uniform(0, ctx.duration_s)), int(rng.integers(lo, hi + 1))) for _ in range(n))


def _drums(rng: np.random.Generator, ctx: _Context) -> list[tuple[float, int]]:
    hat = _GM_DRUMS["ride"] if rng.random() < 0.3 else _GM_DRUMS["closed_hat"]
    out = []
    eighth = ctx.beat_s / 2
    for i in range(int(ctx.duration_s / eighth)):
        t, beat = i * eighth, i // 2
        out.append((t, hat))
        if i % 2 == 0 and beat % ctx.beats_per_bar == 0:
            out.append((t, _GM_DRUMS["kick"]))
            if beat % (4 * ctx.beats_per_bar) == 0 and rng.random() < 0.5:
                out.append((t, _GM_DRUMS["crash"]))
        elif i % 2 == 0 and beat % 2 == 1:
            out.append((t, _GM_DRUMS["snare"]))
        elif rng.random() < 0.08:
            out.append((t, int(rng.choice([_GM_DRUMS["kick"], _GM_DRUMS["tom"], _GM_DRUMS["open_hat"]]))))
    return out


def _articulate(
    rng: np.random.Generator, events: list[tuple[float, int]], ctx: _Context, is_drum: bool, program: int
) -> tuple[NoteEvent, ...]:
    """Durations, velocities and timing jitter; a repeated pitch cuts the previous note of that pitch."""
    legato = float(rng.uniform(0.3, 1.05))
    gap = float(np.median(np.diff(sorted({t for t, _ in events})))) if len(events) > 2 else ctx.beat_s
    jitter = float(rng.uniform(0.0, 0.015))
    base_vel = float(rng.uniform(40, 110))
    swell = float(rng.uniform(-30, 30))
    notes: list[NoteEvent] = []
    last_by_pitch: dict[int, int] = {}
    for t, p in sorted(events):
        onset = max(0.0, t + float(rng.normal(0, jitter)))
        dur = 0.08 if is_drum else max(0.05, gap * legato * float(rng.uniform(0.7, 1.3)))
        vel = int(np.clip(base_vel + swell * onset / ctx.duration_s + rng.normal(0, 8), 1, 127))
        prev_idx = last_by_pitch.get(p)
        if prev_idx is not None and notes[prev_idx].offset_s > onset:
            prev = notes[prev_idx]
            notes[prev_idx] = replace(prev, offset_s=max(prev.onset_s + 0.02, onset - 0.005))
        last_by_pitch[p] = len(notes)
        notes.append(NoteEvent(onset, min(onset + dur, ctx.duration_s + 2.0), p, vel, program, is_drum))
    return tuple(notes)


def build_procedural_tracks(piece_id: str, duration_s: float = PIECE_DURATION_S) -> list[Track]:
    """The tracks of procedural piece `piece_id`, deterministic in the id."""
    rng = build_rng("procedural", piece_id)
    scale_names = list(SCALES)
    weights = np.array(_SCALE_WEIGHTS) / sum(_SCALE_WEIGHTS)
    scale = SCALES[scale_names[rng.choice(len(scale_names), p=weights)]]
    ctx = _Context(
        tonic=int(rng.integers(12)),
        scale=scale,
        beat_s=60.0 / float(rng.uniform(50, 200)),
        beats_per_bar=int(rng.choice([3, 4, 4, 4])),
        progression=tuple(int(d) for d in rng.integers(0, len(scale), size=int(rng.choice([2, 4, 4, 8])))),
        duration_s=duration_s,
    )
    roles = [r for r, p in ROLE_PROBS.items() if rng.random() < p]
    if not any(r != "drums" for r in roles):
        roles.append(str(rng.choice(["melody", "chords", "arpeggio"])))
    tracks = []
    for role in roles:
        if role == "melody":
            low = int(rng.integers(52, 84))
            events = _melody(rng, ctx, low, low + int(rng.integers(12, 25)), slow=False)
        elif role == "counter":
            low = int(rng.integers(43, 67))
            events = _melody(rng, ctx, low, low + 15, slow=True)
        elif role == "bass":
            events = _bass(rng, ctx, int(rng.integers(26, 46)))
        elif role == "chords":
            events = _chords(rng, ctx, int(rng.integers(45, 66)))
        elif role == "arpeggio":
            events = _arpeggio(rng, ctx, int(rng.integers(40, 76)))
        elif role == "cloud":
            events = _cloud(rng, ctx)
        else:
            events = _drums(rng, ctx)
        is_drum = role == "drums"
        program = 0 if is_drum else _program(role, rng)
        if events:
            tracks.append(Track(program, is_drum, _articulate(rng, events, ctx, is_drum, program), role))
    return _thin(tracks, float(rng.uniform(*NOTE_RATE)) * duration_s, rng)


def _thin(tracks: list[Track], max_notes: float, rng: np.random.Generator) -> list[Track]:
    """Drop pitched notes at random until about `max_notes` remain; drums are kept."""
    n = sum(len(t.notes) for t in tracks if not t.is_drum)
    if n <= max_notes:
        return tracks
    keep = max_notes / n
    out = []
    for t in tracks:
        notes = t.notes if t.is_drum else tuple(nt for nt in t.notes if rng.random() < keep)
        if notes:
            out.append(replace(t, notes=notes))
    return out


class ProceduralSource(SourceBase):
    """One procedural piece per requested train clip; train only, so they can never collide with an eval split."""

    name = "synth-procedural"
    kind = "synthetic"

    def list_pieces(self) -> list[Piece]:
        if set(self.clips) - {"train"}:
            raise ValueError(f"{self.name} is train-only; the mix asks it for {sorted(self.clips)}")
        return [
            Piece(self.name, f"proc-{i:08d}", "train", PROCEDURAL_LICENSE, duration_s=PIECE_DURATION_S)
            for i in range(self.clips.get("train", 0))
        ]

    def load_tracks(self, piece: Piece) -> list[Track]:
        return build_procedural_tracks(piece.piece_id, piece.duration_s or PIECE_DURATION_S)
