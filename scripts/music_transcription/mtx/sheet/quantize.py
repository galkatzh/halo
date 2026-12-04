"""The classical baseline of sheet transcription: performed notes in seconds to a Score, with no learning.

Beats by dynamic-programming beat tracking (Ellis 2007) on an onset-strength train; the meter from how beats
subdivide (duplets or triplets) and which beat phase carries accents, bass and harmonic change; positions snapped
to sixteenths and eighth triplets; the key by Krumhansl-Schmuckler on duration-weighted pitch classes.
"""

from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction

import numpy as np

from mtx.sheet.score import TEMPO_RANGE, Key, Meter, Mode, Score, ScoreNote, build_score, spell_pitch

PerformedNote = tuple[float, float, int]  # onset_s, offset_s, MIDI pitch

ENVELOPE_RATE = 100  # frames per second of the onset-strength train
ENVELOPE_SMOOTH_S = 0.02
BEAT_RANGE_BPM = (40.0, 240.0)
TEMPO_PRIOR_BPM = 120.0  # the log-normal tactus prior of Ellis 2007, as librosa sets it
TEMPO_PRIOR_OCTAVES = 1.0
BEAT_TIGHTNESS = 100.0  # how hard the tracker holds its period
ACCENT_WINDOW_BEATS = 0.15  # an onset this close to a beat accents it
EIGHTH_TACTUS_MIN_BPM = 150.0  # beats this fast grouped in three may be the eighths of 6/8 (dotted quarter >= 50)
SIX_OVER_THREE = 1.25  # how much more a 6-beat accent pattern must stand out to read 3 + 3 eighths as one bar
SUBDIVISION_WINDOW_BEATS = 0.04  # under half the 1/12 beat between a sixteenth and a triplet eighth
SIMPLE_METERS = {2: Meter(2, 4), 3: Meter(3, 4), 4: Meter(4, 4)}  # beats per bar -> meter, quarter-note beat
COMPOUND_METER = Meter(6, 8)  # two dotted-quarter beats
# Where an onset may sit inside a beat: sixteenths and eighth triplets of a quarter; eighths and sixteenths of a
# dotted quarter.
SIMPLE_GRID = tuple(Fraction(k, 12) for k in (0, 3, 4, 6, 8, 9, 12))
COMPOUND_GRID = tuple(Fraction(k, 6) for k in range(7))
# Written lengths in quarters a note may take, and the share of it a performance typically sounds.
WRITTEN_DURATIONS = tuple(Fraction(x) for x in ("1/4", "1/3", "1/2", "2/3", "3/4", "1", "3/2", "2", "3", "4", "6"))
ARTICULATION = 0.9
# Krumhansl-Kessler probe-tone profiles, tonic first.
KEY_PROFILES: dict[Mode, tuple[float, ...]] = {
    "major": (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
    "minor": (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
}
# The usual name of each tonic pitch class, so a key never needs more than six accidentals or a double one.
TONIC_NAMES: dict[Mode, tuple[str, ...]] = {
    "major": ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"),
    "minor": ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"),
}


def estimate_key(notes: list[PerformedNote]) -> Key:
    """The key whose profile correlates best with the notes' pitch classes, each weighted by its duration."""
    weights = np.zeros(12)
    for onset, offset, pitch in notes:
        weights[pitch % 12] += min(max(offset - onset, 0.05), 2.0)
    if not weights.any():
        return Key("C", "major")
    best = max(
        (float(np.corrcoef(np.roll(KEY_PROFILES[mode], tonic), weights)[0, 1]), tonic, mode)
        for mode in KEY_PROFILES
        for tonic in range(12)
    )
    _, tonic, mode = best
    return Key(TONIC_NAMES[mode][tonic], mode)


def _note_weight(onset: float, offset: float) -> float:
    return 1.0 + math.log1p(max(offset - onset, 0.0) / 0.1)


def build_onset_envelope(notes: list[PerformedNote]) -> np.ndarray:
    """Onset strength at ENVELOPE_RATE: each onset weighted by its log duration, Gaussian-smoothed, unit std."""
    n = int(max(offset for _, offset, _ in notes) * ENVELOPE_RATE) + ENVELOPE_RATE
    env = np.zeros(n)
    for onset, offset, _ in notes:
        env[int(round(onset * ENVELOPE_RATE))] += _note_weight(onset, offset)
    sigma = ENVELOPE_SMOOTH_S * ENVELOPE_RATE
    half = int(4 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    env = np.convolve(env, kernel, mode="same")
    std = env.std()
    return env / std if std > 0 else env


def estimate_beat_period(env: np.ndarray) -> float:
    """The tactus period in frames: the autocorrelation peak weighted by a log-normal tempo prior."""
    lo = int(ENVELOPE_RATE * 60 / BEAT_RANGE_BPM[1])
    hi = min(int(ENVELOPE_RATE * 60 / BEAT_RANGE_BPM[0]), len(env) - 1)
    centered = env - env.mean()
    lags = np.arange(lo, hi + 1)
    ac = np.array([np.dot(centered[:-lag], centered[lag:]) / (len(env) - lag) for lag in lags])
    prior_lag = ENVELOPE_RATE * 60 / TEMPO_PRIOR_BPM
    prior = np.exp(-0.5 * (np.log2(lags / prior_lag) / TEMPO_PRIOR_OCTAVES) ** 2)
    return float(lags[int(np.argmax(ac * prior))])


def track_beats(env: np.ndarray, period: float) -> np.ndarray:
    """Beat times in seconds by Ellis' dynamic programming: onset strength plus a log-period transition cost.

    librosa's beat_track runs the same algorithm; on our synthetic passages and GuitarSet this one, which keeps
    every beat to the passage's ends, scores higher end to end."""
    n = len(env)
    score = env.copy()
    back = np.full(n, -1)
    for t in range(n):
        lo, hi = t - int(round(2 * period)), t - int(round(period / 2))
        if hi <= 0:
            continue
        prev = np.arange(max(lo, 0), hi)
        cost = -BEAT_TIGHTNESS * np.log((t - prev) / period) ** 2
        best = int(np.argmax(score[prev] + cost))
        score[t] = env[t] + score[prev[best]] + cost[best]
        back[t] = prev[best]
    tail = np.arange(max(0, n - int(round(period))), n)
    t = int(tail[np.argmax(score[tail])])
    beats = [t]
    while back[t] >= 0:
        t = int(back[t])
        beats.append(t)
    return np.array(beats[::-1], dtype=float) / ENVELOPE_RATE


def resolve_beat_positions(times: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Times in beats (beat i at position i), linear between beats and extrapolated past both ends."""
    if len(beats) < 2:
        raise ValueError(f"need at least two beats to place notes, got {len(beats)}")
    pos = np.interp(times, beats, np.arange(len(beats), dtype=float))
    first, last = beats[1] - beats[0], beats[-1] - beats[-2]
    pos = np.where(times < beats[0], (times - beats[0]) / first, pos)
    return np.where(times > beats[-1], len(beats) - 1 + (times - beats[-1]) / last, pos)


def _normalized(values: dict[int, float]) -> dict[int, float]:
    mean = float(np.mean(list(values.values()))) if values else 0.0
    return {k: v / mean for k, v in values.items()} if mean > 0 else {}


def _beat_accents(notes: list[PerformedNote], offsets: np.ndarray, positions: np.ndarray) -> dict[int, float]:
    """Per beat index, three cues of a strong beat, each scaled to mean 1 and summed: the longest note starting on
    it, a new bass note starting on it, and how much the sounding pitch classes changed since the previous beat."""
    longest: dict[int, float] = defaultdict(float)
    lowest: dict[int, int] = {}
    sounding: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(12))
    for (onset, offset, pitch), end, x in zip(notes, offsets, positions, strict=True):
        k = int(round(x))
        if abs(x - k) <= ACCENT_WINDOW_BEATS:
            longest[k] = max(longest[k], offset - onset)
            lowest[k] = min(lowest.get(k, pitch), pitch)
        first = int(math.floor(x + ACCENT_WINDOW_BEATS))
        for beat in range(first, max(first + 1, int(math.ceil(end - ACCENT_WINDOW_BEATS)))):
            sounding[beat][pitch % 12] += 1.0
    bass = {}
    previous = None
    for k in sorted(lowest):
        bass[k] = 1.0 if lowest[k] != previous else 0.0
        previous = lowest[k]
    change = {}
    for k, now in sounding.items():
        before = sounding.get(k - 1)
        if before is not None and now.any() and before.any():
            change[k] = float(np.abs(now / now.sum() - before / before.sum()).sum())
    accents: dict[int, float] = defaultdict(float)
    for cue in (longest, bass, change):
        for k, v in _normalized(cue).items():
            accents[k] += v
    return dict(accents)


def _count_near(frac: np.ndarray, target: float) -> int:
    return int(np.sum(np.abs(frac - target) <= SUBDIVISION_WINDOW_BEATS))


def _best_phase(accents: dict[int, float], grouping: int) -> tuple[float, int]:
    """(contrast, phase): how far the mean accent of beats at `phase` mod `grouping` rises above the mean."""
    mean = float(np.mean(list(accents.values())))
    best = (-math.inf, 0)
    for phase in range(grouping):
        values = [v for k, v in accents.items() if k % grouping == phase]
        if values:
            best = max(best, (float(np.mean(values)) - mean, phase))
    return best


def _splits_in_halves(notes: list[PerformedNote], offsets: np.ndarray, positions: np.ndarray, phase: int) -> bool:
    """Whether bars of three beats from beat `phase` fall in two halves (6/8) rather than three beats (3/4): the
    accent cues at the bar's middle eighth outweigh those at its second and third beats."""
    accents = _beat_accents(notes, 2 * offsets, 2 * positions)
    middle = [v for k, v in accents.items() if (k - 2 * phase) % 6 == 3]
    beats = [v for k, v in accents.items() if (k - 2 * phase) % 6 in (2, 4)]
    return bool(middle) and float(np.mean(middle)) > (float(np.mean(beats)) if beats else 0.0)


def estimate_meter(notes: list[PerformedNote], beats: np.ndarray) -> tuple[Meter, np.ndarray, int]:
    """(meter, its beats, index of a beat that starts a bar). Compound when onsets split beats in three more than in
    two; else the grouping and phase whose beats stand out most in length, bass and harmonic change. A grouping in
    three is 6/8 counted in eighths when fast beats repeat more strongly every six, or 6/8 counted in quarters when
    its bars split in halves; either way its beats become dotted quarters."""
    positions = resolve_beat_positions(np.array([n[0] for n in notes]), beats)
    offsets = resolve_beat_positions(np.array([n[1] for n in notes]), beats)
    frac = positions - np.floor(positions)
    triplets = _count_near(frac, 1 / 3) + _count_near(frac, 2 / 3)
    duplets = _count_near(frac, 1 / 4) + _count_near(frac, 1 / 2) + _count_near(frac, 3 / 4)
    compound = triplets > duplets and triplets >= 0.1 * len(notes)
    accents = _beat_accents(notes, offsets, positions)
    if not accents:
        return (COMPOUND_METER if compound else SIMPLE_METERS[4]), beats, 0
    if compound:
        return COMPOUND_METER, beats, _best_phase(accents, 2)[1]
    # Groupings tried longest first, so 4/4 wins a tie with 2/4: a strong-weak pair every two beats fits both.
    g = max(sorted(SIMPLE_METERS, reverse=True), key=lambda g: _best_phase(accents, g)[0])
    phase = _best_phase(accents, g)[1]
    if g != 3:
        return SIMPLE_METERS[g], beats, phase
    beat_bpm = 60.0 / float(np.median(np.diff(beats)))
    if beat_bpm >= EIGHTH_TACTUS_MIN_BPM:
        contrast6, phase6 = _best_phase(accents, 6)
        if contrast6 > _best_phase(accents, 3)[0] * SIX_OVER_THREE:
            start = phase6 % 3
            return COMPOUND_METER, beats[start::3], (phase6 - start) // 3
    if _splits_in_halves(notes, offsets, positions, phase):
        # Each dotted-quarter beat spans one and a half tracked beats: interpolate them from the downbeat on.
        ticks = np.arange(phase, len(beats) - 1, 1.5)
        return COMPOUND_METER, np.interp(ticks, np.arange(len(beats)), beats), 0
    return SIMPLE_METERS[g], beats, phase


def _beat_quarters(meter: Meter) -> Fraction:
    return Fraction(3, 2) if meter == COMPOUND_METER else Fraction(4, meter.denominator)


def _resolve_duration(performed_q: float) -> Fraction:
    """The written length nearest, on a log scale, to a performed length lengthened by the usual articulation."""
    target = max(performed_q, 1e-3) / ARTICULATION
    return min(WRITTEN_DURATIONS, key=lambda d: abs(math.log(target / float(d))))


def _snap(x: float, grid: tuple[Fraction, ...]) -> Fraction:
    whole = math.floor(x)
    return whole + min(grid, key=lambda g: abs(x - whole - float(g)))


def quantize_to_beats(
    notes: list[PerformedNote], beats: np.ndarray, meter: Meter, downbeat: int, key: Key, tempo_qpm: int
) -> Score:
    """The score of `notes` given their beats: onsets and offsets snapped to the meter's grid, bars counted from the
    beat index `downbeat`, bar 1 being the bar of the first note, pitches spelled in `key`."""
    if not notes:
        return build_score(key, meter, tempo_qpm, ())
    beat_q = _beat_quarters(meter)
    per_bar = int(meter.bar_quarters / beat_q)
    grid = COMPOUND_GRID if meter == COMPOUND_METER else SIMPLE_GRID
    onsets = resolve_beat_positions(np.array([n[0] for n in notes]), beats)
    offsets = resolve_beat_positions(np.array([n[1] for n in notes]), beats)
    starts = [_snap(float(on), grid) - downbeat for on in onsets]
    next_same_pitch: dict[int, Fraction] = {}
    out = []
    first_bar = min(starts) // per_bar
    for i in sorted(range(len(notes)), key=lambda i: starts[i], reverse=True):
        start, pitch = starts[i], notes[i][2]
        duration = _resolve_duration(float(offsets[i] - onsets[i]) * float(beat_q))
        if pitch in next_same_pitch and next_same_pitch[pitch] > start:
            duration = min(duration, (next_same_pitch[pitch] - start) * beat_q)
        next_same_pitch[pitch] = start
        bar = start // per_bar
        pos = (start - bar * per_bar) * beat_q
        out.append(ScoreNote(int(bar - first_bar) + 1, pos, pitch, spell_pitch(pitch, key), duration))
    return build_score(key, meter, tempo_qpm, out)


def build_quantized_score(notes: list[PerformedNote]) -> Score:
    """The baseline's score of performed notes: tracked beats, estimated meter, tempo and key, snapped notes.

    Raises ValueError when the tracker finds fewer than two beats in the notes.
    """
    notes = sorted(notes)
    if not notes:
        raise ValueError("no notes to transcribe: the baseline needs at least two beats of music")
    env = build_onset_envelope(notes)
    meter, beats, downbeat = estimate_meter(notes, track_beats(env, estimate_beat_period(env)))
    beat_bpm = 60.0 / float(np.median(np.diff(beats)))
    tempo = int(np.clip(round(beat_bpm * float(_beat_quarters(meter))), *TEMPO_RANGE))
    return quantize_to_beats(notes, beats, meter, downbeat, estimate_key(notes), tempo)
