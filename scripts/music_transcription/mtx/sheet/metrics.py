"""Grading a written score against the reference score of its passage, and the RL reward built from the grades.

Key: MIREX weighted score on pitch classes (same 1, dominant 0.5, relative 0.3, parallel 0.2), so F# and Gb agree.
Meter: 1 exact; 0.5 for the same beat grouped in a multiple (2/4 vs 4/4, 6/8 vs 12/8); 0.25 for the same bar length
grouped otherwise (3/4 vs 6/8). Tempo: within 4%, or within 4% of double or half (metrical level).
Notes match by MIDI pitch with onsets within ONSET_TOLERANCE_Q quarters, a maximum matching as in mtx.score. The
strict F1 takes positions as written; the aligned F1 is the best over est time scaled by 1, 2 or 1/2 and shifted by
the offsets most same-pitch pairs vote for, so a wrong downbeat, bar count or metrical level costs only the strict
F1. Spelling, duration and position in the bar are graded on the aligned matching. Standard library only.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction

from mtx.score import resolve_maximum_matching, resolve_prf
from mtx.sheet.score import Key, Meter, Score, ScoreNote, decode_score, quarter_onset, tonic_pc

ONSET_TOLERANCE_Q = 1 / 16  # quarters: below the 1/12 gap between a sixteenth and an eighth triplet
DURATION_TOLERANCE_Q = 1 / 16
TEMPO_TOLERANCE = 0.04
ALIGNMENT_SCALES = (1.0, 2.0, 0.5)  # est time x this; 2 undoes a score written at half tempo
ALIGNMENT_OFFSETS_PER_SCALE = 4  # the most-voted shifts tried at each scale
_VOTE_UNITS = 24  # shifts are bucketed to 1/24 quarter when voting
_EPS = 1e-9
# Weights of the reward terms; they sum to 1 so a perfect answer scores 1.
SHEET_REWARD_WEIGHTS = {
    "aligned_f1": 0.35,
    "note_f1": 0.15,
    "key_score": 0.15,
    "meter_score": 0.1,
    "tempo_score": 0.05,
    "duration_score": 0.1,
    "spelling_accuracy": 0.05,
    "bar_position_accuracy": 0.05,
}


@dataclass(frozen=True, slots=True)
class SheetScores:
    key_score: float  # MIREX weighted
    meter_score: float
    tempo_score: float  # 1 within tolerance, 0.5 at double or half, else 0
    note_precision: float  # strict: positions as written
    note_recall: float
    note_f1: float
    aligned_precision: float  # after the best scale and shift
    aligned_recall: float
    aligned_f1: float
    alignment_scale: float
    alignment_offset_q: float  # quarters added to est time after scaling
    spelling_accuracy: float  # share of aligned matches spelled as the reference
    duration_accuracy: float  # share of aligned matches whose scaled duration is the reference's
    duration_score: float  # mean min/max ratio of scaled and reference durations over aligned matches
    bar_position_accuracy: float  # share of aligned matches at the reference's position in the bar
    n_ref: int
    n_est: int
    n_matched: int  # aligned matches
    n_lines: int
    n_bad_lines: int
    parse_ok: bool

    def as_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


def score_key(ref: Key, est: Key) -> float:
    """MIREX key score of `est` against `ref`, on tonic pitch classes."""
    r, e = tonic_pc(ref), tonic_pc(est)
    if ref.mode == est.mode:
        if r == e:
            return 1.0
        return 0.5 if (e - r) % 12 == 7 else 0.0
    if r == e:
        return 0.2
    relative = (r - e) % 12 == 3 if ref.mode == "major" else (e - r) % 12 == 3
    return 0.3 if relative else 0.0


def _beat(meter: Meter) -> tuple[Fraction, int]:
    """(beat length in quarters, beats per bar); 6/8, 9/8, 12/8 count dotted quarters."""
    if meter.denominator == 8 and meter.numerator % 3 == 0 and meter.numerator > 3:
        return Fraction(3, 2), meter.numerator // 3
    return Fraction(4, meter.denominator), meter.numerator


def score_meter(ref: Meter, est: Meter) -> float:
    if ref == est:
        return 1.0
    (rb, rn), (eb, en) = _beat(ref), _beat(est)
    if rb == eb and (rn % en == 0 or en % rn == 0):
        return 0.5
    return 0.25 if ref.bar_quarters == est.bar_quarters else 0.0


def score_tempo(ref_qpm: float, est_qpm: float) -> float:
    ratio = est_qpm / ref_qpm
    if abs(ratio - 1) <= TEMPO_TOLERANCE + _EPS:
        return 1.0
    return 0.5 if any(abs(ratio / m - 1) <= TEMPO_TOLERANCE + _EPS for m in (2.0, 0.5)) else 0.0


def _onsets(score: Score) -> list[float]:
    return [float(quarter_onset(n, score.meter)) for n in score.notes]


def _match(
    ref: Score, est: Score, ref_q: list[float], est_q: list[float], scale: float, offset: float
) -> list[tuple[int, int]]:
    """Maximum matching of ref to est notes of one pitch whose onsets, est mapped by `scale` and `offset`, agree
    within the tolerance; closer onsets are preferred."""
    by_pitch: dict[int, list[int]] = defaultdict(list)
    for j, n in enumerate(est.notes):
        by_pitch[n.pitch].append(j)
    candidates = []
    for i, n in enumerate(ref.notes):
        near = [
            (abs(est_q[j] * scale + offset - ref_q[i]), j)
            for j in by_pitch.get(n.pitch, ())
            if abs(est_q[j] * scale + offset - ref_q[i]) <= ONSET_TOLERANCE_Q + _EPS
        ]
        candidates.append([j for _, j in sorted(near)])
    return resolve_maximum_matching(candidates, len(est.notes))


def _vote_offsets(ref: Score, est: Score, ref_q: list[float], est_q: list[float], scale: float) -> list[float]:
    """The shifts most same-pitch note pairs agree on, at one scale, most voted first."""
    est_by_pitch: dict[int, list[float]] = defaultdict(list)
    for q, n in zip(est_q, est.notes, strict=True):
        est_by_pitch[n.pitch].append(q * scale)
    votes: Counter[int] = Counter()
    for q, n in zip(ref_q, ref.notes, strict=True):
        votes.update(round((q - e) * _VOTE_UNITS) for e in est_by_pitch.get(n.pitch, ()))
    return [k / _VOTE_UNITS for k, _ in votes.most_common(ALIGNMENT_OFFSETS_PER_SCALE)]


def _accuracies(ref: Score, est: Score, pairs: list[tuple[int, int]], scale: float) -> tuple[float, ...]:
    """Spelling, duration (exact share and mean ratio) and bar-position accuracy over matched pairs."""
    if not pairs:
        both_empty = not ref.notes and not est.notes
        return (1.0,) * 4 if both_empty else (0.0,) * 4
    spelled = durations = ratio = placed = 0.0
    for i, j in pairs:
        r, e = ref.notes[i], est.notes[j]
        spelled += r.spelling == e.spelling
        d_est, d_ref = float(e.duration) * scale, float(r.duration)
        durations += abs(d_est - d_ref) <= DURATION_TOLERANCE_Q + _EPS
        ratio += min(d_est, d_ref) / max(d_est, d_ref)
        placed += _same_bar_position(r, e, scale, ref.meter)
    n = len(pairs)
    return spelled / n, durations / n, ratio / n, placed / n


def _same_bar_position(r: ScoreNote, e: ScoreNote, scale: float, meter: Meter) -> bool:
    gap = abs(float(e.pos) * scale - float(r.pos)) % float(meter.bar_quarters)
    return min(gap, float(meter.bar_quarters) - gap) <= ONSET_TOLERANCE_Q + _EPS


def score_scores(ref: Score, est: Score) -> SheetScores:
    """Every grade of a parsed score `est` against `ref`; line counts are left at 0 and parse_ok True."""
    ref_q, est_q = _onsets(ref), _onsets(est)
    n_ref, n_est = len(ref.notes), len(est.notes)
    strict = _match(ref, est, ref_q, est_q, 1.0, 0.0)
    best = (len(strict), 1.0, 0.0, strict)
    for scale in ALIGNMENT_SCALES:
        for offset in _vote_offsets(ref, est, ref_q, est_q, scale):
            pairs = _match(ref, est, ref_q, est_q, scale, offset)
            if len(pairs) > best[0]:
                best = (len(pairs), scale, offset, pairs)
    n_matched, scale, offset, pairs = best
    return SheetScores(
        score_key(ref.key, est.key),
        score_meter(ref.meter, est.meter),
        score_tempo(ref.tempo_qpm, est.tempo_qpm),
        *resolve_prf(len(strict), n_ref, n_est),
        *resolve_prf(n_matched, n_ref, n_est),
        scale,
        offset,
        *_accuracies(ref, est, pairs, scale),
        n_ref,
        n_est,
        n_matched,
        0,
        0,
        True,
    )


def score_sheet(ref: Score, answer_text: str) -> SheetScores:
    """Grade a model's raw answer; an answer that does not parse scores 0 everywhere."""
    parsed = decode_score(answer_text)
    if not parsed.ok:
        return SheetScores(*(0.0,) * 15, len(ref.notes), 0, 0, parsed.n_lines, parsed.n_bad_lines, False)
    return replace(score_scores(ref, parsed.score), n_lines=parsed.n_lines, n_bad_lines=parsed.n_bad_lines)


def sheet_reward(scores: SheetScores) -> float:
    """Scalar RL reward in [0, 1]: the weighted grades, scaled by the share of answer lines that parsed."""
    if not scores.parse_ok:
        return 0.0
    value = sum(w * getattr(scores, k) for k, w in SHEET_REWARD_WEIGHTS.items())
    clean = 1.0 - scores.n_bad_lines / scores.n_lines if scores.n_lines else 1.0
    return value * clean
