"""Transcription metrics and the RL reward: one scorer for eval, rejection sampling and training.

Note metrics follow mir_eval.transcription (onset within 50 ms, same pitch, offset within max(50 ms, 20% of the
reference duration), maximum bipartite matching), re-implemented on the standard library so it runs in the Halo
image; scripts/music_transcription/tests/test_fmt_score.py checks it against mir_eval.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, replace

from mtx.fmt import FPS, Note, decode_notes

ONSET_TOLERANCE_S = 0.05
OFFSET_RATIO = 0.2
OFFSET_MIN_TOLERANCE_S = 0.05
# Weights of the reward terms; they sum to 1 so a perfect answer scores 1.
REWARD_WEIGHTS = {"note_f1": 0.6, "note_offset_f1": 0.2, "frame_f1": 0.2}
# mir_eval rounds time differences to this many decimals before comparing them with a tolerance.
_TIME_DECIMALS = 4


@dataclass(frozen=True, slots=True)
class Scores:
    note_precision: float
    note_recall: float
    note_f1: float
    note_offset_precision: float
    note_offset_recall: float
    note_offset_f1: float
    frame_precision: float
    frame_recall: float
    frame_f1: float
    n_ref: int
    n_est: int
    n_lines: int
    n_bad_lines: int
    parse_ok: bool

    def as_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


def count_matched_notes(ref: list[Note], est: list[Note], *, with_offset: bool, fps: int = FPS) -> int:
    """Size of the maximum matching between reference and estimated notes under mir_eval's rules."""
    return len(resolve_note_matches(ref, est, with_offset=with_offset, fps=fps))


def resolve_note_matches(
    ref: list[Note], est: list[Note], *, with_offset: bool, fps: int = FPS
) -> list[tuple[int, int]]:
    """The maximum matching between reference and estimated notes under mir_eval's rules, as `(ref index, est index)`
    pairs sorted by reference index."""
    candidates: list[list[int]] = []
    for r in ref:
        r_dur = (r.offset - r.onset) / fps
        off_tol = max(OFFSET_MIN_TOLERANCE_S, OFFSET_RATIO * r_dur)
        row = []
        for j, e in enumerate(est):
            if e.pitch != r.pitch:
                continue
            if round(abs(e.onset - r.onset) / fps, _TIME_DECIMALS) > ONSET_TOLERANCE_S:
                continue
            if with_offset and round(abs(e.offset - r.offset) / fps, _TIME_DECIMALS) > off_tol:
                continue
            row.append(j)
        candidates.append(row)
    return resolve_maximum_matching(candidates, len(est))


def resolve_maximum_matching(candidates: list[list[int]], n_right: int) -> list[tuple[int, int]]:
    """A maximum bipartite matching by BFS augmenting paths, as `(left, right)` pairs sorted by left node;
    `candidates[i]` lists the right nodes left node i may take, preferred first."""
    match_right = [-1] * n_right
    match_left = [-1] * len(candidates)
    for start in range(len(candidates)):
        parent: dict[int, int] = {}  # right node -> the left node that reached it
        queue = deque([start])
        visited_left = {start}
        end = -1
        while queue and end < 0:
            i = queue.popleft()
            for j in candidates[i]:
                if j in parent:
                    continue
                parent[j] = i
                if match_right[j] < 0:
                    end = j
                    break
                k = match_right[j]
                if k not in visited_left:
                    visited_left.add(k)
                    queue.append(k)
        if end < 0:
            continue
        # Flip the alternating path back to `start`, whose old match is -1.
        j = end
        while j >= 0:
            i = parent[j]
            j_next = match_left[i]
            match_left[i], match_right[j] = j, i
            j = j_next
    return [(i, j) for i, j in enumerate(match_left) if j >= 0]


def resolve_prf(matched: int, n_ref: int, n_est: int) -> tuple[float, float, float]:
    if n_ref == 0 and n_est == 0:
        return 1.0, 1.0, 1.0
    precision = matched / n_est if n_est else 0.0
    recall = matched / n_ref if n_ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _active_cells(notes: list[Note], n_frames: int) -> set[tuple[int, int]]:
    return {(t, n.pitch) for n in notes for t in range(n.onset, min(n.offset, n_frames))}


def score_notes(ref: list[Note], est: list[Note], n_frames: int, *, fps: int = FPS) -> Scores:
    """Note, note-with-offset and frame metrics of `est` against `ref`; both empty scores 1 everywhere."""
    note = resolve_prf(count_matched_notes(ref, est, with_offset=False, fps=fps), len(ref), len(est))
    note_off = resolve_prf(count_matched_notes(ref, est, with_offset=True, fps=fps), len(ref), len(est))
    ref_cells, est_cells = _active_cells(ref, n_frames), _active_cells(est, n_frames)
    frame = resolve_prf(len(ref_cells & est_cells), len(ref_cells), len(est_cells))
    return Scores(*note, *note_off, *frame, len(ref), len(est), 0, 0, True)


def score_answer(ref: list[Note], answer: str, n_frames: int, *, fps: int = FPS) -> Scores:
    """Score a model's raw answer text; an answer that does not parse scores 0 on every metric."""
    parsed = decode_notes(answer, n_frames)
    if not parsed.ok:
        zeros = (0.0,) * 9
        return Scores(*zeros, len(ref), 0, parsed.n_lines, parsed.n_bad_lines, False)
    s = score_notes(ref, parsed.notes, n_frames, fps=fps)
    return replace(s, n_lines=parsed.n_lines, n_bad_lines=parsed.n_bad_lines)


def reward(scores: Scores) -> float:
    """Scalar RL reward in [0, 1]: weighted F1s, scaled by the share of answer lines that parsed."""
    if not scores.parse_ok:
        return 0.0
    value = sum(w * getattr(scores, k) for k, w in REWARD_WEIGHTS.items())
    clean = 1.0 - scores.n_bad_lines / scores.n_lines if scores.n_lines else 1.0
    return value * clean
