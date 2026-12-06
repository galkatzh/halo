"""Note-start candidates in a prompt's peaks: per pitch, the first frame of each run of frames holding a peak and of
each run of start cues. Each gets a row of features read off the peaks around it and, against a reference, a label;
the candidates a classifier keeps become notes.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mtx import fmt
from mtx.evaluate.heuristic import OVERTONE_INTERVALS

# Intervals below a pitch where a louder peak may make this one its partial: the overtone intervals, then two octaves
# plus a third, two octaves plus a fifth and three octaves.
PARENT_INTERVALS = (*OVERTONE_INTERVALS, 28, 31, 36)
# A start this close to the clip's start may be a note that began before the clip.
EDGE_FRAMES = 3
# Frame distances past this read as "none before": a clip is 125 frames.
MAX_GAP_FRAMES = 125
# A reference note and a candidate match when their starts are at most this many frames apart: the scorer's 50 ms.
MATCH_FRAMES = 1
FEATURES = (
    *("pitch", "t", "t_to_end", "edge", "lvl0", "lvl_m1", "lvl_m2", "lvl_p1", "lvl_p2", "lvl_p3", "max3", "mean3"),
    *("cue0", "cue_m1", "cue_p1", "cue_p2", "cue_run", "cue_lvl", "is_run_start", "gap_before", "since_cue"),
    *("since_cand", "prev_cand_lvl", "prev_cand_cue", "seg_len", "run_left", "seg_mean", "seg_max", "trend1"),
    *("trend3", "frame_n", "frame_cues", "frame_max", "rel_frame_max", "chord_cues", "clip_density", "clip_cues"),
    "pitch_rank",
    *(f"par{k}_lvl" for k in PARENT_INTERVALS),
    *(f"par{k}_cue" for k in PARENT_INTERVALS),
    *("parent_cue_louder", "parent_present_louder"),
    *(f"ch{k}_lvl" for k in OVERTONE_INTERVALS),
    *(f"ch{k}_cue" for k in OVERTONE_INTERVALS),
    *("nb_m1", "nb_p1", "nb_m2", "nb_p2", "nb_cue_m1", "nb_cue_p1"),
)


@dataclass(frozen=True, slots=True)
class PeakGrid:
    level: np.ndarray  # [frame, MIDI pitch] int8: the peak's level, 0 where there is none
    cue: np.ndarray  # [frame, MIDI pitch] bool: the peak is a start cue
    n_frames: int

    def level_at(self, t: int, pitch: int) -> int:
        """The level at a frame and pitch, 0 outside the clip and the pitch range."""
        return int(self.level[t, pitch]) if 0 <= t < self.n_frames and 0 <= pitch < self.level.shape[1] else 0

    def cue_at(self, t: int, pitch: int) -> int:
        return int(self.cue[t, pitch]) if 0 <= t < self.n_frames and 0 <= pitch < self.cue.shape[1] else 0

    def cue_near(self, t: int, pitch: int) -> int:
        """1 when the pitch has a start cue in frame t or the frame either side."""
        return max(self.cue_at(t - 1, pitch), self.cue_at(t, pitch), self.cue_at(t + 1, pitch))


@dataclass(frozen=True, slots=True)
class Candidate:
    onset: int
    pitch: int
    run_end: int  # the first frame from the onset on where the pitch has no peak
    cued: bool  # the onset frame holds a start cue of the pitch


def build_peak_grid(prompt: str, n_frames: int) -> PeakGrid:
    """The peaks of a prompt built by `fmt.build_prompt`, as frame-by-pitch arrays; frames past the clip are dropped."""
    level = np.zeros((n_frames, fmt.MIDI_MAX + 1), dtype=np.int8)
    cue = np.zeros((n_frames, fmt.MIDI_MAX + 1), dtype=bool)
    for t, peaks in fmt.frames_from_prompt(prompt).items():
        if t >= n_frames:
            continue
        for p in peaks:
            level[t, p.pitch] = p.level
            cue[t, p.pitch] = p.onset
    return PeakGrid(level, cue, n_frames)


def _run_starts(mask: np.ndarray) -> np.ndarray:
    """True where a run of True along the frame axis begins."""
    return mask & ~np.vstack([np.zeros((1, mask.shape[1]), dtype=bool), mask[:-1]])


def find_candidates(grid: PeakGrid) -> list[Candidate]:
    """Every run start of peaks and of start cues, by pitch, then onset."""
    present = grid.level > 0
    starts = _run_starts(present) | _run_starts(grid.cue)
    candidates = []
    for pitch in np.flatnonzero(starts.any(0)):
        for t in np.flatnonzero(starts[:, pitch]):
            end = t
            while end < grid.n_frames and present[end, pitch]:
                end += 1
            candidates.append(Candidate(int(t), int(pitch), int(end), bool(grid.cue[t, pitch])))
    return candidates


def build_features(grid: PeakGrid, candidates: Sequence[Candidate]) -> np.ndarray:
    """One float32 row of `FEATURES` per candidate, `candidates` in `find_candidates` order."""
    n, lv, cu = grid.n_frames, grid.level_at, grid.cue_at
    present = grid.level > 0
    run_start, cue_start = _run_starts(present), _run_starts(grid.cue)
    frame_n, frame_cues, frame_max = present.sum(1), grid.cue.sum(1), grid.level.max(1, initial=0)
    clip_density = float(frame_n.mean()) if n else 0.0
    clip_cues = int(cue_start.sum())
    next_start = {}
    for c, nxt in zip(candidates, candidates[1:], strict=False):
        if nxt.pitch == c.pitch:
            next_start[c.onset, c.pitch] = nxt.onset
    rows = []
    prev: Candidate | None = None
    for c in candidates:
        t, p = c.onset, c.pitch
        if prev is None or prev.pitch != p:
            prev_onset, prev_level, prev_cue = -MAX_GAP_FRAMES, 0, 0
        else:
            prev_onset, prev_level, prev_cue = prev.onset, lv(prev.onset, p), int(prev.cued)
        seg_end = min(c.run_end, next_start.get((t, p), n))
        seg = grid.level[t:seg_end, p]
        sounded = np.flatnonzero(present[:t, p])
        cued_before = np.flatnonzero(cue_start[:t, p])
        last_cue = int(cued_before[-1]) if len(cued_before) else -MAX_GAP_FRAMES
        cue_run = 0
        while t + cue_run < n and grid.cue[t + cue_run, p]:
            cue_run += 1
        lvl0 = lv(t, p)
        first3 = [lv(t + d, p) for d in range(3)]
        before = grid.level[max(0, t - 3) : t, p]
        trend3 = sum(lv(t + d, p) for d in range(1, 4)) / 3 - (float(before.mean()) if len(before) else 0.0)
        parent_levels = [lv(t, p - k) for k in PARENT_INTERVALS]
        parent_cues = [grid.cue_near(t, p - k) for k in PARENT_INTERVALS]
        row = [
            *(p, t, n - t, int(t < EDGE_FRAMES), lvl0, lv(t - 1, p), lv(t - 2, p), lv(t + 1, p), lv(t + 2, p)),
            *(lv(t + 3, p), max(first3), sum(first3) / 3),
            *(cu(t, p), cu(t - 1, p), cu(t + 1, p), cu(t + 2, p), cue_run, lvl0 if c.cued else 0),
            int(run_start[t, p]),
            min(t - (int(sounded[-1]) if len(sounded) else -1), MAX_GAP_FRAMES) if run_start[t, p] else 0,
            *(min(t - last_cue, MAX_GAP_FRAMES), min(t - prev_onset, MAX_GAP_FRAMES), prev_level, prev_cue),
            *(seg_end - t, c.run_end - t, float(seg.mean()), int(seg.max()), lvl0 - lv(t - 1, p), trend3),
            *(int(frame_n[t]), int(frame_cues[t]), int(frame_max[t]), lvl0 - int(frame_max[t])),
            *(int(cue_start[max(0, t - 1) : t + 2].sum()), clip_density, clip_cues),
            int((grid.level[t] > lvl0).sum()),
            *parent_levels,
            *parent_cues,
            int(any(cue and level >= lvl0 for cue, level in zip(parent_cues, parent_levels, strict=True))),
            int(any(level >= lvl0 for level in parent_levels)),
            *(lv(t, p + k) for k in OVERTONE_INTERVALS),
            *(grid.cue_near(t, p + k) for k in OVERTONE_INTERVALS),
            *(lv(t, p - 1), lv(t, p + 1), lv(t, p - 2), lv(t, p + 2), cu(t, p - 1), cu(t, p + 1)),
        ]
        rows.append(row)
        prev = c
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(FEATURES))


def label_candidates(candidates: Sequence[Candidate], reference: Sequence[fmt.Note]) -> tuple[np.ndarray, np.ndarray]:
    """`(labels, durations)`: per reference note in order, the unlabelled candidate of its pitch at most
    `MATCH_FRAMES` from its onset, the closest, then a cued one, then the earlier, gets label 1 and the note's
    duration in frames from its own onset. A reference note with no such candidate is out of the reader's reach."""
    labels = np.zeros(len(candidates), dtype=np.int8)
    durations = np.zeros(len(candidates), dtype=np.float32)
    by_pitch = defaultdict(list)
    for i, c in enumerate(candidates):
        by_pitch[c.pitch].append(i)
    for note in reference:
        options = [
            i for i in by_pitch[note.pitch] if abs(candidates[i].onset - note.onset) <= MATCH_FRAMES and not labels[i]
        ]
        if not options:
            continue
        best = min(
            options,
            key=lambda i: (abs(candidates[i].onset - note.onset), -candidates[i].cued, candidates[i].onset),
        )
        labels[best] = 1
        durations[best] = note.offset - candidates[best].onset
    return labels, durations


def decode_candidates(
    candidates: Sequence[Candidate], prob: np.ndarray, durations: np.ndarray, threshold: float, n_frames: int
) -> list[fmt.Note]:
    """The notes of the candidates whose `prob` reaches `threshold`. Of two kept starts of one pitch at most
    `MATCH_FRAMES` apart only the likelier stays; each lasts its predicted duration, at least a frame, cut at the next
    kept start of its pitch and at the clip's end."""
    by_pitch = defaultdict(list)
    for i, c in enumerate(candidates):
        if prob[i] >= threshold:
            by_pitch[c.pitch].append(i)
    notes = []
    for pitch, kept_by_onset in by_pitch.items():
        kept: list[int] = []
        for i in sorted(kept_by_onset, key=lambda i: candidates[i].onset):
            if kept and candidates[i].onset - candidates[kept[-1]].onset <= MATCH_FRAMES:
                if prob[i] > prob[kept[-1]]:
                    kept[-1] = i
                continue
            kept.append(i)
        for j, i in enumerate(kept):
            t = candidates[i].onset
            next_onset = candidates[kept[j + 1]].onset if j + 1 < len(kept) else n_frames
            end = round(t + max(1.0, float(durations[i])))
            notes.append(fmt.Note(t, pitch, max(t + 1, min(end, next_onset, n_frames))))
    return sorted(notes)
