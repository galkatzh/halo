"""Round trips of the text formats and the scorer checked against mir_eval."""

import random

import mir_eval
import numpy as np
import pytest
from mtx.fmt import (
    EMPTY_ANSWER,
    FPS,
    Note,
    Peak,
    build_prompt,
    decode_frames,
    decode_notes,
    encode_frames,
    encode_notes,
    frames_from_prompt,
    notes_from_seconds,
)
from mtx.score import count_matched_notes, reward, score_answer, score_notes


def _random_notes(rng: random.Random, n: int, n_frames: int) -> list[Note]:
    notes = set()
    for _ in range(n):
        onset = rng.randrange(n_frames - 1)
        notes.add(Note(onset, rng.randrange(48, 54), rng.randint(onset + 1, n_frames)))
    return sorted(notes)


def test_frames_round_trip_through_prompt():
    frames = {12: [Peak(64, 8, True), Peak(48, 9, True)], 13: [Peak(48, 9, False)], 40: []}
    text = encode_frames(frames)
    assert text == "12|48I64H\n13|48i"
    # Levels 1..9 are a..i; a 3-digit pitch still parses, as the letter ends each peak.
    assert decode_frames("0|21a108I") == {0: [Peak(21, 1, False), Peak(108, 9, True)]}
    assert decode_frames(text) == {12: [Peak(48, 9, True), Peak(64, 8, True)], 13: [Peak(48, 9, False)]}
    assert frames_from_prompt(build_prompt(text, 200)) == decode_frames(text)


def test_frames_reject_out_of_range():
    with pytest.raises(ValueError):
        encode_frames({0: [Peak(20, 5, False)]})
    with pytest.raises(ValueError):
        decode_frames("0|60j")
    with pytest.raises(ValueError):
        decode_frames("0| 60a")


def test_notes_round_trip_and_empty():
    notes = [Note(33, 50, 47), Note(12, 64, 30), Note(12, 48, 31), Note(12, 48, 31)]
    text = encode_notes(notes)
    assert text == "12 48 31\n12 64 30\n33 50 47"
    assert decode_notes(text, 200).notes == sorted(set(notes))
    assert encode_notes([]) == EMPTY_ANSWER
    empty = decode_notes(EMPTY_ANSWER)
    assert empty.ok and empty.notes == []


def test_decode_notes_counts_bad_lines_and_skips_reasoning():
    answer = "<think>chords?</think>\n```\n12 48 31\n12 200 30\nfoo\n40 60 40\n10 60 300\n```"
    parsed = decode_notes(answer, 200)
    assert parsed.notes == [Note(12, 48, 31)]
    assert (parsed.n_lines, parsed.n_bad_lines, parsed.ok) == (5, 4, True)
    assert not decode_notes("I cannot transcribe this.").ok


def test_notes_from_seconds_window_rules():
    events = [(0.48, 1.0, 60), (0.48, 1.4, 60), (-0.2, 0.5, 62), (7.99, 9.0, 64), (1.0, 1.01, 65), (1.0, 2.0, 15)]
    # The longer of two same-frame 60s survives; a note starting before the window, one starting at its end and
    # one below the piano range are left out; a too-short note keeps one frame.
    assert notes_from_seconds(events, 0.0, 200) == [Note(12, 60, 35), Note(25, 65, 26)]
    shifted = notes_from_seconds([(10.48, 11.0, 60)], 10.0, 200)
    assert shifted == [Note(12, 60, 25)]


@pytest.mark.parametrize("seed", range(40))
def test_note_metrics_match_mir_eval(seed):
    rng = random.Random(seed)
    n_frames = 60
    ref = _random_notes(rng, rng.randint(0, 12), n_frames)
    est = [Note(max(0, n.onset + rng.randint(-2, 2)), n.pitch, n.offset + rng.randint(0, 6)) for n in ref]
    est = sorted(set(est[: rng.randint(0, len(est))] + _random_notes(rng, rng.randint(0, 6), n_frames)))
    if not ref or not est:
        return  # mir_eval refuses empty note lists; the empty cases are pinned below

    def intervals(notes):
        return np.array([[n.onset / FPS, n.offset / FPS] for n in notes])

    def hz(notes):
        return np.array([mir_eval.util.midi_to_hz(n.pitch) for n in notes])

    for with_offset in (False, True):
        expected = mir_eval.transcription.match_notes(
            intervals(ref), hz(ref), intervals(est), hz(est), offset_ratio=0.2 if with_offset else None
        )
        assert count_matched_notes(ref, est, with_offset=with_offset) == len(expected)


def test_empty_cases_and_reward():
    perfect = score_notes([], [], 200)
    assert perfect.note_f1 == perfect.frame_f1 == 1.0
    missed = score_notes([Note(0, 60, 10)], [], 200)
    assert missed.note_f1 == missed.frame_f1 == 0.0
    ref = [Note(12, 48, 31), Note(12, 64, 30)]
    assert reward(score_answer(ref, "12 48 31\n12 64 30", 200)) == pytest.approx(1.0)
    assert reward(score_answer(ref, "12 48 31\n12 64 30\nnot a note", 200)) == pytest.approx(2 / 3)
    assert reward(score_answer(ref, "no idea", 200)) == 0.0
    one_frame_late = score_answer(ref, "13 48 31\n13 64 30", 200)
    assert one_frame_late.note_f1 == 1.0
    two_frames_late = score_answer(ref, "14 48 31\n14 64 30", 200)
    assert two_frames_late.note_f1 == 0.0
