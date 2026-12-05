"""The error analysis sorts false and missed notes into the kinds its table reports."""

from mtx import fmt
from mtx.evaluate.errors import (
    FALSE_NOTE_KINDS,
    analyze_errors,
    find_cue_starts,
    resolve_evidence,
    resolve_false_note_kind,
    resolve_hard_note_kinds,
)

N = fmt.Note
# A C3 held from frame 10 to 40, a G3 from 20 to 30, and an E4 after the C3 ends.
REF = [N(10, 48, 40), N(20, 55, 30), N(45, 64, 50)]


def test_false_notes_take_the_first_kind_they_fit():
    unmatched = [False, False, False]
    kind = {
        note: resolve_false_note_kind(note, REF, unmatched)
        for note in [
            N(12, 48, 20),  # 2 frames after the C3's onset
            N(25, 48, 30),  # inside the held C3
            N(42, 48, 44),  # just after the C3 ends
            N(15, 60, 20),  # an octave above the sounding C3
            N(15, 36, 20),  # an octave below it
            N(15, 49, 20),  # a semitone above it
            N(80, 90, 90),  # near nothing
        ]
    }
    assert list(kind.values()) == [FALSE_NOTE_KINDS[i] for i in (1, 2, 3, 4, 5, 6, 7)]
    assert resolve_false_note_kind(N(12, 48, 20), REF, [True, False, False]) == FALSE_NOTE_KINDS[0]


def test_cue_runs_and_evidence_read_the_input():
    frames = {t: [fmt.Peak(48, 6, t in (9, 10, 11)), fmt.Peak(60, 2, False)] for t in range(9, 40)}
    assert find_cue_starts(frames) == [(9, 48)]
    assert resolve_evidence(frames, REF[0]) == "start cue"
    assert resolve_evidence(frames, N(30, 60, 35)) == "pitch heard, no start cue"
    assert resolve_evidence(frames, REF[2]) == "nothing at that pitch"


def test_hard_notes_are_partials_of_sounding_notes_and_quick_restrikes():
    ref = [N(10, 48, 40), N(10, 60, 40), N(41, 48, 50)]
    assert resolve_hard_note_kinds(ref[0], ref) == []
    assert resolve_hard_note_kinds(ref[1], ref) == ["on a partial of a sounding note"]
    assert resolve_hard_note_kinds(ref[2], ref) == ["restruck within 80 ms"]


def test_analysis_counts_a_system_that_keeps_a_true_cue_and_drops_an_overtone():
    frames = {10: [fmt.Peak(48, 9, True), fmt.Peak(60, 5, True)], 11: [fmt.Peak(48, 8, False)]}
    row = {
        "id": "c",
        "n_frames": 20,
        "prompt": [{"role": "user", "content": fmt.build_prompt(fmt.encode_frames(frames), 20)}],
        "target": "10 48 15",
    }
    systems = {
        "good": [{"id": "c", "completions": ["10 48 15"]}],
        "copy": [{"id": "c", "completions": ["10 48 15\n10 60 12"]}],
    }
    result = analyze_errors([row], systems)
    assert result["input"]["cue starts"] == {"real": 1, "false": 1}
    assert result["systems"]["good"]["cues kept"] == {"real cue, kept": 1, "false cue, dropped": 1}
    assert result["systems"]["copy"]["false notes"] == {"partial of a sounding note": 1}
    assert result["systems"]["copy"]["matched"] == 1
