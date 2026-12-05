"""The two-pass sheet task: windows cut from a passage and joined back, the bar grid, and pass 2's prompt and answer."""

from fractions import Fraction
from typing import get_args

from mtx.fmt import Note, Peak, decode_frames, decode_notes, encode_frames
from mtx.sheet.passages import PASSAGE_FRAMES, build_bar_grid
from mtx.sheet.rows import build_engrave_row, build_window_rows
from mtx.sheet.score import Key, Meter, build_score, place_note
from mtx.sheet.two_pass import (
    NOTE_LAYOUTS,
    WINDOW_FRAMES,
    NoteLayout,
    build_engrave_messages,
    cut_window_notes,
    describe_notes_input,
    encode_engrave_answer,
    encode_input_notes,
    encode_pitch_classes,
    split_engrave_answer,
    split_window_frames,
    stitch_window_notes,
)


def _steady(qpm: float, n_quarters: int) -> tuple[float, ...]:
    return tuple(i * 60.0 / qpm for i in range(n_quarters + 1))


def test_windows_cut_from_a_passage_keep_every_frame_in_its_own_numbering():
    frames = {0: [Peak(60, 9, True)], 124: [Peak(62, 3, False)], 125: [Peak(64, 5, True)], 499: [Peak(67, 1, False)]}
    windows = [decode_frames(w) if w else {} for w in split_window_frames(encode_frames(frames))]
    assert [sorted(w) for w in windows] == [[0, 124], [0], [], [124]]
    assert windows[1][0] == [Peak(64, 5, True)]


def test_window_notes_are_cut_as_note_task_targets_and_stitch_back():
    notes = [Note(3, 60, 140), Note(130, 62, 135), Note(498, 64, 500)]
    windows = [cut_window_notes(notes, k) for k in range(4)]
    # The held note ends at its window's end; a note starting in a window keeps its length inside it.
    assert windows == [[Note(3, 60, 125)], [Note(5, 62, 10)], [], [Note(123, 64, 125)]]
    assert stitch_window_notes(windows) == [Note(3, 60, 125), Note(130, 62, 135), Note(498, 64, 500)]


def test_bar_grid_gives_the_frames_of_each_bars_beats_from_bar_one():
    key, meter = Key("C", "major"), Meter(3, 4)
    score = build_score(key, meter, 120, [place_note(Fraction(i), Fraction(1), 60, key, meter) for i in range(90)])
    # Bars last 1.5 s. The passage starts at 3.7 s, inside bar 3, whose last beat (4.0 s) is its first note: bar 3
    # is the passage's bar 1, and its first two beats come before frame 0.
    bars = build_bar_grid(score, _steady(120, 90), start_s=3.7)
    assert bars[0] == [round((3.0 - 3.7) * 25), round((3.5 - 3.7) * 25), round((4.0 - 3.7) * 25)]
    assert bars[1] == [round((4.5 - 3.7) * 25), round((5.0 - 3.7) * 25), round((5.5 - 3.7) * 25)]
    assert bars[0][0] < bars[0][1] < 0 <= bars[0][2]
    assert bars[-1][0] < PASSAGE_FRAMES <= bars[-1][0] + round(1.5 * 25)
    # 6/8 counts two dotted-quarter beats a bar.
    compound = Meter(6, 8)
    six_eight = build_score(
        key, compound, 120, [place_note(Fraction(i), Fraction(1), 60, key, compound) for i in range(90)]
    )
    assert all(len(b) == 2 for b in build_bar_grid(six_eight, _steady(120, 90), start_s=0.0))


def test_engrave_answer_holds_the_working_then_a_score_the_grader_reads_alone():
    notes = [Note(0, 60, 10), Note(5, 72, 9), Note(20, 67, 30)]
    score_text = "key C major\nmeter 4/4\ntempo 120\n1 0 C4:1"
    answer = encode_engrave_answer(notes, [[0, 12, 25, 38], [50, 62, 75, 88]], score_text)
    steps, score_part = split_engrave_answer(answer)
    assert steps.splitlines() == [
        "classes C:2 C#:0 D:0 Eb:0 E:0 F:0 F#:0 G:1 Ab:0 A:0 Bb:0 B:0",
        "bar 1 0 12 25 38",
        "bar 2 50 62 75 88",
    ]
    assert score_part == score_text
    assert split_engrave_answer("bar 1 0 12") == ("", "bar 1 0 12")
    assert encode_pitch_classes([]).endswith("B:0")


def test_engrave_prompt_carries_the_notes_it_reads():
    notes = [Note(0, 60, 10), Note(130, 62, 140)]
    prompt = build_engrave_messages(notes)[0]["content"]
    body = prompt[prompt.index("<notes>\n") + len("<notes>\n") : prompt.rindex("\n</notes>")]
    assert decode_notes(body).notes == notes
    assert f"pieces of {WINDOW_FRAMES} frames" in prompt and "`classes`" in prompt and "`bar <number>`" in prompt


def _passage(notes_text: str, frames_text: str = "0|60I", bars=None) -> dict:
    return {
        "id": "sheet-generated:test-000001",
        "source": "sheet-generated",
        "kind": "synthetic",
        "n_frames": PASSAGE_FRAMES,
        "frames": frames_text,
        "notes": notes_text,
        "score": "key C major\nmeter 4/4\ntempo 120\n1 0 C4:1",
        "bars": bars,
    }


def test_window_rows_then_engrave_rows_carry_pass_one_answers_through():
    passage = _passage("0 60 10\n130 62 140", "0|60I\n130|62H", bars=[[0, 12, 25, 38]])
    rows = build_window_rows(passage)
    assert [r["id"] for r in rows] == [f"sheet-generated:test-000001#{k}" for k in range(4)]
    assert [r["target"] for r in rows] == ["0 60 10", "5 62 15", "none", "none"]
    answers = {r["id"]: r["target"] for r in rows}
    eval_row = build_engrave_row(passage, answers, sft=False)
    assert eval_row["input_notes"] == "0 60 10\n130 62 140"
    sft_row = build_engrave_row(passage, answers, sft=True)
    assert sft_row["messages"][1]["content"].endswith(passage["score"])
    assert "bar 1 0 12 25 38" in sft_row["messages"][1]["content"]
    # By name, the prompt changes and the answer and the notes the grader reads do not.
    named_sft = build_engrave_row(passage, answers, sft=True, layout="names")
    assert "<notes>\n0 C4:10\n130 D4:140\n</notes>" in named_sft["messages"][0]["content"]
    assert named_sft["messages"][1] == sft_row["messages"][1]
    named_eval = build_engrave_row(passage, answers, sft=False, layout="names")
    assert named_eval["prompt"] == named_sft["messages"][:1] and named_eval["input_notes"] == eval_row["input_notes"]


def test_input_notes_read_as_numbers_or_as_names_grouped_by_onset():
    assert set(NOTE_LAYOUTS) == set(get_args(NoteLayout))
    notes = [
        Note(11, 57, 16),
        Note(11, 45, 52),
        Note(11, 64, 16),
        Note(11, 57, 16),
        Note(30, 61, 40),
        Note(30, 70, 41),
    ]
    assert encode_input_notes(notes, "names") == "11 A2:52 A3:16 E4:16\n30 C#4:40 Bb4:41"
    assert encode_input_notes(notes, "numbers").splitlines()[0] == "11 45 52"
    assert encode_input_notes([], "names") == "none"
    assert describe_notes_input(500).startswith(
        "The input is the notes a transcription model heard in 20 s of music: one note per line as `onset pitch offset`"
    )
    assert "`<pitch name><octave>:<end frame>`" in describe_notes_input(500, "names")
