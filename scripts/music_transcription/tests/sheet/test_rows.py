"""Step-2 rows: window answers stitched per passage, the oracle path, and the two row shapes."""

import json

import pytest
from mtx.fmt import Note
from mtx.sheet.rows import build_passage_notes, build_sheet_row, load_window_answers

PASSAGE = {
    "id": "sheet-generated:test-000001",
    "source": "sheet-generated",
    "kind": "synthetic",
    "n_frames": 500,
    "windows": ["p:0", "p:1", "p:2", "p:3"],
    "score": "key C major\nmeter 4/4\ntempo 100\n1 0 C4:1",
    "oracle_notes": "3 60 20\n130 62 140",
}


def _write_generations(path, answers):
    with path.open("w") as f:
        for wid, text in answers.items():
            f.write(json.dumps({"id": wid, "n_frames": 125, "completions": [text]}) + "\n")


def test_window_answers_stitch_into_passage_frames(tmp_path):
    path = tmp_path / "generations.jsonl"
    _write_generations(path, {"p:0": "3 60 20", "p:1": "none", "p:2": "garbage", "p:3": "0 67 125"})
    notes = build_passage_notes(PASSAGE, load_window_answers(path))
    # An empty answer and one that does not parse both give no notes; window 3 starts at frame 375.
    assert notes == [Note(3, 60, 20), Note(375, 67, 500)]


def test_a_missing_window_answer_raises(tmp_path):
    path = tmp_path / "generations.jsonl"
    _write_generations(path, {"p:0": "3 60 20"})
    with pytest.raises(KeyError, match="p:1"):
        build_passage_notes(PASSAGE, load_window_answers(path))


def test_oracle_rows_use_the_reference_notes():
    assert build_passage_notes(PASSAGE, None) == [Note(3, 60, 20), Note(130, 62, 140)]


def test_row_shapes():
    notes = [Note(3, 60, 20)]
    sft = build_sheet_row(PASSAGE, notes, sft=True)
    assert [m["role"] for m in sft["messages"]] == ["user", "assistant"]
    assert sft["messages"][1]["content"] == PASSAGE["score"]
    prompt = build_sheet_row(PASSAGE, notes, sft=False)
    assert prompt["score"] == PASSAGE["score"] and [m["role"] for m in prompt["prompt"]] == ["user"]
    assert prompt["id"] == PASSAGE["id"] and prompt["n_frames"] == 500
