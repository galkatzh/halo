"""Whole recordings scored as one transcription: window answers stitched in the recording's frames, an outside
transcriber's notes in seconds, and the report's means and paired differences over recordings."""

import json
import sys

import pytest
from mtx.evaluate import pieces
from mtx.fmt import Note, encode_notes

RECORDINGS = [
    {
        "piece_id": "a",
        "n_windows": 2,
        "n_frames": 250,
        "duration_s": 10.0,
        "meta": {},
        "notes": encode_notes([Note(10, 60, 40), Note(120, 62, 150), Note(200, 64, 210)]),
    },
    {"piece_id": "b", "n_windows": 1, "n_frames": 125, "duration_s": 5.0, "meta": {}, "notes": "0 50 20"},
]
# Each window's notes as a perfect window answer would give them: the held note ends at its window's end.
WINDOWS = [
    {"id": "a#0", "piece_id": "a", "window": 0, "target": "10 60 40\n120 62 125"},
    {"id": "a#1", "piece_id": "a", "window": 1, "target": "75 64 85"},
    {"id": "b#0", "piece_id": "b", "window": 0, "target": "0 50 20"},
]


def test_window_answers_stitch_into_the_recordings_frames():
    stitched = pieces.stitch_answers(RECORDINGS, WINDOWS, {w["id"]: w["target"] for w in WINDOWS})
    assert stitched["a"] == [Note(10, 60, 40), Note(120, 62, 125), Note(200, 64, 210)]
    with pytest.raises(KeyError, match="no answer for window a#1"):
        pieces.stitch_answers(RECORDINGS, WINDOWS, {"a#0": "none", "b#0": "none"})
    with pytest.raises(KeyError, match=r"windows \[0\] of 2"):
        pieces.stitch_answers(RECORDINGS, [w for w in WINDOWS if w["id"] != "a#1"], {"a#0": "none", "b#0": "none"})


def test_perfect_window_answers_lose_only_the_offset_cut_at_a_window_end(tmp_path, monkeypatch):
    rec_dir, out = tmp_path / "rec", tmp_path / "out"
    rec_dir.mkdir()
    (rec_dir / "pieces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in RECORDINGS))
    (rec_dir / "windows.jsonl").write_text("".join(json.dumps(w) + "\n" for w in WINDOWS))
    generations = tmp_path / "generations.jsonl"
    generations.write_text("".join(json.dumps({"id": w["id"], "completions": [w["target"]]}) + "\n" for w in WINDOWS))
    external = tmp_path / "bp.jsonl"
    external.write_text(
        json.dumps({"id": "a", "notes": [[0.4, 1.6, 60]]}) + "\n" + json.dumps({"id": "b", "notes": []}) + "\n"
    )
    argv = ["pieces", "--recordings", str(rec_dir), "--generations", str(generations), "--out_dir", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--external", f"bp={external}"])
    pieces.main()
    report = json.loads((out / "report.json").read_text())
    assert report["means"]["model"]["note_f1"] == 1.0
    assert report["means"]["model"]["note_offset_f1"] == pytest.approx((2 / 3 + 1) / 2)
    # The outside transcriber found one of a's three notes (precision 1, recall 1/3) and nothing of b.
    assert report["means"]["bp"]["note_f1"] == pytest.approx(0.25)
    assert report["paired"]["bp"]["note_f1"]["mean"] == pytest.approx(0.75)
    with pytest.raises(KeyError, match="miss 1 recordings"):
        pieces.resolve_external_notes(RECORDINGS, [{"id": "a", "notes": []}])
