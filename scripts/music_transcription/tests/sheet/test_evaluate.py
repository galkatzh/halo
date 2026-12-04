"""Sheet eval: an answer's score graded against the reference score and its notes against the reference notes, and
the classical pipeline answering from a transcriber's notes."""

import json

from mtx.evaluate.generation import Completions, SamplingParams
from mtx.evaluate.report import build_report
from mtx.fmt import FPS, Note, encode_notes
from mtx.sheet.evaluate import SHEET_METRICS, build_quantizer_completer, score_sheet_completions
from mtx.sheet.passages import build_sheet_messages, encode_sheet_answer, split_sheet_answer
from mtx.sheet.score import decode_score
from mtx.sheet.two_pass import encode_engrave_answer

SCORE = "key G major\nmeter 4/4\ntempo 120\n1 0 G4:1\n1 1 A4:1\n1 2 B4:1\n1 3 C5:1\n2 0 D5:2\n2 2 G4:2"
# The score above played at 120 qpm (2 quarters a second, 12.5 frames a quarter), from the first downbeat.
NOTES = [Note(0, 67, 12), Note(12, 69, 25), Note(25, 71, 38), Note(38, 72, 50), Note(50, 74, 75), Note(75, 67, 100)]
PARAMS = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=64, seed=None)
ROW = {
    "id": "sheet-generated:test-000001",
    "source": "sheet-generated",
    "kind": "synthetic",
    "n_frames": 500,
    "prompt": build_sheet_messages("0|67I"),
    "notes": encode_notes(NOTES),
    "score": SCORE,
}


def test_a_record_grades_the_score_and_the_notes_of_each_answer():
    answers = [
        encode_sheet_answer(NOTES, SCORE),
        SCORE,  # no working: graded on its score, with no notes written
        encode_sheet_answer(NOTES[:3], "key D major\nmeter 3/4\ntempo 120\nnone"),
        "not a score",
    ]
    record = score_sheet_completions(ROW, Completions(answers, ["stop"] * 4, 9))
    exact, score_only, wrong, garbage = record["scores"]
    assert record["rewards"][:2] == [1.0, 1.0]
    assert (exact["transcription_f1"], score_only["transcription_f1"]) == (1.0, 0.0)
    assert wrong["note_f1"] == 0.0 and wrong["key_score"] < 1.0 and 0.0 < wrong["transcription_f1"] < 1.0
    assert 0.0 < record["rewards"][2] < 1.0
    assert not garbage["parse_ok"] and record["rewards"][3] < record["rewards"][2]
    report = build_report([record], SHEET_METRICS)
    assert report["overall"]["transcription_f1"] == 1.0 and set(SHEET_METRICS) < set(report["overall"])


def test_the_classical_pipeline_scores_the_transcribers_notes(tmp_path):
    notes_path = tmp_path / "notes.jsonl"
    events = [[n.onset / FPS, n.offset / FPS, n.pitch] for n in NOTES]
    rows = [{"id": ROW["id"], "notes": events}, {"id": "silent", "notes": []}]
    notes_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    complete = build_quantizer_completer(notes_path)
    answer = complete(ROW, PARAMS)
    record = score_sheet_completions(ROW, answer)
    assert record["scores"][0]["transcription_f1"] == 1.0 and record["scores"][0]["aligned_f1"] == 1.0
    parsed = decode_score(split_sheet_answer(answer.texts[0])[1])
    assert parsed.ok and parsed.n_bad_lines == 0 and len(parsed.score.notes) == len(NOTES)
    # A transcriber that hears nothing still gives a well-formed, empty score.
    silent = decode_score(split_sheet_answer(complete(ROW | {"id": "silent"}, PARAMS).texts[0])[1])
    assert silent.ok and silent.n_bad_lines == 0 and not silent.score.notes


def test_a_pass_two_record_grades_the_score_after_the_working_and_the_notes_it_read():
    row = ROW | {"input_notes": encode_notes(NOTES[:3])}
    answer = encode_engrave_answer(NOTES[:3], [[0, 12, 25, 38], [50, 62, 75, 88]], SCORE)
    record = score_sheet_completions(row, Completions([answer, SCORE], ["stop"] * 2, 9))
    assert record["rewards"] == [1.0, 1.0]
    # The notes graded are those pass 1 wrote, whatever the answer holds.
    assert record["scores"][0]["transcription_f1"] == record["scores"][1]["transcription_f1"]
    assert 0.0 < record["scores"][0]["transcription_f1"] < 1.0


def test_the_classical_pipeline_reads_the_notes_a_pass_two_row_holds():
    row = ROW | {"input_notes": encode_notes(NOTES)}
    answer = build_quantizer_completer(None)(row, PARAMS)
    parsed = decode_score(answer.texts[0])
    assert parsed.ok and len(parsed.score.notes) == len(NOTES)
    assert score_sheet_completions(row, answer)["scores"][0]["aligned_f1"] == 1.0
