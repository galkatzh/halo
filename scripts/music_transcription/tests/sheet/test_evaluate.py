"""Sheet eval: a passage record graded against its reference score, and the quantizer answering from the prompt."""

from mtx.evaluate.generation import Completions, SamplingParams
from mtx.evaluate.report import build_report
from mtx.fmt import Note
from mtx.sheet.evaluate import SHEET_METRICS, complete_with_quantizer, score_sheet_completions
from mtx.sheet.passages import build_sheet_messages, notes_from_sheet_prompt
from mtx.sheet.score import decode_score

SCORE = "key G major\nmeter 4/4\ntempo 120\n1 0 G4:1\n1 1 A4:1\n1 2 B4:1\n1 3 C5:1\n2 0 D5:2\n2 2 G4:2"
# The score above played at 120 qpm (2 quarters a second, 12.5 frames a quarter), from the first downbeat.
NOTES = [Note(0, 67, 12), Note(12, 69, 25), Note(25, 71, 38), Note(38, 72, 50), Note(50, 74, 75), Note(75, 67, 100)]
PARAMS = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=64, seed=None)


def _row(notes, n_frames=500):
    return {
        "id": "sheet-generated:test-000001",
        "source": "sheet-generated",
        "kind": "synthetic",
        "n_frames": n_frames,
        "prompt": build_sheet_messages(notes, n_frames),
        "score": SCORE,
    }


def test_the_prompt_gives_back_its_notes():
    assert notes_from_sheet_prompt(_row(NOTES)["prompt"][0]["content"]) == NOTES
    assert notes_from_sheet_prompt(_row([])["prompt"][0]["content"]) == []


def test_a_record_grades_each_answer_against_the_reference():
    answers = Completions([SCORE, "key D major\nmeter 3/4\ntempo 120\nnone", "not a score"], ["stop"] * 3, 9)
    record = score_sheet_completions(_row(NOTES), answers)
    exact, wrong, garbage = record["scores"]
    assert record["rewards"][0] == 1.0 and exact["parse_ok"] and exact["key_score"] == 1.0
    assert wrong["note_f1"] == 0.0 and wrong["key_score"] < 1.0 and 0.0 < record["rewards"][1] < 1.0
    assert not garbage["parse_ok"] and record["rewards"][2] < record["rewards"][1]
    report = build_report([record], SHEET_METRICS)
    assert report["overall"]["reward"] == 1.0 and set(SHEET_METRICS) < set(report["overall"])


def test_the_quantizer_answers_a_parseable_score_of_the_prompts_notes():
    answer = complete_with_quantizer(_row(NOTES), PARAMS)
    parsed = decode_score(answer.texts[0])
    assert parsed.ok and parsed.n_bad_lines == 0 and len(parsed.score.notes) == len(NOTES)
    record = score_sheet_completions(_row(NOTES), answer)
    assert record["scores"][0]["aligned_f1"] == 1.0
    # No notes at all still answers a well-formed, empty score.
    empty = decode_score(complete_with_quantizer(_row([]), PARAMS).texts[0])
    assert empty.ok and empty.n_bad_lines == 0 and not empty.score.notes
