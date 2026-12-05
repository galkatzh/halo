"""The chord task: Harte labels of a composed progression in a passage's frames, the answer format, the scorer checked
against mir_eval, the template baseline, rows and the grader's records."""

import json
import random
import sys
from fractions import Fraction

import mir_eval
import numpy as np
import pytest
from mtx.evaluate.generation import Completions, SamplingParams
from mtx.evaluate.report import build_report
from mtx.fmt import Note, encode_notes
from mtx.sheet import rows
from mtx.sheet.chords import (
    NO_CHORD,
    QUALITY_INTERVALS,
    build_annotated_segments,
    build_chord_segments,
    build_template_chords,
    decode_chord_answer,
    encode_chord_answer,
    name_chord,
    score_chord_answer,
    score_chords,
)
from mtx.sheet.compose import HarmonySpan, compose_piece
from mtx.sheet.evaluate import CHORD_METRICS, complete_with_templates, score_chord_completions
from mtx.sheet.guitarset import resolve_guitarset_chords
from mtx.sheet.score import Key

PARAMS = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=64, seed=None)
REF = [(0, 250, "C:maj"), (250, 500, "G:7")]


def _random_segments(rng: random.Random) -> list[tuple[int, int, str]]:
    cuts = sorted(rng.sample(range(1, 500), rng.randint(1, 10)))
    bounds = [0, *cuts, 500]
    roots = ("C", "C#", "Db", "D", "Eb", "F#", "G", "Ab", "A", "Bb", "B")
    segments = [
        (a, b, NO_CHORD if rng.random() < 0.1 else f"{rng.choice(roots)}:{rng.choice(list(QUALITY_INTERVALS))}")
        for a, b in zip(bounds, bounds[1:], strict=False)
    ]
    return segments[:-1] if rng.random() < 0.3 else segments  # a gap at the end holds no chord


def _mir_eval_scores(ref, est) -> dict[str, float]:
    def labeled(segments):
        if segments[-1][1] < 500:
            segments = [*segments, (segments[-1][1], 500, NO_CHORD)]
        return np.array([[a / 25, b / 25] for a, b, _ in segments]), [label for _, _, label in segments]

    ref_iv, ref_labels = labeled(ref)
    est_iv, est_labels = mir_eval.util.adjust_intervals(*labeled(est), 0.0, 20.0, NO_CHORD, NO_CHORD)
    intervals, ref_labels, est_labels = mir_eval.util.merge_labeled_intervals(ref_iv, ref_labels, est_iv, est_labels)
    durations = mir_eval.util.intervals_to_durations(intervals)
    return {
        f"chord_{rule}": mir_eval.chord.weighted_accuracy(
            getattr(mir_eval.chord, rule)(ref_labels, est_labels), durations
        )
        for rule in ("root", "majmin", "sevenths")
    }


@pytest.mark.filterwarnings("ignore:No reference chords were comparable")
@pytest.mark.parametrize("seed", range(5))
def test_chord_scores_match_mir_eval(seed):
    rng = random.Random(seed)
    for _ in range(40):
        ref = _random_segments(rng)
        est = [
            (a, b, ref[min(i, len(ref) - 1)][2] if rng.random() < 0.5 else lab)
            for i, (a, b, lab) in enumerate(_random_segments(rng))
        ]
        assert score_chords(ref, est) == pytest.approx(_mir_eval_scores(ref, est), abs=1e-12)


def test_chord_scores_weigh_time_and_grade_each_rule():
    # A seventh read as its triad: right root and major/minor, half the time wrong as a seventh.
    assert score_chords(REF, [(0, 250, "C:maj"), (250, 500, "G:maj")]) == {
        "chord_root": 1.0,
        "chord_majmin": 1.0,
        "chord_sevenths": 0.5,
    }
    # Frames no span covers hold no chord; a reference out of a rule's gamut is not counted under it.
    assert score_chords(REF, [(0, 100, "C:maj")])["chord_root"] == pytest.approx(0.2)
    assert score_chords([(0, 250, "B:hdim7"), (250, 500, "C:maj")], [(0, 500, "C:maj")])["chord_majmin"] == 1.0


def test_composed_chords_get_harte_labels_spelled_in_the_key():
    assert name_chord((10, 2, 5), Key("F", "major")) == "Bb:maj"
    assert name_chord((10, 2, 5), Key("B", "major")) == "A#:maj"
    assert name_chord((7, 11, 2, 5), Key("C", "major")) == "G:7"
    assert name_chord((11, 2, 5), Key("C", "major")) == "B:dim"
    with pytest.raises(ValueError, match="no Harte quality"):
        name_chord((0, 2, 7), Key("C", "major"))
    piece = compose_piece("chords-probe", 8)
    spans = piece.harmony
    assert spans[0].start_q == 0 and spans[-1].end_q == piece.phrase_ends_q[-1]
    assert all(a.end_q == b.start_q for a, b in zip(spans, spans[1:], strict=False))
    assert all(":" in name_chord(s.tones, piece.key) for s in spans)


def test_chord_segments_are_the_progression_in_the_passages_frames():
    harmony = [
        HarmonySpan(Fraction(0), Fraction(4), (0, 4, 7)),
        HarmonySpan(Fraction(4), Fraction(8), (0, 4, 7)),  # the same chord again: one span
        HarmonySpan(Fraction(8), Fraction(12), (7, 11, 2, 5)),
        HarmonySpan(Fraction(12), Fraction(16), (0, 4, 7)),
    ]
    quarter_times_s = tuple(0.5 * q for q in range(17))  # 120 qpm: a quarter is 12.5 frames
    segments = build_chord_segments(harmony, Key("C", "major"), quarter_times_s, start_s=1.0)
    assert segments == [(0, 75, "C:maj"), (75, 125, "G:7"), (125, 175, "C:maj")]
    # Annotated spans in seconds are cut to the passage the same way.
    annotated = [(0.0, 3.0, "D#:maj"), (3.0, 20.0, "G#:maj"), (25.0, 2.0, "D#:maj")]
    assert build_annotated_segments(annotated, 2.0) == [(0, 25, "D#:maj"), (25, 500, "G#:maj")]


def test_guitarset_chords_are_the_lead_sheets():
    doc = {
        "annotations": [
            {"namespace": "chord", "data": [{"time": 0.0, "duration": 2.0, "value": "D#:maj"}]},
            {"namespace": "chord", "data": [{"time": 0.0, "duration": 2.0, "value": "D#:sus2(7)/1"}]},
        ]
    }
    assert resolve_guitarset_chords(doc) == [(0.0, 2.0, "D#:maj")]


def test_answers_parse_leniently_and_grade_key_and_chords():
    answer = encode_chord_answer(Key("C", "major"), REF)
    assert answer == "key C major\n0 250 C:maj\n250 500 G:7"
    assert score_chord_answer(Key("C", "major"), REF, answer) == {
        "chord_root": 1.0,
        "chord_majmin": 1.0,
        "chord_sevenths": 1.0,
        "key_score": 1.0,
        "parse_ok": 1.0,
        "n_chords": 2.0,
        "n_lines": 3,
        "n_bad_lines": 0,
    }
    messy = "<think>hm</think>\n```\nkey A minor\n240 500 G:7\n0 260 C:maj\n0 600 C:maj\n10 20 C:sus4\nchords!\n```"
    parsed = decode_chord_answer(messy)
    assert parsed.key == Key("A", "minor") and parsed.n_bad_lines == 3 and parsed.ok
    assert parsed.segments == [(0, 240, "C:maj"), (240, 500, "G:7")]  # an overlap is cut where the next starts
    assert not decode_chord_answer("0 500 C:maj").ok  # no key


def test_the_template_baseline_holds_chords_through_silence():
    notes = [Note(0, 48, 40), Note(0, 52, 40), Note(0, 55, 40), Note(0, 64, 40)]
    notes += [Note(250, 43, 300), Note(250, 47, 300), Note(250, 50, 300), Note(250, 53, 300)]
    notes += [Note(400, 48, 440), Note(400, 52, 440), Note(400, 55, 440)]
    assert build_template_chords(notes)[1] == [(0, 250, "C:maj"), (250, 400, "G:7"), (400, 500, "C:maj")]
    assert build_template_chords([]) == (Key("C", "major"), [(0, 500, NO_CHORD)])


def test_chord_rows_and_records(tmp_path, monkeypatch):
    passage = {
        "id": "sheet-generated:test-000001",
        "source": "sheet-generated",
        "kind": "synthetic",
        "n_frames": 500,
        "frames": "0|48I\n250|43I",
        "notes": "0 48 40\n250 43 300",
        "score": "key C major\nmeter 4/4\ntempo 120\n1 0 C3:4",
        "chords": [list(s) for s in REF],
    }
    answers = {f"{passage['id']}#{k}": "none" for k in range(4)} | {f"{passage['id']}#0": "0 48 40\n0 52 40\n0 55 40"}
    sft = rows.build_chord_row(passage, answers, sft=True)
    assert sft["messages"][1]["content"] == "key C major\n0 250 C:maj\n250 500 G:7"
    assert "0 52 40" in sft["messages"][0]["content"]  # the notes pass 1 wrote, not the reference
    row = rows.build_chord_row(passage, answers, sft=False)
    assert (row["key"], row["chords"], row["input_notes"]) == (
        "C major",
        passage["chords"],
        encode_notes([Note(0, 48, 40), Note(0, 52, 40), Note(0, 55, 40)]),
    )
    record = score_chord_completions(row, Completions([sft["messages"][1]["content"], "nonsense"], ["stop"] * 2, 9))
    assert record["rewards"][0] == 1.0 and record["rewards"][1] == 0.0
    baseline = score_chord_completions(row, complete_with_templates(row, PARAMS))
    # Pass 1 heard only the C chord, so the baseline holds it to the end.
    assert baseline["completions"][0].splitlines()[1:] == ["0 500 C:maj"]
    assert baseline["scores"][0]["chord_root"] == 0.5
    assert set(CHORD_METRICS) <= set(build_report([record], CHORD_METRICS)["overall"])

    # The CLI writes one row per passage that has chords; a corpus piece has none.
    paths = {name: tmp_path / f"{name}.jsonl" for name in ("passages", "windows", "out")}
    paths["passages"].write_text(
        json.dumps(passage) + "\n" + json.dumps(passage | {"id": "bach", "chords": None}) + "\n"
    )
    paths["windows"].write_text("".join(json.dumps({"id": i, "completions": [a]}) + "\n" for i, a in answers.items()))
    argv = ["rows", "chords", "--passages", str(paths["passages"]), "--windows", str(paths["windows"])]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(paths["out"])])
    rows.main()
    assert [json.loads(line)["id"] for line in paths["out"].open()] == [passage["id"]]
    # With note names the prompt reads the notes by name; the baseline still reads them as numbers.
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(paths["out"]), "--note_layout", "names"])
    rows.main()
    (named,) = [json.loads(line) for line in paths["out"].open()]
    assert "\n0 C3:40 E3:40 G3:40\n</notes>" in named["prompt"][0]["content"]
    assert named["input_notes"] == row["input_notes"]
