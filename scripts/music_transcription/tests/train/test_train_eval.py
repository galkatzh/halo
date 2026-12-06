"""The heuristic baseline, the report and the eval CLI end to end (heuristic, an outside transcriber's notes, and a
model behind stand-in servers)."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
from mtx import fmt
from mtx.evaluate.generation import Completions, SamplingParams
from mtx.evaluate.heuristic import build_heuristic_answer
from mtx.evaluate.report import build_report, format_report
from mtx.evaluate.run import build_truncation_retry
from mtx.train.convert import EVAL_DIR, Filters, convert_build
from train_fixtures import FAKE_VLLM, build_clip

KEEP_ALL = Filters(max_prompt_tokens=10**6, max_target_tokens=10**6, rl_fraction=0.0)


def _record(source: str, kind: str, reward: float, note_f1: float, finish: str = "stop") -> dict:
    scores = {
        "note_f1": note_f1,
        "note_precision": note_f1,
        "note_recall": note_f1,
        "note_offset_f1": note_f1 / 2,
        "frame_f1": note_f1,
        "parse_ok": True,
        "n_lines": 4,
        "n_bad_lines": 1,
    }
    return {"source": source, "kind": kind, "rewards": [reward], "scores": [scores], "finish_reasons": [finish]}


def test_heuristic_transcribes_clean_peaks_and_drops_overtones():
    clip = build_clip(random.Random(5), "c", piece_id="p", split="test", source="s", kind="real")
    answer = build_heuristic_answer(
        clip["prompt"], clip["n_frames"], min_level=1, drop_overtones=True, merge_cue_runs=False
    )
    assert answer == clip["target"]
    with_overtones = build_heuristic_answer(
        clip["prompt"], clip["n_frames"], min_level=1, drop_overtones=False, merge_cue_runs=False
    )
    extra = set(with_overtones.splitlines()) - set(clip["target"].splitlines())
    assert {int(line.split()[1]) for line in extra} == {n.pitch + 24 for n in fmt.decode_notes(clip["target"]).notes}


def test_heuristic_min_level_drops_quiet_cues():
    clip = build_clip(random.Random(6), "c", piece_id="p", split="test", source="s", kind="real")
    # Note cues are level 7: at 8 nothing is left.
    answer = build_heuristic_answer(
        clip["prompt"], clip["n_frames"], min_level=8, drop_overtones=True, merge_cue_runs=False
    )
    assert answer == "none"


def test_heuristic_merges_a_run_of_cues_into_one_note():
    # Pitch 60 carries cues in frames 2 to 4 and sounds to frame 9; a new cue at frame 9 starts a second note.
    frames = {t: [fmt.Peak(60, 6, t in (2, 3, 4, 9))] for t in range(2, 12)}
    prompt = fmt.build_prompt(fmt.encode_frames(frames), 20)
    per_cue = build_heuristic_answer(prompt, 20, min_level=1, drop_overtones=False, merge_cue_runs=False)
    assert per_cue == "2 60 3\n3 60 4\n4 60 9\n9 60 12"
    merged = build_heuristic_answer(prompt, 20, min_level=1, drop_overtones=False, merge_cue_runs=True)
    assert merged == "2 60 9\n9 60 12"


def test_report_averages_per_clip_and_splits_by_source_and_kind():
    records = [
        _record("maestro", "real", 1.0, 1.0),
        _record("maestro", "real", 0.0, 0.5, finish="length"),
        _record("synth", "synthetic", 0.5, 0.25),
    ]
    report = build_report(records)
    assert report["overall"]["n"] == 3
    assert report["overall"]["reward"] == pytest.approx(0.5)
    assert report["by_source"]["maestro"]["note_f1"] == pytest.approx(0.75)
    assert report["by_source"]["maestro"]["truncated"] == pytest.approx(0.5)
    assert report["by_kind"]["synthetic"]["note_offset_f1"] == pytest.approx(0.125)
    assert report["overall"]["bad_line_rate"] == pytest.approx(0.25)
    table = format_report(report, "t")
    assert [line.split()[0] for line in table.splitlines()[2:]] == [
        "source:maestro",
        "source:synth",
        "kind:real",
        "kind:synthetic",
        "overall",
    ]
    with pytest.raises(ValueError, match="no records"):
        build_report([])


def _run_eval(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "mtx.evaluate.run", *args], capture_output=True, text=True, check=False, timeout=120
    )


@pytest.fixture
def eval_set(clip_build: Path, tmp_path: Path) -> Path:
    convert_build(clip_build, tmp_path / "data", KEEP_ALL)
    return tmp_path / "data" / EVAL_DIR / "eval-full.jsonl"


@pytest.mark.usefixtures("mtx_pythonpath")
def test_eval_cli_scores_the_heuristic_and_refuses_other_settings_in_its_dir(eval_set: Path, tmp_path: Path):
    out = tmp_path / "eval"
    result = _run_eval("--heuristic", "--eval_set", str(eval_set), "--output_dir", str(out))
    assert result.returncode == 0, result.stderr
    report = json.loads((out / "report.json").read_text())["report"]
    assert report["overall"]["note_f1"] == 1.0 and report["overall"]["n"] == 10
    assert set(report["by_source"]) == {"maestro", "synth-midi"}
    assert "overall" in (out / "report.txt").read_text()
    again = _run_eval("--heuristic", "--eval_set", str(eval_set), "--output_dir", str(out), "--keep_overtones")
    assert again.returncode != 0 and "other settings" in again.stderr


@pytest.mark.usefixtures("mtx_pythonpath")
def test_eval_cli_scores_outside_notes_like_the_reference(eval_set: Path, tmp_path: Path):
    rows = [json.loads(line) for line in eval_set.read_text().splitlines()]

    def write_notes(name: str, rows: list[dict], shift: int) -> Path:
        """Each row's target notes in seconds from the clip start, `shift` frames late."""
        path = tmp_path / name
        lines = []
        for r in rows:
            notes = fmt.decode_notes(r["target"], r["n_frames"]).notes
            seconds = [[(n.onset + shift) / fmt.FPS, (n.offset + shift) / fmt.FPS, n.pitch] for n in notes]
            lines.append(json.dumps({"id": r["id"], "notes": seconds}) + "\n")
        path.write_text("".join(lines))
        return path

    def run(notes: Path, out: str) -> tuple[subprocess.CompletedProcess, Path]:
        args = ("--external", str(notes), "--eval_set", str(eval_set), "--output_dir", str(tmp_path / out))
        return _run_eval(*args), tmp_path / out / "report.json"

    exact, report = run(write_notes("exact.jsonl", rows, 0), "exact")
    assert exact.returncode == 0, exact.stderr
    overall = json.loads(report.read_text())["report"]["overall"]
    assert overall["n"] == 10 and overall["reward"] == pytest.approx(1.0)
    late, report = run(write_notes("late.jsonl", rows, 2), "late")
    assert late.returncode == 0, late.stderr
    assert json.loads(report.read_text())["report"]["overall"]["note_f1"] == 0.0
    partial, _ = run(write_notes("partial.jsonl", rows[1:], 0), "partial")
    assert partial.returncode != 0 and f"no notes for clip {rows[0]['id']}" in partial.stderr


@pytest.mark.usefixtures("mtx_pythonpath")
def test_eval_cli_limit_spreads_the_clips_over_a_set_ordered_by_source(eval_set: Path, tmp_path: Path):
    rows = [json.loads(line) for line in eval_set.read_text().splitlines()]
    ordered = tmp_path / "ordered.jsonl"
    ordered.write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: r["source"])))
    out = tmp_path / "eval"
    result = _run_eval("--heuristic", "--eval_set", str(ordered), "--output_dir", str(out), "--limit", "4")
    assert result.returncode == 0, result.stderr
    report = json.loads((out / "report.json").read_text())["report"]
    assert report["overall"]["n"] == 4
    assert set(report["by_source"]) == {"maestro", "synth-midi"}


@pytest.mark.usefixtures("mtx_pythonpath")
def test_eval_cli_serves_a_model_on_replicas_and_scores_greedy_answers(eval_set: Path, tmp_path: Path):
    out = tmp_path / "eval"
    result = _run_eval(
        "--model",
        "fake-model",
        "--vllm_command",
        f"{sys.executable} {FAKE_VLLM}",
        "--gpus",
        "0,1",
        "--tp",
        "1",
        "--port_base",
        "18731",
        "--startup_timeout",
        "60",
        "--eval_set",
        str(eval_set),
        "--output_dir",
        str(out),
        "--limit",
        "4",
    )
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in (out / "logs").iterdir()) == ["vllm-replica-0.log", "vllm-replica-1.log"]
    records = [json.loads(line) for line in (out / "generations.jsonl").read_text().splitlines()]
    assert len(records) == 4 and all(len(r["completions"]) == 1 for r in records)
    # n=1: the stand-in's first choice is the exact heuristic transcription.
    assert json.loads((out / "report.json").read_text())["report"]["overall"]["reward"] == 1.0


@pytest.mark.usefixtures("mtx_pythonpath")
def test_eval_cli_samples_several_answers_and_vote_keeps_the_notes_they_share(eval_set: Path, tmp_path: Path):
    out = tmp_path / "sampled"
    serve = ["--model", "fake-model", "--vllm_command", f"{sys.executable} {FAKE_VLLM}", "--gpus", "0", "--tp", "1"]
    serve += ["--port_base", "18741", "--startup_timeout", "60", "--eval_set", str(eval_set), "--limit", "4"]
    assert _run_eval(*serve, "--output_dir", str(out), "--samples", "3").returncode != 0
    result = _run_eval(*serve, "--output_dir", str(out), "--samples", "3", "--temperature", "0.7")
    assert result.returncode == 0, result.stderr
    assert json.loads((out / "run.json").read_text())["samples"] == 3

    def vote(*args: str) -> subprocess.CompletedProcess:
        command = [sys.executable, "-m", "mtx.evaluate.vote", "--eval_set", str(eval_set)]
        command += ["--generations", str(out / "generations.jsonl"), *args]
        return subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)

    # Answer i of the stand-in drops the last i notes of the exact one: one vote keeps every note, three cut two.
    result = vote("--output_dir", str(tmp_path / "vote-1"), "--min_votes", "1")
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "vote-1" / "report.json").read_text())["report"]["overall"]["reward"] == 1.0
    result = vote("--output_dir", str(tmp_path / "sweep"), "--sweep")
    assert result.returncode == 0, result.stderr
    recall = [b["note_recall"] for b in json.loads((tmp_path / "sweep" / "sweep.json").read_text()).values()]
    assert recall[0] == 1.0 and recall[0] > recall[2]


def test_truncation_retry_redraws_only_a_cut_answer_and_keeps_the_first_that_finishes():
    calls = []

    def complete(row, params):
        calls.append(params.temperature)
        finish = "length" if row["loops"] > len(calls) - 1 else "stop"
        return Completions([f"answer {len(calls)}"], [finish], 10)

    greedy = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=8, seed=None)
    retry = build_truncation_retry(complete, attempts=3, temperature=0.5)
    assert retry({"loops": 0}, greedy) == Completions(["answer 1"], ["stop"], 10)
    assert calls == [0.0]
    calls.clear()
    assert retry({"loops": 2}, greedy) == Completions(["answer 3"], ["stop"], 30)
    assert calls == [0.0, 0.5, 0.5]
    calls.clear()
    assert retry({"loops": 9}, greedy) == Completions(["answer 4"], ["length"], 40)
