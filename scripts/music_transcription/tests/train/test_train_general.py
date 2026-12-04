"""The general-regression check: reading answers off GSM8K and MMLU completions, the draw of its rows, the paired
comparison, its CLI against stand-in servers, and the launcher's `general` command down to the stage runner."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from launch import stages
from launch.plan import STAGE_IMAGE, add_run_args, build_runs_from_args
from mtx.evaluate import general_sets
from mtx.evaluate.general import (
    ANSWER_TOKENS,
    BENCHMARKS,
    EXTRACTORS,
    SETS_MANIFEST,
    bootstrap_difference,
    compare_records,
    extract_choice,
    extract_number,
    normalize_number,
    resolve_mode_dir,
)
from mtx.rl.rounds import RunLayout, save_done
from train_fixtures import FAKE_VLLM, REPO_ROOT


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("Answer: 1,234", "1234"),
        ("**Answer:** $18.00", "18"),
        ("So she pays 5 + 37 dollars. The answer is 42.", "42"),
        ("Answer: 12\nCheck: 12 * 2 = 24", "12"),  # the cue wins over the last number
        ("To answer this, take 3 apples, then 10 more: 13", "13"),  # "answer" with no colon is no cue
        ("x = 5, then x + 5 = 10", "10"),
        ("<think>Answer: 3?</think>Answer: -4", "-4"),
        ("Answer: .5", "0.5"),
        ("Answer: 1,000,000.", "1000000"),
        ("Answer: 9 maybe</think>no idea", None),  # only the text after the reasoning counts
        ("I cannot tell.", None),
    ],
)
def test_extract_number(text, number):
    assert extract_number(text) == number


@pytest.mark.parametrize(
    ("text", "letter"),
    [
        ("Answer: B", "B"),
        ("**Answer:** (C)", "C"),
        ("The answer is D.", "D"),
        ("The answer is: A because it is", "A"),
        ("Answer: A\nWait, no. Answer: C", "C"),
        ("A", "A"),
        ("(B)", "B"),
        ("B.", "B"),
        ("Answer: <B>", "B"),
        ("Answer: [D]", "D"),
        ("Answer: Alpha", None),
        ("I think C is right", None),
        ("<think>Answer: A</think>Answer: B", "B"),
    ],
)
def test_extract_choice(text, letter):
    assert extract_choice(text) == letter


def test_numbers_compare_by_value():
    assert normalize_number("18.0") == normalize_number("18") == "18"
    assert normalize_number("$1,200.50") == "1200.5"
    assert normalize_number("n/a") is None


def test_tables_keyed_by_benchmark_cover_exactly_the_benchmarks():
    for table in (EXTRACTORS, general_sets.TABLES, general_sets.SET_SIZES, general_sets.ROW_BUILDERS):
        assert set(table) == set(BENCHMARKS)
    for budgets in ANSWER_TOKENS.values():
        assert set(budgets) == set(BENCHMARKS)


def test_gsm8k_rows_draw_and_parse_the_reference():
    items = [{"question": f"q{i}", "answer": f"work\n#### {i},000"} for i in range(50)]
    rows = general_sets.build_gsm8k_rows(items, 10, seed=3)
    assert rows == general_sets.build_gsm8k_rows(items, 10, seed=3)
    assert len({r["id"] for r in rows}) == 10
    for row in rows:
        i = int(row["id"].split("-")[1])
        assert row["answer"] == str(i * 1000)
        assert row["prompt"][0]["content"].endswith(f"q{i}")
    with pytest.raises(ValueError, match="####"):
        general_sets.parse_gsm8k_reference("no final line")


def test_mmlu_rows_are_stratified_by_subject():
    items = [
        {"question": f"{s}{i}", "subject": s, "choices": ["w", "x", "y", "z"], "answer": i % 4}
        for s, n in (("algebra", 60), ("law", 30), ("music", 10))
        for i in range(n)
    ]
    assert general_sets.allocate_by_subject({"a": 60, "b": 30, "c": 10}, 7) == {"a": 4, "b": 2, "c": 1}
    rows = general_sets.build_mmlu_rows(items, 20, seed=0)
    subjects = [r["subject"] for r in rows]
    assert (subjects.count("algebra"), subjects.count("law"), subjects.count("music")) == (12, 6, 2)
    row = rows[0]
    item = items[int(row["id"].split("-")[1])]
    assert row["answer"] == "ABCD"[item["answer"]]
    assert "\nA. w\nB. x\nC. y\nD. z" in row["prompt"][0]["content"]
    with pytest.raises(ValueError, match="options"):
        general_sets.build_mmlu_rows([{**items[0], "choices": ["a", "b"]}], 1, seed=0)


def test_bootstrap_difference_pairs_items():
    base = [True] * 50 + [False] * 50
    trained = [True] * 40 + [False] * 10 + [True] * 5 + [False] * 45
    result = bootstrap_difference(base, trained, resamples=2000, seed=0)
    assert result["delta"] == pytest.approx(-0.05)
    assert (result["base_only"], result["trained_only"]) == (10, 5)
    assert result["ci_low"] < -0.05 < result["ci_high"] < 0.05
    same = bootstrap_difference(base, base, resamples=100, seed=0)
    assert same["delta"] == same["ci_low"] == same["ci_high"] == 0.0
    with pytest.raises(ValueError, match="different items"):
        compare_records([_mmlu_record("a", "B")], [_mmlu_record("b", "B")], resamples=10, seed=0)


def _mmlu_record(item_id: str, completion: str, *, correct: bool = False) -> dict:
    return {"id": item_id, "benchmark": "mmlu", "completion": completion, "answer": "B", "correct": correct}


def test_compare_reads_the_answers_again():
    # The stored verdicts are stale (an older extractor missed "<B>"); compare scores the completions as they read now.
    base = [_mmlu_record("a", "Answer: <B>"), _mmlu_record("b", "Answer: C")]
    trained = [_mmlu_record("a", "Answer: B", correct=True), _mmlu_record("b", "Answer: B", correct=True)]
    result = compare_records(base, trained, resamples=100, seed=0)
    assert (result["base"], result["trained"]) == (0.5, 1.0)


def _write_sets(sets_dir: Path) -> None:
    """Four GSM8K rows, two of them answered 7, and four MMLU rows, three of them answered A."""
    sets_dir.mkdir(parents=True, exist_ok=True)
    rows = {
        "gsm8k": [("g0", "7"), ("g1", "8"), ("g2", "7"), ("g3", "9")],
        "mmlu": [("m0", "A"), ("m1", "A"), ("m2", "B"), ("m3", "A")],
    }
    for benchmark, items in rows.items():
        with (sets_dir / f"{benchmark}.jsonl").open("w") as f:
            for item_id, answer in items:
                content = "Pick one.\n\nQ\n\nA. a\nB. b\nC. c\nD. d" if benchmark == "mmlu" else "How many?"
                row = {"id": item_id, "benchmark": benchmark, "subject": "s", "answer": answer}
                f.write(json.dumps({**row, "prompt": [{"role": "user", "content": content}]}) + "\n")
    (sets_dir / SETS_MANIFEST).write_text(json.dumps({"test": True}))


def _fake_serving(port: int) -> list[str]:
    return ["--vllm_command", f"{sys.executable} {FAKE_VLLM}", "--port_base", str(port), "--startup_timeout", "60"]


@pytest.mark.usefixtures("mtx_pythonpath")
def test_general_cli_scores_both_thinking_modes_and_compares(tmp_path: Path):
    sets_dir = tmp_path / "sets"
    _write_sets(sets_dir)

    def run(model: str, port: int) -> Path:
        root = tmp_path / model
        command = [sys.executable, "-m", "mtx.evaluate.general", "run", "--model", model, "--gpus", "0", "--tp", "1"]
        command += [*_fake_serving(port), "--sets_dir", str(sets_dir), "--output_root", str(root)]
        result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)
        assert result.returncode == 0, result.stderr
        return root

    base, trained = run("base", 18811), run("trained", 18821)
    for mode in ("off", "on"):
        report = json.loads((resolve_mode_dir(base, mode) / "report.json").read_text())
        assert report["enable_thinking"] is (mode == "on")
        assert report["report"]["gsm8k"]["accuracy"] == 0.5
        assert report["report"]["mmlu"]["accuracy"] == 0.75
        record = json.loads((resolve_mode_dir(base, mode) / "gsm8k" / "generations.jsonl").read_text().splitlines()[0])
        assert ("</think>" in record["completion"]) is (mode == "on") and record["extracted"] == "7"
    out = tmp_path / "comparison"
    command = [sys.executable, "-m", "mtx.evaluate.general", "compare", "--base_root", str(base)]
    command += ["--trained_root", str(trained), "--output_dir", str(out), "--resamples", "200"]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)
    assert result.returncode == 0, result.stderr
    comparison = json.loads((out / "comparison.json").read_text())["comparison"]
    assert set(comparison) == {f"{b} thinking {m}" for b in BENCHMARKS for m in ("off", "on")}
    assert comparison["mmlu thinking on"]["delta"] == 0.0 and comparison["mmlu thinking on"]["trained"] == 0.75


def _general_runs(*argv: str) -> list:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", default="r")
    add_run_args(parser)
    return build_runs_from_args(parser.parse_args(argv), REPO_ROOT)


def test_general_command_evaluates_every_model_beside_the_base_then_compares():
    ((name, steps),) = _general_runs("general", "--model", "round-2", "--model", "hf://models/org/repo/round-01")
    assert name == "r"
    data, evals, compares = steps
    assert [c.stage for c in data] == ["general-data"] and data[0].gpus == 0
    models = [c.args[c.args.index("--model") + 1] for c in evals]
    assert models == ["nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "round-2", "hf://models/org/repo/round-01"]
    assert all(c.stage == "general-eval" and c.gpus == 1 and c.image == STAGE_IMAGE["general-eval"] for c in evals)
    assert [(c.args[1], c.args[3]) for c in compares] == [(models[0], "round-2"), (models[0], models[2])]
    for call in data + evals + compares:
        args = stages.build_parser().parse_args(call.argv("/runs/r"))
        assert args.stage == call.stage and getattr(args, "thinking", ["off", "on"]) == ["off", "on"]
    ((_, steps),) = _general_runs("general", "--model", "sft", "--base", "org/base", "--thinking", "off")
    assert steps[1][0].args[:2] == ("--model", "org/base") and steps[1][0].args[-2:] == ("--thinking", "off")


def test_a_published_checkpoint_gets_a_readable_tag():
    layout = RunLayout(Path("/runs/r"))
    tag, model = stages.resolve_model(layout, "hf://models/org/velvet/round-02")
    assert (tag, model) == ("org__velvet__round-02", "hf://models/org/velvet/round-02")


@pytest.mark.usefixtures("mtx_pythonpath")
def test_general_stages_on_cpu(tmp_path: Path):
    """general-eval of the base and a round, then general-compare, against stand-in vLLM servers."""
    run_dir = tmp_path / "run"
    layout = RunLayout(run_dir)
    _write_sets(layout.data / stages.GENERAL_SETS)
    save_done(layout.grpo(2), {"checkpoint": "/ckpt/round-02"})

    def run_stage(*argv: str) -> subprocess.CompletedProcess:
        command = [sys.executable, "-m", "launch.stages", "--run_dir", str(run_dir), *argv]
        return subprocess.run(command, capture_output=True, text=True, check=False, timeout=180)

    assert run_stage("general-data").stdout.startswith("skip")
    for i, model in enumerate(("org/base", "round-2")):
        serving = shlex.join(_fake_serving(18831 + 10 * i))
        result = run_stage("general-eval", "--model", model, "--gpus", "0", "--tp", "1", "--endpoint_args", serving)
        assert result.returncode == 0, result.stderr
    run = json.loads((resolve_mode_dir(layout.eval_root("round-02"), "on") / "run.json").read_text())
    assert run["system"] == "/ckpt/round-02"
    assert run_stage("general-eval", "--model", "round-2").stdout.startswith("skip")
    result = run_stage("general-compare", "--base", "org/base", "--model", "round-2")
    assert result.returncode == 0, result.stderr
    comparison = layout.eval_root("round-02") / "general-vs-org__base" / "comparison.json"
    assert json.loads(comparison.read_text())["systems"]["off"] == {"base": "org/base", "trained": "/ckpt/round-02"}
