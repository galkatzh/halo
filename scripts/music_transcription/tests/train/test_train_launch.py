"""The launch layer: what each tier runs, that every stage call parses on the runner, the platform specs, and the
stage runner end to end on CPU (convert, baseline, sampling and eval against stand-in servers)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from fnmatch import fnmatch
from functools import partial
from pathlib import Path

import pytest
import yaml
from huggingface_hub import BucketFile, RepoFile, Volume
from launch import bucket_uploads, docker_run, hf_jobs, run_transfer, stages
from launch.plan import (
    GRPO_LORA_RECIPE,
    SFT_RECIPE,
    STAGE_IMAGE,
    TIERS,
    DataSource,
    Overrides,
    StageCall,
    build_pipeline,
    build_runs,
    named_recipe_runs,
    parse_sweep,
    run_pipeline,
)
from mtx.rl.rounds import RunLayout, load_done, save_done
from train_fixtures import FAKE_VLLM, REPO_ROOT

DATA_SOURCES = [
    DataSource(build_dir="/clips/dev-v1"),
    DataSource(build_repo="org/clips", revision="v1"),
    DataSource(data_repo="org/data"),
]


def _calls(steps: list[list[StageCall]]) -> list[StageCall]:
    return [call for step in steps for call in step]


def test_every_stage_has_an_image_and_a_runner():
    assert set(STAGE_IMAGE) == set(stages.STAGES)
    subparsers = next(a for a in stages.build_parser()._actions if a.dest == "stage")
    assert set(subparsers.choices) == set(stages.STAGES)


@pytest.mark.parametrize("tier", sorted(TIERS))
@pytest.mark.parametrize("data", DATA_SOURCES)
def test_every_planned_call_parses_on_the_stage_runner(tier: str, data: DataSource):
    for _, steps in build_runs("r", tier, data, None, REPO_ROOT):
        for call in _calls(steps):
            args = stages.build_parser().parse_args(call.argv("/runs/r"))
            assert args.stage == call.stage
            if call.stage in ("sft", "grpo"):
                assert (REPO_ROOT / args.recipe).is_file()
                assert args.nproc == TIERS[tier].gpus


def test_tier1_chain_and_what_runs_in_the_background():
    steps = build_pipeline(TIERS["tier1"], DATA_SOURCES[0], "base", Overrides())
    shape = [[(c.stage, c.background) for c in step] for step in steps]
    assert shape == [
        [("convert", False)],
        [("sft", False), ("heuristic", True)],
        [("sample", False), ("eval", True)],
        [("grpo", False)],
        [("eval", False)],
    ]
    sample, sft_eval = steps[2]
    assert "--keep_tied_groups" in sample.args and sample.gpus == 2
    assert sft_eval.args[:2] == ("--model", "sft") and steps[4][0].args[:2] == ("--model", "round-1")


def test_full_run_rounds_chain_and_baselines():
    steps = build_pipeline(TIERS["full"], DATA_SOURCES[2], "base-model", Overrides(grpo=("learning_rate=1e-6",)))
    calls = _calls(steps)
    grpo = [c for c in calls if c.stage == "grpo"]
    assert [c.args[1] for c in grpo] == ["1", "2", "3", "4"]
    assert all(c.args[-2:] == ("--set", "learning_rate=1e-6") for c in grpo)
    models = sorted({c.args[1] for c in calls if c.stage == "eval"})
    assert models == ["base-model", "round-1", "round-2", "round-3", "round-4", "sft"]
    no_baselines = _calls(build_pipeline(TIERS["full"], DATA_SOURCES[2], "base-model", Overrides(), baselines=False))
    assert not [c for c in no_baselines if c.stage == "heuristic" or c.args[1:2] == ("base-model",)]


def test_tier0_trains_nothing():
    steps = build_pipeline(TIERS["tier0"], DATA_SOURCES[0], None, Overrides())
    assert {c.stage for c in _calls(steps)} == {"convert", "heuristic", "check-recipes"}
    assert all(c.gpus == 0 for c in _calls(steps))
    with pytest.raises(ValueError, match="nothing to sweep"):
        build_runs("r", "tier0", DATA_SOURCES[0], "sft:learning_rate=1e-4", REPO_ROOT)


def test_sweeps_name_runs_and_only_the_first_does_baselines():
    assert parse_sweep(None) == [("", Overrides())]
    assert parse_sweep("grpo:learning_rate=1e-6,2e-6") == [
        ("-learning_rate-1e-6", Overrides(grpo=("learning_rate=1e-6",))),
        ("-learning_rate-2e-6", Overrides(grpo=("learning_rate=2e-6",))),
    ]
    assert parse_sweep("lora_r=16")[0][1] == Overrides(sft=("lora_r=16",))
    for bad in ("rl:lr=1", "lr", "lr="):
        with pytest.raises(ValueError):
            parse_sweep(bad)
    runs = build_runs("r", "tier2", DATA_SOURCES[0], "grpo:learning_rate=1e-6,2e-6", REPO_ROOT)
    assert [name for name, _ in runs] == ["r-learning_rate-1e-6", "r-learning_rate-2e-6"]
    assert [any(c.stage == "heuristic" for c in _calls(s)) for _, s in runs] == [True, False]


def test_data_source_takes_exactly_one():
    for kwargs in ({}, {"data_repo": "a", "build_dir": "/b"}, {"build_dir": "/b", "revision": "v1"}):
        with pytest.raises(ValueError):
            DataSource(**kwargs)


def test_run_pipeline_waits_on_foreground_and_reports_background_failures_last():
    log = []
    steps = [
        [StageCall("sft", (), 8), StageCall("heuristic", ("bad",), 0, background=True)],
        [StageCall("sample", (), 8)],
    ]

    def wait(call: StageCall) -> None:
        log.append(call.stage)
        if call.args == ("bad",):
            raise RuntimeError("eval crashed")

    with pytest.raises(RuntimeError, match="1 background stage"):
        run_pipeline(steps, lambda call: call, wait)
    assert log == ["sft", "sample", "heuristic"]
    log.clear()
    steps[0][0] = StageCall("sft", ("bad",), 8)
    with pytest.raises(RuntimeError, match="eval crashed"):
        run_pipeline(steps, lambda call: call, wait)
    assert log == ["sft"]  # nothing after a failed foreground stage


def test_recipe_runs_cover_every_training_tier():
    runs = named_recipe_runs()
    assert {(tier, method) for tier, method, _, _ in runs} == {
        (name, method)
        for name, tier in TIERS.items()
        for method, recipe in (("sft", tier.sft_recipe), ("grpo", tier.grpo_recipe))
        if recipe
    }
    assert ("probe", "grpo") not in {(tier, method) for tier, method, _, _ in runs}


def test_run_config_fills_only_keys_the_recipe_declares(tmp_path: Path):
    recipe = REPO_ROOT / TIERS["full"].grpo_recipe
    before = recipe.read_text()
    path = stages.write_run_config(recipe, tmp_path / "c.yaml", {"model_name_or_path": "/p", "dataset": ["/d.jsonl"]})
    config = yaml.safe_load(path.read_text())
    assert config["model_name_or_path"] == "/p" and config["dataset"] == ["/d.jsonl"]
    assert config["max_prompt_length"] == yaml.safe_load(before)["max_prompt_length"]
    assert recipe.read_text() == before
    with pytest.raises(KeyError, match="no_such_key"):
        stages.write_run_config(recipe, tmp_path / "c.yaml", {"no_such_key": 1})


def test_docker_command_mounts_caps_and_passes_the_token_by_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    caps = ["--memory=6g", "--cpus=4"]
    sample = StageCall("sample", ("--round", "1"), 2)
    command = docker_run.build_docker_command(sample, tmp_path / "runs/r", tmp_path, "vllm:img", "0,1", caps)
    assert "hf_secret_value" not in " ".join(command)
    assert command[command.index("HF_TOKEN") - 1] == "-e"
    assert command[command.index("--gpus") + 1] == '"device=0,1"'
    assert set(caps) <= set(command)
    assert "PYTHONPATH=/mtx-code/scripts/music_transcription:/opt/vllm_patches:/opt/nccl_compat" in command
    assert command[-5:] == ["--run_dir", str(tmp_path / "runs/r"), "sample", "--round", "1"]
    convert = StageCall("convert", ("--build_dir", "/clips/b"), 0)
    command = docker_run.build_docker_command(convert, tmp_path / "runs/r", tmp_path, "halo:img", "all", [])
    assert "--gpus" not in command and "/clips/b:/clips/b" in command


def test_hf_jobs_flavors_and_specs():
    assert hf_jobs.resolve_flavor("h200", 8) == "h200x8"
    assert hf_jobs.resolve_flavor("h200", 1) == "h200"
    assert hf_jobs.resolve_flavor("h200", 0) == "cpu-upgrade"
    with pytest.raises(ValueError, match="no HF Jobs flavor"):
        hf_jobs.resolve_flavor("h200", 3)
    code = Volume(type="bucket", source="ns/jobs-artifacts", mount_path="/mtx-code")
    call = StageCall("grpo", ("--round", "2"), 8)
    spec = hf_jobs.build_job_spec(call, "r", code=code, bucket="ns/runs", gpu_flavor="h200")
    assert spec["command"] == [
        "python3",
        "-m",
        "launch.stages",
        "--run_dir",
        "/outputs/runs/r",
        "grpo",
        "--round",
        "2",
    ]
    assert spec["flavor"] == "h200x8" and spec["timeout"] == "8h"
    capped = partial(hf_jobs.build_job_spec, call, "r", code=code, bucket="ns/runs", gpu_flavor="h200")
    assert capped(max_hours=1.25)["timeout"] == "1.25h" and capped(max_hours=30)["timeout"] == "8h"
    assert spec["volumes"][1] == Volume(type="bucket", source="ns/runs", mount_path="/outputs", read_only=False)
    assert spec["env"][bucket_uploads.BUCKET_ENV] == "ns/runs" and spec["env"][bucket_uploads.MOUNT_ENV] == "/outputs"


def test_hf_jobs_refuse_a_run_whose_checkpoints_overflow_private_storage():
    hf_jobs.check_private_storage(1, used_gb=0.5, quota_gb=100)
    with pytest.raises(RuntimeError, match="1 training stages need about 70 GB"):
        hf_jobs.check_private_storage(1, used_gb=65.4, quota_gb=100)
    hf_jobs.check_private_storage(0, used_gb=99, quota_gb=100)
    full = build_runs("r", "full", DataSource(build_dir="/b"), (), REPO_ROOT)
    pending = hf_jobs.list_pending_trainings(full, finished=set())
    assert pending == ["runs/r/sft/done.json", *(f"runs/r/rounds/round-0{i}/train/done.json" for i in range(1, 5))]
    assert hf_jobs.list_pending_trainings(full, finished=set(pending[:2])) == pending[2:]


def test_rounds_extends_a_tier_and_its_last_evals_follow_the_last_round():
    ((_, steps),) = build_runs("r", "rl", DataSource(build_dir="/b"), None, REPO_ROOT, rounds=2)
    grpo = [c.args[c.args.index("--round") + 1] for c in _calls(steps) if c.stage == "grpo"]
    assert grpo == ["1", "2"]
    assert {c.args[1] for c in steps[-1]} == {"round-2"}
    pending = hf_jobs.list_pending_trainings([("r", steps)], finished={"runs/r/sft/done.json"})
    assert pending == ["runs/r/rounds/round-01/train/done.json", "runs/r/rounds/round-02/train/done.json"]
    with pytest.raises(ValueError, match="runs no RL rounds"):
        build_runs("r", "probe", DataSource(build_dir="/b"), None, REPO_ROOT, rounds=2)


def _round_values(steps: list[list[StageCall]], stage: str, flag: str) -> list[str | None]:
    """`flag`'s value on each round's `stage` call, None where the call does not pass it."""
    args = [c.args for c in _calls(steps) if c.stage == stage]
    return [a[a.index(flag) + 1] if flag in a else None for a in args]


def test_temperatures_are_one_for_every_round_or_one_per_round():
    data = DataSource(build_dir="/b")
    ((_, steps),) = build_runs("r", "rl", data, None, REPO_ROOT, rounds=2, temperatures=(1.0, 0.7))
    assert _round_values(steps, "sample", "--temperature") == ["1.0", "0.7"]
    ((_, steps),) = build_runs("r", "rl", data, None, REPO_ROOT, rounds=3, temperatures=(0.7,))
    assert _round_values(steps, "sample", "--temperature") == ["0.7", "0.7", "0.7"]
    ((_, steps),) = build_runs("r", "rl", data, None, REPO_ROOT, rounds=2)
    assert _round_values(steps, "sample", "--temperature") == ["1.0", "1.0"]
    with pytest.raises(ValueError, match="2 values of temperature for 3 RL rounds"):
        build_runs("r", "rl", data, None, REPO_ROOT, rounds=3, temperatures=(1.0, 0.7))
    with pytest.raises(ValueError, match="above 0"):
        build_runs("r", "rl", data, None, REPO_ROOT, temperatures=(0.0,))
    with pytest.raises(ValueError, match="runs no RL rounds"):
        build_runs("r", "probe", data, None, REPO_ROOT, temperatures=(0.7,))


def test_the_final_model_reproduces_from_one_tier_command():
    """Round 1 sampled at 1.0 and round 2 at 0.7, both trained with the recipe's loss, on top of the SFT tier."""
    args = hf_jobs.parse_args(
        ["--bucket", "ns/b", "--run_name", "r", "tier", "rl", "--build_dir", "/b", "--rounds", "2"]
        + ["--temperature", "1.0", "0.7"]
    )
    ((name, steps),) = hf_jobs.build_runs_from_args(args, REPO_ROOT)
    assert name == "r"
    assert _round_values(steps, "sample", "--temperature") == ["1.0", "0.7"]
    assert _round_values(steps, "grpo", "--loss_type") == [None, None]
    assert {c.args[1] for c in steps[-1]} == {"round-2"}
    assert {c.args[c.args.index("--eval_set") + 1] for c in steps[-1]} == {"val", "eval-mini", "eval-full"}


def test_loss_types_reach_each_round_and_parse_on_the_stage_runner():
    data = DataSource(build_dir="/b")
    loss_types = ("grpo", "grpo", "dr_grpo")
    ((_, steps),) = build_runs("r", "rl", data, None, REPO_ROOT, rounds=3, loss_types=loss_types)
    assert _round_values(steps, "grpo", "--loss_type") == list(loss_types)
    for call in _calls(steps):
        args = stages.build_parser().parse_args(call.argv("/runs/r"))
        if call.stage == "grpo":
            assert args.loss_type == loss_types[args.round - 1]
    ((_, steps),) = build_runs("r", "rl", data, None, REPO_ROOT, rounds=2, loss_types=("dr_grpo",))
    assert _round_values(steps, "grpo", "--loss_type") == ["dr_grpo", "dr_grpo"]
    with pytest.raises(ValueError, match="2 values of loss_type for 3 RL rounds"):
        build_runs("r", "rl", data, None, REPO_ROOT, rounds=3, loss_types=("grpo", "dr_grpo"))


def test_a_finished_round_refuses_other_sampling_or_loss_settings(tmp_path: Path):
    layout = RunLayout(tmp_path / "run")
    save_done(layout.samples(1), {"policy": "/p", "sampling": {"k": 8, "temperature": 1.0}})
    sample = ["--run_dir", str(layout.root), "sample", "--round", "1"]
    stages.main([*sample, "--temperature", "1.0"])  # skipped: drawn as asked
    with pytest.raises(ValueError, match="sampled at temperature 1.0, and this run asks 0.7"):
        stages.main([*sample, "--temperature", "0.7"])

    grpo = ["--run_dir", str(layout.root), "grpo", "--round", "1", "--recipe", GRPO_LORA_RECIPE]
    stages.write_run_config(REPO_ROOT / GRPO_LORA_RECIPE, layout.configs / "round-01-grpo.yaml", {})
    save_done(layout.grpo(1), {"checkpoint": "hf://models/ns/m/round-01"})
    stages.main(grpo)  # skipped: the recipe's loss, as the round trained
    stages.main([*grpo, "--loss_type", "grpo"])
    with pytest.raises(ValueError, match="trains with loss_type grpo .* this run asks dr_grpo"):
        stages.main([*grpo, "--loss_type", "dr_grpo"])
    with pytest.raises(ValueError, match="as --loss_type"):
        stages.main([*grpo, "--set", "loss_type=dr_grpo"])


class _TrainingStarted(Exception):
    pass


def test_a_round_trains_with_the_loss_type_its_config_records(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    layout = RunLayout(tmp_path / "run")
    save_done(layout.grpo(2), {"checkpoint": "hf://models/ns/m/round-02"})
    save_done(layout.samples(3), {"policy": "hf://models/ns/m/round-02", "sampling": {"temperature": 0.7}})

    def start(command: list[str], *, cwd: Path | None = None) -> None:
        raise _TrainingStarted(command)

    monkeypatch.setattr(stages, "run_command", start)
    monkeypatch.setattr(stages, "fetch_checkpoint", lambda checkpoint: f"/local/{checkpoint.rsplit('/', 1)[-1]}")
    grpo = ["--run_dir", str(layout.root), "grpo", "--round", "3", "--recipe", GRPO_LORA_RECIPE]
    with pytest.raises(_TrainingStarted):
        stages.main([*grpo, "--loss_type", "dr_grpo"])
    config = yaml.safe_load((layout.configs / "round-03-grpo.yaml").read_text())
    assert (config["loss_type"], config["model_name_or_path"]) == ("dr_grpo", "/local/round-02")
    # An interrupted dr_grpo round never resumes under the recipe's loss.
    with pytest.raises(ValueError, match="trains with loss_type dr_grpo"):
        stages.main(grpo)


def test_sft_can_start_from_a_published_round_on_other_rows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    layout = RunLayout(tmp_path / "run")

    def start(command: list[str], *, cwd: Path | None = None) -> None:
        raise _TrainingStarted(command)

    monkeypatch.setattr(stages, "run_command", start)
    monkeypatch.setattr(stages, "fetch_checkpoint", lambda checkpoint: f"/local/{checkpoint.rsplit('/', 1)[-1]}")
    sft = ["--run_dir", str(layout.root), "sft", "--recipe", SFT_RECIPE]
    with pytest.raises(_TrainingStarted):
        stages.main([*sft, "--rows", "sheet_sft.jsonl", "--init", "hf://models/ns/m/round-02"])
    config = yaml.safe_load((layout.configs / "sft.yaml").read_text())
    assert config["model_name_or_path"] == "/local/round-02"
    assert config["dataset"] == [str(layout.data / "sheet_sft.jsonl")]
    # Without --init the recipe's own model stays.
    shutil.rmtree(layout.root)
    with pytest.raises(_TrainingStarted):
        stages.main(sft)
    config = yaml.safe_load((layout.configs / "sft.yaml").read_text())
    recipe = yaml.safe_load((REPO_ROOT / SFT_RECIPE).read_text())
    assert config["model_name_or_path"] == recipe["model_name_or_path"]
    assert config["dataset"] == [str(layout.data / stages.SFT_ROWS)]


def test_sheet_eval_grades_a_model_or_the_quantizer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    layout = RunLayout(tmp_path / "run")
    commands = []
    monkeypatch.setattr(stages, "run_command", lambda command, *, cwd=None: commands.append(command))
    monkeypatch.setattr(stages, "fetch_checkpoint", lambda checkpoint: f"/local/{checkpoint.rsplit('/', 1)[-1]}")
    run = ["--run_dir", str(layout.root), "sheet-eval", "--eval_set", "sheet-test"]
    stages.main([*run, "--model", "hf://models/ns/m/round-02", "--tp", "1"])
    stages.main([*run, "--model", "quantizer"])
    model_run, quantizer_run = commands
    assert model_run[model_run.index("--model") + 1] == "/local/round-02"
    assert model_run[model_run.index("--output_dir") + 1] == str(layout.eval_dir("ns__m__round-02", "sheet-test"))
    assert model_run[model_run.index("--eval_set") + 1] == str(layout.data / "eval" / "sheet-test.jsonl")
    assert "--quantizer" in quantizer_run and "--model" not in quantizer_run
    assert quantizer_run[quantizer_run.index("--output_dir") + 1] == str(layout.eval_dir("quantizer", "sheet-test"))
    # A finished grading is skipped.
    (layout.eval_dir("quantizer", "sheet-test") / "report.json").parent.mkdir(parents=True)
    (layout.eval_dir("quantizer", "sheet-test") / "report.json").write_text("{}")
    stages.main([*run, "--model", "quantizer"])
    assert len(commands) == 2


def test_modal_command_builds_the_runs_hf_jobs_would():
    pytest.importorskip("modal")
    modal_app = pytest.importorskip("launch.modal_app")
    words = ["tier", "rl", "--build_dir", "/vol/clips/b", "--rounds", "3", "--temperature", "1.0", "0.7", "0.7"]
    words += ["--loss_type", "grpo", "grpo", "dr_grpo"]
    on_modal = modal_app.build_runs_from_args(
        modal_app.parse_command(" ".join(["--run_name", "r", *words])), REPO_ROOT
    )
    on_hf = hf_jobs.build_runs_from_args(
        hf_jobs.parse_args(["--bucket", "ns/b", "--run_name", "r", *words]), REPO_ROOT
    )
    assert on_modal == on_hf
    general = ["general", "--model", "hf://models/ns/m/round-02", "--eval_gpus", "1"]
    on_modal = modal_app.build_runs_from_args(
        modal_app.parse_command(" ".join(["--run_name", "g", *general])), REPO_ROOT
    )
    on_hf = hf_jobs.build_runs_from_args(
        hf_jobs.parse_args(["--bucket", "ns/b", "--run_name", "g", *general]), REPO_ROOT
    )
    assert on_modal == on_hf and {c.stage for c in _calls(on_modal[0][1])} >= {"general-data", "general-eval"}
    stage = modal_app.parse_command("--run_name r stage --stage_gpus 2 -- eval --model round-2 --eval_set val")
    ((_, [[call]]),) = modal_app.build_runs_from_args(stage, REPO_ROOT)
    assert (call.stage, call.gpus, call.args) == ("eval", 2, ("--model", "round-2", "--eval_set", "val"))
    assert modal_app.resolve_timeout_s(call) == 4 * 3600
    assert modal_app.resolve_timeout_s(StageCall("convert", (), 0)) == 2 * 3600


def test_run_transfer_keeps_small_state_through_a_round():
    paths = [
        "data/sft.jsonl",
        "configs/round-02-grpo.yaml",
        "configs/round-03-grpo.yaml",
        "sft/done.json",
        "sft/checkpoint-111/model.safetensors",
        "rounds/round-02/train/done.json",
        "rounds/round-02/train/checkpoint-128/model-00001-of-00013.safetensors",
        "rounds/round-03/sample/done.json",
        "rounds/round-03/train/done.json",
        "rounds/round-03/train/checkpoint-128/config.json",
        "eval/round-02/eval-full/report.json",
        "eval/round-03/eval-full/report.json",
        "eval/round-03@retry3-t0.5/eval-full/report.json",
        "hub/ns__m/round-02/config.json",
    ]
    kept = [
        "configs/round-02-grpo.yaml",
        "data/sft.jsonl",
        "eval/round-02/eval-full/report.json",
        "rounds/round-02/train/done.json",
        "sft/done.json",
    ]
    assert run_transfer.select_run_state(paths, 2) == kept
    assert run_transfer.select_run_state(paths, 2, next_round_samples=True) == sorted(
        [*kept, "rounds/round-03/sample/done.json"]
    )


def test_run_transfer_needs_published_policies_and_matching_next_samples():
    state = {
        "sft/done.json": {"checkpoint": "hf://models/ns/m/sft"},
        "rounds/round-01/train/done.json": {"checkpoint": "hf://models/ns/m/round-01"},
        "rounds/round-02/train/done.json": {"checkpoint": "hf://models/ns/m/round-02"},
        "rounds/round-03/sample/done.json": {"policy": "hf://models/ns/m/round-02"},
    }
    run_transfer.verify_transferable(state, 2)
    with pytest.raises(ValueError, match="round 3's samples come from"):
        run_transfer.verify_transferable({**state, "rounds/round-03/sample/done.json": {"policy": "/x"}}, 2)
    unpublished = {**state, "rounds/round-02/train/done.json": {"checkpoint": "/outputs/runs/r/ckpt"}}
    with pytest.raises(ValueError, match="publish it first"):
        run_transfer.verify_transferable(unpublished, 2)
    with pytest.raises(FileNotFoundError, match="round-03/train has not finished"):
        run_transfer.verify_transferable(state, 3)


def _bucket(tmp_path: Path) -> tuple[Path, Path, float]:
    """A mount with an old file, a link, and two files a stage wrote: (mount, run dir, stage start)."""
    mount, run = tmp_path / "outputs", tmp_path / "outputs" / "runs" / "r"
    (run / "sft" / "checkpoint-150").mkdir(parents=True)
    (run / "data.jsonl").write_text("old")
    os.utime(run / "data.jsonl", (1000.0, 1000.0))
    started = (run / "data.jsonl").stat().st_mtime + 3600
    for name, size in (("model.safetensors", 7), ("done.json", 2)):
        (run / "sft" / "checkpoint-150" / name).write_bytes(b"x" * size)
        os.utime(run / "sft" / "checkpoint-150" / name, (started + 60, started + 60))
    (run / "sft" / "latest").symlink_to(run / "sft" / "checkpoint-150")
    return mount, run, started


class _DirBucket:
    """The Hub's bucket API over a local directory: `sync_bucket` both ways, `list_bucket_tree`. `lose` names files
    an upload drops, as a lossy transfer would."""

    def __init__(self, root: Path, lose: tuple[str, ...] = ()) -> None:
        self.root, self.lose = root, lose

    def _local(self, uri: str) -> Path:
        return self.root / uri.removeprefix("hf://buckets/ns/b/")

    def sync_bucket(self, source: str, dest: str, *, delete: bool = False) -> None:
        upload = dest.startswith("hf://")
        src, dst = (Path(source), self._local(dest)) if upload else (self._local(source), Path(dest))
        files = {p.relative_to(src): p for p in src.rglob("*") if p.is_file()} if src.exists() else {}
        for rel, path in files.items():
            if not (upload and rel.name in self.lose):
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dst / rel)
        if delete and dst.exists():
            for p in [p for p in dst.rglob("*") if p.is_file() and p.relative_to(dst) not in files]:
                p.unlink()

    def list_bucket_tree(self, bucket: str, prefix: str, *, recursive: bool):
        for p in sorted((self.root / prefix).rglob("*")):
            if p.is_file():
                path = p.relative_to(self.root).as_posix()
                yield BucketFile(type="file", path=path, size=p.stat().st_size, xetHash="")


def _on_hf_jobs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    mount = tmp_path / "outputs"
    monkeypatch.setenv(bucket_uploads.BUCKET_ENV, "ns/b")
    monkeypatch.setenv(bucket_uploads.MOUNT_ENV, str(mount))
    monkeypatch.setattr(bucket_uploads, "STAGING_ROOT", tmp_path / "staging")
    return mount


def test_training_off_hf_jobs_writes_its_output_dir_in_place(tmp_path: Path):
    target = tmp_path / "runs" / "r" / "sft"
    assert bucket_uploads.open_staging_dir(target, api=None) == target
    bucket_uploads.publish_staging_dir(target, target, api=None)  # one directory: nothing to publish


def test_training_on_hf_jobs_resumes_from_the_bucket_and_mirrors_back(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mount = _on_hf_jobs(monkeypatch, tmp_path)
    api = _DirBucket(tmp_path / "bucket")
    earlier = tmp_path / "bucket" / "runs" / "r" / "sft" / "checkpoint-50"
    earlier.mkdir(parents=True)
    (earlier / "trainer_state.json").write_text("{}")
    target = mount / "runs" / "r" / "sft"
    staging = bucket_uploads.open_staging_dir(target, api=api)
    assert staging == tmp_path / "staging" / "runs" / "r" / "sft"
    assert (staging / "checkpoint-50" / "trainer_state.json").exists()  # a rerun resumes from it
    # Training saves step 100 the way Halo does (a streamed shard renamed into place) and rotates step 50 out.
    (staging / "checkpoint-100").mkdir()
    (staging / "checkpoint-100" / "model-streaming-00001.safetensors").write_bytes(b"w" * 9)
    (staging / "checkpoint-100" / "model-streaming-00001.safetensors").rename(
        staging / "checkpoint-100" / "model-00001-of-00001.safetensors"
    )
    shutil.rmtree(staging / "checkpoint-50")
    bucket_uploads.publish_staging_dir(staging, target, api=api)
    held = sorted(
        p.relative_to(tmp_path / "bucket").as_posix() for p in (tmp_path / "bucket").rglob("*") if p.is_file()
    )
    assert held == ["runs/r/sft/checkpoint-100/model-00001-of-00001.safetensors"]


def test_a_lossy_publish_raises_naming_the_missing_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mount = _on_hf_jobs(monkeypatch, tmp_path)
    api = _DirBucket(tmp_path / "bucket", lose=("model-00001-of-00002.safetensors",))
    staging = bucket_uploads.open_staging_dir(mount / "runs" / "r" / "sft", api=api)
    (staging / "checkpoint-10").mkdir()
    for i in (1, 2):
        (staging / "checkpoint-10" / f"model-0000{i}-of-00002.safetensors").write_bytes(b"w")
    with pytest.raises(RuntimeError, match=r"missing \['checkpoint-10/model-00001-of-00002.safetensors'\]"):
        bucket_uploads.publish_staging_dir(staging, mount / "runs" / "r" / "sft", api=api)


class _DirRepo:
    """A Hub model repo kept in a directory: upload_folder copies what the ignore patterns let through."""

    def __init__(self, root: Path, lose: str | None = None) -> None:
        self.root, self.lose = root, lose

    def upload_folder(self, *, folder_path, repo_id, path_in_repo, ignore_patterns):
        for path in Path(folder_path).rglob("*"):
            rel = path.relative_to(folder_path).as_posix()
            if path.is_file() and rel != self.lose and not any(fnmatch(rel, p) for p in ignore_patterns):
                (self.root / repo_id / path_in_repo / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, self.root / repo_id / path_in_repo / rel)

    def list_repo_tree(self, repo_id, *, path_in_repo, recursive):
        base = self.root / repo_id
        for path in sorted((base / path_in_repo).rglob("*")):
            if path.is_file():
                yield RepoFile(path=path.relative_to(base).as_posix(), size=path.stat().st_size, oid="", blobId="")


def _finished_sft(run: Path) -> Path:
    checkpoint = run / "sft" / "checkpoint-9"
    checkpoint.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "README.md"):
        (checkpoint / name).write_text("{}")
    (checkpoint / "trainer_state.json").write_text('{"log_history": []}')
    (checkpoint / "model.safetensors").write_bytes(b"w" * 7)
    (checkpoint / "resume_adapter").mkdir()
    (checkpoint / "resume_adapter" / "adapter_model.safetensors").write_bytes(b"a")
    save_done(run / "sft", {"checkpoint": str(checkpoint)})
    return checkpoint


def test_publish_model_moves_the_servable_files_to_the_repo_and_points_the_run_there(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    hub = _DirRepo(tmp_path / "hub")
    monkeypatch.setattr(stages, "HfApi", lambda: hub)
    checkpoint = _finished_sft(tmp_path / "run")
    stages.main(["--run_dir", str(tmp_path / "run"), "publish-model", "--model", "sft", "--repo", "ns/m"])
    held = sorted(p.relative_to(tmp_path / "hub").as_posix() for p in (tmp_path / "hub").rglob("*") if p.is_file())
    assert held == [
        f"ns/m/sft/{n}"
        for n in ("chat_template.jinja", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
    ]
    assert load_done(tmp_path / "run" / "sft")["checkpoint"] == "hf://models/ns/m/sft"
    assert not checkpoint.exists()
    fetched = []
    monkeypatch.setattr(stages, "snapshot_download", lambda repo, **kw: fetched.append((repo, kw)))
    _, model = stages.resolve_model(RunLayout(tmp_path / "run"), "sft")
    assert stages.fetch_checkpoint(model) == str(stages.HUB_CHECKPOINT_ROOT / "ns__m" / "sft")
    assert fetched == [("ns/m", {"allow_patterns": ["sft/*"], "local_dir": stages.HUB_CHECKPOINT_ROOT / "ns__m"})]
    assert stages.fetch_checkpoint("/outputs/runs/r/sft/checkpoint-9") == "/outputs/runs/r/sft/checkpoint-9"


def test_publish_model_keeps_the_run_copy_when_the_repo_lacks_a_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(stages, "HfApi", lambda: _DirRepo(tmp_path / "hub", lose="model.safetensors"))
    checkpoint = _finished_sft(tmp_path / "run")
    with pytest.raises(RuntimeError, match="model.safetensors"):
        stages.main(["--run_dir", str(tmp_path / "run"), "publish-model", "--model", "sft", "--repo", "ns/m"])
    assert load_done(tmp_path / "run" / "sft")["checkpoint"] == str(checkpoint)
    assert (checkpoint / "model.safetensors").exists()


def test_bucket_uploads_wait_until_every_written_file_lands_at_its_size(tmp_path: Path):
    mount, run, started = _bucket(tmp_path)
    ckpt = "runs/r/sft/checkpoint-150"
    # The bucket fills over three polls: nothing, a torn shard, then everything.
    polls = iter([{}, {f"{ckpt}/model.safetensors": 3, f"{ckpt}/done.json": 2}])
    full = {f"{ckpt}/model.safetensors": 7, f"{ckpt}/done.json": 2}
    asked = []

    def remote_sizes(paths):
        asked.append(sorted(paths))
        return next(polls, full)

    sleeps = []
    n = bucket_uploads.wait_for_uploads(
        run, started, mount=mount, remote_sizes=remote_sizes, timeout_s=60, sleep=sleeps.append
    )
    assert n == 2 and len(sleeps) == 2
    assert asked[0] == [f"{ckpt}/done.json", f"{ckpt}/model.safetensors"]  # not the old file, not the link


def test_bucket_uploads_time_out_naming_what_is_missing(tmp_path: Path):
    mount, run, started = _bucket(tmp_path)
    ticks = iter(range(0, 1000, 30))
    with pytest.raises(TimeoutError, match=r"lacks 1 of 2 files.*model\.safetensors"):
        bucket_uploads.wait_for_uploads(
            run,
            started,
            mount=mount,
            remote_sizes=lambda paths: {"runs/r/sft/checkpoint-150/done.json": 2},
            timeout_s=100,
            clock=lambda: next(ticks),
            sleep=lambda s: None,
        )


def test_hf_jobs_dry_run_prints_every_job_and_touches_no_network(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    def refuse(*args, **kwargs):
        raise AssertionError("a dry run reached the network")

    for name in ("run_job", "sync_job_volume", "get_token", "wait_for_job", "inspect_job"):
        monkeypatch.setattr(hf_jobs, name, refuse)
    hf_jobs.main(["--bucket", "ns/b", "--run_name", "r", "--dry_run", "tier", "tier2", "--build_repo", "org/clips"])
    printed = capsys.readouterr().out
    expected = len(_calls(build_runs("r", "tier2", DATA_SOURCES[1], None, REPO_ROOT)[0][1]))
    assert printed.count('"image"') == expected
    assert '"HF_TOKEN": "<local token>"' in printed


def test_modal_app_defines_its_functions():
    modal = pytest.importorskip("modal")
    modal_app = pytest.importorskip("launch.modal_app")
    for name in ("run_halo_gpu", "run_vllm_gpu", "run_cpu", "orchestrate"):
        assert isinstance(getattr(modal_app, name), modal.Function)
    assert set(modal_app.RECIPES) == {recipe for _, _, recipe, _ in named_recipe_runs()}


def _run_stage(run_dir: Path, *argv: str) -> subprocess.CompletedProcess:
    command = [sys.executable, "-m", "launch.stages", "--run_dir", str(run_dir), *argv]
    return subprocess.run(command, capture_output=True, text=True, check=False, timeout=180)


@pytest.mark.usefixtures("mtx_pythonpath")
def test_stage_runner_chain_on_cpu(clip_build: Path, tmp_path: Path):
    """convert -> heuristic -> sample (round 1 from the SFT export) -> eval, against stand-in vLLM servers."""
    run_dir = tmp_path / "run"
    layout = RunLayout(run_dir)
    fake = f"--vllm_command '{sys.executable} {FAKE_VLLM}' --port_base 18791 --startup_timeout 60"
    convert_args = "--rl_fraction 0.5"
    result = _run_stage(run_dir, "convert", "--build_dir", str(clip_build), "--convert_args", convert_args)
    assert result.returncode == 0, result.stderr
    assert "skip:" in _run_stage(run_dir, "convert", "--build_dir", str(clip_build)).stdout
    result = _run_stage(run_dir, "heuristic", "--eval_set", "eval-mini")
    assert result.returncode == 0, result.stderr
    report = json.loads((layout.eval_dir("heuristic", "eval-mini") / "report.json").read_text())
    assert report["report"]["overall"]["note_f1"] == 1.0

    sample = ("sample", "--round", "1", "--prompts_per_round", "4", "--k", "3", "--gpus", "0", "--tp", "1")
    assert "has no done.json" in _run_stage(run_dir, *sample, "--endpoint_args", fake).stderr
    save_done(layout.sft, {"checkpoint": "/ckpt/sft-export"})
    result = _run_stage(run_dir, *sample, "--endpoint_args", fake)
    assert result.returncode == 0, result.stderr
    done = load_done(layout.samples(1))
    assert done["policy"] == "/ckpt/sft-export" and done["n_prompts"] == 4 and done["n_groups_kept"] == 4
    assert len((layout.samples(1) / "grpo.jsonl").read_text().splitlines()) == 4
    assert _run_stage(run_dir, *sample).stdout.startswith("skip")

    evaluate = ("eval", "--model", "sft", "--eval_set", "eval-mini", "--gpus", "0", "--tp", "1")
    result = _run_stage(run_dir, *evaluate, "--endpoint_args", fake)
    assert result.returncode == 0, result.stderr
    run = json.loads((layout.eval_dir("sft", "eval-mini") / "run.json").read_text())
    assert run["system"] == "/ckpt/sft-export"
    assert "has not finished" in _run_stage(run_dir, "eval", "--model", "round-1", "--eval_set", "eval-mini").stderr
