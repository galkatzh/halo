"""The launch layer: what each tier runs, that every stage call parses on the runner, the platform specs, and the
stage runner end to end on CPU (convert, baseline, sampling and eval against stand-in servers)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest
import yaml
from huggingface_hub import Volume
from launch import bucket_uploads, docker_run, hf_jobs, stages
from launch.plan import (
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
    assert _run_stage(run_dir, "convert", "--build_dir", str(clip_build)).stdout.startswith("skip")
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
