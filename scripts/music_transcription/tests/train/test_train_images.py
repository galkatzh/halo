"""The code that runs in the images, run there: tier 0 in the Halo image, sampling and eval in the vLLM image, and the
thinking-off template contract on the real tokenizer. Needs Docker and the pulled images, so it runs only with
MTX_TEST_IMAGES=1; the template check also needs MTX_TEST_TOKENIZER (a local copy of the model's tokenizer files).
Containers run one at a time under MTX_TEST_DOCKER_ARGS (default: 6 GB, 4 CPUs) as the calling user.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest
from launch import docker_run
from launch.plan import HALO_IMAGES, IMAGE_CODE_ROOT, IMAGE_PYTHONPATH
from mtx.rl.rounds import RunLayout, load_done, save_done
from train_fixtures import REPO_ROOT

pytestmark = pytest.mark.skipif(os.environ.get("MTX_TEST_IMAGES") != "1", reason="set MTX_TEST_IMAGES=1 to run")

DOCKER_CAPS = os.environ.get("MTX_TEST_DOCKER_ARGS", "--memory=6g --memory-swap=6g --cpus=4")
TESTS_IN_IMAGE = f"{IMAGE_CODE_ROOT}/scripts/music_transcription/tests/train"
FAKE_IN_IMAGE = f"python3 {TESTS_IN_IMAGE}/fake_vllm_server.py"


def _docker_run(tmp_path: Path, *argv: str) -> None:
    caps = f"{DOCKER_CAPS} --user {os.getuid()}:{os.getgid()}"
    docker_run.main(["--scratch", str(tmp_path), "--run_name", "r", "--docker_args", caps, *argv])


def test_tier0_runs_in_the_halo_image(clip_build: Path, tmp_path: Path):
    _docker_run(tmp_path, "tier", "tier0", "--build_dir", str(clip_build))
    layout = RunLayout(tmp_path / "runs" / "r")
    assert json.loads((layout.data / "manifest.json").read_text())["counts"]["sft"]
    report = json.loads((layout.eval_dir("heuristic", "eval-mini") / "report.json").read_text())
    assert report["report"]["overall"]["note_f1"] == 1.0


def test_sampling_and_eval_run_in_the_vllm_image(clip_build: Path, tmp_path: Path):
    convert = ["convert", "--build_dir", str(clip_build), "--convert_args", "--rl_fraction 0.5"]
    _docker_run(tmp_path, "stage", "--stage_gpus", "0", "--", *convert)
    layout = RunLayout(tmp_path / "runs" / "r")
    save_done(layout.sft, {"checkpoint": "/ckpt/sft-export"})
    endpoint = f"--vllm_command '{FAKE_IN_IMAGE}' --startup_timeout 120"
    sample = ["sample", "--round", "1", "--prompts_per_round", "4", "--k", "3", "--gpus", "0", "--tp", "1"]
    _docker_run(tmp_path, "stage", "--stage_gpus", "0", "--", *sample, "--endpoint_args", endpoint)
    assert load_done(layout.samples(1))["n_groups_kept"] == 4
    evaluate = ["eval", "--model", "sft", "--eval_set", "eval-mini", "--gpus", "0", "--tp", "1"]
    _docker_run(tmp_path, "stage", "--stage_gpus", "0", "--", *evaluate, "--endpoint_args", endpoint)
    assert json.loads((layout.eval_dir("sft", "eval-mini") / "report.json").read_text())["report"]["overall"]["n"] == 5


@pytest.mark.skipif(not os.environ.get("MTX_TEST_TOKENIZER"), reason="set MTX_TEST_TOKENIZER to a tokenizer dir")
def test_training_renders_continue_the_served_prompt():
    tokenizer = Path(os.environ["MTX_TEST_TOKENIZER"]).resolve()
    pythonpath = f"{TESTS_IN_IMAGE}:{IMAGE_CODE_ROOT}/scripts/music_transcription:{IMAGE_PYTHONPATH['halo']}"
    command = ["docker", "run", "--rm", *shlex.split(DOCKER_CAPS), "-e", f"PYTHONPATH={pythonpath}"]
    command += ["-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HF_HUB_OFFLINE=1"]
    command += [
        "-v",
        f"{REPO_ROOT}:{IMAGE_CODE_ROOT}:ro",
        "-v",
        f"{tokenizer}:/tokenizer:ro",
        "--entrypoint",
        "python3",
    ]
    command += [HALO_IMAGES["hopper"], f"{TESTS_IN_IMAGE}/image_template_check.py", "/tokenizer"]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=600)
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stderr[-3000:]
