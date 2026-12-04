"""Modal app of the music-transcription runs: every stage in its own container of Halo's or vLLM's image, one
Volume holding every run, the Hub token from a Modal secret, the run itself driven by a CPU function on Modal.

  cd scripts/music_transcription
  modal run --detach -m launch.modal_app --command "--run_name t1 tier tier1 --build_repo <org>/<clip build>"
  modal run -m launch.modal_app --command "--run_name t1 stage --stage_gpus 2 -- eval --model sft --eval_set val"
--command takes what launch.hf_jobs takes after its own flags (`launch.plan.add_run_args`); a --build_dir is a path
on the Volume, under /vol. Read at import, so set them alike for every `modal run` of one run: MTX_MODAL_GPU (H100,
H200 or B200; default H200), MTX_MODAL_VOLUME (default mtx-runs), MTX_MODAL_HF_SECRET (a secret holding HF_TOKEN;
default none, so public downloads run anonymously and the Hub-writing stages fail for want of a token) and
MTX_MODAL_STAGE_TIMEOUT_H (a cap on each container's timeout, in hours, over the stage's own; default 24, Modal's
maximum). Rerunning a command resumes its run: finished stages are skipped. Use Modal's image builder 2025.06 or
newer, which keeps its runtime apart from the images' Python packages.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

import modal

from launch.plan import (
    GPU_ARCH,
    HALO_IMAGES,
    IMAGE_CODE_ROOT,
    IMAGE_PYTHONPATH,
    TIERS,
    VLLM_IMAGE,
    StageCall,
    add_run_args,
    build_runs_from_args,
    run_pipeline,
)

GPU_TYPE = os.environ.get("MTX_MODAL_GPU", "H200")
VOLUME_NAME = os.environ.get("MTX_MODAL_VOLUME", "mtx-runs")
HF_SECRET_NAME = os.environ.get("MTX_MODAL_HF_SECRET", "")
STAGE_TIMEOUT_S = round(float(os.environ.get("MTX_MODAL_STAGE_TIMEOUT_H", "24")) * 3600)
VOLUME_ROOT = "/vol"
REPO_ROOT = Path(__file__).resolve().parents[3]
MTX_DIR = "scripts/music_transcription"
RECIPES = sorted({p for tier in TIERS.values() for p in (tier.sft_recipe, tier.grpo_recipe) if p})
DAY_S = 24 * 3600  # Modal's cap on a function's timeout
MODAL_DEPS_DIR = "/opt/modal_deps"


def _build_image(kind: str) -> modal.Image:
    """The image as published, its entrypoint cleared, with this checkout's mtx code and recipes at IMAGE_CODE_ROOT."""
    tag = VLLM_IMAGE if kind == "vllm" else HALO_IMAGES[GPU_ARCH[GPU_TYPE]]
    # Modal starts its runtime with `python`; the vLLM image ships `python3` only.
    setup = ['RUN command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python']
    if kind == "vllm":
        # Modal mounts its client at /pkg but not the client's dependencies: the Halo image ships them, the vLLM image
        # does not. A .pth file puts them after the image's own packages, so vLLM keeps every version it pins.
        setup.append(
            f'RUN python3 -m pip install --no-cache-dir --target {MODAL_DEPS_DIR} "modal=={modal.__version__}"'
            f" && echo {MODAL_DEPS_DIR} > \"$(python3 -c 'import site; print(site.getsitepackages()[0])')/zz-modal-deps.pth\""
        )
    image = (
        modal.Image.from_registry(tag, setup_dockerfile_commands=setup)
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": f"{IMAGE_CODE_ROOT}/{MTX_DIR}:{IMAGE_PYTHONPATH[kind]}",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": f"{VOLUME_ROOT}/hf",
                "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
            }
        )
    )
    for recipe in RECIPES:
        image = image.add_local_file(REPO_ROOT / recipe, f"{IMAGE_CODE_ROOT}/{recipe}")
    return image.add_local_dir(
        REPO_ROOT / MTX_DIR, f"{IMAGE_CODE_ROOT}/{MTX_DIR}", ignore=["**/__pycache__", "tests/**", "**/.pytest_cache"]
    )


# The checkout's code reaches the containers through the images only, as it does on every other platform.
app = modal.App("mtx-transcription", include_source=False)
halo_image = _build_image("halo")
vllm_image = _build_image("vllm")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
secrets = [modal.Secret.from_name(HF_SECRET_NAME)] if HF_SECRET_NAME else []
stage_settings = {"volumes": {VOLUME_ROOT: volume}, "secrets": secrets, "timeout": min(STAGE_TIMEOUT_S, DAY_S)}


def _run_stage(argv: list[str]) -> None:
    """Run the stage runner on the Volume: see the latest commits first, commit what the stage wrote even if it
    failed (sft and grpo resume from it)."""
    volume.reload()
    try:
        subprocess.run(["python3", "-m", "launch.stages", *argv], check=True)
    finally:
        volume.commit()


@app.function(image=halo_image, gpu=f"{GPU_TYPE}:8", **stage_settings)
def run_halo_gpu(argv: list[str]) -> None:
    _run_stage(argv)


@app.function(image=vllm_image, gpu=f"{GPU_TYPE}:8", **stage_settings)
def run_vllm_gpu(argv: list[str]) -> None:
    _run_stage(argv)


@app.function(image=halo_image, cpu=8, memory=32768, **stage_settings)
def run_cpu(argv: list[str]) -> None:
    _run_stage(argv)


def resolve_timeout_s(call: StageCall) -> int:
    """The call's container timeout: the stage's own, capped by MTX_MODAL_STAGE_TIMEOUT_H and Modal's one day."""
    return min(call.timeout_hours * 3600, STAGE_TIMEOUT_S, DAY_S)


def _spawn(call: StageCall, run_dir: str) -> modal.FunctionCall:
    timeout = resolve_timeout_s(call)
    if not call.gpus:
        return run_cpu.with_options(timeout=timeout).spawn(call.argv(run_dir))
    function = run_vllm_gpu if call.image == "vllm" else run_halo_gpu
    return function.with_options(gpu=f"{GPU_TYPE}:{call.gpus}", timeout=timeout).spawn(call.argv(run_dir))


@app.function(image=halo_image, cpu=1, timeout=DAY_S)
def orchestrate(run_name: str, steps: list[list[StageCall]]) -> None:
    """One run, step by step, each stage on its own container; a sweep runs one of these per value."""
    run_dir = f"{VOLUME_ROOT}/runs/{run_name}"
    run_pipeline(steps, lambda call: _spawn(call, run_dir), lambda handle: handle.get())


def parse_command(command: str) -> argparse.Namespace:
    """`--run_name <run> tier ...` or `--run_name <run> stage ...`, as `launch.plan.build_runs_from_args` reads it."""
    parser = argparse.ArgumentParser(prog="modal run -m launch.modal_app --command")
    parser.add_argument("--run_name", required=True, help="The run's directory under /vol/runs on the Volume.")
    add_run_args(parser)
    return parser.parse_args(shlex.split(command))


@app.local_entrypoint()
def main(command: str) -> None:
    """A tier, one run per sweep value side by side, or one stage; each run driven by `orchestrate` on Modal."""
    runs = build_runs_from_args(parse_command(command), REPO_ROOT)
    modal.FunctionCall.gather(*(orchestrate.spawn(name, steps) for name, steps in runs))
