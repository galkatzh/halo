"""Run a tier, or one stage, on this machine: each stage in its own container of Halo's or vLLM's image, one after
another (a Brev VM, or any x86_64 host with Docker and GPUs). Host side: needs requirements-train.txt only.

  cd scripts/music_transcription
  python -m launch.docker_run --scratch "$HALO_SCRATCH" --run_name t1 tier tier1 --build_dir <clip build>
  python -m launch.docker_run --scratch "$HALO_SCRATCH" --run_name t1 stage -- eval --model sft --eval_set eval-mini
A sweep's runs (--sweep) go one after another here.
The run lives in <scratch>/runs/<run_name>; rerunning the same command resumes it. HF_TOKEN, when set, is passed
through by name. --dry_run prints the docker commands.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from functools import partial
from pathlib import Path

from launch.plan import (
    GPU_ARCH,
    HALO_IMAGES,
    IMAGE_CODE_ROOT,
    IMAGE_PYTHONPATH,
    VLLM_IMAGE,
    StageCall,
    add_run_args,
    build_runs_from_args,
    run_pipeline,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
# The CLAUDE.md launch flags: DeepEP and NCCL want the host IPC namespace, pinned memory and a large /dev/shm.
DOCKER_RUN_FLAGS = (
    "--ipc=host",
    "--ulimit",
    "memlock=-1",
    "--ulimit",
    "stack=67108864",
    "--shm-size=128g",
)


def build_docker_command(
    call: StageCall, run_dir: Path, scratch: Path, image: str, gpus: str, docker_args: list[str]
) -> list[str]:
    """`docker run` of the stage runner for one call: the checkout read-only at IMAGE_CODE_ROOT, scratch at its own
    path, caches on scratch, `docker_args` (resource caps, --user) as given."""
    command = ["docker", "run", "--rm", *DOCKER_RUN_FLAGS, *docker_args]
    if call.gpus:
        command += ["--gpus", "all" if gpus == "all" else f'"device={gpus}"']
    env = {
        "PYTHONPATH": f"{IMAGE_CODE_ROOT}/scripts/music_transcription:{IMAGE_PYTHONPATH[call.image]}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": str(scratch / "hf"),
        "HF_DATASETS_CACHE": str(scratch / "hf" / "datasets"),
        "TMPDIR": str(scratch / "tmp"),
        "HALO_DATA_ROOT": str(scratch),
    }
    for name, value in env.items():
        command += ["-e", f"{name}={value}"]
    if "HF_TOKEN" in os.environ:
        command += ["-e", "HF_TOKEN"]  # by name: the value stays out of the command line
    command += ["-v", f"{REPO_ROOT}:{IMAGE_CODE_ROOT}:ro", "-v", f"{scratch}:{scratch}"]
    for path in _extra_mounts(call, run_dir, scratch):
        command += ["-v", f"{path}:{path}"]
    command += ["--entrypoint", "python3", image, "-m", "launch.stages", *call.argv(str(run_dir))]
    return command


def _extra_mounts(call: StageCall, run_dir: Path, scratch: Path) -> list[Path]:
    """Host paths a call reads outside scratch: the run directory and a local clip build."""
    paths = [run_dir]
    if "--build_dir" in call.args:
        paths.append(Path(call.args[call.args.index("--build_dir") + 1]))
    return [p for p in paths if not p.is_relative_to(scratch)]


def resolve_images(gpu_type: str) -> dict[str, str]:
    return {"halo": HALO_IMAGES[GPU_ARCH[gpu_type]], "vllm": VLLM_IMAGE}


def run_command(command: list[str], dry_run: bool) -> subprocess.CalledProcessError | None:
    """The failure, returned rather than raised, so a background stage's failure waits for the end of the run."""
    print("+", shlex.join(command), flush=True)
    if dry_run:
        return None
    result = subprocess.run(command, check=False)
    return subprocess.CalledProcessError(result.returncode, command) if result.returncode else None


def run_stage(
    call: StageCall,
    *,
    run_dir: Path,
    scratch: Path,
    images: dict[str, str],
    gpus: str,
    docker_args: list[str],
    dry_run: bool,
) -> subprocess.CalledProcessError | None:
    command = build_docker_command(call, run_dir, scratch, images[call.image], gpus, docker_args)
    return run_command(command, dry_run)


def _raise_failure(failure: subprocess.CalledProcessError | None) -> None:
    if failure is not None:
        raise failure


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scratch", type=Path, required=True, help="A large local disk: runs, caches, temp files.")
    parser.add_argument("--run_name", required=True, help="The run's directory name under <scratch>/runs.")
    parser.add_argument("--gpu_type", default="H200", choices=sorted(GPU_ARCH), help="Picks the Halo image.")
    parser.add_argument("--gpus", default="all", help="GPUs the containers get: all, or a comma list of ids.")
    parser.add_argument(
        "--docker_args",
        default="",
        help="Extra `docker run` flags, one string: caps on a shared machine (--memory=6g --memory-swap=6g --cpus=4).",
    )
    parser.add_argument("--pull", action="store_true", help="docker pull both images first.")
    parser.add_argument("--dry_run", action="store_true", help="Print the commands, run nothing.")
    add_run_args(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    scratch = args.scratch.resolve()
    images = resolve_images(args.gpu_type)
    if args.pull:
        for image in sorted(set(images.values())):
            _raise_failure(run_command(["docker", "pull", image], args.dry_run))
    if not args.dry_run:
        for directory in ("hf/datasets", "tmp"):
            (scratch / directory).mkdir(parents=True, exist_ok=True)
    for run_name, steps in build_runs_from_args(args, REPO_ROOT):
        start = partial(
            run_stage,
            run_dir=scratch / "runs" / run_name,
            scratch=scratch,
            images=images,
            gpus=args.gpus,
            docker_args=shlex.split(args.docker_args),
            dry_run=args.dry_run,
        )
        run_pipeline(steps, start, _raise_failure)


if __name__ == "__main__":
    main()
