"""Run a tier, or one stage, on Hugging Face Jobs: each stage one job of Halo's or vLLM's image, every run in a Storage
Bucket mounted at /outputs, the mtx code synced to a read-only job volume, the token from the local login.

  cd scripts/music_transcription
  python -m launch.hf_jobs --bucket <ns>/<bucket> --run_name t1 tier tier1 --build_repo <org>/<clip build>
  python -m launch.hf_jobs --bucket <ns>/<bucket> --run_name t1 stage -- eval --model sft --eval_set eval-mini
This process submits the jobs and waits on them, a sweep's runs side by side; rerunning the command resumes the run.
--dry_run prints every job spec and touches no network. A --build_dir is a path the jobs read, under /outputs.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

from huggingface_hub import (
    HfApi,
    JobHardware,
    JobInfo,
    Volume,
    get_token,
    inspect_job,
    run_job,
    sync_job_volume,
    wait_for_job,
)
from mtx.rl.rounds import DONE_FILE, RunLayout

from launch.bucket_uploads import BUCKET_ENV, MOUNT_ENV
from launch.plan import (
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

REPO_ROOT = Path(__file__).resolve().parents[3]
MTX_DIR = "scripts/music_transcription"
OUTPUTS = "/outputs"
CPU_FLAVOR = "cpu-upgrade"
FLAVORS = frozenset(h.value for h in JobHardware)
# H200 is the Hopper flavor; the image follows the GPU.
IMAGES = {"halo": HALO_IMAGES["hopper"], "vllm": VLLM_IMAGE}
DRY_RUN_CODE_SOURCE = "<namespace>/jobs-artifacts (synced at submission)"
TRAINING_STAGES = frozenset({"sft", "grpo"})
CHECKPOINT_GB = 70  # a merged Lightning checkpoint with its resume adapter is 64.9 GB
FREE_PRIVATE_STORAGE_GB = 100  # a free account's private storage; PRO has 1 TB


def resolve_flavor(gpu_flavor: str, gpus: int) -> str:
    """`h200` -> `h200`, `h200x2`, ... by GPU count; CPU stages run on CPU_FLAVOR."""
    flavor = CPU_FLAVOR if gpus == 0 else gpu_flavor if gpus == 1 else f"{gpu_flavor}x{gpus}"
    if flavor not in FLAVORS:
        raise ValueError(f"no HF Jobs flavor {flavor!r} for {gpus} GPUs of {gpu_flavor}")
    return flavor


def build_job_spec(
    call: StageCall, run_name: str, *, code: Volume, bucket: str, gpu_flavor: str, max_hours: float | None = None
) -> dict:
    """`run_job` keyword arguments for one call, without the secrets; `max_hours` caps the stage's own timeout."""
    hours = call.timeout_hours if max_hours is None else min(call.timeout_hours, max_hours)
    return {
        "image": IMAGES[call.image],
        "command": ["python3", "-m", "launch.stages", *call.argv(f"{OUTPUTS}/runs/{run_name}")],
        "env": {
            "PYTHONPATH": f"{IMAGE_CODE_ROOT}/{MTX_DIR}:{IMAGE_PYTHONPATH[call.image]}",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            # The job's own disk (3 TB per H200): the Hub serves the base model in under a minute, and the bucket's
            # free private quota (100 GB) is kept for checkpoints.
            "HF_HOME": "/tmp/hf",
            BUCKET_ENV: bucket,
            MOUNT_ENV: OUTPUTS,
        },
        "flavor": resolve_flavor(gpu_flavor, call.gpus),
        "timeout": f"{hours:g}h",
        "name": f"mtx-{run_name}-{call.stage}",
        "labels": {"mtx-run": run_name, "mtx-stage": call.stage},
        "volumes": [code, Volume(type="bucket", source=bucket, mount_path=OUTPUTS, read_only=False)],
    }


def stage_code(destination: Path) -> Path:
    """What the jobs import, copied out of the checkout: scripts/music_transcription (no tests) and the recipes."""
    shutil.copytree(
        REPO_ROOT / MTX_DIR,
        destination / MTX_DIR,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "tests"),
    )
    recipes = {p for tier in TIERS.values() for p in (tier.sft_recipe, tier.grpo_recipe) if p}
    for recipe in sorted(recipes):
        (destination / recipe).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / recipe, destination / recipe)
    return destination


def find_done_file(run_name: str, call: StageCall) -> str:
    """The bucket path of a training call's done.json."""
    layout = RunLayout(Path("runs") / run_name)
    stage_dir = layout.sft if call.stage == "sft" else layout.grpo(int(call.args[call.args.index("--round") + 1]))
    return (stage_dir / DONE_FILE).as_posix()


def list_pending_trainings(runs: list[tuple[str, list[list[StageCall]]]], finished: set[str]) -> list[str]:
    """Done-file paths of the training calls of `runs` that have not finished (`finished` holds those that have)."""
    calls = [(name, call) for name, steps in runs for step in steps for call in step if call.stage in TRAINING_STAGES]
    return [path for name, call in calls if (path := find_done_file(name, call)) not in finished]


def check_private_storage(pending_trainings: int, *, used_gb: float, quota_gb: float) -> None:
    """Raise unless the namespace's private storage holds one more checkpoint per pending training stage: the Hub
    refuses a bucket write past the quota, and a training job that cannot publish its checkpoint loses it."""
    trainings = pending_trainings
    need_gb = trainings * CHECKPOINT_GB
    if used_gb + need_gb > quota_gb:
        raise RuntimeError(
            f"{trainings} training stages need about {need_gb} GB of private storage, but {used_gb:.0f} of "
            f"{quota_gb:g} GB are in use: delete old checkpoints from the bucket or raise --private_storage_gb"
        )


def measure_private_buckets_gb(namespace: str) -> float:
    """What the namespace's private buckets hold, in GB (private repos count against the quota too: keep none)."""
    return sum(b.size for b in HfApi().list_buckets(namespace=namespace) if b.private) / 1e9


def wait_for_success(job: JobInfo) -> None:
    wait_for_job(job.id)
    status = inspect_job(job_id=job.id).status
    if status.stage != "COMPLETED":
        raise RuntimeError(f"job {job.id} ended {status.stage}: {status.message} ({job.url}; `hf jobs logs {job.id}`)")


def submit(call: StageCall, run_name: str, *, spec_args: dict, token: str) -> JobInfo:
    job = run_job(**build_job_spec(call, run_name, **spec_args), secrets={"HF_TOKEN": token})
    print(f"submitted {call.stage} {' '.join(call.args)}: {job.url}", flush=True)
    return job


def print_spec(call: StageCall, run_name: str, *, spec_args: dict) -> None:
    spec = build_job_spec(call, run_name, **spec_args)
    spec["volumes"] = [asdict(v) for v in spec["volumes"]]
    spec["secrets"] = {"HF_TOKEN": "<local token>"}
    print(json.dumps(spec, indent=2), flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bucket", required=True, help="Storage Bucket for runs and caches: <namespace>/<name>.")
    parser.add_argument("--run_name", required=True, help="The run's directory under /outputs/runs in the bucket.")
    parser.add_argument("--gpu_flavor", default="h200", help="GPU flavor family; x<N> is appended per stage.")
    parser.add_argument(
        "--max_hours", type=float, help="Cap every job's timeout, in hours: a hung job bills until it."
    )
    parser.add_argument(
        "--private_storage_gb",
        type=float,
        default=FREE_PRIVATE_STORAGE_GB,
        help="The namespace's private storage quota; each training stage needs room for one more checkpoint.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Print the job specs, submit nothing.")
    add_run_args(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    runs = build_runs_from_args(args, REPO_ROOT)
    if args.dry_run:
        code = Volume(type="bucket", source=DRY_RUN_CODE_SOURCE, mount_path=IMAGE_CODE_ROOT, read_only=True)
        spec_args = {"code": code, "bucket": args.bucket, "gpu_flavor": args.gpu_flavor, "max_hours": args.max_hours}
        for run_name, steps in runs:
            run_pipeline(steps, partial(print_spec, run_name=run_name, spec_args=spec_args), lambda _: None)
        return
    token = get_token()
    if not token:
        raise RuntimeError("no Hugging Face token: run `hf auth login` or export HF_TOKEN")
    api = HfApi()
    wanted = [
        find_done_file(name, call)
        for name, steps in runs
        for step in steps
        for call in step
        if call.stage in TRAINING_STAGES
    ]
    finished = {f.path for f in api.get_bucket_paths_info(args.bucket, wanted)} if wanted else set()
    pending = list_pending_trainings(runs, finished)
    used_gb = measure_private_buckets_gb(args.bucket.split("/")[0])
    check_private_storage(len(pending), used_gb=used_gb, quota_gb=args.private_storage_gb)
    with tempfile.TemporaryDirectory() as tmp:
        code = sync_job_volume(stage_code(Path(tmp)), IMAGE_CODE_ROOT, remote_name=f"mtx-code-{args.run_name}")
    spec_args = {"code": code, "bucket": args.bucket, "gpu_flavor": args.gpu_flavor, "max_hours": args.max_hours}
    with ThreadPoolExecutor(max_workers=len(runs)) as pool:
        futures = [
            pool.submit(
                run_pipeline,
                steps,
                partial(submit, run_name=run_name, spec_args=spec_args, token=token),
                wait_for_success,
            )
            for run_name, steps in runs
        ]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
