"""Copy a run's small state from a Hugging Face Storage Bucket to the Modal Volume, so its finished stages are done there.

  python -m launch.run_transfer --bucket bgkb/mtx-runs --run sft-bp-v1 --through_round 2 --to_run sft-bp-v1-dr
Copies the datasets, configs, done markers, samples, logs and eval reports of SFT and rounds 1..--through_round, never
a checkpoint: every kept policy must be published (hf://), which a Modal stage downloads. --dry_run lists the files.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path

import modal
from huggingface_hub import BucketFile, HfApi
from mtx.rl.rounds import DONE_FILE

STATE_DIRS = ("data", "configs", "sft", "rounds", "eval")  # all else (clips/, hub/) is bulk a stage fetches again
_CHECKPOINT_DIR = re.compile(r"^checkpoint-\d+$")
_ROUND_PATH = re.compile(r"^rounds/round-(\d+)/([^/]+)/")
_ROUND_EVAL = re.compile(r"^eval/round-(\d+)(?:@[^/]*)?/")
_ROUND_CONFIG = re.compile(r"^configs/round-(\d+)-grpo\.yaml$")
_HUB_CHECKPOINT = "hf://"


def select_run_state(paths: list[str], through_round: int, *, next_round_samples: bool = False) -> list[str]:
    """The paths (relative to the run directory) of the run's state up to round `through_round`: no checkpoint
    directory, nothing of a later round, except the next round's samples when `next_round_samples`."""
    kept = []
    for path in paths:
        parts = path.split("/")
        if parts[0] not in STATE_DIRS or any(_CHECKPOINT_DIR.match(p) for p in parts[:-1]):
            continue
        if m := _ROUND_PATH.match(path):
            r, stage = int(m.group(1)), m.group(2)
            if r > through_round and not (next_round_samples and r == through_round + 1 and stage == "sample"):
                continue
        elif (m := _ROUND_EVAL.match(path) or _ROUND_CONFIG.match(path)) and int(m.group(1)) > through_round:
            continue
        kept.append(path)
    return sorted(kept)


def verify_transferable(state: dict[str, dict], through_round: int) -> None:
    """Raise unless every kept policy (`sft`, rounds 1..`through_round`) is a published hf:// checkpoint, and kept
    next-round samples were drawn from round `through_round`'s policy; `state` maps done-file paths to their JSON."""
    policies = ["sft", *(f"rounds/round-{r:02d}/train" for r in range(1, through_round + 1))]
    for stage in policies:
        done = state.get(f"{stage}/{DONE_FILE}")
        if done is None:
            raise FileNotFoundError(f"{stage} has not finished in the bucket: no {DONE_FILE}")
        if not done["checkpoint"].startswith(_HUB_CHECKPOINT):
            raise ValueError(
                f"{stage}'s checkpoint {done['checkpoint']} lives only in the bucket: publish it first "
                "(launch.stages publish-model)"
            )
    samples = state.get(f"rounds/round-{through_round + 1:02d}/sample/{DONE_FILE}")
    if samples is not None and samples["policy"] != state[f"{policies[-1]}/{DONE_FILE}"]["checkpoint"]:
        raise ValueError(f"round {through_round + 1}'s samples come from {samples['policy']}, not {policies[-1]}")


def verify_volume_run_absent(volume: modal.Volume, run_name: str) -> None:
    """Raise when the Volume already holds the run: a transfer never writes into an existing run."""
    try:
        entries = volume.listdir(f"runs/{run_name}")
    except modal.exception.NotFoundError:
        return
    if entries:
        raise FileExistsError(f"the Volume already holds runs/{run_name}: choose another --to_run or remove it")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bucket", required=True, help="The Storage Bucket holding runs/<run>: <namespace>/<name>.")
    parser.add_argument("--run", required=True, help="The run's name in the bucket.")
    parser.add_argument("--through_round", type=int, required=True, help="The last RL round to copy.")
    parser.add_argument("--to_run", required=True, help="The run's name on the Volume, under /vol/runs.")
    parser.add_argument("--volume", default="mtx-runs", help="The Modal Volume (MTX_MODAL_VOLUME of the app).")
    parser.add_argument(
        "--next_round_samples",
        action="store_true",
        help="Also copy round through_round+1's finished samples, drawn from round through_round's policy.",
    )
    parser.add_argument("--dry_run", action="store_true", help="List what would be copied; write nothing.")
    return parser.parse_args(argv)


def download_files(api: HfApi, bucket: str, files: dict[str, BucketFile], local: Path) -> None:
    """Download `files` (keyed by their path relative to `local`) from the bucket into `local`."""
    for rel in files:
        (local / rel).parent.mkdir(parents=True, exist_ok=True)
    api.download_bucket_files(bucket, [(f, str(local / rel)) for rel, f in files.items()], raise_on_missing_files=True)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    api = HfApi()
    prefix = f"runs/{args.run}"
    files = {
        f.path.removeprefix(f"{prefix}/"): f
        for f in api.list_bucket_tree(args.bucket, prefix, recursive=True)
        if isinstance(f, BucketFile)
    }
    kept = select_run_state(list(files), args.through_round, next_round_samples=args.next_round_samples)
    print(f"{len(kept)} of {len(files)} files, {sum(files[p].size for p in kept) / 1e6:.1f} MB", flush=True)
    volume = modal.Volume.from_name(args.volume)
    verify_volume_run_absent(volume, args.to_run)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp)
        done_files = {p: files[p] for p in kept if p.endswith(f"/{DONE_FILE}")}
        download_files(api, args.bucket, done_files, local)
        verify_transferable({p: json.loads((local / p).read_text()) for p in done_files}, args.through_round)
        if args.dry_run:
            print("\n".join(kept))
            return
        download_files(api, args.bucket, {p: files[p] for p in kept if p not in done_files}, local)
        with volume.batch_upload() as batch:
            batch.put_directory(local, f"/runs/{args.to_run}")
    print(f"copied hf://buckets/{args.bucket}/{prefix} to the Volume {args.volume} at runs/{args.to_run}", flush=True)


if __name__ == "__main__":
    main()
