"""Get what an HF Job writes into its mounted Storage Bucket, whole.

The mount uploads closed files in the background, abandons pending uploads shortly after the job exits, and can lose
the rename of a file still uploading. So every stage waits for its uploads before exiting, and training, whose
checkpoint saves rename large shards, writes on local disk that is mirrored to the bucket through the Hub API.
The HF Jobs launcher sets BUCKET_ENV and MOUNT_ENV; elsewhere (Modal, Docker) every function here does nothing.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from huggingface_hub import BucketFile, HfApi

BUCKET_ENV = "MTX_BUCKET"  # <namespace>/<name> of the bucket mounted at MOUNT_ENV
MOUNT_ENV = "MTX_BUCKET_MOUNT"
TIMEOUT_ENV = "MTX_BUCKET_UPLOAD_TIMEOUT_S"
DEFAULT_TIMEOUT_S = 1800  # a 63 GB merged checkpoint uploads in about 5 minutes
MTIME_SLACK_S = 5  # a file closed this long before the stage started still counts as the stage's
STAGING_ROOT = Path("/tmp/mtx-staging")  # on the job's own disk (3 TB per H200)


def list_written_files(root: Path, since: float) -> dict[Path, int]:
    """Regular files under `root` (symlinks aside: a mount keeps them in memory only) modified at or after `since`,
    with their sizes."""
    written = {}
    for directory, _, names in os.walk(root):
        for name in names:
            path = Path(directory) / name
            if path.is_symlink():
                continue
            stat = path.stat()
            if stat.st_mtime >= since - MTIME_SLACK_S:
                written[path] = stat.st_size
    return written


def list_pending_uploads(
    files: dict[Path, int], mount: Path, remote_sizes: Callable[[Iterable[str]], dict[str, int]]
) -> list[str]:
    """Bucket paths of `files` the bucket does not hold yet at their local size."""
    wanted = {path.relative_to(mount).as_posix(): size for path, size in files.items()}
    held = remote_sizes(wanted)
    return sorted(key for key, size in wanted.items() if held.get(key) != size)


def build_remote_sizes(bucket: str) -> Callable[[Iterable[str]], dict[str, int]]:
    """Sizes of the given paths as the bucket holds them (a missing path is left out)."""
    api = HfApi()
    return lambda paths: {f.path: f.size for f in api.get_bucket_paths_info(bucket, list(paths))}


def wait_for_uploads(
    root: Path,
    since: float,
    *,
    mount: Path,
    remote_sizes: Callable[[Iterable[str]], dict[str, int]],
    timeout_s: float,
    poll_s: float = 15.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Block until the bucket holds every file written under `root` since `since` at its size; returns how many
    files that was. Raises TimeoutError naming what is still missing after `timeout_s`."""
    files = list_written_files(root, since)
    total = sum(files.values())
    deadline = clock() + timeout_s
    while pending := list_pending_uploads(files, mount, remote_sizes):
        if clock() >= deadline:
            raise TimeoutError(
                f"after {timeout_s:.0f} s the bucket still lacks {len(pending)} of {len(files)} files the stage "
                f"wrote, first {pending[:5]}; raise ${TIMEOUT_ENV} or check the mount's upload rate"
            )
        missing = set(pending)
        left = sum(size for path, size in files.items() if path.relative_to(mount).as_posix() in missing)
        print(f"bucket uploads: {len(pending)} files, {left / 1e9:.1f} of {total / 1e9:.1f} GB pending", flush=True)
        sleep(poll_s)
    print(f"bucket uploads: all {len(files)} files ({total / 1e9:.1f} GB) are in the bucket", flush=True)
    return len(files)


def wait_for_job_uploads(root: Path, since: float) -> None:
    """On HF Jobs (BUCKET_ENV set), wait for the bucket to hold what was written under `root`; elsewhere nothing."""
    bucket = os.environ.get(BUCKET_ENV)
    if not bucket:
        return
    timeout_s = float(os.environ.get(TIMEOUT_ENV, DEFAULT_TIMEOUT_S))
    mount = Path(os.environ[MOUNT_ENV])
    wait_for_uploads(root, since, mount=mount, remote_sizes=build_remote_sizes(bucket), timeout_s=timeout_s)


def resolve_bucket_path(path: Path) -> tuple[str, str] | None:
    """`(bucket, path in the bucket)` of a path on the job's bucket mount; None off HF Jobs."""
    bucket = os.environ.get(BUCKET_ENV)
    if not bucket:
        return None
    return bucket, path.relative_to(os.environ[MOUNT_ENV]).as_posix()


def verify_bucket_mirror(local: Path, bucket: str, prefix: str, api: HfApi) -> int:
    """Raise unless the bucket holds under `prefix` exactly the files under `local`, at their sizes; returns how
    many files that is."""
    mine = {p.relative_to(local).as_posix(): p.stat().st_size for p in local.rglob("*") if p.is_file()}
    held = {
        f.path.removeprefix(f"{prefix}/"): f.size
        for f in api.list_bucket_tree(bucket, prefix, recursive=True)
        if isinstance(f, BucketFile)
    }
    if mine != held:
        missing = sorted(k for k in mine if k not in held)
        extra = sorted(k for k in held if k not in mine)
        torn = sorted(k for k in mine if k in held and held[k] != mine[k])
        raise RuntimeError(
            f"hf://buckets/{bucket}/{prefix} does not mirror {local}: missing {missing[:5]}, extra {extra[:5]}, "
            f"different size {torn[:5]}"
        )
    return len(mine)


def open_staging_dir(target: Path, api: HfApi | None = None) -> Path:
    """Where a training stage writes `target`: on HF Jobs a local directory holding the bucket's copy of `target`, so
    a rerun resumes from its checkpoints; elsewhere `target` itself."""
    found = resolve_bucket_path(target)
    if found is None:
        return target
    bucket, prefix = found
    staging = STAGING_ROOT / prefix
    staging.mkdir(parents=True, exist_ok=True)
    (api or HfApi()).sync_bucket(f"hf://buckets/{bucket}/{prefix}", str(staging))
    return staging


def publish_staging_dir(staging: Path, target: Path, api: HfApi | None = None) -> None:
    """Mirror `staging` to `target`'s place in the bucket through the Hub API, deleting what it no longer holds,
    and verify the copy file by file; nothing when the two are one directory (off HF Jobs)."""
    if staging == target:
        return
    bucket, prefix = resolve_bucket_path(target)
    api = api or HfApi()
    api.sync_bucket(str(staging), f"hf://buckets/{bucket}/{prefix}", delete=True)
    n = verify_bucket_mirror(staging, bucket, prefix, api)
    print(f"bucket mirror: {n} files of {staging} are in hf://buckets/{bucket}/{prefix}", flush=True)


def delete_bucket_dir(bucket: str, prefix: str, api: HfApi | None = None) -> int:
    """Delete every file under `prefix` in the bucket through the Hub API (the mount's own deletes are as lossy as
    its renames); returns how many there were."""
    api = api or HfApi()
    paths = [f.path for f in api.list_bucket_tree(bucket, prefix, recursive=True) if isinstance(f, BucketFile)]
    if paths:
        api.batch_bucket_files(bucket, delete=paths)
    return len(paths)
