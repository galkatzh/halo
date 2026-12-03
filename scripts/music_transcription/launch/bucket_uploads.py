"""Hold a job on a mounted Storage Bucket open until the bucket holds what the job wrote.

An HF Jobs bucket mount uploads closed files in the background and abandons what it has not uploaded shortly after
the job's process exits, so a stage that ends by saving a checkpoint must wait for its uploads before returning.
The HF Jobs launcher sets BUCKET_ENV and MOUNT_ENV; elsewhere (Modal, Docker) nothing waits.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from huggingface_hub import HfApi

BUCKET_ENV = "MTX_BUCKET"  # <namespace>/<name> of the bucket mounted at MOUNT_ENV
MOUNT_ENV = "MTX_BUCKET_MOUNT"
TIMEOUT_ENV = "MTX_BUCKET_UPLOAD_TIMEOUT_S"
DEFAULT_TIMEOUT_S = 1800  # a 63 GB merged checkpoint uploads in about 5 minutes
MTIME_SLACK_S = 5  # a file closed this long before the stage started still counts as the stage's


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
