"""vLLM replicas of one model on this machine, data parallel over prompts, and the endpoint flags the CLIs share.

Each replica is a `vllm serve` process on its own GPUs and port; `EndpointPool` balances requests across them.
`--base_url` points a CLI at servers that already run instead. Runs in the vLLM image (`python3`, no installs).
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import time
import urllib.error
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from mtx.evaluate.generation import EndpointPool, find_served_model, request_json

# The cookbook's flag for Nemotron-H: the Mamba state cache in fp32. No reasoning or tool parser: the answer must stay
# in `content`, and thinking is off in every request.
DEFAULT_VLLM_ARGS = "--mamba-ssm-cache-dtype float32"


def resolve_gpus(spec: str) -> list[str]:
    """`all` (CUDA_VISIBLE_DEVICES, else every GPU nvidia-smi lists) or a comma list of device ids."""
    if spec != "all":
        return [g.strip() for g in spec.split(",") if g.strip()]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return [g.strip() for g in visible.split(",") if g.strip()]
    listed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, check=True
    )
    return listed.stdout.split()


class VllmFleet:
    """`len(gpus) // tp` replicas of `model`; entering starts them and waits until each answers `/health`."""

    def __init__(
        self,
        model: str,
        gpus: list[str],
        *,
        tp: int,
        port_base: int,
        max_model_len: int,
        extra_args: list[str],
        log_dir: Path,
        vllm_command: list[str],
        startup_timeout_s: float,
    ) -> None:
        if tp < 1 or len(gpus) < tp or len(gpus) % tp:
            raise ValueError(f"{len(gpus)} GPUs ({gpus}) do not split into replicas of --tp {tp}")
        self.model = model
        self.groups = [gpus[i : i + tp] for i in range(0, len(gpus), tp)]
        self.ports = [port_base + i for i in range(len(self.groups))]
        self.tp = tp
        self.max_model_len = max_model_len
        self.extra_args = extra_args
        self.log_dir = log_dir
        self.vllm_command = vllm_command
        self.startup_timeout_s = startup_timeout_s
        self._processes: list[subprocess.Popen] = []

    @property
    def base_urls(self) -> list[str]:
        return [f"http://127.0.0.1:{port}" for port in self.ports]

    def __enter__(self) -> VllmFleet:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        try:
            for i, (group, port) in enumerate(zip(self.groups, self.ports, strict=True)):
                command = [
                    *self.vllm_command,
                    "serve",
                    self.model,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--tensor-parallel-size",
                    str(self.tp),
                    "--max-model-len",
                    str(self.max_model_len),
                    *self.extra_args,
                ]
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(group)}
                with (self.log_dir / f"vllm-replica-{i}.log").open("w") as log:
                    self._processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
            self._wait_ready()
        except BaseException:
            self._stop()
            raise
        print(f"{len(self._processes)} vLLM replicas of {self.model} ready: {self.base_urls}", flush=True)
        return self

    def __exit__(self, *exc) -> None:
        self._stop()

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        pending = set(range(len(self._processes)))
        while pending:
            for i in sorted(pending):
                code = self._processes[i].poll()
                if code is not None:
                    tail = (self.log_dir / f"vllm-replica-{i}.log").read_text().splitlines()[-40:]
                    raise RuntimeError(f"vLLM replica {i} exited with {code} while starting:\n" + "\n".join(tail))
                try:
                    request_json(f"{self.base_urls[i]}/v1/models", timeout_s=5)
                except (urllib.error.URLError, ConnectionError, TimeoutError):
                    continue
                pending.discard(i)
            if pending and time.monotonic() > deadline:
                raise TimeoutError(f"vLLM replicas {sorted(pending)} not ready after {self.startup_timeout_s:.0f}s")
            if pending:
                time.sleep(5)

    def _stop(self) -> None:
        for process in self._processes:
            if process.poll() is None:
                process.terminate()
        for process in self._processes:
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self._processes.clear()


def add_endpoint_args(parser: argparse.ArgumentParser) -> argparse._MutuallyExclusiveGroup:
    """The serving flags; returns the required one-of group of `--model` / `--base_url` for a CLI to extend."""
    group = parser.add_argument_group("model endpoints: serve --model here, or point at --base_url")
    target = group.add_mutually_exclusive_group(required=True)
    target.add_argument("--model", help="Hub id or local checkpoint to serve with vLLM replicas on this machine.")
    target.add_argument(
        "--base_url",
        help="Comma-separated root URLs (http://host:port) of OpenAI-compatible servers already serving the model.",
    )
    group.add_argument("--served_model", help="Model name the --base_url servers know (default: the one they serve).")
    group.add_argument("--gpus", default="all", help="GPUs for the replicas: 'all' or a comma list (default: all).")
    group.add_argument("--tp", type=int, default=2, help="Tensor-parallel size of each replica (default: 2).")
    group.add_argument("--port_base", type=int, default=8100, help="Port of replica 0; replica i takes +i.")
    group.add_argument(
        "--max_model_len", type=int, default=16384, help="vLLM context per sequence (default: %(default)s)."
    )
    group.add_argument(
        "--vllm_args", default=DEFAULT_VLLM_ARGS, help="Extra `vllm serve` flags, one string (default: %(default)r)."
    )
    group.add_argument("--vllm_command", default="vllm", help="The vLLM CLI (default: vllm).")
    group.add_argument(
        "--startup_timeout", type=float, default=2400.0, help="Seconds a replica may take to load (download included)."
    )
    group.add_argument("--request_timeout", type=float, default=1800.0, help="Seconds one request may take.")
    group.add_argument("--max_attempts", type=int, default=4, help="Attempts per request on a server-side error.")
    group.add_argument(
        "--max_workers", type=int, default=256, help="Requests in flight across all endpoints (default: %(default)s)."
    )
    return target


@contextmanager
def open_endpoint_pool(args: argparse.Namespace, log_dir: Path) -> Iterator[EndpointPool]:
    """The `add_endpoint_args` choice as a pool: replicas started here for `--model`, stopped on exit."""
    if args.base_url:
        base_urls = [u.strip().rstrip("/") for u in args.base_url.split(",") if u.strip()]
        model = args.served_model or find_served_model(base_urls[0])
        yield EndpointPool(base_urls, model, timeout_s=args.request_timeout, max_attempts=args.max_attempts)
        return
    fleet = VllmFleet(
        args.model,
        resolve_gpus(args.gpus),
        tp=args.tp,
        port_base=args.port_base,
        max_model_len=args.max_model_len,
        extra_args=shlex.split(args.vllm_args),
        log_dir=log_dir,
        vllm_command=shlex.split(args.vllm_command),
        startup_timeout_s=args.startup_timeout,
    )
    with fleet:
        yield EndpointPool(fleet.base_urls, args.model, timeout_s=args.request_timeout, max_attempts=args.max_attempts)
