"""Completions for a prompt set, scored with `mtx.score` as they arrive, written one JSONL record per prompt.

Records are appended as prompts finish and a rerun skips the ids already written, so an interrupted run resumes.
Requests go to OpenAI-compatible chat endpoints (vLLM) over the standard library, to the least busy endpoint first.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from mtx import fmt, score

# Server-side trouble worth another attempt; any other HTTP error is a bad request and raises at once.
RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class SamplingParams:
    n: int
    temperature: float
    top_p: float
    max_tokens: int
    seed: int | None
    # Off for SFT, sampling and eval alike: Halo renders an SFT answer as `<think></think>` + notes, which is exactly
    # what the template's generation prompt holds with thinking off, so the model continues with the notes.
    enable_thinking: bool = False


@dataclass(frozen=True, slots=True)
class Completions:
    texts: list[str]
    finish_reasons: list[str]
    completion_tokens: int  # summed over the texts


Completer = Callable[[dict, SamplingParams], Completions]


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def request_json(url: str, payload: dict | None = None, *, timeout_s: float) -> dict:
    """GET (no payload) or POST JSON; raises `urllib.error.URLError` / `HTTPError` as urllib does."""
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.loads(response.read())


def find_served_model(base_url: str, *, timeout_s: float = 30.0) -> str:
    """The one model an endpoint serves; raises when it serves several, which the caller must then name."""
    models = [m["id"] for m in request_json(f"{base_url}/v1/models", timeout_s=timeout_s)["data"]]
    if len(models) != 1:
        raise ValueError(f"{base_url} serves {models}; pass --served_model to pick one")
    return models[0]


class EndpointPool:
    """Chat completions over several replicas of one model, each request to the replica with the fewest in flight."""

    def __init__(self, base_urls: Sequence[str], model: str, *, timeout_s: float, max_attempts: int) -> None:
        if not base_urls:
            raise ValueError("EndpointPool needs at least one base URL")
        self.base_urls = list(base_urls)
        self.model = model
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self._in_flight = dict.fromkeys(self.base_urls, 0)
        self._lock = threading.Lock()

    def complete(self, row: dict, params: SamplingParams) -> Completions:
        payload = {
            "model": self.model,
            "messages": row["prompt"],
            "n": params.n,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
            "chat_template_kwargs": {"enable_thinking": params.enable_thinking},
        }
        if params.seed is not None:
            payload["seed"] = params.seed
        response = self._post_with_retries(payload)
        choices = sorted(response["choices"], key=lambda c: c["index"])
        texts = [c["message"]["content"] for c in choices]
        if len(texts) != params.n or any(t is None for t in texts):
            raise RuntimeError(
                f"{row['id']}: expected {params.n} answers with content, got {texts!r}. A reasoning parser on the "
                "server moves an answer out of `content`: serve without --reasoning-parser."
            )
        return Completions(texts, [c["finish_reason"] for c in choices], response["usage"]["completion_tokens"])

    def _post_with_retries(self, payload: dict) -> dict:
        for attempt in range(1, self.max_attempts + 1):
            with self._lock:
                base_url = min(self.base_urls, key=self._in_flight.__getitem__)
                self._in_flight[base_url] += 1
            try:
                return request_json(f"{base_url}/v1/chat/completions", payload, timeout_s=self.timeout_s)
            except urllib.error.HTTPError as e:
                if e.code not in RETRY_STATUS or attempt == self.max_attempts:
                    raise RuntimeError(
                        f"{base_url} answered HTTP {e.code}: {e.read().decode(errors='replace')}"
                    ) from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == self.max_attempts:
                    raise RuntimeError(f"{base_url} unreachable after {attempt} attempts: {e}") from e
            finally:
                with self._lock:
                    self._in_flight[base_url] -= 1
            time.sleep(2**attempt)
        raise AssertionError("unreachable")


def score_completions(row: dict, completions: Completions) -> dict:
    """The record of one prompt: its answers with per-answer metrics and RL rewards against the row's target."""
    ref = fmt.decode_notes(row["target"], row["n_frames"]).notes
    scores = [score.score_answer(ref, text, row["n_frames"]) for text in completions.texts]
    return {
        "id": row["id"],
        "source": row["source"],
        "kind": row["kind"],
        "n_frames": row["n_frames"],
        "completions": completions.texts,
        "finish_reasons": completions.finish_reasons,
        "completion_tokens": completions.completion_tokens,
        "scores": [s.as_dict() for s in scores],
        "rewards": [score.reward(s) for s in scores],
    }


def generate_records(
    rows: Sequence[dict],
    complete: Completer,
    params: SamplingParams,
    out_path: Path,
    *,
    max_workers: int,
    log_every: int = 50,
    score_record: Callable[[dict, Completions], dict] = score_completions,
) -> list[dict]:
    """Records of every row, in row order: those `out_path` already holds, then the rest, generated and appended;
    `score_record` turns a row and its completions into the record.

    Raises the first request failure after cancelling the queued ones; the records written so far stay for a rerun.
    """
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("prompt ids must be unique")
    done = {r["id"]: r for r in load_jsonl(out_path)} if out_path.exists() else {}
    todo = [row for row in rows if row["id"] not in done]
    lock = threading.Lock()
    started = time.monotonic()

    def run(row: dict) -> None:
        record = score_record(row, complete(row, params))
        with lock:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            done[row["id"]] = record
            n_done = len(done)
        if n_done % log_every == 0:
            print(f"{n_done}/{len(rows)} prompts, {time.monotonic() - started:.0f}s", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as out, ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(run, row) for row in todo]
        finished, _ = wait(futures, return_when=FIRST_EXCEPTION)
        failed = next((f for f in finished if f.exception() is not None), None)
        if failed is not None:
            for f in futures:
                f.cancel()
            raise failed.exception()
    return [done[i] for i in ids]
