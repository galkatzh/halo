"""The chat client and the resumable generation loop, against a stand-in server."""

from __future__ import annotations

import json
import random
import threading
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from fake_vllm_server import FakeVllmHandler, build_server
from mtx import fmt
from mtx.evaluate.generation import (
    Completions,
    EndpointPool,
    SamplingParams,
    generate_records,
    load_jsonl,
    score_completions,
)
from train_fixtures import build_clip

PARAMS = SamplingParams(n=3, temperature=1.0, top_p=1.0, max_tokens=64, seed=7)


def _prompt_row(i: int) -> dict:
    clip = build_clip(random.Random(i), f"clip-{i}", piece_id="p", split="test", source="maestro", kind="real")
    frames_text = fmt.encode_frames(fmt.frames_from_prompt(clip["prompt"]))
    return {
        "id": clip["clip_id"],
        "source": clip["source"],
        "kind": clip["kind"],
        "n_frames": clip["n_frames"],
        "prompt": fmt.build_messages(frames_text, clip["n_frames"]),
        "target": clip["target"],
    }


def _serve(server: ThreadingHTTPServer) -> Iterator[str]:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture
def fake_server() -> Iterator[tuple[str, ThreadingHTTPServer]]:
    server = build_server("127.0.0.1", 0, "fake-model")
    for url in _serve(server):
        yield url, server


class _FlakyHandler(FakeVllmHandler):
    def do_POST(self) -> None:
        self.server.failures_left -= 1
        if self.server.failures_left >= 0:
            self.rfile.read(int(self.headers["Content-Length"]))
            self._send(self.server.fail_status, {"error": "busy"})
            return
        super().do_POST()


def _flaky_server(failures: int, status: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHandler)
    server.model, server.requests, server.failures_left, server.fail_status = "fake-model", [], failures, status
    return server


def test_requests_carry_thinking_off_and_the_sampling_params(fake_server):
    url, server = fake_server
    pool = EndpointPool([url], "fake-model", timeout_s=10, max_attempts=1)
    completions = pool.complete(_prompt_row(0), PARAMS)
    sent = server.requests[0]
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert (sent["n"], sent["temperature"], sent["max_tokens"], sent["seed"]) == (3, 1.0, 64, 7)
    assert sent["messages"] == _prompt_row(0)["prompt"]
    # The server lists choices in reverse; the client orders them by index.
    lines = [len(t.splitlines()) for t in completions.texts]
    assert lines == sorted(lines, reverse=True) and lines[0] > lines[-1]


def test_server_errors_are_retried(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("mtx.evaluate.generation.time.sleep", lambda s: None)
    for url in _serve(_flaky_server(failures=2, status=503)):
        pool = EndpointPool([url], "fake-model", timeout_s=10, max_attempts=3)
        assert len(pool.complete(_prompt_row(0), PARAMS).texts) == 3


def test_a_bad_request_raises_at_once(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("mtx.evaluate.generation.time.sleep", lambda s: None)
    server = _flaky_server(failures=1, status=400)
    for url in _serve(server):
        pool = EndpointPool([url], "fake-model", timeout_s=10, max_attempts=5)
        with pytest.raises(RuntimeError, match="HTTP 400"):
            pool.complete(_prompt_row(0), PARAMS)
    assert server.failures_left == 0  # one attempt only


def test_requests_spread_over_replicas(tmp_path: Path):
    servers = [build_server("127.0.0.1", 0, "fake-model") for _ in range(2)]
    serving = [_serve(s) for s in servers]
    pool = EndpointPool([next(g) for g in serving], "fake-model", timeout_s=10, max_attempts=1)
    generate_records([_prompt_row(i) for i in range(16)], pool.complete, PARAMS, tmp_path / "out.jsonl", max_workers=8)
    assert all(s.requests for s in servers)
    assert sum(len(s.requests) for s in servers) == 16
    for g in serving:
        next(g, None)


def test_a_perfect_answer_scores_one_and_garbage_zero():
    row = _prompt_row(3)
    record = score_completions(row, Completions([row["target"], "no notes here"], ["stop", "stop"], 10))
    assert record["rewards"] == [1.0, 0.0]
    assert record["scores"][0]["note_f1"] == 1.0 and record["scores"][1]["parse_ok"] is False


def test_generation_resumes_where_it_stopped(tmp_path: Path):
    rows = [_prompt_row(i) for i in range(6)]
    calls, failed = [], []

    def complete(row: dict, params: SamplingParams) -> Completions:
        calls.append(row["id"])
        if row["id"] == "clip-4" and not failed:
            failed.append(row["id"])
            raise ConnectionError("replica died")
        return Completions([row["target"]] * params.n, ["stop"] * params.n, 5)

    out = tmp_path / "samples.jsonl"
    with pytest.raises(ConnectionError):
        generate_records(rows, complete, PARAMS, out, max_workers=1)
    written = {r["id"] for r in load_jsonl(out)}
    assert {"clip-0", "clip-1", "clip-2", "clip-3"} <= written and "clip-4" not in written
    calls.clear()
    records = generate_records(rows, complete, PARAMS, out, max_workers=2)
    assert sorted(calls) == sorted({r["id"] for r in rows} - written)
    assert [r["id"] for r in records] == [r["id"] for r in rows]
    assert len(load_jsonl(out)) == 6
    assert json.loads(out.read_text().splitlines()[0])["rewards"] == [1.0] * 3
