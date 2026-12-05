"""A stand-in for `vllm serve` in tests: `/v1/models` and `/v1/chat/completions`, stdlib only.

Choice i of a request is the heuristic transcription with its last i notes cut, so a group's rewards differ. A
transcription request without thinking off is refused with 400, as the real check would be a silent quality loss.
Any other prompt is answered `Answer: 7` (a number) or `Answer: A` (multiple choice), after a reasoning block when
thinking is on, as the real server returns it without a reasoning parser.
Started like the real CLI: python3 fake_vllm_server.py serve <model> --port <p> [vllm flags, ignored]
"""

from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mtx import fmt
from mtx.evaluate.heuristic import build_heuristic_answer

_N_FRAMES = re.compile(r"(\d+) frames in total")


def build_answers(prompt: str, n: int) -> list[str]:
    n_frames = int(_N_FRAMES.search(prompt).group(1))
    lines = build_heuristic_answer(
        prompt, n_frames, min_level=1, drop_overtones=True, merge_cue_runs=False
    ).splitlines()
    return ["\n".join(lines[: len(lines) - i]) or fmt.EMPTY_ANSWER for i in range(n)]


def build_general_answer(prompt: str, *, thinking: bool) -> str:
    answer = "Answer: A" if "\nA. " in prompt else "Answer: 7"
    return f"Let me think: 3 + 5.</think>{answer}" if thinking else answer


class FakeVllmHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self._send(404, {"error": self.path})
            return
        self._send(200, {"data": [{"id": self.server.model}]})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        prompt = body["messages"][-1]["content"]
        thinking = body.get("chat_template_kwargs", {}).get("enable_thinking")
        if _N_FRAMES.search(prompt) is None:
            answers = [build_general_answer(prompt, thinking=thinking is not False)] * body["n"]
        elif thinking is not False:
            self._send(400, {"error": "thinking must be off"})
            return
        else:
            answers = build_answers(prompt, body["n"])
        choices = [
            {"index": i, "message": {"role": "assistant", "content": a}, "finish_reason": "stop"}
            for i, a in reversed(list(enumerate(answers)))
        ]
        usage = {"completion_tokens": sum(len(a) // 3 for a in answers)}
        self._send(200, {"choices": choices, "usage": usage})

    def log_message(self, *args) -> None:
        pass

    def _send(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def build_server(host: str, port: int, model: str) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), FakeVllmHandler)
    server.model = model
    server.requests = []
    return server


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["serve"])
    parser.add_argument("model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args, _ = parser.parse_known_args()
    build_server(args.host, args.port, args.model).serve_forever()


if __name__ == "__main__":
    main()
