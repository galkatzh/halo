"""The RL round: groups to offline-GRPO rows, the run layout and policy chain, prompt slices, and the sampler CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from mtx.evaluate.generation import load_jsonl
from mtx.rl.groups import build_grpo_rows
from mtx.rl.rounds import RunLayout, load_done, resolve_policy, save_done, select_round_prompts
from mtx.train.checkpoints import find_last_checkpoint, verify_servable
from mtx.train.convert import EVAL_DIR, Filters, convert_build
from train_fixtures import FAKE_VLLM


def _record(rid: str, rewards: list[float]) -> dict:
    return {
        "id": rid,
        "completions": [f"answer {i}" for i in range(len(rewards))],
        "rewards": rewards,
        "scores": [{"note_f1": r, "parse_ok": r > 0} for r in rewards],
        "finish_reasons": ["stop"] * (len(rewards) - 1) + ["length"],
        "completion_tokens": 10 * len(rewards),
    }


PROMPTS = [{"id": i, "prompt": [{"role": "user", "content": f"clip {i}"}]} for i in "abc"]


def test_tied_groups_are_dropped_and_counted():
    records = [_record("a", [0.5, 0.5, 0.5]), _record("b", [0.2, 0.9, 0.4]), _record("c", [0.3, 0.3004, 0.3])]
    rows, stats = build_grpo_rows(PROMPTS, records, min_reward_std=1e-3, keep_tied_groups=False)
    assert [r["id"] for r in rows] == ["b"]
    assert rows[0]["prompt"] == PROMPTS[1]["prompt"]
    assert rows[0]["completions"] == [[{"role": "assistant", "content": f"answer {i}"}] for i in range(3)]
    assert rows[0]["rewards"] == [0.2, 0.9, 0.4]
    assert (stats["n_groups_kept"], stats["n_groups_tied"], stats["n_completions"]) == (1, 2, 9)
    assert stats["truncated_rate"] == pytest.approx(1 / 3)
    assert sum(stats["reward_histogram"]) == 9 and stats["reward_histogram"][9] == 1


def test_keep_tied_groups_keeps_them_and_all_tied_raises():
    records = [_record("a", [0.5, 0.5]), _record("b", [0.0, 0.0])]
    rows, stats = build_grpo_rows(PROMPTS, records, min_reward_std=1e-3, keep_tied_groups=True)
    assert len(rows) == 2 and stats["n_groups_tied"] == 0
    with pytest.raises(ValueError, match="all 2 groups tied"):
        build_grpo_rows(PROMPTS, records, min_reward_std=1e-3, keep_tied_groups=False)


def test_round_prompts_are_fresh_slices_that_wrap():
    pool = [{"id": i} for i in range(10)]
    rounds = [[r["id"] for r in select_round_prompts(pool, r, 4, seed=3)] for r in (1, 2, 3)]
    assert len(set(rounds[0]) | set(rounds[1])) == 8
    assert len(set(rounds[2])) == 4 and set(rounds[2]) & set(rounds[0])  # 12 > 10: round 3 wraps
    assert rounds == [[r["id"] for r in select_round_prompts(pool, r, 4, seed=3)] for r in (1, 2, 3)]
    assert sorted(r["id"] for r in select_round_prompts(pool, 1, 50, seed=3)) == list(range(10))


def test_each_round_starts_from_the_previous_export(tmp_path: Path):
    layout = RunLayout(tmp_path)
    with pytest.raises(FileNotFoundError, match="run it first"):
        resolve_policy(layout, 1)
    save_done(layout.sft, {"checkpoint": "/ckpt/sft"})
    save_done(layout.grpo(1), {"checkpoint": "/ckpt/r1"})
    assert resolve_policy(layout, 1) == "/ckpt/sft"
    assert resolve_policy(layout, 2) == "/ckpt/r1"
    with pytest.raises(FileNotFoundError):
        resolve_policy(layout, 3)
    assert load_done(layout.grpo(1)) == {"checkpoint": "/ckpt/r1"}
    assert not list(layout.grpo(1).glob(".*tmp"))
    with pytest.raises(ValueError, match="rounds count from 1"):
        layout.round_dir(0)


def _write_checkpoint(path: Path, *, shards: tuple[str, ...] = ("a.safetensors", "b.safetensors")) -> Path:
    path.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "chat_template.jinja", "trainer_state.json"):
        (path / name).write_text("{}")
    (path / "tokenizer_config.json").write_text("{}")
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w1": "a.safetensors", "w2": "b.safetensors"}})
    )
    for shard in shards:
        (path / shard).write_bytes(b"")
    return path


def test_last_complete_checkpoint_is_the_export(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        find_last_checkpoint(tmp_path)
    _write_checkpoint(tmp_path / "checkpoint-8")
    _write_checkpoint(tmp_path / "checkpoint-12")
    torn = _write_checkpoint(tmp_path / "checkpoint-16")
    (torn / "trainer_state.json").unlink()
    (tmp_path / "checkpoint-9x").mkdir()
    assert find_last_checkpoint(tmp_path) == tmp_path / "checkpoint-12"


def test_verify_servable_refuses_missing_shards_adapters_and_no_template(tmp_path: Path):
    verify_servable(_write_checkpoint(tmp_path / "ok"))
    with pytest.raises(FileNotFoundError, match="b.safetensors"):
        verify_servable(_write_checkpoint(tmp_path / "torn", shards=("a.safetensors",)))
    adapter = _write_checkpoint(tmp_path / "adapter")
    (adapter / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="adapter checkpoint"):
        verify_servable(adapter)
    no_template = _write_checkpoint(tmp_path / "no-template")
    (no_template / "chat_template.jinja").unlink()
    with pytest.raises(FileNotFoundError, match="chat template"):
        verify_servable(no_template)
    (no_template / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ x }}"}))
    verify_servable(no_template)


@pytest.mark.usefixtures("mtx_pythonpath")
def test_sample_cli_writes_scored_groups_and_grpo_rows(clip_build: Path, tmp_path: Path):
    convert_build(clip_build, tmp_path / "data", Filters(10**6, 10**6, 0.0))
    out = tmp_path / "sample"
    command = [sys.executable, "-m", "mtx.rl.sample", "--model", "fake-policy", "--prompts"]
    command += [str(tmp_path / "data" / EVAL_DIR / "eval-full.jsonl"), "--output_dir", str(out), "--k", "4"]
    command += ["--vllm_command", f"{sys.executable} {FAKE_VLLM}", "--gpus", "0", "--tp", "1", "--port_base", "18761"]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)
    assert result.returncode == 0, result.stderr
    rows = load_jsonl(out / "grpo.jsonl")
    stats = json.loads((out / "stats.json").read_text())
    assert len(rows) == stats["n_groups_kept"] == 10
    assert all(len(r["completions"]) == len(r["rewards"]) == 4 for r in rows)
    # The stand-in's choice i drops i notes: rewards fall with i, so every group has spread.
    assert all(r["rewards"][0] == 1.0 and r["rewards"] == sorted(r["rewards"], reverse=True) for r in rows)
    assert stats["sampling"] == {"k": 4, "temperature": 1.0, "top_p": 1.0, "max_tokens": 2048}
    assert len(load_jsonl(out / "samples.jsonl")) == 10
