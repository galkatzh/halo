"""Scored samples -> offline-GRPO rows (one group per prompt), with the statistics of the round that produced them.

A group whose rewards barely differ carries no advantage, only cost and noise, so it is dropped and counted.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence

# Ten equal-width reward bins over [0, 1] for the round's histogram.
REWARD_BINS = 10


def build_grpo_rows(
    prompt_rows: Sequence[dict], records: Sequence[dict], *, min_reward_std: float, keep_tied_groups: bool
) -> tuple[list[dict], dict]:
    """`(rows, stats)`: a row `{id, prompt, completions, rewards}` per kept group, in record order.

    A group is tied when its rewards' population std is below `min_reward_std`; `keep_tied_groups` keeps those too
    (a smoke run's untrained policy may tie everywhere). Raises ValueError when no group is left.
    """
    prompts = {row["id"]: row["prompt"] for row in prompt_rows}
    rows, tied = [], 0
    for record in records:
        rewards = record["rewards"]
        if statistics.pstdev(rewards) < min_reward_std and not keep_tied_groups:
            tied += 1
            continue
        rows.append(
            {
                "id": record["id"],
                "prompt": prompts[record["id"]],
                "completions": [[{"role": "assistant", "content": text}] for text in record["completions"]],
                "rewards": rewards,
            }
        )
    if not rows:
        raise ValueError(
            f"all {len(records)} groups tied (reward std < {min_reward_std}): the policy answers each prompt alike. "
            "Sample more completions or at a higher temperature; a smoke run can pass --keep_tied_groups."
        )
    return rows, build_round_stats(records, n_kept=len(rows), n_tied=tied)


def build_round_stats(records: Sequence[dict], *, n_kept: int, n_tied: int) -> dict:
    """What a round's samples look like: rewards, parse rate, note F1, length, truncation, groups kept."""
    rewards = [r for record in records for r in record["rewards"]]
    scores = [s for record in records for s in record["scores"]]
    finishes = [f for record in records for f in record["finish_reasons"]]
    histogram = [0] * REWARD_BINS
    for r in rewards:
        histogram[min(int(r * REWARD_BINS), REWARD_BINS - 1)] += 1
    return {
        "n_prompts": len(records),
        "n_completions": len(rewards),
        "n_groups_kept": n_kept,
        "n_groups_tied": n_tied,
        "reward_mean": statistics.fmean(rewards),
        "reward_std": statistics.pstdev(rewards),
        "group_reward_std_mean": statistics.fmean(statistics.pstdev(r["rewards"]) for r in records),
        "group_reward_max_mean": statistics.fmean(max(r["rewards"]) for r in records),
        "note_f1_mean": statistics.fmean(s["note_f1"] for s in scores),
        "parse_ok_rate": statistics.fmean(float(s["parse_ok"]) for s in scores),
        "truncated_rate": statistics.fmean(float(f == "length") for f in finishes),
        "completion_tokens_mean": sum(r["completion_tokens"] for r in records) / len(rewards),
        "reward_histogram": histogram,
    }
