"""The rows of the general-regression check: GSM8K and MMLU test items from the Hub at pinned revisions, one seeded
draw (MMLU's stratified by subject), written as JSONL with a manifest so the serving image reads them without pyarrow.

  python -m mtx.evaluate.general_sets --out_dir <run>/data/general
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from mtx.evaluate.general import BENCHMARKS, CHOICE_LETTERS, SETS_MANIFEST, normalize_number


@dataclass(frozen=True, slots=True)
class HubTable:
    repo: str
    revision: str
    filename: str


TABLES = {
    "gsm8k": HubTable("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet"),
    "mmlu": HubTable("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all/test-00000-of-00001.parquet"),
}
SET_SIZES = {"gsm8k": 500, "mmlu": 1000}
DRAW_SEED = 0
GSM8K_PROMPT = """Solve this math problem. Reason step by step, then write the final answer on the last line as `Answer: <number>`.

{question}"""
MMLU_PROMPT = """Answer this multiple-choice question about {subject}. Write the letter of the correct option on the last line as `Answer: <letter>`.

{question}

{options}"""
_GSM8K_FINAL = "####"


def parse_gsm8k_reference(solution: str) -> str:
    """The normalized number after GSM8K's `####`; raises ValueError when the solution has none."""
    if _GSM8K_FINAL not in solution:
        raise ValueError(f"GSM8K solution without {_GSM8K_FINAL}: {solution[-80:]!r}")
    number = normalize_number(solution.rsplit(_GSM8K_FINAL, 1)[1].strip())
    if number is None:
        raise ValueError(f"GSM8K final answer is no number: {solution[-80:]!r}")
    return number


def build_gsm8k_rows(items: Sequence[dict], n: int, seed: int) -> list[dict]:
    """`n` items drawn uniformly, in their table order, as eval rows; ids keep the table index."""
    picked = sorted(random.Random(seed).sample(range(len(items)), n))
    return [
        {
            "id": f"gsm8k-{i:04d}",
            "benchmark": "gsm8k",
            "subject": "math",
            "prompt": [{"role": "user", "content": GSM8K_PROMPT.format(question=items[i]["question"].strip())}],
            "answer": parse_gsm8k_reference(items[i]["answer"]),
        }
        for i in picked
    ]


def allocate_by_subject(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Items per subject, proportional to its size and summing to `n` (largest remainders get the leftovers)."""
    total = sum(sizes.values())
    if not 0 < n <= total:
        raise ValueError(f"cannot draw {n} of {total} items")
    quotas = {s: n * size / total for s, size in sizes.items()}
    counts = {s: int(q) for s, q in quotas.items()}
    leftovers = sorted(sizes, key=lambda s: (counts[s] - quotas[s], s))[: n - sum(counts.values())]
    for s in leftovers:
        counts[s] += 1
    return counts


def build_mmlu_rows(items: Sequence[dict], n: int, seed: int) -> list[dict]:
    """`n` items stratified by subject (proportional), each subject drawn with its own seeded generator."""
    by_subject: dict[str, list[int]] = defaultdict(list)
    for i, item in enumerate(items):
        if len(item["choices"]) != len(CHOICE_LETTERS):
            raise ValueError(f"MMLU item {i} has {len(item['choices'])} options, not {len(CHOICE_LETTERS)}")
        by_subject[item["subject"]].append(i)
    counts = allocate_by_subject({s: len(ids) for s, ids in by_subject.items()}, n)
    picked = sorted(i for s, ids in by_subject.items() for i in random.Random(f"{seed}-{s}").sample(ids, counts[s]))
    rows = []
    for i in picked:
        item = items[i]
        subject = item["subject"].replace("_", " ")
        options = "\n".join(f"{letter}. {text}" for letter, text in zip(CHOICE_LETTERS, item["choices"], strict=True))
        content = MMLU_PROMPT.format(subject=subject, question=item["question"].strip(), options=options)
        rows.append(
            {
                "id": f"mmlu-{i:05d}",
                "benchmark": "mmlu",
                "subject": item["subject"],
                "prompt": [{"role": "user", "content": content}],
                "answer": CHOICE_LETTERS[item["answer"]],
            }
        )
    return rows


ROW_BUILDERS = {"gsm8k": build_gsm8k_rows, "mmlu": build_mmlu_rows}


def load_table(table: HubTable) -> list[dict]:
    return pq.read_table(
        hf_hub_download(table.repo, table.filename, repo_type="dataset", revision=table.revision)
    ).to_pylist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for benchmark in BENCHMARKS:
        rows = ROW_BUILDERS[benchmark](load_table(TABLES[benchmark]), SET_SIZES[benchmark], DRAW_SEED)
        with (args.out_dir / f"{benchmark}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{benchmark}: {len(rows)} rows", flush=True)
    manifest = {"tables": {b: asdict(t) for b, t in TABLES.items()}, "sizes": SET_SIZES, "seed": DRAW_SEED}
    # Written last: the stage treats a directory with a manifest as finished.
    (args.out_dir / SETS_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
