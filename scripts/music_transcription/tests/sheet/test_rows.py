"""Sheet rows: SFT conversations with the notes then the score as the answer, eval rows, and the replay mix."""

import json
import sys

import pytest
from mtx.fmt import Note
from mtx.sheet import rows
from mtx.sheet.passages import encode_sheet_answer

PASSAGE = {
    "id": "sheet-generated:test-000001",
    "source": "sheet-generated",
    "kind": "synthetic",
    "n_frames": 500,
    "frames": "3|60I\n4|60h",
    "notes": "3 60 20\n130 62 140",
    "score": "key C major\nmeter 4/4\ntempo 100\n1 0 C4:1",
}


def test_row_shapes():
    sft = rows.build_sheet_row(PASSAGE, sft=True)
    assert [m["role"] for m in sft["messages"]] == ["user", "assistant"]
    assert "3|60I\n4|60h" in sft["messages"][0]["content"]
    assert sft["messages"][1]["content"] == encode_sheet_answer(
        [Note(3, 60, 20), Note(130, 62, 140)], PASSAGE["score"]
    )
    prompt = rows.build_sheet_row(PASSAGE, sft=False)
    assert [m["role"] for m in prompt["prompt"]] == ["user"] and prompt["prompt"] == sft["messages"][:1]
    assert (prompt["notes"], prompt["score"], prompt["n_frames"]) == (PASSAGE["notes"], PASSAGE["score"], 500)


def test_sft_rows_mix_in_a_seeded_replay_sample(tmp_path, monkeypatch):
    passages, replay, out = tmp_path / "passages.jsonl", tmp_path / "replay.jsonl", tmp_path / "rows.jsonl"
    passages.write_text("".join(json.dumps(PASSAGE | {"id": f"p{i}"}) + "\n" for i in range(3)))
    replay.write_text(
        "".join(json.dumps({"messages": [{"role": "user", "content": f"r{i}"}], "id": i}) + "\n" for i in range(10))
    )

    def write(*extra):
        monkeypatch.setattr(
            sys, "argv", ["rows", "one-call", "--passages", str(passages), "--out", str(out), "--sft", *extra]
        )
        rows.main()
        return [json.loads(line) for line in out.open()]

    mixed = write("--replay", str(replay), "--replay_rows", "4")
    replayed = [r for r in mixed if r["messages"][0]["content"].startswith("r")]
    assert len(mixed) == 7 and len(replayed) == 4 and all(set(r) == {"messages"} for r in mixed)
    assert write("--replay", str(replay), "--replay_rows", "4") == mixed  # the same seed draws the same mix
    with pytest.raises(ValueError, match="holds 10 rows"):
        write("--replay", str(replay), "--replay_rows", "11")
    with pytest.raises(SystemExit):
        write("--replay", str(replay))
