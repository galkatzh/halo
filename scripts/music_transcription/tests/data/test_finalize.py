"""Eval sets: test clips only, shares by source weight with leftovers passed on, pieces taken in turn."""

from collections import Counter

from mtx.data.finalize import build_eval_sets, select_stratified


def _rows(source: str, kind: str, pieces: int, clips_per_piece: int, split: str = "test") -> list[dict]:
    return [
        {
            "clip_id": f"{source}:{split}-{p}:{w}:0",
            "source": source,
            "kind": kind,
            "piece_id": f"{split}-{p}",
            "split": split,
        }
        for p in range(pieces)
        for w in range(clips_per_piece)
    ]


def _by_source(ids: list[str]) -> Counter:
    return Counter(i.split(":")[0] for i in ids)


def test_real_sources_get_their_weighted_share():
    rows = (
        _rows("maestro", "real", 50, 10)
        + _rows("synth-a", "synthetic", 50, 10)
        + _rows("synth-b", "synthetic", 50, 10)
    )
    assert _by_source(select_stratified(rows, 400, seed=0, real_weight=2.0)) == {
        "maestro": 200,
        "synth-a": 100,
        "synth-b": 100,
    }
    assert _by_source(select_stratified(rows, 300, seed=0)) == {"maestro": 100, "synth-a": 100, "synth-b": 100}


def test_a_short_source_passes_its_share_on():
    rows = _rows("guitarset", "real", 6, 5) + _rows("maestro", "real", 40, 10) + _rows("synth-a", "synthetic", 40, 10)
    # guitarset holds 30 clips of its 160 share; the other 130 split 2:1.
    counts = _by_source(select_stratified(rows, 400, seed=0, real_weight=2.0))
    assert counts == {"guitarset": 30, "maestro": 247, "synth-a": 123}


def test_pieces_are_taken_in_turn():
    picked = select_stratified(_rows("maestro", "real", 10, 20), 25, seed=3)
    per_piece = Counter(i.split(":")[1] for i in picked)
    assert sorted(per_piece.values()) == [2] * 5 + [3] * 5


def test_eval_sets_hold_test_clips_and_mini_sits_inside_full():
    rows = _rows("maestro", "real", 30, 10) + _rows("synth-a", "synthetic", 30, 10)
    rows += _rows("synth-a", "synthetic", 30, 10, split="train")
    sets = build_eval_sets(rows, n_mini=30, n_full=150, seed=0, real_weight=2.0)
    test_ids = {r["clip_id"] for r in rows if r["split"] == "test"}
    assert set(sets["eval-full"]) <= test_ids and len(sets["eval-full"]) == 150
    assert set(sets["eval-mini"]) <= set(sets["eval-full"]) and _by_source(sets["eval-mini"]) == {
        "maestro": 20,
        "synth-a": 10,
    }
    assert sets == build_eval_sets(rows, n_mini=30, n_full=150, seed=0, real_weight=2.0)
