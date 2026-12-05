"""Two eval runs over the same clips compared clip by clip, and the paired bootstrap the comparisons share."""

import pytest
from mtx.evaluate.bootstrap import bootstrap_mean_difference
from mtx.evaluate.paired import compare_runs


def _record(clip_id: str, note_f1: float, reward: float) -> dict:
    scores = {"note_f1": note_f1, "note_precision": note_f1, "note_recall": note_f1, "note_offset_f1": 0.0}
    return {"id": clip_id, "scores": [scores | {"frame_f1": 0.0}], "rewards": [reward]}


def test_runs_compare_clip_by_clip_whatever_their_order():
    a = [_record("x", 0.2, 0.1), _record("y", 0.5, 0.4), _record("z", 0.9, 0.9)]
    b = [_record("z", 0.9, 0.95), _record("x", 0.6, 0.3), _record("y", 0.4, 0.4)]
    result = compare_runs(a, b, metrics=("note_f1", "reward"))
    note = result["metrics"]["note_f1"]
    assert result["n"] == 3
    assert (note["a"], note["b"], note["diff"]) == pytest.approx((1.6 / 3, 1.9 / 3, 0.1))
    assert (note["b_higher"], note["b_lower"]) == (1, 1)  # x up, y down, z tied
    assert note["low"] <= note["diff"] <= note["high"]
    assert result["metrics"]["reward"]["diff"] == pytest.approx(0.25 / 3)
    with pytest.raises(ValueError, match="different clips: 1 ids differ"):
        compare_runs(a, b[:2])


def test_the_bootstrap_interval_holds_the_mean_and_shrinks_with_more_pairs():
    few = bootstrap_mean_difference([1.0, -1.0, 0.5, 0.0])
    many = bootstrap_mean_difference([1.0, -1.0, 0.5, 0.0] * 100)
    assert few[0] == many[0] == pytest.approx(0.125)
    assert few[1] < many[1] <= 0.125 <= many[2] < few[2]
    assert bootstrap_mean_difference([0.3, 0.3]) == pytest.approx((0.3, 0.3, 0.3))
    assert bootstrap_mean_difference([1.0, 0.0], seed=1) == bootstrap_mean_difference([1.0, 0.0], seed=1)
    with pytest.raises(ValueError, match="no paired differences"):
        bootstrap_mean_difference([])
