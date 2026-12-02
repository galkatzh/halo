"""Pool sizes come from memory and the CPU quota, and a request that does not fit is refused."""

import pytest
from mtx.data import resources


def test_workers_follow_the_memory_budget(monkeypatch):
    monkeypatch.setattr(resources, "read_cpu_limit", lambda: 16)
    # (budget - 1 GB headroom) / per-worker peak, floored.
    assert resources.resolve_workers(None, 0.8, max_memory_gb=4.0) == 3
    assert resources.resolve_workers(None, 0.5, max_memory_gb=30.0) == 16


def test_workers_never_exceed_the_cpu_quota(monkeypatch):
    monkeypatch.setattr(resources, "read_cpu_limit", lambda: 2)
    assert resources.resolve_workers(None, 0.1, max_memory_gb=64.0) == 2


def test_requests_that_do_not_fit_raise():
    with pytest.raises(MemoryError):
        resources.resolve_workers(None, 2.0, max_memory_gb=2.5)
    with pytest.raises(MemoryError):
        resources.resolve_workers(8, 1.0, max_memory_gb=4.0)
    assert resources.resolve_workers(2, 1.0, max_memory_gb=4.0) == 2


def test_available_memory_is_positive_and_bounded():
    available = resources.read_available_memory_gb()
    assert 0 < available < 1e4
    assert resources.read_cpu_limit() >= 1
