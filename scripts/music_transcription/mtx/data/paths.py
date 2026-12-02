"""Where data lives: one root (`--data-root` or `$MTX_DATA_ROOT`) holding `raw/`, `rooms/` and `clips/`."""

from __future__ import annotations

import os
from pathlib import Path

DATA_ROOT_ENV = "MTX_DATA_ROOT"


def resolve_data_root(flag: Path | None) -> Path:
    """The `--data-root` flag, else `$MTX_DATA_ROOT`; there is no default location."""
    if flag is not None:
        return flag
    env = os.environ.get(DATA_ROOT_ENV)
    if not env:
        raise ValueError(f"no data root: pass --data-root or set {DATA_ROOT_ENV}")
    return Path(env)
