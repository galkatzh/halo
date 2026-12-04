"""A performance's tempo map: the performed time of each quarter note, and the conversions between score position
and seconds it gives."""

from __future__ import annotations

import bisect
import math
from fractions import Fraction


def resolve_time_s(quarter_times_s: tuple[float, ...], q: Fraction | float) -> float:
    """The performed time of position `q` (quarters from the start of bar 1); past the end the last quarter's
    duration continues."""
    last = len(quarter_times_s) - 1
    i = min(max(int(math.floor(q)), 0), last - 1)
    return quarter_times_s[i] + (float(q) - i) * (quarter_times_s[i + 1] - quarter_times_s[i])


def resolve_quarter_at(quarter_times_s: tuple[float, ...], t_s: float) -> float:
    """The score position, in quarter notes, performed at `t_s`; linear between the performed quarters and
    extrapolated at the first or last quarter's pace outside them."""
    i = min(max(bisect.bisect_right(quarter_times_s, t_s) - 1, 0), len(quarter_times_s) - 2)
    t0, t1 = quarter_times_s[i], quarter_times_s[i + 1]
    return i + (t_s - t0) / (t1 - t0)
