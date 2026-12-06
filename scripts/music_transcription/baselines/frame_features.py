"""Frame features on the 40 ms grid of the targets (frame k centred on k / `mtx.fmt.FPS` s): a frozen model's outputs
pooled onto it, and the `.npz` file of one feature over a list of clips: `ids` [clips], `frames` [clips, n_frames,
dim] in float16, and `source`, what computed them.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from mtx.fmt import FPS


def pool_mean(hidden: np.ndarray, hop_s: float, n_frames: int) -> np.ndarray:
    """`[n_frames, dim]`: per grid frame, the mean of the encoder frames (centred on (i + 0.5) * hop_s) within half a
    grid frame of it, or the nearest encoder frame where none is."""
    centres = (np.arange(len(hidden)) + 0.5) * hop_s
    out = np.empty((n_frames, hidden.shape[1]), dtype=np.float32)
    for k, t in enumerate(np.arange(n_frames) / FPS):
        near = np.abs(centres - t) <= 0.5 / FPS + 1e-9
        out[k] = hidden[near].mean(0) if near.any() else hidden[np.argmin(np.abs(centres - t))]
    return out


def pool_max(activations: np.ndarray, times: np.ndarray, n_frames: int) -> np.ndarray:
    """`[n_frames, dim]`: per grid frame, the max of the model frames (at `times` seconds) nearest it, 0 where none
    is; the pooling of `mtx.data.note_model.pool_to_frames`, given the frame times."""
    k = np.round(times * FPS).astype(int)
    inside = (k >= 0) & (k < n_frames)
    out = np.zeros((n_frames, activations.shape[1]), dtype=np.float32)
    np.maximum.at(out, k[inside], activations[inside])
    return out


def save_frames(path: Path, ids: Sequence[str], frames: np.ndarray, source: str) -> None:
    np.savez(path, ids=np.asarray(ids), frames=frames.astype(np.float16), source=np.asarray(source))


def load_frames(path: Path) -> tuple[list[str], np.ndarray, str]:
    """(ids, float16 frames, source) of a file `save_frames` wrote."""
    with np.load(path) as saved:
        return saved["ids"].tolist(), saved["frames"], str(saved["source"])
