"""Room impulse responses for the effects chain: a seeded pyroomacoustics bank plus real IR sets, one `.npz`.

Every IR starts at its direct sound, so convolving with it never delays the audio against its labels. A bank is
a directory (`samples.npy`, `offsets.npy`, `meta.json`) read through a memory map, so a worker pages in only the
impulse responses its clips use.

    python -m mtx.data.rooms --out $MTX_DATA_ROOT/rooms/rooms-v1 --count 400 \\
        [--real-dir DIR --real-name NAME --real-license SPDX ...]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
import soundfile as sf

from mtx.data.audio import SAMPLE_RATE, resample
from mtx.data.seeding import build_rng

SIMULATED_LICENSE = "CC0-1.0"
_DIRECT_THRESHOLD = 0.1  # the direct sound is the first sample within 20 dB of the IR's peak
_LEAD_SAMPLES = 4
_TAIL_DB = -60.0


@dataclass(frozen=True)
class RoomBank:
    samples: np.ndarray  # every IR back to back; a read-only memory map once saved
    offsets: np.ndarray  # IR i is samples[offsets[i]:offsets[i + 1]]
    meta: list[dict]  # per IR: id, source, license and the parameters that made it

    @classmethod
    def from_irs(cls, irs: list[np.ndarray], meta: list[dict]) -> RoomBank:
        offsets = np.cumsum([0] + [len(ir) for ir in irs])
        return cls(np.concatenate(irs).astype(np.float32), offsets, meta)

    def __len__(self) -> int:
        return len(self.meta)

    def get_ir(self, index: int) -> np.ndarray:
        return np.asarray(self.samples[self.offsets[index] : self.offsets[index + 1]])


def trim_ir(ir: np.ndarray) -> np.ndarray:
    """Start at the direct sound, end where the tail falls `_TAIL_DB` under the peak, peak scaled to 1."""
    mag = np.abs(ir)
    peak = float(mag.max())
    if peak <= 0:
        raise ValueError("impulse response is silent")
    start = max(0, int(np.argmax(mag >= _DIRECT_THRESHOLD * peak)) - _LEAD_SAMPLES)
    above = np.flatnonzero(mag >= peak * 10 ** (_TAIL_DB / 20))
    return (ir[start : int(above[-1]) + 1] / peak).astype(np.float32)


def build_simulated_bank(count: int, seed: int, sr: int = SAMPLE_RATE) -> RoomBank:
    """`count` shoebox rooms (hybrid image-source + ray tracing) with random size, RT60 and positions."""
    irs, meta = [], []
    for i in range(count):
        rng = build_rng("room", seed, i)
        dims = rng.uniform([3.0, 3.0, 2.4], [30.0, 22.0, 10.0])
        volume = float(np.prod(dims))
        surface = 2.0 * float(dims[0] * dims[1] + dims[0] * dims[2] + dims[1] * dims[2])
        # Sabine's RT60 with every wall fully absorbing: a large room cannot ring shorter than this.
        rt60_min = 24.0 * np.log(10.0) * volume / (343.0 * surface)
        rt60 = float(rng.uniform(max(0.15, 1.25 * rt60_min), 2.5))
        e_abs, _ = pra.inverse_sabine(rt60, dims.tolist())
        room = pra.ShoeBox(
            dims.tolist(), fs=sr, materials=pra.Material(e_abs), max_order=3, air_absorption=True, ray_tracing=True
        )
        room.set_ray_tracing(receiver_radius=0.5, n_rays=2000, energy_thres=1e-5)
        source = rng.uniform(0.5, dims - 0.5)
        mic = rng.uniform(0.5, dims - 0.5)
        room.add_source(source.tolist())
        room.add_microphone(mic.tolist())
        room.compute_rir()
        irs.append(trim_ir(np.asarray(room.rir[0][0])))
        meta.append(
            {
                "id": f"sim-{seed}-{i:05d}",
                "source": "pyroomacoustics",
                "license": SIMULATED_LICENSE,
                "dims_m": np.round(dims, 2).tolist(),
                "rt60_s": round(rt60, 3),
                "distance_m": round(float(np.linalg.norm(source - mic)), 2),
            }
        )
    return RoomBank.from_irs(irs, meta)


def load_ir_directory(directory: Path, name: str, license_id: str, sr: int = SAMPLE_RATE) -> RoomBank:
    """Every audio file under `directory` (first channel), resampled to `sr` and trimmed."""
    irs, meta = [], []
    for path in sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".wav", ".flac", ".aif", ".aiff"}):
        data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        irs.append(trim_ir(resample(data[:, 0], file_sr, sr)))
        meta.append({"id": f"{name}:{path.relative_to(directory)}", "source": name, "license": license_id})
    if not irs:
        raise FileNotFoundError(f"no impulse responses (.wav/.flac/.aif) under {directory}")
    return RoomBank.from_irs(irs, meta)


def save_room_bank(bank: RoomBank, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "samples.npy", bank.samples)
    np.save(directory / "offsets.npy", bank.offsets)
    (directory / "meta.json").write_text(json.dumps(bank.meta) + "\n")


def load_room_bank(directory: Path) -> RoomBank:
    """A saved bank; the samples stay on disk behind a read-only memory map."""
    return RoomBank(
        np.load(directory / "samples.npy", mmap_mode="r"),
        np.load(directory / "offsets.npy"),
        json.loads((directory / "meta.json").read_text()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=400, help="simulated rooms")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--real-dir", type=Path, action="append", default=[], help="a directory of real IR files")
    parser.add_argument("--real-name", action="append", default=[], help="name of each --real-dir set")
    parser.add_argument("--real-license", action="append", default=[], help="SPDX-ish license of each --real-dir")
    args = parser.parse_args()
    if not len(args.real_dir) == len(args.real_name) == len(args.real_license):
        parser.error("give --real-name and --real-license once per --real-dir")
    banks = [build_simulated_bank(args.count, args.seed)]
    banks += [
        load_ir_directory(d, n, lic)
        for d, n, lic in zip(args.real_dir, args.real_name, args.real_license, strict=True)
    ]
    bank = RoomBank.from_irs([b.get_ir(i) for b in banks for i in range(len(b))], [m for b in banks for m in b.meta])
    save_room_bank(bank, args.out)
    print(f"saved {len(bank)} impulse responses to {args.out}")


if __name__ == "__main__":
    main()
