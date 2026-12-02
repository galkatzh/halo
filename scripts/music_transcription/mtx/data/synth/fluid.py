"""FluidSynth rendering of one note track with a General MIDI SoundFont (pyfluidsynth, libfluidsynth 2.x).

SoundFonts load lazily: each track gets a new synth holding only the SoundFont it renders with, with dynamic
sample loading (only the samples of the selected preset reach memory), deleted afterwards, so a worker never
holds a SoundFont between tracks. The synth renders above the clip rate and is resampled down, which keeps upper partials from
aliasing; its own reverb and chorus stay off because the effects chain owns the room.
"""

from __future__ import annotations

import ctypes
from collections.abc import Mapping, Sequence

import numpy as np

from mtx.data.audio import resample
from mtx.data.sources.base import NoteEvent
from mtx.data.synth.soundfonts import SoundFont

try:
    import fluidsynth
except ImportError:  # pyfluidsynth raises ImportError when the libfluidsynth shared library is missing
    fluidsynth = None

FLUID_SAMPLE_RATE = 32000
DRUM_CHANNEL = 9
DRUM_BANK = 128
_FLUID_GAIN = 0.2
_MIDI_CHANNELS = 16
_FLUID_WARN = 2  # libfluidsynth log level of warnings ("No preset found on channel ..." after every unload)
_FLUID_SETTINGS = {
    "synth.reverb.active": 0,
    "synth.chorus.active": 0,
    "synth.polyphony": 512,
    "synth.dynamic-sample-loading": 1,
}


class FluidRenderer:
    """Knows every SoundFont's presets; holds no synth and no SoundFont between tracks."""

    def __init__(self, soundfonts: Mapping[str, SoundFont], sample_rate: int = FLUID_SAMPLE_RATE) -> None:
        if fluidsynth is None:
            raise ImportError(
                "FluidRenderer needs pyfluidsynth and the libfluidsynth shared library (apt install libfluidsynth3, "
                "or point LD_LIBRARY_PATH at a directory holding libfluidsynth.so)"
            )
        if not soundfonts:
            raise ValueError("FluidRenderer needs at least one SoundFont; download them with mtx.data.download")
        self.sample_rate = sample_rate
        self.soundfonts = dict(soundfonts)
        # Float output: the int16 path dithers and clips.
        self._write_float = fluidsynth.cfunc(
            "fluid_synth_write_float",
            ctypes.c_int,
            ("synth", ctypes.c_void_p, 1),
            ("len", ctypes.c_int, 1),
            ("lout", ctypes.c_void_p, 1),
            ("loff", ctypes.c_int, 1),
            ("lincr", ctypes.c_int, 1),
            ("rout", ctypes.c_void_p, 1),
            ("roff", ctypes.c_int, 1),
            ("rincr", ctypes.c_int, 1),
        )
        set_log = fluidsynth.cfunc(
            "fluid_set_log_function",
            ctypes.c_void_p,
            ("level", ctypes.c_int, 1),
            ("fun", ctypes.c_void_p, 1),
            ("data", ctypes.c_void_p, 1),
        )
        set_log(_FLUID_WARN, None, None)
        self.presets = {name: self._read_presets(sf) for name, sf in sorted(self.soundfonts.items())}

    def _open(self, sf: SoundFont) -> tuple[fluidsynth.Synth, int]:
        """A new synth holding only `sf`, with dynamic sample loading (samples load when a preset is selected)."""
        synth = fluidsynth.Synth(
            gain=_FLUID_GAIN, samplerate=float(self.sample_rate), channels=_MIDI_CHANNELS, **_FLUID_SETTINGS
        )
        sfid = synth.sfload(str(sf.path))
        if sfid < 0:
            synth.delete()
            raise OSError(f"FluidSynth could not load SoundFont {sf.name!r} from {sf.path}")
        return synth, sfid

    def _read_presets(self, sf: SoundFont) -> frozenset[tuple[int, int]]:
        """(bank, program) pairs a SoundFont defines, read from its headers alone."""
        synth, sfid = self._open(sf)
        try:
            return frozenset(
                (bank, prog)
                for bank in (0, DRUM_BANK)
                for prog in range(128)
                if synth.sfpreset_name(sfid, bank, prog) is not None
            )
        finally:
            synth.delete()

    def find_soundfonts_with(self, program: int, is_drum: bool) -> list[str]:
        """Names of the SoundFonts that define the preset a track asks for, sorted."""
        key = (DRUM_BANK if is_drum else 0, program)
        return [name for name, presets in sorted(self.presets.items()) if key in presets]

    def render_track(
        self, soundfont: str, program: int, is_drum: bool, notes: Sequence[NoteEvent], start_s: float, n: int, sr: int
    ) -> np.ndarray:
        """`n` samples at `sr` from `start_s` of the track's notes; a note begun earlier starts at the buffer start.

        Each track gets a new synth, so a render never depends on the tracks rendered before it.
        """
        channel = DRUM_CHANNEL if is_drum else 0
        synth, sfid = self._open(self.soundfonts[soundfont])
        try:
            synth.program_select(channel, sfid, DRUM_BANK if is_drum else 0, program)
            stereo = self._play(synth, channel, notes, start_s, int(np.ceil(n * self.sample_rate / sr)))
        finally:
            synth.delete()
        return resample(stereo.mean(axis=1), self.sample_rate, sr)[:n]

    def _play(
        self, synth: fluidsynth.Synth, channel: int, notes: Sequence[NoteEvent], start_s: float, total: int
    ) -> np.ndarray:
        events = []
        for nt in notes:
            # Note-offs sort before note-ons at the same sample, so a repeated key is released then struck.
            events.append((max(0.0, nt.onset_s - start_s), 1, nt.pitch, nt.velocity))
            events.append((max(0.0, nt.offset_s - start_s), 0, nt.pitch, 0))
        out = np.zeros((total, 2), dtype=np.float32)
        pos = 0
        for t, is_on, pitch, velocity in sorted(events):
            target = min(int(round(t * self.sample_rate)), total)
            if target > pos:
                self._render_into(synth, out[pos:target])
                pos = target
            if is_on:
                synth.noteon(channel, pitch, velocity)
            else:
                synth.noteoff(channel, pitch)
        if total > pos:
            self._render_into(synth, out[pos:])
        return out

    def _render_into(self, synth: fluidsynth.Synth, block: np.ndarray) -> None:
        """Synthesize into `block`, a contiguous (n, 2) float32 view, in place."""
        ptr = block.ctypes.data
        if self._write_float(synth.synth, len(block), ptr, 0, 2, ptr, 1, 2) != 0:
            raise RuntimeError("fluid_synth_write_float failed")
