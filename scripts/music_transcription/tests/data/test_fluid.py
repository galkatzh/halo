"""FluidSynth renders load one SoundFont at a time and hold none between tracks (keeps build workers small)."""

import numpy as np
import pytest
from mtx.data.sources.base import NoteEvent
from mtx.data.synth import fluid

pytestmark = pytest.mark.skipif(fluid.fluidsynth is None, reason="libfluidsynth is not installed")


class _SpySynth(fluid.fluidsynth.Synth if fluid.fluidsynth else object):
    """Counts the SoundFonts loaded across all live synths."""

    loaded: list[str] = []
    peak = 0

    def sfload(self, filename, update_midi_preset=0):
        _SpySynth.loaded.append(filename)
        _SpySynth.peak = max(_SpySynth.peak, len(_SpySynth.loaded))
        return super().sfload(filename, update_midi_preset)

    def delete(self):
        _SpySynth.loaded.clear()
        super().delete()


@pytest.fixture
def spy(monkeypatch):
    _SpySynth.loaded, _SpySynth.peak = [], 0
    monkeypatch.setattr(fluid.fluidsynth, "Synth", _SpySynth)
    return _SpySynth


def test_soundfonts_load_one_at_a_time_and_never_stay(spy, small_soundfont):
    two = {"a": small_soundfont, "b": small_soundfont}
    renderer = fluid.FluidRenderer(two)
    assert spy.peak == 1 and spy.loaded == []
    notes = [NoteEvent(0.1, 0.6, 60, 100, 0, False), NoteEvent(0.3, 0.9, 64, 90, 0, False)]
    audio = renderer.render_track("b", 0, False, notes, 0.0, 16000, 16000)
    assert spy.peak == 1 and spy.loaded == []
    assert audio.shape == (16000,) and np.abs(audio[2000:]).max() > 0.01
    # Nothing sounds before the first note-on at 0.1 s.
    assert np.abs(audio[:1500]).max() < 1e-3


def test_render_is_independent_of_the_previous_track(small_soundfont):
    renderer = fluid.FluidRenderer({small_soundfont.name: small_soundfont})
    notes = [NoteEvent(0.0, 0.5, 48, 100, 0, False)]
    first = renderer.render_track(small_soundfont.name, 0, False, notes, 0.0, 16000, 16000)
    renderer.render_track(
        small_soundfont.name, 40, False, [NoteEvent(0.0, 1.0, 72, 127, 40, False)], 0.0, 16000, 16000
    )
    again = renderer.render_track(small_soundfont.name, 0, False, notes, 0.0, 16000, 16000)
    np.testing.assert_array_equal(first, again)


def test_preset_lookup_skips_soundfonts_without_the_preset(small_soundfont):
    renderer = fluid.FluidRenderer({small_soundfont.name: small_soundfont})
    assert (0, 0) in renderer.presets[small_soundfont.name] and (128, 0) in renderer.presets[small_soundfont.name]
    assert renderer.find_soundfonts_with(0, is_drum=False) == [small_soundfont.name]
    assert renderer.find_soundfonts_with(127, is_drum=True) == []
