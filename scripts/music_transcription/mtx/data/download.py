"""Downloads of the raw datasets, SoundFonts and impulse responses, each with its license on record.

Every asset lands in its own directory `<raw_root>/<asset>/`, with `SOURCE.json` (URLs, checksums, license).
Archives extract into a fresh subdirectory, with member paths checked so nothing is written outside it.

    python -m mtx.data.download --data-root $MTX_DATA_ROOT guitarset maestro-midi soundfont-fluidr3 ...
    python -m mtx.data.download --list
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

from mtx.data.paths import resolve_data_root

_CHUNK = 1 << 20
_TIMEOUT_S = 60
_ARCHIVE_SUFFIXES = (".tar.gz", ".tar.xz", ".tar.bz2", ".tbz2", ".tgz", ".zip")


@dataclass(frozen=True)
class RemoteFile:
    url: str
    filename: str
    size: int | None = None
    md5: str | None = None
    extract: bool = False


@dataclass(frozen=True)
class Asset:
    name: str
    license: str
    files: tuple[RemoteFile, ...]
    homepage: str
    note: str = ""


_ZENODO = "https://zenodo.org/records/{record}/files/{key}?download=1"
_MAESTRO = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/"
_LMD = "http://hog.ee.columbia.edu/craffel/lmd/"
_GH_RAW = "https://raw.githubusercontent.com/"

ASSETS: dict[str, Asset] = {
    a.name: a
    for a in (
        Asset(
            "guitarset",
            "CC-BY-4.0",
            (
                RemoteFile(
                    _ZENODO.format(record=3371780, key="annotation.zip"),
                    "annotation.zip",
                    39132574,
                    "b39b78e63d3446f2e54ddb7a54df9b10",
                    extract=True,
                ),
                RemoteFile(
                    _ZENODO.format(record=3371780, key="audio_mono-mic.zip"),
                    "audio_mono-mic.zip",
                    656927981,
                    "275966d6610ac34999b58426beb119c3",
                    extract=True,
                ),
            ),
            "https://guitarset.weebly.com",
        ),
        Asset(
            "maestro-midi",
            "CC-BY-NC-SA-4.0",
            (
                RemoteFile(
                    _MAESTRO + "maestro-v3.0.0-midi.zip",
                    "maestro-v3.0.0-midi.zip",
                    58416533,
                    "b7656589d0ff8f1170d13f69837390ba",
                    extract=True,
                ),
                RemoteFile(
                    _MAESTRO + "maestro-v3.0.0.csv", "maestro-v3.0.0.csv", 298977, "a58880e1f235de49a5914979dcc543ee"
                ),
            ),
            "https://magenta.tensorflow.org/datasets/maestro",
            "audio is read per piece from the 108 GB zip with HTTP range requests (mtx.data.maestro_audio)",
        ),
        Asset(
            "lakh-clean",
            "CC-BY-4.0",
            (RemoteFile(_LMD + "clean_midi.tar.gz", "clean_midi.tar.gz", 234283029, extract=True),),
            "https://colinraffel.com/projects/lmd/",
        ),
        Asset(
            "lakh-matched",
            "CC-BY-4.0",
            (RemoteFile(_LMD + "lmd_matched.tar.gz", "lmd_matched.tar.gz", 1407072670, extract=True),),
            "https://colinraffel.com/projects/lmd/",
        ),
        Asset(
            "basic-pitch",
            "Apache-2.0",
            (
                RemoteFile(
                    _GH_RAW + "spotify/basic-pitch/v0.4.0/basic_pitch/saved_models/icassp_2022/nmp.onnx",
                    "nmp.onnx",
                    230444,
                    "883df6247c450a4cd693c758a9b753df",
                ),
            ),
            "https://github.com/spotify/basic-pitch",
            "the note model of the note-model front end (mtx.data.note_model), as basic-pitch 0.4.0 ships it",
        ),
        Asset(
            "slakh-splits",
            "CC-BY-4.0",
            (
                RemoteFile(_GH_RAW + "ethman/slakh-utils/master/splits/duplicates.json", "duplicates.json", 268523),
                RemoteFile(_GH_RAW + "ethman/slakh-utils/master/splits/redux.json", "redux.json", 119104),
            ),
            "https://github.com/ethman/slakh-utils",
            "maps every Slakh2100 track to its Lakh MIDI md5, so Lakh renders can follow Slakh's split",
        ),
        Asset(
            "babyslakh",
            "CC-BY-4.0",
            (
                RemoteFile(
                    _ZENODO.format(record=4603870, key="babyslakh_16k.tar.gz"),
                    "babyslakh_16k.tar.gz",
                    882818115,
                    "311096dc2bde7d61c97e930edbfc7f78",
                    extract=True,
                ),
            ),
            "https://zenodo.org/records/4603870",
            "Track00001-00020 of Slakh2100, all in its train range",
        ),
        Asset(
            "slakh2100",
            "CC-BY-4.0",
            (
                RemoteFile(
                    _ZENODO.format(record=4599666, key="slakh2100_flac_redux.tar.gz"),
                    "slakh2100_flac_redux.tar.gz",
                    104322767708,
                    "f4b71b6c45ac9b506f59788456b3f0c4",
                    extract=True,
                ),
            ),
            "https://zenodo.org/records/4599666",
            "about 105 GB; cloud builds only",
        ),
        Asset(
            "musicnet-em",
            "CC-BY-NC-SA-4.0",
            (
                RemoteFile(
                    _GH_RAW + "benadar293/benadar293.github.io/main/musicnet_em.zip",
                    "musicnet_em.zip",
                    3225899,
                    "91060f59a92ccae8c9d2bf88c63381d7",
                    extract=True,
                ),
            ),
            "https://benadar293.github.io",
            "refined MusicNet labels (Maman & Bermano, ICML 2022)",
        ),
        Asset(
            "musicnet",
            "CC-BY-4.0",
            (
                RemoteFile(
                    _ZENODO.format(record=5120004, key="musicnet.tar.gz"),
                    "musicnet.tar.gz",
                    11097394998,
                    "844764911fa0d5b97c97da944a057590",
                    extract=True,
                ),
                RemoteFile(
                    _ZENODO.format(record=5120004, key="musicnet_metadata.csv"),
                    "musicnet_metadata.csv",
                    43775,
                    "1caef62cee9c875235e62aac368b49d8",
                ),
            ),
            "https://zenodo.org/records/5120004",
            "about 11 GB",
        ),
        Asset(
            "rir-air",
            "MIT",
            (
                RemoteFile(
                    "https://www.iks.rwth-aachen.de/fileadmin/user_upload/downloads/forschung/tools-downloads/"
                    "air_database_release_1_4.zip",
                    "air_database_release_1_4.zip",
                    202650373,
                    extract=True,
                ),
            ),
            "https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/aachen-impulse-response-database/",
            "Aachen Impulse Response database 1.4 (.mat files; license.txt inside)",
        ),
        Asset(
            "soundfont-fluidr3",
            "MIT",
            (
                RemoteFile(
                    "https://github.com/pianobooster/fluid-soundfont/releases/download/v3.1/FluidR3_GM.sf2",
                    "FluidR3_GM.sf2",
                    148398306,
                ),
            ),
            "https://salsa.debian.org/multimedia-team/fluid-soundfont",
        ),
        Asset(
            "soundfont-generaluser",
            "LicenseRef-GeneralUser-GS-2.0",
            (
                RemoteFile(
                    _GH_RAW + "mrbumpy409/GeneralUser-GS/684543d5e5efaef08d02be50dcda8d552478fa60/GeneralUser-GS.sf2",
                    "GeneralUser-GS.sf2",
                    32319396,
                ),
            ),
            "https://github.com/mrbumpy409/GeneralUser-GS",
            "free for any use, including commercial; sample provenance is not fully documented by its author",
        ),
        Asset(
            "soundfont-musescore",
            "MIT",
            (
                RemoteFile(
                    "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2",
                    "MuseScore_General.sf2",
                    215614036,
                ),
            ),
            "https://musescore.org/en/handbook/3/soundfonts-and-sfz-files",
        ),
        Asset(
            "soundfont-timgm6mb",
            "GPL-2.0",
            (
                RemoteFile(
                    "https://sources.debian.org/data/main/t/timgm6mb-soundfont/1.3-5/TimGM6mb.sf2",
                    "TimGM6mb.sf2",
                    5969788,
                ),
            ),
            "https://sourceforge.net/projects/mscore/files/soundfont/",
        ),
        Asset(
            "soundfont-salamander",
            "CC-BY-3.0",
            (
                RemoteFile(
                    "https://freepats.zenvoid.org/Piano/SalamanderGrandPiano/SalamanderGrandPiano-SF2-V3+20200602.tar.xz",
                    "SalamanderGrandPiano-SF2-V3+20200602.tar.xz",
                    310397984,
                    extract=True,
                ),
            ),
            "https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html",
            "piano only: renders use it for piano programs 0-7",
        ),
    )
}


def download_file(remote: RemoteFile, dest: Path) -> Path:
    """Stream `remote` to `dest`, checking size and md5; a complete file already there is kept."""
    if dest.is_file() and (remote.size is None or dest.stat().st_size == remote.size):
        return dest
    part = dest.with_name(dest.name + ".part")
    md5 = hashlib.md5()
    with requests.get(remote.url, stream=True, timeout=_TIMEOUT_S) as r:
        r.raise_for_status()
        with part.open("wb") as f:
            for chunk in r.iter_content(_CHUNK):
                f.write(chunk)
                md5.update(chunk)
    size = part.stat().st_size
    if remote.size is not None and size != remote.size:
        raise OSError(
            f"{remote.url}: got {size} bytes, expected {remote.size}; the file changed or the transfer broke"
        )
    if remote.md5 is not None and md5.hexdigest() != remote.md5:
        raise OSError(f"{remote.url}: md5 {md5.hexdigest()} != {remote.md5}")
    os.replace(part, dest)
    return dest


def extract_archive(archive: Path, dest: Path) -> Path:
    """Unpack a zip or tar archive into the new directory `dest`; refuses members that escape it."""
    if dest.exists():
        return dest
    tmp = dest.with_name(dest.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    root = tmp.resolve()
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if not (root / member).resolve().is_relative_to(root):
                    raise ValueError(f"{archive}: member {member!r} escapes the extraction directory")
            zf.extractall(tmp)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(tmp, filter="data")  # the "data" filter rejects absolute paths, links out and devices
    os.replace(tmp, dest)
    return dest


def resolve_extract_dir(directory: Path, filename: str) -> Path:
    """Where an archive unpacks: its name without the archive suffix."""
    suffix = next((s for s in _ARCHIVE_SUFFIXES if filename.endswith(s)), None)
    if suffix is None:
        raise ValueError(f"{filename}: not a known archive type {_ARCHIVE_SUFFIXES}")
    return directory / filename[: -len(suffix)]


def fetch_asset(name: str, raw_root: Path, keep_archives: bool = False) -> Path:
    """Download (and extract) asset `name` under `raw_root/name`, then write its `SOURCE.json`."""
    asset = ASSETS[name]
    directory = raw_root / name
    directory.mkdir(parents=True, exist_ok=True)
    for remote in asset.files:
        target = directory / remote.filename
        if not remote.extract:
            download_file(remote, target)
            continue
        extracted = resolve_extract_dir(directory, remote.filename)
        if extracted.exists():
            continue
        extract_archive(download_file(remote, target), extracted)
        if not keep_archives:
            target.unlink()
    (directory / "SOURCE.json").write_text(json.dumps(asdict(asset), indent=2) + "\n")
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assets", nargs="*", choices=sorted(ASSETS), metavar="ASSET")
    parser.add_argument("--data-root", type=Path, help="defaults to $MTX_DATA_ROOT; assets go under <root>/raw")
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--list", action="store_true", help="print every asset with its size and license")
    args = parser.parse_args()
    if args.list:
        for a in ASSETS.values():
            size = sum(f.size or 0 for f in a.files) / 1e9
            print(f"{a.name:24s} {size:8.2f} GB  {a.license:30s} {a.note}")
        return
    raw_root = resolve_data_root(args.data_root) / "raw"
    for name in args.assets:
        print(f"{name}: {fetch_asset(name, raw_root, args.keep_archives)}")


if __name__ == "__main__":
    main()
