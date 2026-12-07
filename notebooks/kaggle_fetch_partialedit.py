"""Fetch PartialEdit on Kaggle and save it as a reusable Kaggle Dataset.

Paste this into a Kaggle notebook cell and run it with "Save & Run All (Commit)". The
contents of ``/kaggle/working`` then become a Dataset you attach to every later notebook,
so the download happens once and never again.

Why do this on Kaggle rather than locally
-----------------------------------------
Training needs a GPU, and the GPU is here. Downloading 12 GB to a laptop only to upload
it back to Kaggle is the same bytes twice, over a home connection instead of a datacenter
one. The only part worth having locally is a small sample for checking code.

Run it **once per subset**
--------------------------
Set ``SUBSET`` below and commit; then change it and commit again. One dataset per subset,
because a notebook's output is capped at 20 GB and the two subsets together extract to
roughly that. Measured compression ratio on E1: a 3.37 GB archive extracts to about
5.7 GB, so E1 lands near 5.7 GB and E2 near 14.7 GB. Each fits comfortably on its own;
together they would be at the limit, and a run that dies at 19.9 GB wastes an hour.

Settings for the commit
-----------------------
* Accelerator: **None**. This only downloads and unpacks; a GPU would be idle and would
  eat the weekly quota.
* Internet: **on**. Required to reach Zenodo.
* Persistence: not needed; the committed output is what becomes the dataset.
"""

import hashlib
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

# --------------------------------------------------------------------------
# what to fetch
# --------------------------------------------------------------------------
SUBSET = "E1"          # change to "E2" and commit a second time
RECORD = "18829689"    # version 1.1; do NOT use 15519188, see below

# Version 1.1 is not a repackaging of 1.0: every checksum changed, three files were
# added, and the E2 / E2-Codec sizes swapped, which suggests the two were mislabelled in
# the first release. Pin the record id so a future version cannot change the data under
# a run that has already produced results.

BASE = f"https://zenodo.org/records/{RECORD}/files"

# md5 sums as the Zenodo API reports them for this record.
CHECKSUMS = {
    "E1.tar.gz": "1f489d2ff488ddd6c9b655127725af2f",
    "E2.tar.gz": "0e2cb7ba075b301de55ab8657cfa7631",
    "PartialEdit_E1E2.csv": "3ff74c4e5cab69013d1d9c4a30f59cae",
    "PartialEdit_spk.zip": "09b1e6e2e345918ee8250b547dcd67ba",
    "modified_txt.tar.gz": "108934d45414c92c1bd14c9dc89b227b",
    "txt.tar.gz": "5191f55b438d71cb47f07ccd75eddb43",
    "README.md": "14f0fee2123e6b31ef9e36f3377c00f0",
}

SMALL = ["PartialEdit_E1E2.csv", "PartialEdit_spk.zip", "README.md",
         "modified_txt.tar.gz", "txt.tar.gz"]

OUT = Path("/kaggle/working/PartialEdit")
# Archives go to scratch, which is not saved into the dataset. Only the extracted audio
# should end up in the output, or the dataset would carry both and double in size.
SCRATCH = Path("/kaggle/temp/partialedit_archives")


def md5(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(name: str, destination: Path) -> Path:
    """Download one file and verify it, resuming if the session restarted."""
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / name
    expected = CHECKSUMS.get(name)

    if path.exists() and expected and md5(path) == expected:
        print(f"  {name}: already present and verified")
        return path

    print(f"  {name}: downloading")
    subprocess.run(
        ["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "5", "-C", "-",
         "-o", str(path), f"{BASE}/{name}?download=1"],
        check=True,
    )
    if expected:
        got = md5(path)
        if got != expected:
            # A corrupt archive extracts into files that are silently truncated, and a
            # truncated wav shifts every label after the cut. Fail here instead.
            path.unlink()
            raise RuntimeError(f"{name}: md5 {got}, expected {expected}")
        print(f"  {name}: md5 ok")
    return path


def unpack(path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    print(f"  unpacking {path.name}")
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            archive.extractall(destination)
    else:
        with tarfile.open(path) as archive:
            # filter="data" refuses absolute paths and paths escaping the destination.
            # These archives are from a trusted source, but a download is still a
            # download and this costs nothing.
            try:
                archive.extractall(destination, filter="data")
            except TypeError:        # Python < 3.12
                archive.extractall(destination)


print(f"fetching PartialEdit {SUBSET} from Zenodo record {RECORD}")
OUT.mkdir(parents=True, exist_ok=True)

for name in SMALL:
    path = fetch(name, SCRATCH)
    if path.suffix in {".gz", ".zip"}:
        unpack(path, OUT)
    else:
        shutil.copy(path, OUT / name)

archive = fetch(f"{SUBSET}.tar.gz", SCRATCH)
unpack(archive, OUT)

# The archives live in scratch and are not part of the dataset, but removing them frees
# space for the next step of a long session.
shutil.rmtree(SCRATCH, ignore_errors=True)

wavs = list(OUT.rglob("*.wav"))
size_gb = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e9
print()
print(f"{len(wavs):,} wav files, {size_gb:.2f} GB in {OUT}")
print("commit the notebook; the output becomes a Dataset you can attach elsewhere.")

if size_gb > 19:
    print("WARNING: close to the 20 GB output cap. Commit one subset at a time.")

# A quick look, so a broken commit is visible before it is used for a month.
import soundfile as sf

for path in wavs[:3]:
    info = sf.info(str(path))
    print(f"  {path.relative_to(OUT)}  {info.samplerate} Hz  "
          f"{info.channels} ch  {info.duration:.2f} s")
