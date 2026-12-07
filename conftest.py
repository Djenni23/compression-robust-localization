"""Shared test setup: import path, and a fake PartialEdit dataset.

pytest inserts the directory of the top-level ``conftest.py`` into ``sys.path``, so
keeping this file at the repository root is enough for ``from src import ...``; no
installation step is needed.

The fake dataset lives here rather than in one test module because the data, training,
precompute and demo tests all need it. It is deliberately small and synthetic: the real
PartialEdit release is about 12 GB and none of the logic under test needs real speech.

What it does need is the **real** shape of the release, and that was corrected once the
actual files arrived. The annotation file therefore mirrors what was measured in
``PartialEdit_E1E2.csv``, not what the Zenodo description said:

* no header row;
* the first field is a path relative to the dataset root, with the subset in it;
* the last field is the total duration;
* everything between is start/end pairs, so a row has 4, 6 or 8 fields.

It also ships official-style speaker lists, since the release defines its own splits.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGET_SR = 16_000


def build_fake_partialedit(root: Path, n_speakers: int = 6, n_per_speaker: int = 3,
                           subsets=("E1",)):
    """Write a PartialEdit-shaped dataset under ``root``.

    Returns ``(csv_path, dataset_root, spec)``. ``spec`` maps each relative path to the
    ground truth the fixture created, so a test can check the loader against it.
    """
    rows = []
    spec = {}
    rng = np.random.default_rng(0)

    for subset in subsets:
        for s_index in range(n_speakers):
            speaker = f"p{225 + s_index}"
            for utt in range(n_per_speaker):
                duration_s = 1.5 + 0.5 * ((s_index + utt) % 5)   # 1.5 s to 3.5 s
                n_samples = int(duration_s * TARGET_SR)
                name = f"{speaker}_{utt + 1:03d}_edited_partial_16k.wav"
                rel_path = f"{subset}/{speaker}/{name}"
                path = root / rel_path
                path.parent.mkdir(parents=True, exist_ok=True)

                # A tone inside each edited region, so the task is learnable and a smoke
                # training run can show the loss actually falling.
                t = np.arange(n_samples) / TARGET_SR
                signal = rng.normal(size=n_samples) * 0.2

                start = 0.4 + 0.1 * utt
                end = start + 0.3
                regions = [(start, end)]
                if utt == 2:                       # a second region on every third file
                    regions.append((end + 0.2, end + 0.4))

                for r_start, r_end in regions:
                    i0, i1 = int(r_start * TARGET_SR), int(r_end * TARGET_SR)
                    signal[i0:i1] += 0.4 * np.sin(2 * np.pi * 2000 * t[i0:i1])

                sf.write(str(path), np.clip(signal, -1, 1).astype(np.float32),
                         TARGET_SR, subtype="PCM_16")

                # The real row layout: path, then every boundary, then the duration.
                bounds = [f"{v:.2f}" for r in regions for v in r]
                rows.append(",".join([rel_path, *bounds,
                                      f"{n_samples / TARGET_SR:.2f}"]))
                spec[rel_path] = {"n_samples": n_samples, "regions": regions,
                                  "speaker": speaker, "subset": subset}

    csv_path = root / "PartialEdit_E1E2.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Official-style speaker lists, as PartialEdit_spk.zip provides them.
    speakers = [f"p{225 + i}" for i in range(n_speakers)]
    cut_train = max(1, n_speakers // 2)
    cut_dev = max(cut_train + 1, cut_train + n_speakers // 4)
    for split, members in (("train", speakers[:cut_train]),
                           ("dev", speakers[cut_train:cut_dev]),
                           ("eval", speakers[cut_dev:])):
        folder = root / "spk" / split
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{split}.spk").write_text("\n".join(members) + "\n", encoding="utf-8")

    return csv_path, root, spec


@pytest.fixture(scope="session")
def fake_dataset(tmp_path_factory):
    """``(csv_path, dataset_root, spec)`` for a 6-speaker, 18-file fake dataset."""
    return build_fake_partialedit(tmp_path_factory.mktemp("fake_partialedit"))


@pytest.fixture(scope="session")
def utterances(fake_dataset):
    """The fake dataset loaded through the real loader."""
    from src.data import load_metadata

    csv_path, dataset_root, _ = fake_dataset
    items, report = load_metadata(csv_path, dataset_root)
    assert report["missing_audio"] == 0
    assert report["unparsable_rows"] == 0
    return items
