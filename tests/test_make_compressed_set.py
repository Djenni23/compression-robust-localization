"""Tests for scripts/make_compressed_set.py.

The script runs for hours over several gigabytes, so the properties that matter are the
ones that protect a long job: it must be safely resumable, it must not let one subset
overwrite another, and a failed file must not stop the run.
"""

import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_compressed_set as mcs  # noqa: E402

from src.codecs import TARGET_SR  # noqa: E402

ffmpeg_missing = shutil.which("ffmpeg") is None
needs_ffmpeg = pytest.mark.skipif(ffmpeg_missing, reason="ffmpeg not on PATH")


def write_wav(path: Path, n_samples: int, sr: int = TARGET_SR) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sf.write(str(path), (rng.normal(size=n_samples) * 0.2).astype(np.float32), sr,
             subtype="PCM_16")
    return path


# ---------------------------------------------------------------------------
# resume safety
# ---------------------------------------------------------------------------

def test_a_missing_output_is_not_valid(tmp_path):
    assert mcs.output_is_valid(tmp_path / "absent.wav", 16_000) is False


def test_a_complete_output_is_valid(tmp_path):
    path = write_wav(tmp_path / "ok.wav", 16_000)
    assert mcs.output_is_valid(path, 16_000) is True


def test_a_truncated_output_is_rejected(tmp_path):
    """The failure this check exists for.

    A killed run leaves a half-written wav behind. Trusting it because the path exists
    would shift every label after the cut, on an unknown subset of the data, with nothing
    to show that it happened.
    """
    path = write_wav(tmp_path / "half.wav", 8_000)
    assert mcs.output_is_valid(path, 16_000) is False


def test_an_output_at_the_wrong_sample_rate_is_rejected(tmp_path):
    path = write_wav(tmp_path / "slow.wav", 8_000, sr=8_000)
    assert mcs.output_is_valid(path, 8_000) is False  # right frames, wrong rate


def test_an_unreadable_output_is_rejected(tmp_path):
    path = tmp_path / "garbage.wav"
    path.write_bytes(b"not a wav file at all")
    assert mcs.output_is_valid(path, 16_000) is False


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------

def test_build_tasks_lists_every_condition_and_file(tmp_path):
    sources = [("E1", write_wav(tmp_path / "src" / "a.wav", 16_000), 16_000),
               ("E1", write_wav(tmp_path / "src" / "b.wav", 16_000), 16_000)]
    tasks, already = mcs.build_tasks(sources, ["opus_12k", "mp3_32k"],
                                     tmp_path / "out", overwrite=False)
    assert len(tasks) == 4 and already == 0


def test_build_tasks_skips_outputs_that_are_already_valid(tmp_path):
    source = write_wav(tmp_path / "src" / "a.wav", 16_000)
    sources = [("E1", source, 16_000)]
    out = tmp_path / "out"
    write_wav(out / "opus_12k" / "E1" / "a.wav", 16_000)

    tasks, already = mcs.build_tasks(sources, ["opus_12k", "mp3_32k"], out,
                                     overwrite=False)
    assert already == 1
    assert [t[0] for t in tasks] == ["mp3_32k"]


def test_build_tasks_redoes_a_truncated_output(tmp_path):
    source = write_wav(tmp_path / "src" / "a.wav", 16_000)
    out = tmp_path / "out"
    write_wav(out / "opus_12k" / "E1" / "a.wav", 4_000)  # interrupted run
    tasks, already = mcs.build_tasks([("E1", source, 16_000)], ["opus_12k"], out,
                                     overwrite=False)
    assert already == 0 and len(tasks) == 1


def test_overwrite_ignores_valid_outputs(tmp_path):
    source = write_wav(tmp_path / "src" / "a.wav", 16_000)
    out = tmp_path / "out"
    write_wav(out / "opus_12k" / "E1" / "a.wav", 16_000)
    tasks, already = mcs.build_tasks([("E1", source, 16_000)], ["opus_12k"], out,
                                     overwrite=True)
    assert already == 0 and len(tasks) == 1


def test_the_subset_keeps_e1_and_e2_apart(tmp_path):
    """E1 and E2 are built from the same VCTK utterances, so they share filenames.

    Without the subset level in the output path, one would overwrite the other and half
    the dataset would be paired with the wrong labels.
    """
    name = "p225_001_edited_partial_16k.wav"
    sources = [
        ("E1", write_wav(tmp_path / "E1" / name, 16_000), 16_000),
        ("E2", write_wav(tmp_path / "E2" / name, 16_000), 16_000),
    ]
    tasks, _ = mcs.build_tasks(sources, ["opus_12k"], tmp_path / "out", overwrite=False)
    destinations = {t[3] for t in tasks}
    assert len(destinations) == 2, "E1 and E2 would write to the same file"
    assert any(f"{Path('opus_12k') / 'E1' / name}" in d for d in destinations)
    assert any(f"{Path('opus_12k') / 'E2' / name}" in d for d in destinations)


def test_existing_ancestor_walks_up_to_a_real_directory(tmp_path):
    deep = tmp_path / "a" / "b" / "c" / "d"
    assert mcs._existing_ancestor(deep) == tmp_path.resolve()
    (tmp_path / "a").mkdir()
    assert mcs._existing_ancestor(deep) == (tmp_path / "a").resolve()


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def test_report_round_trip(tmp_path):
    rows = [{
        "condition": "opus_12k", "subset": "E1", "filename": "a.wav",
        "n_samples": 16000, "lag_samples": 0, "lag_ms": 0.0, "corr_peak": 0.97,
        "raw_decoded_samples": 16000, "status": "written", "error": "",
    }]
    path = tmp_path / "report.csv"
    mcs.write_report(path, rows)
    loaded = mcs.read_existing_report(path)
    assert ("opus_12k", "E1", "a.wav") in loaded
    assert loaded[("opus_12k", "E1", "a.wav")]["status"] == "written"


def test_reading_a_missing_report_gives_nothing(tmp_path):
    assert mcs.read_existing_report(tmp_path / "none.csv") == {}


def test_report_keeps_earlier_rows_so_a_resumed_job_ends_complete(tmp_path):
    path = tmp_path / "report.csv"
    mcs.write_report(path, [{
        "condition": "opus_12k", "subset": "E1", "filename": "old.wav",
        "n_samples": 1, "lag_samples": 0, "lag_ms": 0.0, "corr_peak": 1.0,
        "raw_decoded_samples": 1, "status": "written", "error": "",
    }])
    known = mcs.read_existing_report(path)
    known[("mp3_32k", "E1", "new.wav")] = {
        "condition": "mp3_32k", "subset": "E1", "filename": "new.wav",
        "n_samples": 1, "lag_samples": 0, "lag_ms": 0.0, "corr_peak": 1.0,
        "raw_decoded_samples": 1, "status": "written", "error": "",
    }
    mcs.write_report(path, known.values())
    with path.open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 2


def test_summarise_reports_the_lag_per_condition():
    rows = [
        {"condition": "amrnb_12k2", "subset": "E1", "filename": f"{i}.wav",
         "lag_samples": 80, "lag_ms": 5.0, "corr_peak": 0.9, "status": "written"}
        for i in range(3)
    ]
    text = mcs.summarise(rows, ["amrnb_12k2"])
    assert "amrnb_12k2" in text
    assert "80" in text          # one deterministic lag value
    assert "5.00" in text


def test_summarise_counts_failures():
    rows = [
        {"condition": "opus_6k", "subset": "E1", "filename": "a.wav",
         "lag_samples": 1, "lag_ms": 0.06, "corr_peak": 0.8, "status": "written"},
        {"condition": "opus_6k", "subset": "E1", "filename": "b.wav",
         "status": "failed", "error": "boom"},
    ]
    text = mcs.summarise(rows, ["opus_6k"])
    line = [l for l in text.splitlines() if "opus_6k" in l][0]
    assert line.split()[1] == "1"   # written
    assert line.split()[2] == "1"   # failed


# ---------------------------------------------------------------------------
# one task
# ---------------------------------------------------------------------------

@needs_ffmpeg
def test_process_one_writes_a_file_of_the_right_length(tmp_path):
    source = write_wav(tmp_path / "a.wav", 2 * TARGET_SR)
    destination = tmp_path / "out" / "a.wav"
    row = mcs._process_one(("opus_12k", "E1", str(source), str(destination),
                            2 * TARGET_SR))
    assert row["status"] == "written", row["error"]
    assert sf.info(str(destination)).frames == 2 * TARGET_SR
    assert abs(float(row["lag_ms"])) < 20.0


def test_process_one_returns_a_failed_row_instead_of_raising(tmp_path):
    """One bad file must not end a multi-hour job."""
    row = mcs._process_one(("opus_12k", "E1", str(tmp_path / "absent.wav"),
                            str(tmp_path / "out.wav"), 16_000))
    assert row["status"] == "failed"
    assert row["error"]


def test_process_one_rejects_an_unknown_condition(tmp_path):
    source = write_wav(tmp_path / "a.wav", 16_000)
    row = mcs._process_one(("mp3_999k", "E1", str(source),
                            str(tmp_path / "out.wav"), 16_000))
    assert row["status"] == "failed"
    assert "KeyError" in row["error"]


# ---------------------------------------------------------------------------
# integration with the loader
# ---------------------------------------------------------------------------

@needs_ffmpeg
def test_the_loader_finds_what_this_script_wrote(fake_dataset, tmp_path):
    """The layout contract between this script and src/data.py, checked in one place.

    If either side changes the path shape, the loader quietly falls back to compressing
    on the fly: the run still works, just many times slower, and nothing says why. That
    is what ``n_fallback`` is for, and this test pins it at zero.
    """
    from src.data import PartialEditDataset, load_metadata

    csv_path, dataset_root, _ = fake_dataset
    utterances, _ = load_metadata(csv_path, dataset_root)
    sources = [(u.subset, u.path, u.n_samples) for u in utterances[:4]]

    out_root = tmp_path / "compressed"
    tasks, _ = mcs.build_tasks(sources, ["opus_12k"], out_root, overwrite=False)
    for task in tasks:
        Path(task[3]).parent.mkdir(parents=True, exist_ok=True)
        row = mcs._process_one(task)
        assert row["status"] == "written", row["error"]

    dataset = PartialEditDataset(
        utterances[:4], n_frames=40, codec_pool=["opus_12k"],
        precomputed_root=out_root, seed=0,
    )
    items = [dataset[i] for i in range(len(dataset))]
    assert all(item["condition"] == "opus_12k" for item in items)
    assert dataset.n_fallback == 0, "the loader did not find the precomputed copies"
    assert all(item["n_frames"] == 40 for item in items)


@needs_ffmpeg
def test_a_missing_cache_falls_back_and_is_counted(fake_dataset, tmp_path):
    from src.data import PartialEditDataset, load_metadata

    csv_path, dataset_root, _ = fake_dataset
    utterances, _ = load_metadata(csv_path, dataset_root)
    dataset = PartialEditDataset(
        utterances[:2], n_frames=40, codec_pool=["mp3_32k"],
        precomputed_root=tmp_path / "does_not_exist", seed=0,
    )
    _ = [dataset[i] for i in range(len(dataset))]
    assert dataset.n_fallback == 2
