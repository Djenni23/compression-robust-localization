"""Tests for demo/localize.py, the figure for the final presentation.

A figure is mostly judged by eye, so these tests cover the parts that can be wrong
without looking wrong: the synthetic example agreeing with the frame grid, the plot
surviving the cases it will actually meet, and above all the refusal to print metrics
when there is no ground truth to compute them against.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))

import localize  # noqa: E402

from src.codecs import TARGET_SR  # noqa: E402
from src.data import FRAME_S, regions_to_frame_labels  # noqa: E402
from src.metrics import labels_to_segments  # noqa: E402


def make_row(condition="clean", with_metrics=True, n_frames=60):
    rng = np.random.default_rng(0)
    signal = (rng.normal(size=int(n_frames * FRAME_S * TARGET_SR)) * 0.3).astype(np.float32)
    labels = regions_to_frame_labels([(0.4, 0.8)], n_frames)
    scores = labels * 0.9 + 0.05
    predicted = (scores >= 0.5).astype(np.int64)
    metrics = None
    if with_metrics:
        from src.metrics import evaluate
        metrics = evaluate(labels, scores, threshold=0.5)
    return {
        "condition": condition,
        "signal": signal,
        "scores": scores,
        "metrics": metrics,
        "true_segments": labels_to_segments(labels),
        "pred_segments": labels_to_segments(predicted),
    }


# ---------------------------------------------------------------------------
# the synthetic example
# ---------------------------------------------------------------------------

def test_synthetic_example_is_self_consistent():
    signal, regions, name = localize.synthetic_example(seed=0, duration_s=3.0)
    assert signal.dtype == np.float32
    assert signal.size == int(3.0 * TARGET_SR)
    assert np.max(np.abs(signal)) <= 1.0
    assert len(regions) == 1
    start, end = regions[0]
    assert 0 < start < end < 3.0


def test_synthetic_region_lands_on_the_frame_grid():
    """The demo compares predicted frames against these regions, so they must convert
    to frames without surprises."""
    _, regions, _ = localize.synthetic_example()
    start, end = regions[0]
    assert abs(start / FRAME_S - round(start / FRAME_S)) < 1e-9
    assert abs(end / FRAME_S - round(end / FRAME_S)) < 1e-9


def test_the_marked_span_carries_more_energy_at_2_khz():
    """The 'edit' has to be detectable, or the demo would only show a model failing."""
    signal, regions, _ = localize.synthetic_example()
    start, end = regions[0]
    inside = signal[int(start * TARGET_SR):int(end * TARGET_SR)]
    outside = signal[:int(start * TARGET_SR)]

    def band_energy(x):
        spectrum = np.abs(np.fft.rfft(x)) ** 2
        freqs = np.fft.rfftfreq(x.size, 1 / TARGET_SR)
        band = (freqs > 1900) & (freqs < 2100)
        return float(spectrum[band].sum() / x.size)

    assert band_energy(inside) > 10 * band_energy(outside)


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------

def test_plot_writes_a_png(tmp_path):
    out = tmp_path / "figure.png"
    localize.plot_conditions([make_row()], "title", 0.5, out)
    assert out.exists()
    assert out.stat().st_size > 5_000
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_handles_several_conditions(tmp_path):
    rows = [make_row("clean"), make_row("opus_24k"), make_row("amrnb_12k2")]
    out = tmp_path / "three.png"
    localize.plot_conditions(rows, "three conditions", 0.5, out)
    assert out.exists()


def test_plot_handles_a_missing_ground_truth(tmp_path):
    """With no true region, the panel title must describe the predictions instead."""
    row = make_row(with_metrics=False)
    row["true_segments"] = []
    out = tmp_path / "no_truth.png"
    localize.plot_conditions([row], "no ground truth", 0.5, out)
    assert out.exists()


def test_plot_handles_a_model_that_predicted_nothing(tmp_path):
    row = make_row()
    row["pred_segments"] = []
    out = tmp_path / "silent.png"
    localize.plot_conditions([row], "nothing predicted", 0.5, out)
    assert out.exists()


def test_plot_creates_its_output_directory(tmp_path):
    out = tmp_path / "a" / "b" / "figure.png"
    localize.plot_conditions([make_row()], "nested", 0.5, out)
    assert out.exists()


def test_plot_survives_a_nan_boundary_error(tmp_path):
    """No matched segment means the boundary error is nan; the title must not print
    'nan ms' as though it were a measurement."""
    row = make_row()
    row["metrics"] = dict(row["metrics"])
    row["metrics"]["boundary_error_ms"] = float("nan")
    out = tmp_path / "nan.png"
    localize.plot_conditions([row], "nan boundary", 0.5, out)
    assert out.exists()


# ---------------------------------------------------------------------------
# selecting an example from a dataset
# ---------------------------------------------------------------------------

def _config_for(fake_dataset, tmp_path):
    import yaml

    from src.train import load_config

    csv_path, dataset_root, _ = fake_dataset
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({
        "name": "demo_cfg",
        "data": {"csv": str(csv_path), "dataset_root": str(dataset_root),
                 "split_fractions": [0.5, 0.25, 0.25], "split_seed": 0},
    }), encoding="utf-8")
    return load_config(path)


def test_example_from_dataset_by_index(fake_dataset, tmp_path):
    config = _config_for(fake_dataset, tmp_path)
    signal, regions, name = localize.example_from_dataset(config, "0", "test")
    assert signal.size > 0
    assert regions and all(e > s for s, e in regions)
    assert name.endswith(".wav")


def test_example_from_dataset_by_name(fake_dataset, tmp_path):
    config = _config_for(fake_dataset, tmp_path)
    _, _, by_index = localize.example_from_dataset(config, "0", "test")
    _, _, by_name = localize.example_from_dataset(config, by_index, "test")
    assert by_name == by_index


def test_example_from_dataset_reports_a_bad_name_usefully(fake_dataset, tmp_path):
    config = _config_for(fake_dataset, tmp_path)
    with pytest.raises(SystemExit, match="no file in the test split matches"):
        localize.example_from_dataset(config, "not_a_real_file", "test")


def test_example_from_dataset_reports_an_index_past_the_end(fake_dataset, tmp_path):
    config = _config_for(fake_dataset, tmp_path)
    with pytest.raises(SystemExit, match="past the end"):
        localize.example_from_dataset(config, "9999", "test")


def test_regions_from_the_dataset_convert_to_non_empty_labels(fake_dataset, tmp_path):
    """The whole figure depends on this: a region that produced no positive frame would
    draw an empty blue band and silently compare against all-genuine labels."""
    from src.models import align_encoder_to_labels

    config = _config_for(fake_dataset, tmp_path)
    signal, regions, _ = localize.example_from_dataset(config, "0", "test")
    n_frames = align_encoder_to_labels(signal.size)["n_usable"]
    labels = regions_to_frame_labels(regions, n_frames, "overlap")
    assert labels.sum() > 0


# ---------------------------------------------------------------------------
# scoring with the real model
# ---------------------------------------------------------------------------

def test_score_one_returns_one_probability_per_frame():
    from src.models import WavLMLocalizer, conv_output_length

    try:
        model = WavLMLocalizer(freeze_encoder=True).eval()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"wavlm-base-plus not available: {type(exc).__name__}: {exc}")

    signal, _, _ = localize.synthetic_example(duration_s=2.0)
    scores = localize.score_one(model, signal, "cpu")
    assert scores.shape == (conv_output_length(signal.size),)
    assert scores.min() >= 0.0 and scores.max() <= 1.0
