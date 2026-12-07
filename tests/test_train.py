"""Tests for src/train.py: config validation, bookkeeping, and a real smoke run.

Most of these are about refusing bad configurations. That is where the value is: a
training loop that crashes is a nuisance, but a training loop that runs happily on a
config it silently misread produces a number nobody can trace, and the course grades
traceability.
"""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import yaml

from src.train import (
    ExperimentConfig,
    FeatureCache,
    load_config,
    prepare_run_dir,
    set_seeds,
    validate_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"


def write_config(tmp_path: Path, **overrides) -> Path:
    """A minimal valid config, with the given sections merged in."""
    base = {
        "name": "unit_test",
        "seed": 0,
        "data": {"csv": "x.csv", "dataset_root": "audio"},
    }
    for section, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(section), dict):
            base[section] = {**base[section], **value}
        else:
            base[section] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(base), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# the configs that ship with the repository
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")))
def test_every_shipped_config_is_valid(path):
    """A typo in a committed config must fail here, not after an hour of GPU time."""
    config = load_config(path)
    assert config.name
    assert config.data.csv


def test_h1_and_h2_differ_only_in_the_augmentation():
    """The ablation discipline, enforced as a test.

    H2 claims codec augmentation is what improves compressed-audio localization. That
    claim only holds if the two runs are identical in everything else. If someone also
    changes the learning rate or the crop length, the comparison measures the sum of the
    changes and the ablation is worthless. This test is the cheapest possible guard.
    """
    h1 = asdict(load_config(CONFIG_DIR / "h1_baseline_clean.yaml"))
    h2 = asdict(load_config(CONFIG_DIR / "h2_codec_augmented.yaml"))

    differences = set()

    def walk(a, b, prefix=""):
        for key in set(a) | set(b):
            path = f"{prefix}{key}"
            if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
                walk(a[key], b[key], prefix=path + ".")
            elif a.get(key) != b.get(key):
                differences.add(path)

    walk(h1, h2)
    assert differences == {"name", "training.codec_pool"}, (
        f"H1 and H2 differ in {sorted(differences)}; only the name and the codec pool "
        "may differ, or the ablation does not isolate the augmentation"
    )


def test_the_augmented_config_keeps_clean_in_the_pool():
    config = load_config(CONFIG_DIR / "h2_codec_augmented.yaml")
    assert config.training.codec_pool is not None
    assert "clean" in config.training.codec_pool


# ---------------------------------------------------------------------------
# config parsing
# ---------------------------------------------------------------------------

def test_load_config_applies_defaults(tmp_path):
    config = load_config(write_config(tmp_path))
    assert config.model.encoder == "microsoft/wavlm-base-plus"
    assert config.model.freeze_encoder is True
    assert config.training.epochs == 20
    assert config.run_id == "unit_test_seed0"


def test_cli_overrides_name_and_seed(tmp_path):
    config = load_config(write_config(tmp_path), {"seed": 7, "name": "other"})
    assert config.seed == 7
    assert config.run_id == "other_seed7"


def test_an_unknown_top_level_key_is_rejected(tmp_path):
    path = write_config(tmp_path, optimiser={"lr": 1})
    with pytest.raises(ValueError, match="unknown top-level keys"):
        load_config(path)


def test_an_unknown_key_inside_a_section_is_rejected(tmp_path):
    """The expensive silent failure: a misspelled key falls back to a default while the
    config file claims something else, and the result table is then wrong invisibly."""
    path = write_config(tmp_path, training={"learning_rate": 0.1})
    with pytest.raises(ValueError, match="unknown keys in 'training'"):
        load_config(path)
    # and the message must say what is accepted, or the user cannot fix it
    try:
        load_config(path)
    except ValueError as exc:
        assert "lr" in str(exc)


def test_a_missing_name_or_data_section_is_rejected(tmp_path):
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"data": {"csv": "x", "subsets": {}}}))
    with pytest.raises(ValueError, match="must define 'name'"):
        load_config(tmp_path / "a.yaml")
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({"name": "x"}))
    with pytest.raises(ValueError, match="must define a 'data' section"):
        load_config(tmp_path / "b.yaml")


# ---------------------------------------------------------------------------
# the guards that protect the experiment
# ---------------------------------------------------------------------------

def test_an_unseen_codec_in_the_training_pool_is_refused(tmp_path):
    """The single most damaging possible config error.

    Training on an unseen codec would make every unseen-codec result in the paper
    meaningless, and nothing about the run would look wrong.
    """
    path = write_config(tmp_path, training={"codec_pool": ["clean", "amrnb_12k2"]})
    with pytest.raises(ValueError, match="unseen"):
        load_config(path)


def test_an_unknown_codec_in_the_pool_is_refused(tmp_path):
    path = write_config(tmp_path, training={"codec_pool": ["clean", "mp3_999k"]})
    with pytest.raises(KeyError):
        load_config(path)


def test_whole_file_training_requires_batch_size_one(tmp_path):
    """Whole files have different lengths, so a batch of them would be padded, and
    padding changes WavLM features measurably."""
    path = write_config(tmp_path, training={"n_frames": None, "batch_size": 4})
    with pytest.raises(ValueError, match="batch_size must be 1"):
        load_config(path)
    ok = write_config(tmp_path, training={"n_frames": None, "batch_size": 1})
    assert load_config(ok).training.batch_size == 1


def test_caching_and_resampling_cannot_both_be_on(tmp_path):
    """Resampling changes every item each epoch, so cached features would be stale."""
    path = write_config(
        tmp_path, training={"cache_features": True, "resample_per_epoch": True}
    )
    with pytest.raises(ValueError, match="cannot both be on"):
        load_config(path)


def test_caching_requires_a_frozen_encoder(tmp_path):
    path = write_config(tmp_path, model={"freeze_encoder": False},
                        training={"cache_features": True})
    with pytest.raises(ValueError, match="requires freeze_encoder"):
        load_config(path)


def test_invalid_label_mode_and_threshold_criterion_are_refused(tmp_path):
    with pytest.raises(ValueError, match="label_mode"):
        load_config(write_config(tmp_path, data={"label_mode": "majority"}))
    with pytest.raises(ValueError, match="threshold_criterion"):
        load_config(write_config(tmp_path, eval={"threshold_criterion": "accuracy"}))
    with pytest.raises(ValueError, match="not a known condition"):
        load_config(write_config(tmp_path, eval={"threshold_condition": "opus_999k"}))


def test_nonsense_training_sizes_are_refused(tmp_path):
    with pytest.raises(ValueError, match="batch_size"):
        load_config(write_config(tmp_path, training={"batch_size": 0}))
    with pytest.raises(ValueError, match="epochs"):
        load_config(write_config(tmp_path, training={"epochs": 0}))


# ---------------------------------------------------------------------------
# bookkeeping
# ---------------------------------------------------------------------------

def test_set_seeds_makes_torch_and_numpy_reproducible():
    import numpy as np

    set_seeds(123)
    a = (torch.randn(4).tolist(), np.random.rand(4).tolist())
    set_seeds(123)
    b = (torch.randn(4).tolist(), np.random.rand(4).tolist())
    assert a == b


def test_prepare_run_dir_refuses_to_overwrite(tmp_path, monkeypatch):
    """Overwriting silently is how a result table ends up describing a run that is gone."""
    import src.train as train_module

    monkeypatch.setattr(train_module, "RUNS_DIR", tmp_path / "runs")
    config = load_config(write_config(tmp_path))

    run_dir = train_module.prepare_run_dir(config)
    (run_dir / "best.pt").write_text("placeholder")

    with pytest.raises(SystemExit, match="already exists"):
        train_module.prepare_run_dir(config)

    again = train_module.prepare_run_dir(config, force=True)
    assert not (again / "best.pt").exists()


def test_run_id_includes_the_seed(tmp_path):
    assert load_config(write_config(tmp_path), {"seed": 3}).run_id == "unit_test_seed3"


def test_git_commit_returns_a_string():
    from src.train import git_commit
    value = git_commit()
    assert isinstance(value, str) and value


def test_describe_environment_records_what_makes_runs_comparable():
    from src.train import describe_environment

    environment = describe_environment()
    for key in ("python", "torch", "transformers", "numpy", "cuda_available",
                "ffmpeg", "git_commit", "codec_conditions_available"):
        assert key in environment, f"missing {key}"
    # it has to be JSON-serialisable, since it is written next to every run
    json.dumps(environment)


# ---------------------------------------------------------------------------
# feature cache
# ---------------------------------------------------------------------------

def test_feature_cache_stores_features_and_labels():
    cache = FeatureCache(max_bytes=10_000_000)
    assert cache.get(0) is None
    cache.put(0, torch.randn(10, 8), torch.ones(10, dtype=torch.long))
    found = cache.get(0)
    assert found is not None
    features, labels = found
    assert features.shape == (10, 8)
    assert features.dtype == torch.float16  # halved on purpose, the head only reads them
    assert labels.shape == (10,)
    assert cache.stats()["entries"] == 1


def test_feature_cache_stops_at_its_limit_and_says_so():
    """Too little memory must slow a run down, not crash it, and must be visible."""
    cache = FeatureCache(max_bytes=1_000)
    for index in range(20):
        cache.put(index, torch.randn(100, 100), torch.zeros(100, dtype=torch.long))
    assert cache.stats()["refused"] > 0
    assert cache.bytes <= cache.max_bytes


def test_feature_cache_hit_rate_is_reported():
    cache = FeatureCache(max_bytes=10_000_000)
    cache.put(1, torch.randn(4, 4), torch.zeros(4, dtype=torch.long))
    cache.get(1)
    cache.get(2)
    assert cache.stats()["hit_rate"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------

def test_a_full_training_run_on_the_fake_dataset(fake_dataset, tmp_path, monkeypatch):
    """The real loop, on real audio, writing real artefacts.

    This is the test that would catch a broken interface between the config, the loader,
    the model, the loss and the run bookkeeping. It trains a 769-parameter head for a few
    epochs on 18 synthetic files, which is fast enough to keep in the suite.

    Skipped when the WavLM checkpoint is not available locally.
    """
    import src.train as train_module
    from src.models import WavLMLocalizer

    try:
        WavLMLocalizer(freeze_encoder=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"wavlm-base-plus not available: {type(exc).__name__}: {exc}")

    csv_path, dataset_root, _ = fake_dataset
    monkeypatch.setattr(train_module, "RUNS_DIR", tmp_path / "runs")

    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(yaml.safe_dump({
        "name": "pytest_smoke",
        "seed": 0,
        "data": {
            "csv": str(csv_path),
            "dataset_root": str(dataset_root),
            "split_fractions": [0.5, 0.25, 0.25],
            "split_seed": 0,
        },
        "model": {"freeze_encoder": True, "head_hidden": 0},
        "training": {
            "n_frames": 40, "batch_size": 4, "epochs": 3, "lr": 0.05,
            "cache_features": True, "max_cache_gb": 0.5,
            "early_stopping_patience": 3,
        },
        "eval": {"dev_max_files": 4},
    }), encoding="utf-8")

    config = load_config(config_path)
    summary = train_module.train(config, device="cpu")

    run_dir = tmp_path / "runs" / "pytest_smoke_seed0"
    for name in ("config.resolved.yaml", "environment.json", "train_log.jsonl",
                 "split.txt", "summary.json", "best.pt"):
        assert (run_dir / name).exists(), f"{name} was not written"

    # The threshold was chosen and saved with the checkpoint, not left to a default.
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    assert "threshold" in checkpoint
    assert checkpoint["threshold"] == pytest.approx(summary["threshold"])
    assert 0.0 <= summary["threshold"] <= 1.0
    # A frozen encoder is not stored in the checkpoint: it is reproducible from the hub.
    assert checkpoint["encoder_state"] is None

    assert summary["parameters"]["trainable"] == 769
    assert summary["dev"]["n_files"] > 0
    assert 0.0 <= summary["dev"]["frame_eer"] <= 1.0

    # Every epoch left a log line, which is what makes a result traceable.
    lines = [json.loads(line) for line in
             (run_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    epochs = [line for line in lines if line.get("event") == "epoch"]
    assert len(epochs) >= 1
    assert all("train_loss" in line and "dev_frame_eer" in line for line in epochs)
    # The cache must have been used after the first epoch, or it is not doing its job.
    if len(epochs) > 1:
        assert epochs[-1]["cache"]["hit_rate"] > 0


def test_training_refuses_to_overwrite_an_existing_run(fake_dataset, tmp_path, monkeypatch):
    import src.train as train_module

    monkeypatch.setattr(train_module, "RUNS_DIR", tmp_path / "runs")
    csv_path, dataset_root, _ = fake_dataset
    config_path = tmp_path / "c.yaml"
    config_path.write_text(yaml.safe_dump({
        "name": "occupied",
        "data": {"csv": str(csv_path), "dataset_root": str(dataset_root)},
    }), encoding="utf-8")
    config = load_config(config_path)

    run_dir = train_module.prepare_run_dir(config)
    (run_dir / "summary.json").write_text("{}")
    with pytest.raises(SystemExit):
        train_module.train(config, device="cpu")
