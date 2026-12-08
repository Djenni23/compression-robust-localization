"""Training a frame-level localizer, with every run traceable to a config and a log.

The course requires that every result be traceable to a config file and a run log, and
that one main result be reproducible from a clean environment. This module is built
around that rather than around convenience:

* a run is fully described by one YAML file plus a seed;
* **unknown keys in the YAML raise**, because a silently ignored typo means the config
  does not describe the run that happened;
* each run writes its own directory and **refuses to overwrite** an existing one;
* the resolved config, the environment, a per-epoch log and a summary are all saved
  next to the checkpoint.

Three design decisions worth stating
------------------------------------
**Batches are assembled by hand, not by a DataLoader.** The frozen-encoder path caches
encoder outputs per item, which needs item identity inside the loop, and an explicit loop
is easier to read and defend than a sampler plus a collate function plus worker
processes. Since the frozen path reads each audio file once, worker parallelism would buy
little anyway.

**The encoder output cache is only valid when items are stable.** With
``resample_per_epoch: false`` the dataset returns the same crop and the same codec for
item *i* in every epoch, so its features can be computed once. Turning resampling on
changes items every epoch, and the cache is then refused rather than silently serving
stale features.

**Early stopping watches frame EER, not the loss or F1.** EER needs no threshold, so it
measures discriminability alone. Stopping on a threshold-dependent metric would entangle
model selection with a threshold that has not been chosen yet.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

from src.codecs import AUGMENTATION_POOL, CODEC_CONDITIONS, UNSEEN_CONDITIONS
from src.data import (
    LABEL_MODES,
    PartialEditDataset,
    Utterance,
    collate_frames,
    describe_split,
    estimate_positive_rate,
    load_metadata,
    load_speaker_splits,
    speaker_split,
    split_by_speaker_lists,
)
from src.evaluate import THRESHOLD_CRITERIA, aggregate, score_dataset, select_threshold
from src.models import (WavLMLocalizer, build_model, masked_bce_loss,
                        balanced_boundary_loss, boundary_targets_from_labels)

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "results" / "runs"


# ===========================================================================
# configuration
# ===========================================================================

@dataclass
class DataConfig:
    """Where the data is and how it is divided.

    ``speaker_lists`` points at the release's own speaker partition (the contents of
    ``PartialEdit_spk.zip``). Prefer it: results are only comparable with the published
    ones when the split is the published one. Leave it null to fall back on our own
    seeded speaker-disjoint split, which is what PartialSpoof or an ad hoc corpus needs.
    ``split_fractions`` and ``split_seed`` are then used, and are ignored otherwise.
    """

    csv: str
    dataset_root: str
    subsets: Optional[List[str]] = None       # None means every subset in the CSV
    speaker_lists: Optional[str] = None       # the official partition, if available
    split_fractions: Tuple[float, float, float] = (0.8, 0.1, 0.1)
    split_seed: int = 0
    label_mode: str = "overlap"
    max_files: Optional[int] = None
    precomputed_root: Optional[str] = None


@dataclass
class ModelConfig:
    # "wavlm" is the proposed method; "lfcc" is the classical baseline the protocol
    # asks for (LFCC features + a small CNN), which shares no component with WavLM.
    kind: str = "wavlm"
    encoder: str = "microsoft/wavlm-base-plus"
    freeze_encoder: bool = True
    head_hidden: int = 0
    head_dropout: float = 0.0
    layer_aggregation: str = "last"
    # "mlp" = per-frame head; "conv" = 1-D convolutions over the frame axis, which is
    # the direct test of whether fragmented output is a missing-context problem.
    head_kind: str = "mlp"
    # Used by kind == "lfcc", and by head_kind == "conv".
    lfcc_n_ceps: int = 20
    conv_channels: int = 64
    conv_kernel: int = 5
    conv_layers: int = 2


@dataclass
class TrainingConfig:
    n_frames: Optional[int] = 150
    batch_size: int = 8
    epochs: int = 20
    lr: float = 1.0e-3
    weight_decay: float = 0.0
    codec_pool: Optional[List[str]] = None
    resample_per_epoch: bool = False
    cache_features: bool = True
    max_cache_gb: float = 4.0
    early_stopping_patience: int = 5
    pos_weight: Optional[float] = None  # None means: measure it from the crops


@dataclass
class EvalConfig:
    threshold_criterion: str = "f1"
    threshold_condition: str = "clean"
    dev_max_files: Optional[int] = 200


@dataclass
class ExperimentConfig:
    name: str
    data: DataConfig
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def run_id(self) -> str:
        return f"{self.name}_seed{self.seed}"


def _build(cls, mapping: Dict[str, Any], path: str):
    """Instantiate a config dataclass, rejecting keys it does not define.

    A misspelled key is the most expensive kind of silent failure in an experiment: the
    run proceeds with a default, the config file claims otherwise, and the result table
    is then wrong in a way nobody can see.
    """
    if not isinstance(mapping, dict):
        raise ValueError(f"{path} must be a mapping, got {type(mapping).__name__}")
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(mapping) - known)
    if unknown:
        raise ValueError(
            f"unknown keys in '{path}': {unknown}\n"
            f"keys accepted here: {sorted(known)}"
        )
    return cls(**mapping)


def load_config(path: str | Path, overrides: Optional[Dict[str, Any]] = None) -> ExperimentConfig:
    """Load and validate a YAML experiment config."""
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")

    raw = dict(raw)
    for key, value in (overrides or {}).items():
        if value is not None:
            raw[key] = value

    top_known = {f.name for f in fields(ExperimentConfig)}
    unknown = sorted(set(raw) - top_known)
    if unknown:
        raise ValueError(
            f"unknown top-level keys in {path}: {unknown}\n"
            f"keys accepted: {sorted(top_known)}"
        )
    if "name" not in raw:
        raise ValueError(f"{path} must define 'name'")
    if "data" not in raw:
        raise ValueError(f"{path} must define a 'data' section")

    config = ExperimentConfig(
        name=str(raw["name"]),
        seed=int(raw.get("seed", 0)),
        data=_build(DataConfig, raw["data"], "data"),
        model=_build(ModelConfig, raw.get("model", {}), "model"),
        training=_build(TrainingConfig, raw.get("training", {}), "training"),
        eval=_build(EvalConfig, raw.get("eval", {}), "eval"),
    )
    validate_config(config)
    return config


def validate_config(config: ExperimentConfig) -> None:
    """Catch the mistakes that would invalidate a result rather than crash a run."""
    if config.data.label_mode not in LABEL_MODES:
        raise ValueError(f"data.label_mode must be one of {LABEL_MODES}")
    if config.eval.threshold_criterion not in THRESHOLD_CRITERIA:
        raise ValueError(f"eval.threshold_criterion must be one of {THRESHOLD_CRITERIA}")
    if config.eval.threshold_condition not in CODEC_CONDITIONS:
        raise ValueError(
            f"eval.threshold_condition {config.eval.threshold_condition!r} is not a "
            f"known condition"
        )
    if config.model.layer_aggregation not in {"last", "weighted"}:
        raise ValueError("model.layer_aggregation must be 'last' or 'weighted'")
    if config.training.batch_size < 1:
        raise ValueError("training.batch_size must be at least 1")
    if config.training.epochs < 1:
        raise ValueError("training.epochs must be at least 1")

    pool = config.training.codec_pool
    if pool:
        unknown = [c for c in pool if c not in CODEC_CONDITIONS]
        if unknown:
            raise KeyError(f"unknown conditions in training.codec_pool: {unknown}")
        leaked = [c for c in pool if c in UNSEEN_CONDITIONS]
        if leaked:
            raise ValueError(
                f"training.codec_pool contains unseen conditions {leaked}. Training on "
                "an unseen codec would make every unseen-codec result meaningless."
            )
    if config.training.n_frames is None and config.training.batch_size != 1:
        raise ValueError(
            "training.n_frames is null (whole files), so batch_size must be 1: a batch "
            "of whole files would be padded, and padding changes WavLM features "
            "(see results/model_check.txt)."
        )
    if config.training.cache_features and config.training.resample_per_epoch:
        raise ValueError(
            "cache_features and resample_per_epoch cannot both be on: resampling "
            "changes every item each epoch, so cached encoder outputs would be stale."
        )
    if config.training.cache_features and not config.model.freeze_encoder:
        raise ValueError(
            "cache_features requires freeze_encoder: a fine-tuned encoder produces "
            "different features after every optimiser step."
        )


# ===========================================================================
# reproducibility bookkeeping
# ===========================================================================

def set_seeds(seed: int) -> None:
    """Seed every generator the run touches."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    """Current commit, or an explicit marker. Never a guess."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT),
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
        return "not a git repository"
    except (OSError, subprocess.SubprocessError):
        return "git unavailable"


def describe_environment() -> Dict[str, Any]:
    """Everything needed to tell whether two runs are comparable."""
    import soundfile
    import transformers

    from src.codecs import check_conditions, ffmpeg_version

    try:
        ffmpeg = ffmpeg_version()
        encoders = check_conditions()
    except Exception as exc:  # noqa: BLE001
        ffmpeg, encoders = f"unavailable: {exc}", {}

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "soundfile": soundfile.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": (torch.cuda.get_device_name(0)
                        if torch.cuda.is_available() else "cpu"),
        "ffmpeg": ffmpeg,
        "codec_conditions_available": encoders,
        "git_commit": git_commit(),
    }


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prepare_run_dir(
    config: ExperimentConfig,
    force: bool = False,
    runs_dir: Optional[Path] = None,
) -> Path:
    """Create the run directory, refusing to overwrite an existing one.

    Overwriting silently is how a result table ends up describing a run that no longer
    exists. ``--force`` makes the decision explicit and visible in the shell history.

    ``runs_dir`` overrides the default ``results/runs``, which matters on hosted
    notebooks where only one directory is persisted (``/kaggle/working``, for instance).
    """
    run_dir = (Path(runs_dir) if runs_dir else RUNS_DIR) / config.run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        if not force:
            raise SystemExit(
                f"{run_dir} already exists and is not empty.\n"
                "Choose another name or seed, or pass --force to overwrite it."
            )
        for item in sorted(run_dir.rglob("*"), reverse=True):
            item.unlink() if item.is_file() else item.rmdir()
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


# ===========================================================================
# encoder output cache
# ===========================================================================

class FeatureCache:
    """In-memory cache of encoder outputs, keyed by dataset index.

    Only correct when items are stable across epochs, which is why
    :func:`validate_config` refuses it together with ``resample_per_epoch`` or a
    trainable encoder.

    Stored as float16: the head reads these as inputs, it does not differentiate through
    them, and halving the memory roughly doubles how much of an epoch fits in RAM. The
    cache stops growing at ``max_bytes`` and records how many items it had to leave out,
    so a run on a machine with too little memory degrades in speed rather than failing,
    and says so in the log.
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = int(max_bytes)
        self.store: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.refused = 0

    def get(self, index: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Cached ``(features, labels)``, or ``None``.

        The labels are cached together with the features on purpose. Without them, every
        batch would still have to call ``dataset[i]``, which decodes the audio and, under
        augmentation, runs two ffmpeg processes. The cache would then save the encoder
        forward pass and nothing else, which is the smaller half of the cost on CPU.
        """
        found = self.store.get(index)
        if found is None:
            self.misses += 1
            return None
        self.hits += 1
        return found

    def put(self, index: int, features: torch.Tensor, labels: torch.Tensor) -> None:
        half = features.detach().to(torch.float16).cpu()
        kept_labels = labels.detach().cpu()
        size = (half.numel() * half.element_size()
                + kept_labels.numel() * kept_labels.element_size())
        if self.bytes + size > self.max_bytes:
            self.refused += 1
            return
        self.store[index] = (half, kept_labels)
        self.bytes += size

    def stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": len(self.store),
            "megabytes": round(self.bytes / 1e6, 1),
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
            "refused": self.refused,
        }


# ===========================================================================
# data assembly
# ===========================================================================

def build_splits(config: ExperimentConfig) -> Tuple[Dict[str, List[Utterance]], Dict[str, Any]]:
    """Load the annotations and divide them by speaker.

    The release ships its own speaker partition, and `data.speaker_lists` selects it.
    Using our own random split instead would still be speaker-disjoint and still be
    valid, but the numbers would no longer be comparable with the published ones, which
    is most of the point of having a competitive baseline.
    """
    utterances, report = load_metadata(
        config.data.csv, config.data.dataset_root, subsets=config.data.subsets
    )
    reports: Dict[str, Any] = {"metadata": report}
    if not utterances:
        raise SystemExit(
            "no utterances loaded; check data.csv, data.dataset_root and data.subsets"
        )

    if config.data.max_files is not None:
        # Deterministic subsample for a CPU-scale run. Sorting first means the subset
        # does not depend on filesystem order.
        utterances = sorted(utterances, key=lambda u: (u.subset, u.filename))
        rng = np.random.default_rng(config.data.split_seed)
        keep = rng.permutation(len(utterances))[: config.data.max_files]
        utterances = [utterances[i] for i in sorted(keep)]

    if config.data.speaker_lists:
        speaker_lists = load_speaker_splits(config.data.speaker_lists)
        splits = split_by_speaker_lists(utterances, speaker_lists)
        unassigned = splits.pop("unassigned")
        reports["split_source"] = "official speaker lists"
        reports["speakers_per_split"] = {k: len(v) for k, v in speaker_lists.items()}
        reports["unassigned_utterances"] = len(unassigned)
        if unassigned:
            print(f"warning: {len(unassigned)} utterances have a speaker that is in no "
                  f"official list, e.g. {sorted({u.speaker for u in unassigned})[:5]}")
    else:
        splits = speaker_split(
            utterances,
            tuple(config.data.split_fractions),  # type: ignore[arg-type]
            seed=config.data.split_seed,
        )
        reports["split_source"] = (
            f"random speaker-disjoint split, fractions "
            f"{tuple(config.data.split_fractions)}, seed {config.data.split_seed}"
        )
    return splits, reports


# ===========================================================================
# training
# ===========================================================================

def _unpack(head_out):
    """A head returns either logits, or a dict when it has auxiliary outputs."""
    if isinstance(head_out, dict):
        return head_out["logits"], head_out.get("boundary_logits")
    return head_out, None


def _encode(model, waveform: torch.Tensor) -> torch.Tensor:
    """Frozen front-end features for a batch, with no gradient graph.

    Delegates to the model, so the same loop drives the WavLM localizer and the LFCC
    baseline without knowing which one it holds.
    """
    return model.encode_frames(waveform)


def train(
    config: ExperimentConfig,
    force: bool = False,
    device: str = "auto",
    runs_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run one experiment end to end and return its summary."""
    started = time.time()
    run_dir = prepare_run_dir(config, force=force, runs_dir=runs_dir)
    set_seeds(config.seed)
    torch_device = resolve_device(device)

    log_path = run_dir / "train_log.jsonl"
    log_handle = log_path.open("w", encoding="utf-8")

    def log(record: Dict[str, Any]) -> None:
        log_handle.write(json.dumps(record, default=str) + "\n")
        log_handle.flush()

    environment = describe_environment()
    (run_dir / "environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )
    (run_dir / "config.resolved.yaml").write_text(
        yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8"
    )

    # ---- data ----------------------------------------------------------
    splits, load_reports = build_splits(config)
    split_text = describe_split(splits)
    (run_dir / "split.txt").write_text(split_text, encoding="utf-8")
    print(split_text)
    log({"event": "splits", "reports": load_reports})

    train_set = PartialEditDataset(
        splits["train"],
        n_frames=config.training.n_frames,
        label_mode=config.data.label_mode,
        codec_pool=config.training.codec_pool,
        precomputed_root=config.data.precomputed_root,
        seed=config.seed,
    )
    dev_utterances = splits["dev"]
    if config.eval.dev_max_files is not None:
        dev_utterances = dev_utterances[: config.eval.dev_max_files]
    dev_set = PartialEditDataset(
        dev_utterances,
        n_frames=None,                                      # whole files, no padding
        label_mode=config.data.label_mode,
        forced_condition=config.eval.threshold_condition,
        precomputed_root=config.data.precomputed_root,
    )
    print(f"train crops: {len(train_set)} ({train_set.n_dropped} files too short)")
    print(f"dev files  : {len(dev_set)} under '{config.eval.threshold_condition}'")

    # ---- class weight --------------------------------------------------
    if config.training.pos_weight is not None:
        pos_weight = float(config.training.pos_weight)
        crop_stats: Dict[str, float] = {"pos_weight": pos_weight, "source": "config"}
    else:
        crop_stats = estimate_positive_rate(train_set, n_samples=400, seed=config.seed)
        pos_weight = float(crop_stats["pos_weight"])
    print(f"pos_weight : {pos_weight:.3f}  "
          f"(crop positive rate {crop_stats.get('positive_rate', float('nan')):.4f}, "
          f"empty crops {crop_stats.get('empty_crops', float('nan')):.3f})")
    log({"event": "class_balance", **crop_stats, "pos_weight": pos_weight})

    # ---- model ---------------------------------------------------------
    model = build_model(config.model).to(torch_device)
    counts = model.count_parameters()
    print(f"parameters : {counts['total']:,} total, {counts['trainable']:,} trainable")
    log({"event": "model", **counts, "device": str(torch_device)})

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.Adam(
        trainable, lr=config.training.lr, weight_decay=config.training.weight_decay
    )

    use_cache = (config.training.cache_features
                 and config.model.freeze_encoder
                 and config.model.layer_aggregation != "weighted")
    cache = FeatureCache(int(config.training.max_cache_gb * 1e9)) if use_cache else None

    # ---- loop ----------------------------------------------------------
    rng = np.random.default_rng(config.seed)
    best = {"epoch": -1, "dev_frame_eer": float("inf")}
    epochs_without_improvement = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(config.training.epochs):
        if config.training.resample_per_epoch:
            train_set.set_epoch(epoch)
        model.train()
        order = rng.permutation(len(train_set))
        epoch_loss, n_batches = 0.0, 0
        epoch_started = time.time()

        for start in range(0, len(order), config.training.batch_size):
            indices = [int(i) for i in order[start:start + config.training.batch_size]]
            cached = [cache.get(i) for i in indices] if cache is not None else []

            if cache is not None and all(c is not None for c in cached):
                # Full cache hit: no audio is decoded and no codec is run this batch.
                features = torch.stack([c[0] for c in cached]).to(  # type: ignore[index]
                    torch_device, dtype=torch.float32)
                labels = torch.stack([c[1] for c in cached]).to(  # type: ignore[index]
                    torch_device, dtype=torch.float32)
                mask = torch.ones_like(labels)
                logits, boundary_logits = _unpack(model.head(features))
            else:
                items = [train_set[i] for i in indices]
                batch = collate_frames(items)
                labels = batch["labels"].to(torch_device).float()
                mask = batch["frame_mask"].to(torch_device)
                if cache is not None:
                    features = _encode(model, batch["waveform"].to(torch_device))
                    for position, index in enumerate(indices):
                        cache.put(index, features[position], items[position]["labels"])
                    logits, boundary_logits = _unpack(model.head(features))
                else:
                    out = model(batch["waveform"].to(torch_device))
                    logits = out["logits"]
                    boundary_logits = out.get("boundary_logits")

            loss = masked_bce_loss(logits, labels, mask, pos_weight=pos_weight)
            if boundary_logits is not None:
                # BAM weights its auxiliary boundary loss at 0.5; kept identical so the
                # comparison is about the mechanism, not about a retuned coefficient.
                loss = loss + 0.5 * balanced_boundary_loss(
                    boundary_logits, boundary_targets_from_labels(labels), mask)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            epoch_loss += float(loss.detach())
            n_batches += 1

        mean_loss = epoch_loss / max(1, n_batches)
        dev_results = score_dataset(model, dev_set, device=torch_device)
        dev_metrics = aggregate(dev_results, threshold=0.5)
        record = {
            "event": "epoch",
            "epoch": epoch,
            "train_loss": mean_loss,
            "dev_frame_eer": dev_metrics["frame_eer"],
            "dev_frame_f1_at_0.5": dev_metrics["frame_f1_micro"],
            "seconds": round(time.time() - epoch_started, 1),
        }
        if cache is not None:
            record["cache"] = cache.stats()
        history.append(record)
        log(record)
        print(f"epoch {epoch:>3}  loss {mean_loss:.4f}  "
              f"dev frame EER {dev_metrics['frame_eer']:.4f}  "
              f"({record['seconds']:.0f}s)")

        # Early stopping on a threshold-free metric, so model selection does not depend
        # on a threshold that has not been chosen yet.
        if dev_metrics["frame_eer"] < best["dev_frame_eer"]:
            best = {"epoch": epoch, "dev_frame_eer": dev_metrics["frame_eer"]}
            epochs_without_improvement = 0
            torch.save(
                {
                    "head": model.head.state_dict(),
                    "layer_weights": (model.layer_weights.detach().cpu()
                                      if model.layer_weights is not None else None),
                    "encoder_state": (None if config.model.freeze_encoder
                                      else model.encoder.state_dict()),
                    "config": asdict(config),
                    "epoch": epoch,
                    "dev_frame_eer": dev_metrics["frame_eer"],
                },
                run_dir / "best.pt",
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.training.early_stopping_patience:
                print(f"early stopping: no dev improvement for "
                      f"{epochs_without_improvement} epochs")
                log({"event": "early_stop", "epoch": epoch})
                break

    # ---- threshold, chosen once, on dev --------------------------------
    checkpoint = torch.load(run_dir / "best.pt", map_location=torch_device,
                            weights_only=False)
    model.head.load_state_dict(checkpoint["head"])
    if checkpoint.get("layer_weights") is not None and model.layer_weights is not None:
        with torch.no_grad():
            model.layer_weights.copy_(checkpoint["layer_weights"].to(torch_device))

    dev_results = score_dataset(model, dev_set, device=torch_device)
    threshold_info = select_threshold(
        dev_results, criterion=config.eval.threshold_criterion
    )
    dev_final = aggregate(dev_results, threshold_info["threshold"])

    checkpoint["threshold"] = threshold_info["threshold"]
    checkpoint["threshold_info"] = threshold_info
    torch.save(checkpoint, run_dir / "best.pt")

    print()
    print(f"threshold  : {threshold_info['threshold']:.4f} "
          f"(chosen by {threshold_info['criterion']} on dev under "
          f"'{config.eval.threshold_condition}')")
    print(f"dev frame EER {dev_final['frame_eer']:.4f}  "
          f"F1 {dev_final['frame_f1_micro']:.4f}  IoU {dev_final['frame_iou']:.4f}")

    summary = {
        "run_id": config.run_id,
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "threshold": threshold_info["threshold"],
        "threshold_info": threshold_info,
        "dev": dev_final,
        "pos_weight": pos_weight,
        "crop_stats": crop_stats,
        "parameters": counts,
        "n_train_crops": len(train_set),
        "n_train_dropped": train_set.n_dropped,
        "n_dev_files": len(dev_set),
        "wall_seconds": round(time.time() - started, 1),
        "environment": environment,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                          encoding="utf-8")
    log({"event": "summary", **{k: v for k, v in summary.items() if k != "environment"}})
    log_handle.close()
    print(f"\nrun written to {run_dir}")
    return summary


# ===========================================================================
# CLI
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=None,
                        help="overrides seed in the config, for multi-seed runs")
    parser.add_argument("--name", type=str, default=None,
                        help="overrides name in the config")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing run directory")
    parser.add_argument("--runs-dir", type=Path, default=None,
                        help="where to write the run (default results/runs); set this on "
                             "hosted notebooks that only persist one directory")
    args = parser.parse_args()

    config = load_config(args.config, {"seed": args.seed, "name": args.name})
    print(f"run id     : {config.run_id}")
    train(config, force=args.force, device=args.device, runs_dir=args.runs_dir)


if __name__ == "__main__":
    main()
