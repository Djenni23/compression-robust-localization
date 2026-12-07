"""Scoring a model over a dataset, choosing the threshold, and aggregating per condition.

Two rules shape this module, and both exist to stop the compression comparison from
measuring the wrong thing.

**The threshold is chosen once and then frozen.** It is selected on the development set
under one condition (``clean`` by default) and reused unchanged for every test condition.
Re-tuning it per condition would quietly hide the effect we are trying to measure: a
model whose scores collapsed under compression could still look fine at a threshold
fitted to that collapse.

**Both threshold-free and threshold-dependent metrics are reported.** Frame EER needs no
threshold, so it isolates "the scores got worse". Frame F1, segment IoU and boundary
error all use the frozen threshold, so they also absorb "the threshold stopped fitting".
Reported together, the two separate a genuine loss of discriminability from a loss of
calibration. Reported alone, either one misleads.

Aggregation is explicit about micro versus macro, because the two answer different
questions and the gap between them is informative: micro pools every frame, so long
utterances dominate; macro averages per file, so every utterance counts once.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.codecs import CODEC_CONDITIONS
from src.data import PartialEditDataset, Utterance, collate_frames
from src.metrics import (
    compute_eer,
    frame_iou,
    frame_prf,
    labels_to_segments,
    match_segments,
)

THRESHOLD_CRITERIA = ("f1", "eer")


@dataclass
class FileResult:
    """Per-frame labels and scores for one file under one condition."""

    filename: str
    speaker: str
    subset: str
    condition: str
    labels: np.ndarray
    scores: np.ndarray


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_dataset(
    model,
    dataset: PartialEditDataset,
    device: str | torch.device = "cpu",
    progress: bool = False,
) -> List[FileResult]:
    """Run the model over every item and return per-file scores.

    Items are processed **one at a time**. That is not a performance oversight: batching
    files of different lengths would pad them, and padding changes wavlm-base-plus
    features by a large factor (see ``results/model_check.txt``). A score that depended
    on which other files shared a batch would not be a measurement.
    """
    model.eval()
    model.to(device)
    results: List[FileResult] = []
    iterator = range(len(dataset))
    if progress:
        from tqdm import tqdm
        iterator = tqdm(iterator, desc="scoring", unit="file")

    for index in iterator:
        item = dataset[index]
        batch = collate_frames([item])
        output = model(batch["waveform"].to(device))
        scores = torch.sigmoid(output["logits"])[0].float().cpu().numpy()
        labels = item["labels"].numpy()
        n = min(scores.size, labels.size)
        results.append(FileResult(
            filename=str(item["filename"]),
            speaker=str(item["speaker"]),
            subset=str(item["subset"]),
            condition=str(item["condition"]),
            labels=labels[:n],
            scores=scores[:n],
        ))
    return results


def pool(results: Sequence[FileResult]) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate every file's labels and scores into two flat arrays."""
    if not results:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    labels = np.concatenate([r.labels for r in results])
    scores = np.concatenate([r.scores for r in results])
    return labels, scores


# ---------------------------------------------------------------------------
# threshold selection
# ---------------------------------------------------------------------------

def select_threshold(
    results: Sequence[FileResult],
    criterion: str = "f1",
    n_grid: int = 256,
) -> Dict[str, float]:
    """Choose one decision threshold on the development set.

    ``criterion="f1"``
        The threshold maximising the pooled (micro) frame F1. This is the operating point
        the F1, IoU and boundary metrics will be reported at, so it is the consistent
        choice when those are the headline metrics.
    ``criterion="eer"``
        The threshold where miss rate equals false-alarm rate. Independent of class
        balance, but it is not the point that maximises F1, so F1 reported at it will
        look worse than it could.

    The sweep uses ``n_grid`` quantiles of the observed scores rather than every distinct
    value: with millions of frames the latter is both slow and pointlessly fine-grained.
    Quantiles rather than a uniform grid, because frame scores cluster near 0 and 1 and a
    uniform grid would spend almost all its points where nothing happens.

    Returns the threshold plus the dev metrics at it, so the run log records what was
    optimised and what it achieved.
    """
    if criterion not in THRESHOLD_CRITERIA:
        raise ValueError(f"criterion must be one of {THRESHOLD_CRITERIA}")
    labels, scores = pool(results)
    if labels.size == 0:
        raise ValueError("no results to select a threshold on")
    if labels.max() == labels.min():
        raise ValueError(
            "the development set has only one class, so no threshold is meaningful; "
            "check the split and the label derivation"
        )

    eer, eer_threshold = compute_eer(scores, labels)
    if criterion == "eer":
        chosen = float(eer_threshold)
    else:
        quantiles = np.linspace(0.0, 1.0, n_grid)
        grid = np.unique(np.quantile(scores, quantiles))
        best_f1, chosen = -1.0, 0.5
        for threshold in grid:
            predicted = (scores >= threshold).astype(np.int64)
            tp = int(np.sum((labels == 1) & (predicted == 1)))
            fp = int(np.sum((labels == 0) & (predicted == 1)))
            fn = int(np.sum((labels == 1) & (predicted == 0)))
            denominator = 2 * tp + fp + fn
            f1 = (2 * tp / denominator) if denominator else 0.0
            if f1 > best_f1:
                best_f1, chosen = f1, float(threshold)

    at_threshold = aggregate(results, chosen)
    return {
        "threshold": chosen,
        "criterion": criterion,
        "dev_frame_eer": float(eer),
        "dev_eer_threshold": float(eer_threshold),
        "dev_frame_f1_micro": at_threshold["frame_f1_micro"],
        "dev_frame_iou": at_threshold["frame_iou"],
    }


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def aggregate(
    results: Sequence[FileResult],
    threshold: float,
    frame_ms: float = 20.0,
    iou_threshold: float = 0.0,
) -> Dict[str, float]:
    """Aggregate per-file results into the numbers that go in a table.

    Returned keys, and why each is there:

    ``frame_eer``
        Pooled over all frames, threshold-free. The one metric that cannot be blamed on
        a badly chosen threshold.
    ``frame_f1_micro`` / ``frame_f1_macro``
        Micro pools every frame, so long utterances weigh more. Macro averages per file,
        so each utterance counts once. A large gap between them means performance depends
        on utterance length, which is worth knowing before drawing a conclusion.
    ``frame_iou``
        Pooled intersection over union of manipulated frames.
    ``segment_iou_mean``, ``boundary_error_ms``, ``start_bias_ms``, ``end_bias_ms``
        Averaged over *matched* segment pairs across all files. The signed biases are
        kept because a codec that shifts predictions systematically would be invisible in
        the absolute error.
    ``n_missed``, ``n_false_alarm``, ``files_with_no_prediction``
        Reported next to the boundary error, always. A model that predicts almost nothing
        gets an excellent boundary error on its few lucky segments, and these counts are
        what exposes it.
    """
    if not results:
        return {}

    labels, scores = pool(results)
    predicted = (scores >= threshold).astype(np.int64)

    eer, _ = compute_eer(scores, labels)

    tp = int(np.sum((labels == 1) & (predicted == 1)))
    fp = int(np.sum((labels == 0) & (predicted == 1)))
    fn = int(np.sum((labels == 1) & (predicted == 0)))
    denominator = 2 * tp + fp + fn
    f1_micro = (2 * tp / denominator) if denominator else 0.0

    per_file_f1: List[float] = []
    ious: List[float] = []
    start_errors: List[float] = []
    end_errors: List[float] = []
    n_true = n_pred = n_matched = 0
    files_without_prediction = 0

    for result in results:
        file_predicted = (result.scores >= threshold).astype(np.int64)
        per_file_f1.append(frame_prf(result.labels, file_predicted)["f1"])
        if file_predicted.sum() == 0:
            files_without_prediction += 1

        true_segments = labels_to_segments(result.labels)
        pred_segments = labels_to_segments(file_predicted)
        matches = match_segments(true_segments, pred_segments, iou_threshold)
        n_true += len(true_segments)
        n_pred += len(pred_segments)
        n_matched += len(matches)
        for i, j, iou in matches:
            ious.append(iou)
            start_errors.append((pred_segments[j][0] - true_segments[i][0]) * frame_ms)
            end_errors.append((pred_segments[j][1] - true_segments[i][1]) * frame_ms)

    def mean_or_nan(values: List[float]) -> float:
        return float(np.mean(values)) if values else float("nan")

    return {
        "n_files": len(results),
        "n_frames": int(labels.size),
        "positive_rate": float(labels.mean()) if labels.size else float("nan"),
        "threshold": float(threshold),
        "frame_eer": float(eer),
        "frame_f1_micro": float(f1_micro),
        "frame_f1_macro": mean_or_nan(per_file_f1),
        "frame_precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "frame_recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "frame_iou": frame_iou(labels, predicted),
        "segment_iou_mean": mean_or_nan(ious),
        "boundary_error_ms": mean_or_nan([abs(v) for v in start_errors + end_errors]),
        "start_error_ms": mean_or_nan([abs(v) for v in start_errors]),
        "end_error_ms": mean_or_nan([abs(v) for v in end_errors]),
        "start_bias_ms": mean_or_nan(start_errors),
        "end_bias_ms": mean_or_nan(end_errors),
        "n_true_segments": n_true,
        "n_pred_segments": n_pred,
        "n_matched": n_matched,
        "n_missed": n_true - n_matched,
        "n_false_alarm": n_pred - n_matched,
        "files_with_no_prediction": files_without_prediction,
    }


# ---------------------------------------------------------------------------
# per-condition evaluation
# ---------------------------------------------------------------------------

def evaluate_conditions(
    model,
    utterances: Sequence[Utterance],
    conditions: Sequence[str],
    threshold: float,
    label_mode: str = "overlap",
    precomputed_root: Optional[str] = None,
    device: str | torch.device = "cpu",
    progress: bool = False,
) -> List[Dict[str, float]]:
    """Evaluate the same model and the same threshold under each condition.

    One row per condition. The threshold is passed in, never recomputed here: it belongs
    to the trained model and was fixed on the development set.
    """
    unknown = [c for c in conditions if c not in CODEC_CONDITIONS]
    if unknown:
        raise KeyError(f"unknown conditions: {unknown}")

    rows: List[Dict[str, float]] = []
    for condition in conditions:
        dataset = PartialEditDataset(
            utterances,
            n_frames=None,                     # whole files, no padding
            label_mode=label_mode,
            forced_condition=condition,        # the test path: no random draw
            precomputed_root=precomputed_root,
        )
        results = score_dataset(model, dataset, device=device, progress=progress)
        row = {"condition": condition}
        row.update(aggregate(results, threshold))
        rows.append(row)
    return rows


def condition_table(
    rows: Sequence[Dict[str, float]],
    reference: str = "clean",
    metrics: Sequence[str] = ("frame_eer", "frame_f1_micro", "frame_iou",
                              "segment_iou_mean", "boundary_error_ms"),
) -> str:
    """Text table of the per-condition results, with the change against ``clean``.

    The change column is the point of the whole project, so it is computed here rather
    than left to a reader with a calculator. For EER and boundary error, lower is better,
    so a positive change is a degradation; for F1 and IoU it is the reverse. The arrow
    marks the direction that is worse, in both cases.
    """
    if not rows:
        return "(no results)"
    lower_is_better = {"frame_eer", "boundary_error_ms", "start_error_ms", "end_error_ms"}
    base = next((r for r in rows if r.get("condition") == reference), None)

    header = f"{'condition':<14}" + "".join(f"{m:>20}" for m in metrics)
    lines = [header, "-" * len(header)]
    for row in rows:
        cells = []
        for metric in metrics:
            value = row.get(metric, float("nan"))
            cell = f"{value:.4f}" if value == value else "nan"
            if base is not None and row is not base:
                reference_value = base.get(metric, float("nan"))
                if value == value and reference_value == reference_value:
                    delta = value - reference_value
                    worse = delta > 0 if metric in lower_is_better else delta < 0
                    cell += f" ({delta:+.4f}{'!' if worse else ' '})"
            cells.append(f"{cell:>20}")
        lines.append(f"{str(row.get('condition', '?')):<14}" + "".join(cells))
    lines.append("")
    lines.append("  change against " + reference + "; '!' marks the worse direction")
    lines.append("  lower is better: frame_eer, boundary_error_ms")
    lines.append("  higher is better: frame_f1_micro, frame_iou, segment_iou_mean")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def sample_across_speakers(
    utterances: Sequence, max_files: int
) -> List:
    """Take ``max_files`` utterances spread evenly over the speakers.

    Taking the first *n* of the split is what this originally did, and it was wrong: the
    annotation file is ordered by speaker, so the first 250 files of a 69-speaker test
    split covered **four** speakers. The resulting numbers described four people, not the
    test set, and nothing about the run said so.

    Round-robin over speakers instead: one utterance from each speaker, then a second
    from each, and so on. Every speaker is represented, the sample is deterministic and
    needs no seed, and it stays the same whenever the split does, so two runs remain
    comparable.
    """
    if max_files >= len(utterances):
        return list(utterances)

    by_speaker: Dict[str, List] = {}
    for utterance in utterances:
        by_speaker.setdefault(utterance.speaker, []).append(utterance)

    chosen: List = []
    speakers = sorted(by_speaker)
    depth = 0
    while len(chosen) < max_files:
        added = False
        for speaker in speakers:
            group = by_speaker[speaker]
            if depth < len(group):
                chosen.append(group[depth])
                added = True
                if len(chosen) == max_files:
                    break
        if not added:
            break
        depth += 1
    return chosen


def load_run(run_dir: str | Path, device: str = "auto"):
    """Rebuild a trained model and its frozen threshold from a run directory.

    The threshold comes from the checkpoint, never from a default. A run whose checkpoint
    has no threshold was not finished, and evaluating it at an arbitrary 0.5 would
    produce numbers that look like results.
    """
    from src.train import load_config, resolve_device  # deferred: train imports this module

    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.resolved.yaml")
    torch_device = resolve_device(device)

    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    if "threshold" not in checkpoint:
        raise SystemExit(
            f"{run_dir / 'best.pt'} has no threshold, so training did not finish. "
            "Re-run the training rather than evaluating at an arbitrary threshold."
        )

    from src.models import WavLMLocalizer

    model = WavLMLocalizer(
        encoder_name=config.model.encoder,
        freeze_encoder=config.model.freeze_encoder,
        head_hidden=config.model.head_hidden,
        head_dropout=config.model.head_dropout,
        layer_aggregation=config.model.layer_aggregation,
    )
    model.head.load_state_dict(checkpoint["head"])
    if checkpoint.get("layer_weights") is not None and model.layer_weights is not None:
        with torch.no_grad():
            model.layer_weights.copy_(checkpoint["layer_weights"])
    if checkpoint.get("encoder_state") is not None:
        model.encoder.load_state_dict(checkpoint["encoder_state"])
    model.to(torch_device).eval()
    return model, config, float(checkpoint["threshold"]), torch_device


def main() -> None:
    import argparse
    import csv as csv_module

    from src.codecs import PROTOCOL_CONDITIONS
    from src.train import build_splits

    parser = argparse.ArgumentParser(
        description="Evaluate a finished run under every codec condition.",
    )
    parser.add_argument("--run", required=True, type=Path,
                        help="a run directory under results/runs/")
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"],
                        help="which split to score (default dev)")
    parser.add_argument("--conditions", nargs="*", default=None,
                        help=f"default: {' '.join(PROTOCOL_CONDITIONS)}")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--confirm-test", action="store_true",
                        help="required to score the test split")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    # The test split is meant to be scored once, at the end, under the frozen protocol.
    # Making that an explicit flag is a cheap way to stop it being used as a second dev
    # set, which is the usual route to an over-optimistic result.
    if args.split == "test" and not args.confirm_test:
        raise SystemExit(
            "Scoring the test split needs --confirm-test.\n"
            "The protocol scores test once, after the dev set has settled every choice. "
            "Use --split dev while anything is still being decided."
        )

    model, config, threshold, device = load_run(args.run, args.device)
    conditions = args.conditions or PROTOCOL_CONDITIONS
    print(f"run       : {args.run}")
    print(f"threshold : {threshold:.4f} (frozen, chosen on dev at training time)")
    print(f"split     : {args.split}")
    print(f"conditions: {' '.join(conditions)}")
    print()

    splits, _ = build_splits(config)
    utterances = splits[args.split]
    if args.max_files is not None:
        utterances = sample_across_speakers(utterances, args.max_files)
        speakers = len({u.speaker for u in utterances})
        print(f"scoring {len(utterances)} of {len(splits[args.split])} files, "
              f"covering {speakers} speakers")

    rows = evaluate_conditions(
        model, utterances, conditions, threshold,
        label_mode=config.data.label_mode,
        precomputed_root=config.data.precomputed_root,
        device=device,
        # Progress bars only when a human is watching: piped into a log file they would
        # add thousands of lines of carriage returns around the one table that matters.
        progress=sys.stderr.isatty(),
    )

    out = args.out or Path(args.run) / f"eval_{args.split}.csv"
    fieldnames = sorted({key for row in rows for key in row})
    fieldnames = ["condition"] + [f for f in fieldnames if f != "condition"]
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv_module.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(condition_table(rows))
    print(f"\nwrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
