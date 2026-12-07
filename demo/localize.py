"""Show where a model thinks speech was edited, before and after compression.

This is the figure for the final presentation. It takes one utterance, runs the same
trained model with the same frozen threshold under several conditions, and plots what
changes. Side by side, clean against a WhatsApp-like Opus message, it shows hypothesis H1
as a picture rather than as a row in a table.

Each condition gets two stacked panels sharing a time axis:

* the waveform, with the **true** edited region outlined in blue and hatched, and the
  **predicted** region filled in red;
* the per-frame probability of "manipulated", with the frozen decision threshold drawn
  as a dashed line, so a viewer can see whether a miss was a collapse of the scores or
  just a threshold that no longer fits.

On colour: the project brief asks for the predicted region in red, so red it is. The true
region is a blue hatched outline rather than green, because red against green is the one
pair a noticeable share of any audience cannot separate, and this gets projected on a
screen.

Examples
--------
Pick a file from the run's own test split, so the true region comes from the dataset::

    python demo/localize.py --run results/runs/h1_baseline_clean_seed0 \\
        --from-dataset 0 --split test

Any 16 kHz wav, with the region given by hand::

    python demo/localize.py --run results/runs/h1_baseline_clean_seed0 \\
        --audio voice.wav --true-region 1.20 1.75

Check the figure without any dataset, on a synthetic example::

    python demo/localize.py --run results/runs/cpu_smoke_seed0 --synthetic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # a file, not a window: this has to work over ssh and in CI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.codecs import (  # noqa: E402
    CODEC_CONDITIONS,
    TARGET_SR,
    apply_condition_to_array,
    read_mono,
)
from src.data import FRAME_S, regions_to_frame_labels  # noqa: E402
from src.metrics import evaluate, labels_to_segments  # noqa: E402
from src.models import align_encoder_to_labels  # noqa: E402

TRUE_COLOUR = "#1f4e79"
PRED_COLOUR = "#c0392b"
PROB_COLOUR = "#2c3e50"


# ---------------------------------------------------------------------------
# getting one example
# ---------------------------------------------------------------------------

def synthetic_example(seed: int = 0, duration_s: float = 3.0):
    """A synthetic utterance with a known edited span, so the demo runs with no dataset.

    The "edit" is an added tone. It is not a deepfake and does not pretend to be: this
    mode exists to check that the figure renders and that the plumbing is right, which is
    worth being able to do before the dataset finishes downloading.
    """
    from scipy.signal import butter, sosfiltfilt

    rng = np.random.default_rng(seed)
    n = int(duration_s * TARGET_SR)
    t = np.arange(n) / TARGET_SR
    sos = butter(4, [100 / (TARGET_SR / 2), 3400 / (TARGET_SR / 2)],
                 btype="bandpass", output="sos")
    signal = sosfiltfilt(sos, rng.normal(size=n))
    signal = signal * (0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 3.5 * t)))
    signal = signal / (np.max(np.abs(signal)) + 1e-12) * 0.6

    start, end = 1.0, 1.6
    i0, i1 = int(start * TARGET_SR), int(end * TARGET_SR)
    signal[i0:i1] += 0.4 * np.sin(2 * np.pi * 2000 * t[i0:i1])
    return (np.clip(signal, -1, 1).astype(np.float32),
            [(start, end)],
            f"synthetic_{seed}.wav")


def example_from_dataset(config, selector: str, split: str):
    """Take an utterance and its true regions from the run's own split.

    Preferred over ``--audio``, because the regions come from the dataset rather than
    from whatever a human typed on the command line.
    """
    from src.train import build_splits

    splits, _ = build_splits(config)
    items = splits[split]
    if not items:
        raise SystemExit(f"the {split} split is empty")

    if selector.isdigit():
        index = int(selector)
        if index >= len(items):
            raise SystemExit(f"{split} has {len(items)} files, index {index} is past the end")
        utterance = items[index]
    else:
        matching = [u for u in items if selector in u.filename]
        if not matching:
            raise SystemExit(
                f"no file in the {split} split matches {selector!r}; "
                f"first few are {[u.filename for u in items[:3]]}"
            )
        utterance = matching[0]

    signal = read_mono(utterance.path, TARGET_SR)
    return signal, list(utterance.regions), utterance.filename


# ---------------------------------------------------------------------------
# running the model
# ---------------------------------------------------------------------------

def score_one(model, signal: np.ndarray, device) -> np.ndarray:
    """Per-frame probabilities of "manipulated" for one signal."""
    waveform = torch.from_numpy(np.ascontiguousarray(signal, dtype=np.float32))
    with torch.no_grad():
        output = model(waveform.unsqueeze(0).to(device))
    return torch.sigmoid(output["logits"])[0].float().cpu().numpy()


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------

def shade_segments(ax, segments: Sequence[Tuple[int, int]], colour: str,
                   filled: bool, label: Optional[str]) -> None:
    """Mark frame segments on a time axis, once with a label and the rest without."""
    for position, (start, end) in enumerate(segments):
        kwargs = dict(color=colour, label=label if position == 0 else None)
        if filled:
            ax.axvspan(start * FRAME_S, end * FRAME_S, alpha=0.30, lw=0, **kwargs)
        else:
            ax.axvspan(start * FRAME_S, end * FRAME_S, alpha=0.95, facecolor="none",
                       edgecolor=colour, hatch="///", lw=1.8,
                       label=label if position == 0 else None)


def plot_conditions(rows: List[dict], title: str, threshold: float, out_path: Path) -> None:
    n = len(rows)
    fig, axes = plt.subplots(
        2 * n, 1, figsize=(12, 3.1 * n), sharex=True, layout="constrained",
        gridspec_kw={"height_ratios": [2, 1] * n},
    )
    if n == 1:
        axes = np.asarray(axes)
    axes = np.asarray(axes).reshape(-1)

    for index, row in enumerate(rows):
        ax_wave, ax_prob = axes[2 * index], axes[2 * index + 1]
        signal = row["signal"]
        time = np.arange(signal.size) / TARGET_SR

        ax_wave.plot(time, signal, lw=0.45, color="#7f8c8d")
        shade_segments(ax_wave, row["pred_segments"], PRED_COLOUR, True, "predicted")
        shade_segments(ax_wave, row["true_segments"], TRUE_COLOUR, False, "true edit")
        ax_wave.set_ylabel("amplitude")
        ax_wave.set_ylim(-1.05, 1.05)
        metrics = row["metrics"]
        if metrics is None:
            # No ground truth was supplied. Scoring against all-genuine labels would
            # print an F1 that looks like a measurement and is not one, so describe the
            # predictions instead and say plainly that nothing is being measured.
            predicted_s = sum(e - s for s, e in row["pred_segments"]) * FRAME_S
            ax_wave.set_title(
                f"{row['condition']}    "
                f"{len(row['pred_segments'])} predicted region(s), "
                f"{predicted_s:.2f} s total    (no ground truth given)",
                loc="left", fontsize=10,
            )
        else:
            boundary = metrics["boundary_error_ms"]
            boundary_text = "no match" if boundary != boundary else f"{boundary:.0f} ms"
            ax_wave.set_title(
                f"{row['condition']}    "
                f"frame F1 {metrics['frame_f1']:.3f}    "
                f"IoU {metrics['frame_iou']:.3f}    "
                f"boundary {boundary_text}",
                loc="left", fontsize=10,
            )
        if index == 0:
            ax_wave.legend(loc="upper right", fontsize=8, framealpha=0.9)

        ax_prob.plot(np.arange(row["scores"].size) * FRAME_S, row["scores"],
                     lw=1.1, color=PROB_COLOUR)
        ax_prob.axhline(threshold, ls="--", lw=1.0, color="#95a5a6")
        ax_prob.text(0.002, threshold, f" threshold {threshold:.2f}", va="bottom",
                     fontsize=7, color="#7f8c8d",
                     transform=ax_prob.get_yaxis_transform())
        shade_segments(ax_prob, row["true_segments"], TRUE_COLOUR, False, None)
        ax_prob.set_ylim(-0.03, 1.03)
        ax_prob.set_yticks([0.0, 0.5, 1.0])
        ax_prob.set_ylabel("p(edited)")

    axes[-1].set_xlabel("time (s)")
    axes[-1].set_xlim(0, max(r["signal"].size for r in rows) / TARGET_SR)
    fig.suptitle(title, fontsize=12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path,
                        help="a finished run directory under results/runs/")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-dataset", metavar="INDEX_OR_NAME",
                        help="take a file and its true regions from the run's split")
    source.add_argument("--audio", type=Path, help="a 16 kHz mono wav")
    source.add_argument("--synthetic", action="store_true",
                        help="generate an example, so no dataset is needed")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"],
                        help="which split --from-dataset draws from (default test)")
    parser.add_argument("--true-region", nargs=2, type=float, action="append",
                        metavar=("START", "END"),
                        help="true edited region in seconds, repeatable, for --audio")
    parser.add_argument("--conditions", nargs="*",
                        default=["clean", "opus_24k"],
                        help="conditions to compare (default: clean opus_24k, the "
                             "typical WhatsApp voice-message bitrate)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out", type=Path, default=None,
                        help="output PNG (default demo/<name>_<run>.png)")
    args = parser.parse_args()

    unknown = [c for c in args.conditions if c not in CODEC_CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown conditions: {unknown}")

    from src.evaluate import load_run

    model, config, threshold, device = load_run(args.run, args.device)
    print(f"run       : {args.run}")
    print(f"threshold : {threshold:.4f} (frozen, chosen on dev at training time)")

    if args.synthetic:
        signal, regions, name = synthetic_example()
        print("example   : synthetic (plumbing check, not a deepfake)")
    elif args.audio is not None:
        signal = read_mono(args.audio, TARGET_SR)
        regions = [tuple(r) for r in (args.true_region or [])]
        name = args.audio.name
        if not regions:
            print("note      : no --true-region given, so only predictions are shown")
    else:
        signal, regions, name = example_from_dataset(
            config, args.from_dataset, args.split
        )
    print(f"example   : {name}  {signal.size / TARGET_SR:.2f} s")
    print(f"true      : " + (", ".join(f"{s:.2f}-{e:.2f}s" for s, e in regions)
                             or "not provided"))
    print()

    n_frames = align_encoder_to_labels(signal.size)["n_usable"]
    labels = regions_to_frame_labels(regions, n_frames, config.data.label_mode)

    rows: List[dict] = []
    if regions:
        print(f"{'condition':<13} {'frame F1':>9} {'IoU':>7} {'seg IoU':>8} "
              f"{'boundary':>10} {'segments':>9}")
    else:
        print(f"{'condition':<13} {'regions':>9} {'total':>9}   (no ground truth, "
              f"so no metrics)")

    for condition in args.conditions:
        if condition == "clean":
            degraded = signal
        else:
            degraded, _ = apply_condition_to_array(signal, condition)
        scores = score_one(model, degraded, device)
        usable = min(scores.size, labels.size)
        predicted = (scores[:usable] >= threshold).astype(np.int64)
        pred_segments = labels_to_segments(predicted)

        # Metrics need ground truth. Computing them against all-genuine labels would
        # produce numbers that read like a measurement of the model and are not.
        metrics = (evaluate(labels[:usable], scores[:usable], threshold=threshold)
                   if regions else None)

        rows.append({
            "condition": condition,
            "signal": degraded,
            "scores": scores[:usable],
            "metrics": metrics,
            "true_segments": labels_to_segments(labels[:usable]),
            "pred_segments": pred_segments,
        })

        if metrics is None:
            total_s = sum(e - s for s, e in pred_segments) * FRAME_S
            print(f"{condition:<13} {len(pred_segments):>9} {total_s:>8.2f}s")
        else:
            boundary = metrics["boundary_error_ms"]
            print(f"{condition:<13} {metrics['frame_f1']:>9.3f} "
                  f"{metrics['frame_iou']:>7.3f} {metrics['segment_iou_mean']:>8.3f} "
                  f"{('n/a' if boundary != boundary else f'{boundary:.0f} ms'):>10} "
                  f"{metrics['n_pred']:>9}")

    out = args.out or (ROOT / "demo" / f"{Path(name).stem}_{Path(args.run).name}.png")
    plot_conditions(rows, f"{name}  —  {Path(args.run).name}", threshold, out)
    print(f"\nfigure written to {out}")

    if len(rows) > 1 and regions:
        # Signed as value-minus-reference, the same convention as
        # src.evaluate.condition_table, so a degradation is always negative for a
        # higher-is-better metric. An earlier version printed the difference the other
        # way round, which made every drop look like an improvement.
        reference = next((r for r in rows if r["condition"] == "clean"), rows[0])
        print()
        print(f"change in frame F1 against {reference['condition']} "
              f"(negative is worse):")
        for row in rows:
            if row is reference:
                continue
            change = row["metrics"]["frame_f1"] - reference["metrics"]["frame_f1"]
            flag = "  worse" if change < 0 else ("  better" if change > 0 else "")
            print(f"  {row['condition']:<13} {change:+.3f}{flag}")


if __name__ == "__main__":
    main()
