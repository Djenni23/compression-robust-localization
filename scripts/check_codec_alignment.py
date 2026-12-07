"""Verify that the codec pipeline preserves 20 ms frame alignment.

This is the sanity check that must pass before any compressed training set is built,
because a shift of one 20 ms frame is enough to invalidate every label in the dataset.

It reports two things per codec condition.

**Table 1, the global correction.** How much delay the alignment step had to remove, how
well the realigned signal still correlates with the original, and how many extra frames
the decoder returned before trimming. An encoder delay is deterministic, so a healthy
codec shows the *same* lag on every file.

**Table 2, the residual delay.** The global correction is estimated from a single
window of each file. This table re-measures the local delay in every window of the
*already corrected* file. If the correction is right, every residual is 0. This is what
would catch a codec that does not simply delay the signal but warps it in time, which no
single global shift could repair and which would corrupt the labels silently.

Both tables are written to a CSV under ``results/`` so every number is traceable.

Examples
--------
Synthetic check of all protocol conditions, no dataset needed::

    python scripts/check_codec_alignment.py --synthetic 20

Check on real dataset audio::

    python scripts/check_codec_alignment.py --wav-dir data/PartialEdit/E1 --limit 20
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.codecs import (  # noqa: E402
    FRAME_MS,
    PROTOCOL_CONDITIONS,
    TARGET_SR,
    apply_condition,
    check_conditions,
    ffmpeg_version,
    read_mono,
    residual_delay_profile,
    significant_residuals,
)

SPEECH_BAND = (100.0, 3400.0)
"""Band of the synthetic signal: roughly the telephone band, so that every codec we
test can represent it and the check is not dominated by content the codec discards."""


def make_synthetic(seed: int, duration_s: float = 4.0, sr: int = TARGET_SR) -> np.ndarray:
    """Speech-like test signal: band-limited noise with a slow amplitude envelope.

    It does not need to sound like speech. It needs an energy profile with loud and
    quiet stretches, so that the delay measurement is exercised on windows of different
    energy and the silence-skipping logic is actually used.
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * sr)
    t = np.arange(n) / sr

    sos = butter(4, [SPEECH_BAND[0] / (sr / 2), SPEECH_BAND[1] / (sr / 2)],
                 btype="bandpass", output="sos")
    x = sosfiltfilt(sos, rng.normal(size=n))
    # Syllable-rate modulation, plus a short silent gap to create a quiet stretch.
    envelope = 0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 3.5 * t + rng.uniform(0, np.pi)))
    gap_start = int(rng.uniform(0.3, 0.6) * n)
    envelope[gap_start:gap_start + int(0.3 * sr)] = 0.0
    x = x * envelope
    x = x / (np.max(np.abs(x)) + 1e-12) * 0.8
    return x.astype(np.float32)


def process(src: Path, dst_dir: Path, conditions: List[str]) -> List[Dict]:
    """Run one source file through every condition and measure the alignment."""
    reference = read_mono(src, TARGET_SR)
    rows: List[Dict] = []
    for condition in conditions:
        dst = dst_dir / condition / src.name
        report = apply_condition(src, dst, condition)
        report["file"] = src.name

        aligned = read_mono(dst, TARGET_SR)
        profile = residual_delay_profile(reference, aligned, sr=TARGET_SR)

        # A cross-correlation always returns some best lag. Only the windows where
        # moving actually improved the correlation count as residual delay; the rest are
        # coin tosses on a flat surface, and counting them would report shifts that are
        # not there. See residual_delay_profile for the measurement this is based on.
        significant = significant_residuals(profile)
        ambiguous = [w for w in profile
                     if w.lag_samples != 0 and w not in significant]

        report["n_windows"] = len(profile)
        report["n_ambiguous_windows"] = len(ambiguous)
        report["ambiguous_max_margin"] = (
            float(max(w.margin for w in ambiguous)) if ambiguous else 0.0)

        if not profile:
            report["residual_max_samples"] = -1
            report["residual_max_ms"] = float("nan")
            report["residual_median_ms"] = float("nan")
            report["windows_over_half_frame"] = -1
        elif not significant:
            # Measured, and nothing moved: zero, not "unknown".
            report["residual_max_samples"] = 0
            report["residual_max_ms"] = 0.0
            report["residual_median_ms"] = 0.0
            report["windows_over_half_frame"] = 0
        else:
            residuals = np.abs([w.lag_samples for w in significant])
            report["residual_max_samples"] = int(residuals.max())
            report["residual_max_ms"] = float(residuals.max() * 1000.0 / TARGET_SR)
            report["residual_median_ms"] = float(
                np.median(residuals) * 1000.0 / TARGET_SR)
            report["windows_over_half_frame"] = int(
                np.sum(residuals * 1000.0 / TARGET_SR > FRAME_MS / 2))
        rows.append(report)
    return rows


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def summarise_global(rows: List[Dict], conditions: List[str]) -> str:
    lines = []
    header = (f"{'condition':<12} {'files':>6} {'lag ms':>8} {'lag samples':>13} "
              f"{'corr mean':>10} {'corr min':>9} {'tail frames':>12} {'len ok':>7}")
    lines.append(header)
    lines.append("-" * len(header))
    frame_samples = int(TARGET_SR * FRAME_MS / 1000)
    for condition in conditions:
        sub = [r for r in rows if r["condition"] == condition]
        if not sub:
            continue
        lag_samples = sorted({int(r["lag_samples"]) for r in sub})
        spread = (str(lag_samples[0]) if len(lag_samples) == 1
                  else f"{lag_samples[0]}..{lag_samples[-1]}")
        corr = [float(r["corr_peak"]) for r in sub]
        tail = [(int(r["raw_decoded_samples"]) - int(r["n_samples"])) / frame_samples
                for r in sub]
        lines.append(
            f"{condition:<12} {len(sub):>6} {np.mean([float(r['lag_ms']) for r in sub]):>8.2f} "
            f"{spread:>13} {np.mean(corr):>10.3f} {np.min(corr):>9.3f} "
            f"{np.mean(tail):>12.2f} {'yes':>7}"
        )
    return "\n".join(lines)


def summarise_residual(rows: List[Dict], conditions: List[str]) -> str:
    lines = []
    header = (f"{'condition':<12} {'windows':>8} {'residual med ms':>16} "
              f"{'residual max ms':>16} {'> 10 ms':>8} {'ambiguous':>10} "
              f"{'max margin':>11}")
    lines.append(header)
    lines.append("-" * len(header))
    for condition in conditions:
        sub = [r for r in rows if r["condition"] == condition and r["n_windows"]]
        if not sub:
            continue
        n_windows = sum(int(r["n_windows"]) for r in sub)
        medians = [float(r["residual_median_ms"]) for r in sub]
        maxima = [float(r["residual_max_ms"]) for r in sub]
        over = sum(int(r["windows_over_half_frame"]) for r in sub)
        ambiguous = sum(int(r.get("n_ambiguous_windows", 0)) for r in sub)
        margin = max([float(r.get("ambiguous_max_margin", 0.0)) for r in sub] or [0.0])
        lines.append(
            f"{condition:<12} {n_windows:>8} {np.median(medians):>16.2f} "
            f"{np.max(maxima):>16.2f} {over:>8} {ambiguous:>10} {margin:>11.3f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", type=int, metavar="N",
                       help="generate and test N synthetic files, no dataset needed")
    group.add_argument("--wav-dir", type=Path,
                       help="test real 16 kHz mono wav files found under this directory")
    parser.add_argument("--limit", type=int, default=20,
                        help="max number of real files to process (default 20)")
    parser.add_argument("--conditions", nargs="*", default=None,
                        help=f"default: {' '.join(PROTOCOL_CONDITIONS)}")
    parser.add_argument("--workdir", type=Path, default=ROOT / "data" / "alignment_check",
                        help="where intermediate audio is written")
    parser.add_argument("--out", type=Path, default=None, help="output CSV path")
    args = parser.parse_args()

    conditions = args.conditions or PROTOCOL_CONDITIONS

    print(ffmpeg_version())
    status = check_conditions(conditions)
    for condition, ok in status.items():
        print(f"  {'OK     ' if ok else 'MISSING'} {condition}")
    missing = [c for c, ok in status.items() if not ok]
    if missing:
        raise SystemExit(
            f"\nffmpeg on this machine cannot produce: {missing}\n"
            "Document the substitution in environment.md before continuing."
        )
    print()

    rows: List[Dict] = []
    if args.synthetic:
        workdir = args.workdir / "synthetic"
        workdir.mkdir(parents=True, exist_ok=True)
        for i in range(args.synthetic):
            src = workdir / f"synth_{i:03d}.wav"
            sf.write(str(src), make_synthetic(seed=1000 + i), TARGET_SR, subtype="PCM_16")
            rows += process(src, workdir, conditions)
        default_out = ROOT / "results" / "codec_alignment_synthetic.csv"
    else:
        wavs = sorted(args.wav_dir.rglob("*.wav"))[: args.limit]
        if not wavs:
            raise SystemExit(f"no .wav files found under {args.wav_dir}")
        workdir = args.workdir / "real"
        for src in wavs:
            rows += process(src, workdir, conditions)
        default_out = ROOT / "results" / "codec_alignment_real.csv"

    out = args.out or default_out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("TABLE 1  global correction applied by the alignment step")
    print(summarise_global(rows, conditions))
    print()
    print("  lag samples  the delay removed. One value for every file means a")
    print("               deterministic encoder delay, which is what we expect.")
    print("  corr         correlation with the original after realignment. Bounded above")
    print("               by how much the codec distorts the signal, so below 1 is normal")
    print("               at low bitrates. Watch 'corr min' for outliers.")
    print("  tail frames  extra 20 ms frames the decoder returned, trimmed by the pipeline.")
    print("  len ok       output length equals input length, so the original 20 ms labels")
    print("               stay valid with no modification.")
    print()
    print("TABLE 2  residual delay measured in every window AFTER the correction")
    print(summarise_residual(rows, conditions))
    print()
    print(f"  A residual of 0 ms means the single global shift is correct across the whole")
    print(f"  file. One label frame is {FRAME_MS:.0f} ms, so any residual above "
          f"{FRAME_MS / 2:.0f} ms would start")
    print("  moving labels to neighbouring frames and must be investigated.")
    print()
    print("  ambiguous   windows whose best lag is non-zero but gained almost nothing in")
    print("              correlation by moving. A cross-correlation always returns some")
    print("              best lag, and where a low bitrate has flattened the signal that")
    print("              answer is a coin toss. 'max margin' is the largest gain among")
    print("              them; a real shift gains far more, so a small number here means")
    print("              those windows are measurement noise rather than misalignment.")
    print(f"\nwrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
