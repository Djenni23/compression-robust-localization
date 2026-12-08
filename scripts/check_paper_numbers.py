"""Check every arm-level figure quoted in the paper against the run directories.

The paper quotes numbers that were transcribed by hand from `results/paper_tables.md`
and `results/model_comparison.md`. Transcription is exactly the step where a stale
number survives a re-run, so this script re-derives each quoted figure from the
`eval_test.csv` files and fails if any of them has drifted.

    python scripts/check_paper_numbers.py

Two things this does *not* do, so that it is not mistaken for more than it is. It does
not parse `paper/paper.md`: the claims below are declared here, and adding a new figure
to the paper means adding a line here too. And it checks figures that come from run
directories only -- the derived quantities in Section 5.5 (ratios, paired differences)
are recomputed from the same CSVs by `scripts/model_comparison.py`.
"""

from __future__ import annotations

import argparse
import csv
import glob
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

# (arm, condition, metric, the value printed in paper/paper.md)
CLAIMS = [
    # Section 5.1 and 5.2 -- the clean-trained arm
    ("cpu_h1_clean", "clean", "frame_eer", 0.2101),
    ("cpu_h1_clean", "mp3_64k", "frame_eer", 0.2133),
    ("cpu_h1_clean", "opus_24k", "frame_eer", 0.2142),
    ("cpu_h1_clean", "mp3_32k", "frame_eer", 0.2199),
    ("cpu_h1_clean", "opus_12k", "frame_eer", 0.2201),
    ("cpu_h1_clean", "amrnb_12k2", "frame_eer", 0.2297),
    ("cpu_h1_clean", "opus_6k", "frame_eer", 0.2381),
    ("cpu_h1_clean", "clean", "frame_f1_micro", 0.5449),
    ("cpu_h1_clean", "clean", "n_pred_segments", 3018),
    ("cpu_h1_clean", "opus_6k", "n_pred_segments", 4010),
    ("cpu_h1_clean", "clean", "boundary_error_ms", 206.5),

    # Section 5.3 -- the augmented arm
    ("cpu_h2_augmented", "clean", "frame_eer", 0.2147),
    ("cpu_h2_augmented", "opus_6k", "frame_eer", 0.2353),
    ("cpu_h2_augmented", "amrnb_12k2", "frame_eer", 0.2317),

    # Section 5.5 -- the 2x2 and the boundary arm
    ("cpu_h1_clean_conv", "clean", "frame_eer", 0.1893),
    ("cpu_h1_clean_conv", "clean", "frame_f1_micro", 0.5649),
    ("cpu_h1_clean_conv", "clean", "n_pred_segments", 1690),
    ("cpu_h1_clean_conv", "clean", "boundary_error_ms", 168.4),
    ("cpu_h1_clean_conv", "mp3_32k", "frame_eer", 0.2040),
    ("cpu_h1_clean_conv", "opus_6k", "frame_eer", 0.2261),
    ("cpu_b0_lfcc_nocontext", "clean", "frame_eer", 0.2343),
    ("cpu_b0_lfcc_nocontext", "amrnb_12k2", "frame_eer", 0.4341),
    ("cpu_b0_lfcc", "clean", "frame_eer", 0.1484),
    ("cpu_b0_lfcc", "clean", "frame_f1_micro", 0.6253),
    ("cpu_b0_lfcc", "clean", "segment_iou_mean", 0.6685),
    ("cpu_b0_lfcc", "clean", "boundary_error_ms", 131.9),
    ("cpu_b0_lfcc", "clean", "n_pred_segments", 1933),
    ("cpu_b0_lfcc", "mp3_32k", "frame_eer", 0.4162),
    ("cpu_b0_lfcc", "amrnb_12k2", "frame_eer", 0.4498),
    ("cpu_b1_boundary", "clean", "frame_eer", 0.1929),
    ("cpu_b1_boundary", "clean", "frame_f1_micro", 0.5708),
    ("cpu_b1_boundary", "clean", "n_pred_segments", 1623),
    ("cpu_b1_boundary", "clean", "boundary_error_ms", 176.5),
]


def measured(runs_dir: pathlib.Path, arm: str, condition: str, key: str):
    values = []
    for run in sorted(glob.glob(str(runs_dir / ("%s_seed*" % arm)))):
        path = pathlib.Path(run) / "eval_test.csv"
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["condition"] == condition:
                    values.append(float(row[key]))
    return statistics.fmean(values) if values else None, len(values)


def tolerance(key: str) -> float:
    """What rounding the paper's own precision allows."""
    if key == "n_pred_segments":
        return 0.5          # the paper prints whole segments
    if key.endswith("_ms"):
        return 0.05         # printed to one decimal
    return 0.00005          # printed to four decimals


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=pathlib.Path, default=ROOT / "results" / "runs")
    ap.add_argument("--quiet", action="store_true", help="print only failures")
    args = ap.parse_args()

    failures, skipped = [], []
    for arm, condition, key, quoted in CLAIMS:
        value, n_seeds = measured(args.runs_dir, arm, condition, key)
        if value is None:
            skipped.append("%s / %s / %s: no evaluated run" % (arm, condition, key))
            continue
        ok = abs(value - quoted) <= tolerance(key)
        if not ok:
            failures.append("%s / %s / %s: paper says %s, runs say %.4f (%d seeds)"
                            % (arm, condition, key, quoted, value, n_seeds))
        if not args.quiet:
            print("%-5s %-24s %-11s %-18s %-9s -> %.4f"
                  % ("ok" if ok else "DRIFT", arm, condition, key, quoted, value))

    print()
    for line in skipped:
        print("skipped:", line)
    if failures:
        print("\n%d figure(s) in the paper no longer match the runs:" % len(failures))
        for line in failures:
            print("  -", line)
        sys.exit(1)
    print("all %d quoted figures match the run directories"
          % (len(CLAIMS) - len(skipped)))


if __name__ == "__main__":
    main()
