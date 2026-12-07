"""Aggregate several seeds of the same configuration into the paper's tables.

The protocol asks for at least three seeds per configuration, reported as mean and
standard deviation, and for a paired comparison on the key question. This script does
both from the ``eval_<split>.csv`` files the runs already wrote.

    python scripts/aggregate_seeds.py --runs results/runs/cpu_h1_clean_seed* \\
                                             results/runs/cpu_h2_augmented_seed* \\
                                      --split test --out results/paper_tables.md

Runs are grouped by the part of their name before ``_seed``, so the two arms separate
themselves and no bookkeeping is needed.

Why the comparison is paired
----------------------------
Comparing the mean of one arm against the mean of the other throws away the fact that
seed *k* of both arms shares a data split, a subsample and an initialisation stream.
Differencing within a seed first removes that shared variation, so a small but consistent
effect stays visible where an unpaired comparison would bury it under seed-to-seed
spread. With three seeds no meaningful p-value is available, so we report the mean
difference, its spread, and **how many seeds agree on the sign** — which is the honest
summary at this sample size.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.codecs import CODEC_CONDITIONS, PROTOCOL_CONDITIONS  # noqa: E402

METRICS = [
    ("frame_eer", "Frame EER", 4, True),
    ("frame_f1_micro", "Frame F1", 4, False),
    ("frame_iou", "Frame IoU", 4, False),
    ("segment_iou_mean", "Segment IoU", 4, False),
    ("boundary_error_ms", "Boundary (ms)", 1, True),
]

SEED_SUFFIX = re.compile(r"_seed(\d+)$")


def arm_and_seed(run_dir: Path) -> Tuple[str, int]:
    match = SEED_SUFFIX.search(run_dir.name)
    if not match:
        raise SystemExit(
            f"{run_dir.name} does not end in _seed<N>; cannot tell which arm it belongs to"
        )
    return run_dir.name[: match.start()], int(match.group(1))


def read_eval(run_dir: Path, split: str) -> Dict[str, Dict[str, float]]:
    path = run_dir / f"eval_{split}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found; evaluate that run first")
    out: Dict[str, Dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            values: Dict[str, float] = {}
            for key, _, _, _ in METRICS:
                raw = row.get(key, "")
                try:
                    number = float(raw)
                except (TypeError, ValueError):
                    continue
                if number == number:
                    values[key] = number
            out[row["condition"]] = values
    return out


def mean_sd(values: Sequence[float]) -> Tuple[float, Optional[float]]:
    if not values:
        return float("nan"), None
    if len(values) == 1:
        return values[0], None
    return statistics.fmean(values), statistics.stdev(values)


def fmt(mean: float, sd: Optional[float], decimals: int) -> str:
    if mean != mean:
        return "n/a"
    if sd is None:
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {sd:.{decimals}f}"


def label(condition: str) -> str:
    spec = CODEC_CONDITIONS.get(condition)
    if spec is None or spec.split == "clean":
        return f"`{condition}`"
    return f"`{condition}` ({spec.split})"


def arm_table(per_seed: Dict[int, Dict[str, Dict[str, float]]]) -> str:
    conditions = [c for c in PROTOCOL_CONDITIONS
                  if any(c in s for s in per_seed.values())]
    header = "| Condition | " + " | ".join(h for _, h, _, _ in METRICS) + " |"
    lines = [header, "|---" * (len(METRICS) + 1) + "|"]

    baseline: Dict[str, float] = {}
    for key, _, _, _ in METRICS:
        values = [s["clean"][key] for s in per_seed.values()
                  if "clean" in s and key in s["clean"]]
        if values:
            baseline[key] = statistics.fmean(values)

    for condition in conditions:
        cells = []
        for key, _, decimals, lower_better in METRICS:
            values = [s[condition][key] for s in per_seed.values()
                      if condition in s and key in s[condition]]
            mean, sd = mean_sd(values)
            text = fmt(mean, sd, decimals)
            if condition != "clean" and key in baseline and mean == mean:
                delta = mean - baseline[key]
                worse = delta > 0 if lower_better else delta < 0
                text += f" ({delta:+.{decimals}f}{'*' if worse else ''})"
            cells.append(text)
        lines.append(f"| {label(condition)} | " + " | ".join(cells) + " |")

    lines += ["", f"Mean ± standard deviation over {len(per_seed)} seeds "
                  f"({', '.join(str(s) for s in sorted(per_seed))}). "
                  "Change against `clean` in brackets; `*` marks the worse direction."]
    return "\n".join(lines)


def paired_table(
    arm_a: Dict[int, Dict[str, Dict[str, float]]],
    arm_b: Dict[int, Dict[str, Dict[str, float]]],
    key: str = "frame_eer",
) -> str:
    seeds = sorted(set(arm_a) & set(arm_b))
    if not seeds:
        return "(no seed is present in both arms)"

    lines = [
        "| Condition | Clean-trained | Augmented | Difference | Seeds improved |",
        "|---|---|---|---|---|",
    ]
    conditions = [c for c in PROTOCOL_CONDITIONS
                  if all(c in arm_a[s] and c in arm_b[s] for s in seeds)]

    for condition in conditions:
        a = [arm_a[s][condition][key] for s in seeds]
        b = [arm_b[s][condition][key] for s in seeds]
        differences = [y - x for x, y in zip(a, b)]
        mean_a, sd_a = mean_sd(a)
        mean_b, sd_b = mean_sd(b)
        mean_d, sd_d = mean_sd(differences)
        improved = sum(1 for d in differences if d < 0)
        lines.append(
            f"| {label(condition)} | {fmt(mean_a, sd_a, 4)} | {fmt(mean_b, sd_b, 4)} | "
            f"{fmt(mean_d, sd_d, 4)} | {improved} / {len(seeds)} |"
        )

    lines += [
        "",
        f"Paired within each of {len(seeds)} seeds, then averaged. Lower EER is better, "
        "so a negative difference means codec augmentation helped.",
        "",
        "**How to read the last column.** With three seeds no useful p-value exists. "
        "What can be said is whether the effect pointed the same way every time. A "
        "difference whose spread exceeds its mean, or that does not hold in every seed, "
        "is not yet evidence.",
    ]
    return "\n".join(lines)


def provenance(runs: Sequence[Path]) -> str:
    lines = []
    for run_dir in sorted(runs):
        path = run_dir / "summary.json"
        if not path.exists():
            lines.append(f"- `{run_dir.name}`: no summary.json")
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        environment = summary.get("environment", {})
        lines.append(
            f"- `{run_dir.name}`: best epoch {summary.get('best_epoch')}, "
            f"threshold {summary.get('threshold', float('nan')):.4f}, "
            f"{summary.get('n_train_crops')} train crops, "
            f"dev EER {summary.get('dev', {}).get('frame_eer', float('nan')):.4f}, "
            f"torch {environment.get('torch', '?')}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "paper_tables.md")
    args = parser.parse_args()

    arms: Dict[str, Dict[int, Dict[str, Dict[str, float]]]] = defaultdict(dict)
    for run_dir in args.runs:
        arm, seed = arm_and_seed(run_dir)
        arms[arm][seed] = read_eval(run_dir, args.split)

    blocks = ["# Result tables", "",
              "Generated by `scripts/aggregate_seeds.py`. Do not edit by hand.", ""]

    for arm in sorted(arms):
        per_seed = arms[arm]
        blocks += [f"## {arm} ({len(per_seed)} seeds)", "", arm_table(per_seed), ""]

    names = sorted(arms)
    if len(names) == 2:
        clean_arm = next((n for n in names if "h1" in n or "clean" in n), names[0])
        other = [n for n in names if n != clean_arm][0]
        blocks += ["## Ablation: codec augmentation, paired by seed", "",
                   paired_table(arms[clean_arm], arms[other]), ""]

    blocks += ["## Provenance", "", provenance(args.runs), ""]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(blocks), encoding="utf-8")
    print("\n".join(blocks))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
