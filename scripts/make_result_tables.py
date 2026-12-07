"""Turn finished runs into the result tables of the paper.

Every number in the paper should come from a file, not from someone reading a terminal
and typing it into a document. This script reads the ``eval_<split>.csv`` that
``src/evaluate.py`` writes for each run and emits Markdown tables ready to paste into
``paper/paper.md``, together with the provenance line that says which run produced them.

    python scripts/make_result_tables.py --runs results/runs/cpu_h1_clean_seed0 \\
                                                results/runs/cpu_h2_augmented_seed0 \\
                                         --split test --out results/paper_tables.md

With two runs it also emits the H2 ablation table, comparing the second against the
first condition by condition, which is the comparison the hypothesis is about.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.codecs import CODEC_CONDITIONS, PROTOCOL_CONDITIONS  # noqa: E402

# Metric, column heading, number of decimals, and whether lower is better.
METRICS = [
    ("frame_eer", "Frame EER", 4, True),
    ("frame_f1_micro", "Frame F1", 4, False),
    ("frame_iou", "Frame IoU", 4, False),
    ("segment_iou_mean", "Segment IoU", 4, False),
    ("boundary_error_ms", "Boundary err (ms)", 1, True),
]


def read_eval(run_dir: Path, split: str) -> List[Dict[str, str]]:
    path = run_dir / f"eval_{split}.csv"
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Evaluate the run first:\n"
            f"  python -m src.evaluate --run {run_dir} --split {split}"
        )
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_summary(run_dir: Path) -> Dict:
    path = run_dir / "summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def value(row: Dict[str, str], key: str) -> Optional[float]:
    raw = row.get(key, "")
    if raw in ("", "nan", "None"):
        return None
    try:
        number = float(raw)
    except ValueError:
        return None
    return None if number != number else number


def fmt(number: Optional[float], decimals: int) -> str:
    return "n/a" if number is None else f"{number:.{decimals}f}"


def condition_label(name: str) -> str:
    spec = CODEC_CONDITIONS.get(name)
    if spec is None:
        return f"`{name}`"
    if spec.split == "clean":
        return f"`{name}`"
    return f"`{name}` ({spec.split})"


def per_condition_table(rows: Sequence[Dict[str, str]], reference: str = "clean") -> str:
    """One row per condition, each metric with its change against clean."""
    by_condition = {r["condition"]: r for r in rows}
    base = by_condition.get(reference)
    order = [c for c in PROTOCOL_CONDITIONS if c in by_condition]

    header = "| Condition | " + " | ".join(h for _, h, _, _ in METRICS) + " |"
    rule = "|---" * (len(METRICS) + 1) + "|"
    lines = [header, rule]

    for condition in order:
        row = by_condition[condition]
        cells = []
        for key, _, decimals, lower_better in METRICS:
            current = value(row, key)
            text = fmt(current, decimals)
            if base is not None and condition != reference:
                reference_value = value(base, key)
                if current is not None and reference_value is not None:
                    delta = current - reference_value
                    worse = delta > 0 if lower_better else delta < 0
                    text += f" ({delta:+.{decimals}f}{'*' if worse else ''})"
            cells.append(text)
        lines.append(f"| {condition_label(condition)} | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("Change against `clean` in brackets; `*` marks the worse direction.")
    return "\n".join(lines)


def ablation_table(
    clean_rows: Sequence[Dict[str, str]],
    augmented_rows: Sequence[Dict[str, str]],
) -> str:
    """H2: the augmented arm against the clean-trained arm, condition by condition."""
    a = {r["condition"]: r for r in clean_rows}
    b = {r["condition"]: r for r in augmented_rows}
    order = [c for c in PROTOCOL_CONDITIONS if c in a and c in b]

    lines = [
        "| Condition | Frame EER, clean-trained | Frame EER, augmented | Change |",
        "|---|---|---|---|",
    ]
    for condition in order:
        x, y = value(a[condition], "frame_eer"), value(b[condition], "frame_eer")
        if x is None or y is None:
            lines.append(f"| {condition_label(condition)} | n/a | n/a | n/a |")
            continue
        delta = y - x
        verdict = "better" if delta < 0 else ("worse" if delta > 0 else "same")
        lines.append(f"| {condition_label(condition)} | {x:.4f} | {y:.4f} | "
                     f"{delta:+.4f} ({verdict}) |")
    lines.append("")
    lines.append("Lower EER is better, so a negative change means augmentation helped.")
    lines.append("")
    lines.append("H2 requires two things at once: an improvement on the compressed "
                 "conditions, **including the unseen ones**, and no meaningful loss on "
                 "`clean`. Read the `clean` row first.")
    return "\n".join(lines)


def provenance(run_dir: Path, split: str) -> str:
    summary = read_summary(run_dir)
    environment = summary.get("environment", {})
    parts = [
        f"- Run `{run_dir.name}`, split `{split}`",
        f"  - threshold {summary.get('threshold', 'n/a')} "
        f"(chosen by {summary.get('threshold_info', {}).get('criterion', 'n/a')} on dev)",
        f"  - best epoch {summary.get('best_epoch', 'n/a')} of "
        f"{summary.get('epochs_run', 'n/a')} run",
        f"  - {summary.get('n_train_crops', 'n/a')} training crops, "
        f"{summary.get('n_dev_files', 'n/a')} dev files",
        f"  - trainable parameters {summary.get('parameters', {}).get('trainable', 'n/a'):,}"
        if isinstance(summary.get("parameters", {}).get("trainable"), int)
        else "  - trainable parameters n/a",
        f"  - torch {environment.get('torch', '?')}, ffmpeg "
        f"{environment.get('ffmpeg', '?')[:40]}",
        f"  - git commit `{environment.get('git_commit', '?')[:12]}`",
    ]
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", type=Path, required=True,
                        help="run directories; the first is the clean-trained arm")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "results" / "paper_tables.md")
    args = parser.parse_args()

    blocks: List[str] = ["# Result tables", "",
                         "Generated by `scripts/make_result_tables.py`. "
                         "Do not edit by hand: regenerate it.", ""]

    all_rows = []
    for run_dir in args.runs:
        rows = read_eval(run_dir, args.split)
        all_rows.append(rows)
        blocks += [f"## {run_dir.name}", "", per_condition_table(rows), "",
                   "### Provenance", "", provenance(run_dir, args.split), ""]

    if len(all_rows) >= 2:
        blocks += ["## Ablation: codec augmentation (H2)", "",
                   ablation_table(all_rows[0], all_rows[1]), ""]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(blocks), encoding="utf-8")
    print("\n".join(blocks))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
