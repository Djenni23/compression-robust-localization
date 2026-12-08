"""Compare the localizer against the classical baseline, with context controlled.

The protocol asks for a comparison against at least one simple/classical model. Running
that comparison honestly turned out to need four arms rather than two, because the
obvious two-arm version confounds *what the features are* with *how much temporal context
the trainable part sees*:

                              features        context
    cpu_h1_clean              WavLM           no   (per-frame MLP head)
    cpu_h1_clean_conv         WavLM           yes  (2 conv layers, kernel 5 -> 180 ms)
    cpu_b0_lfcc_nocontext     LFCC            no   (kernel 1, i.e. per-frame MLP)
    cpu_b0_lfcc               LFCC            yes  (2 conv layers, kernel 5 -> 180 ms)

Everything else is held fixed: same utterances, same split seed, same crop length, same
schedule, same class weighting, same frozen-threshold procedure, same test sample, same
three seeds. So the 2x2 reads as a factorial design and each factor can be isolated.

    python scripts/model_comparison.py --runs-dir results/runs --split test \\
                                       --out results/model_comparison.md

Arms whose runs are absent are skipped with a note rather than silently dropped.
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.codecs import CODEC_CONDITIONS, PROTOCOL_CONDITIONS  # noqa: E402

# arm name -> (features, context, label). The first four form the 2x2; the fifth is the
# boundary-aware arm, which has context *and* an extra mechanism, so it is reported
# alongside the grid rather than inside it.
ARMS = [
    ("cpu_h1_clean",          "WavLM", "no",       "WavLM + per-frame MLP"),
    ("cpu_h1_clean_conv",     "WavLM", "yes",      "WavLM + conv head"),
    ("cpu_b0_lfcc_nocontext", "LFCC",  "no",       "LFCC + per-frame MLP"),
    ("cpu_b0_lfcc",           "LFCC",  "yes",      "LFCC + conv head"),
    ("cpu_b1_boundary",       "WavLM", "gated",    "WavLM + boundary-aware head"),
]
GRID = [a for a, _, c, _ in ARMS if c in ("no", "yes")]

SEED_RE = re.compile(r"_seed(\d+)$")


def load_arm(runs_dir: Path, arm: str, split: str) -> Dict[int, Dict[str, Dict[str, float]]]:
    out: Dict[int, Dict[str, Dict[str, float]]] = {}
    for run_dir in sorted(runs_dir.glob(f"{arm}_seed*")):
        m = SEED_RE.search(run_dir.name)
        if not m:
            continue
        path = run_dir / f"eval_{split}.csv"
        if not path.exists():
            continue
        rows: Dict[str, Dict[str, float]] = {}
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                values = {}
                for key, raw in row.items():
                    if key == "condition":
                        continue
                    try:
                        values[key] = float(raw)
                    except (TypeError, ValueError):
                        pass
                rows[row["condition"]] = values
        if rows:
            out[int(m.group(1))] = rows
    return out


def mean_sd(values: Sequence[float]) -> Tuple[float, Optional[float]]:
    if not values:
        return float("nan"), None
    if len(values) == 1:
        return values[0], None
    return statistics.fmean(values), statistics.stdev(values)


def cell(per_seed, condition: str, key: str, decimals: int = 4) -> str:
    vals = [s[condition][key] for s in per_seed.values()
            if condition in s and key in s[condition]]
    mean, sd = mean_sd(vals)
    if mean != mean:
        return "n/a"
    return f"{mean:.{decimals}f}" + (f" ± {sd:.{decimals}f}" if sd is not None else "")


def value(per_seed, condition: str, key: str) -> Optional[float]:
    vals = [s[condition][key] for s in per_seed.values()
            if condition in s and key in s[condition]]
    return statistics.fmean(vals) if vals else None


def paired_diff(a, b, condition: str, key: str) -> Optional[Tuple[float, float, int, int]]:
    """Mean difference b - a over shared seeds, its SD, and how many moved which way."""
    seeds = sorted(set(a) & set(b))
    diffs = []
    for s in seeds:
        if condition in a[s] and condition in b[s] \
                and key in a[s][condition] and key in b[s][condition]:
            diffs.append(b[s][condition][key] - a[s][condition][key])
    if not diffs:
        return None
    mean = statistics.fmean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    better = sum(1 for d in diffs if d < 0)
    return mean, sd, better, len(diffs)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "results" / "runs")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "model_comparison.md")
    args = ap.parse_args()

    loaded = {}
    missing = []
    for arm, _, _, _ in ARMS:
        data = load_arm(args.runs_dir, arm, args.split)
        if data:
            loaded[arm] = data
        else:
            missing.append(arm)

    if not loaded:
        raise SystemExit("no evaluated runs found")

    out: List[str] = [
        "# Localizer against the classical baseline",
        "",
        "Generated by `scripts/model_comparison.py`. Do not edit by hand.",
        "",
    ]
    if missing:
        out += [f"**Arms not yet evaluated:** {', '.join('`' + m + '`' for m in missing)}.", ""]

    # ---- 1. the 2x2 on clean audio ----------------------------------------
    out += [
        "## 1. Clean audio: features crossed with temporal context",
        "",
        "| Arm | Features | Context | Frame EER | Frame F1 | Pred. segments | Boundary (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, feats, ctx, labelled in ARMS:
        if arm not in loaded:
            continue
        d = loaded[arm]
        out.append(
            f"| `{arm}` | {feats} | {ctx} | {cell(d, 'clean', 'frame_eer')} | "
            f"{cell(d, 'clean', 'frame_f1_micro')} | "
            f"{cell(d, 'clean', 'n_pred_segments', 0)} | "
            f"{cell(d, 'clean', 'boundary_error_ms', 1)} |"
        )
    n_seeds = max(len(d) for d in loaded.values())
    out += [
        "",
        f"Mean ± standard deviation over {n_seeds} seeds. There are **263 true edited "
        "regions** in the test sample, so the predicted-segment column says how badly "
        "each arm fragments its output. The first four rows form the 2x2; "
        "`cpu_b1_boundary` has context *and* a boundary-gating mechanism, so it is "
        "reported alongside the grid rather than inside it, and it is a lighter "
        "substitute for BAM rather than BAM itself.",
        "",
    ]

    # ---- 2. the two contrasts ---------------------------------------------
    out += [
        "## 2. What each factor contributes",
        "",
        "Paired within each seed, on clean audio, frame EER. Negative means the second "
        "arm is better.",
        "",
        "| Contrast | Holding fixed | Mean diff | SD | Seeds improved |",
        "|---|---|---|---|---|",
    ]
    contrasts = [
        ("cpu_h1_clean", "cpu_h1_clean_conv", "add context", "WavLM features"),
        ("cpu_b0_lfcc_nocontext", "cpu_b0_lfcc", "add context", "LFCC features"),
        ("cpu_h1_clean", "cpu_b0_lfcc_nocontext", "WavLM -> LFCC", "no context"),
        ("cpu_h1_clean_conv", "cpu_b0_lfcc", "WavLM -> LFCC", "context"),
    ]
    for a, b, what, fixed in contrasts:
        if a not in loaded or b not in loaded:
            continue
        r = paired_diff(loaded[a], loaded[b], "clean", "frame_eer")
        if r is None:
            continue
        mean, sd, better, n = r
        out.append(f"| {what} | {fixed} | {mean:+.4f} | {sd:.4f} | {better} / {n} |")
    out += [""]

    # ---- 3. robustness of each arm ----------------------------------------
    out += [
        "## 3. Does the baseline degrade under compression too?",
        "",
        "Frame EER per condition, and the change against that arm's own clean score. "
        "H1 asks whether compression hurts; this asks whether it hurts *both* model "
        "families or only the one we proposed.",
        "",
    ]
    header = "| Condition | " + " | ".join(
        f"`{a}`" for a, _, _, _ in ARMS if a in loaded) + " |"
    out += [header, "|---" * (1 + sum(1 for a, _, _, _ in ARMS if a in loaded)) + "|"]
    for condition in PROTOCOL_CONDITIONS:
        cells = []
        for arm, _, _, _ in ARMS:
            if arm not in loaded:
                continue
            d = loaded[arm]
            v = value(d, condition, "frame_eer")
            base = value(d, "clean", "frame_eer")
            if v is None:
                cells.append("n/a")
            elif condition == "clean" or base is None:
                cells.append(f"{v:.4f}")
            else:
                cells.append(f"{v:.4f} ({v - base:+.4f})")
        spec = CODEC_CONDITIONS.get(condition)
        tag = "" if spec is None or spec.split == "clean" else f" ({spec.split})"
        out.append(f"| `{condition}`{tag} | " + " | ".join(cells) + " |")
    out += [""]

    # ---- 4. fragmentation across conditions -------------------------------
    out += [
        "## 4. Fragmentation",
        "",
        "Predicted segments for 263 true regions. A model that fragments its output "
        "emits many more segments than there are regions, whatever its frame-level "
        "score.",
        "",
        header,
        "|---" * (1 + sum(1 for a, _, _, _ in ARMS if a in loaded)) + "|",
    ]
    for condition in PROTOCOL_CONDITIONS:
        cells = []
        for arm, _, _, _ in ARMS:
            if arm not in loaded:
                continue
            v = value(loaded[arm], condition, "n_pred_segments")
            cells.append("n/a" if v is None else f"{v:,.0f}")
        out.append(f"| `{condition}` | " + " | ".join(cells) + " |")
    out += [""]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
