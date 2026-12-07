"""Paired significance analysis for the key comparisons.

The protocol asks for "a paired test or bootstrap confidence intervals for the key
comparison". This script provides the seed-level half of that, computed from the
``eval_<split>.csv`` files the runs already wrote:

    python scripts/paired_tests.py --runs results/runs/cpu_h1_clean_seed* \\
                                          results/runs/cpu_h2_augmented_seed* \\
                                   --split test --out results/paired_tests.md

What it reports, per condition
------------------------------
* the paired mean difference and its standard deviation across seeds;
* a **paired t-test** over seeds, with an exact p-value (for 3 seeds, df = 2, the
  Student t CDF has the closed form ``F(t) = 1/2 + t / (2*sqrt(t^2 + 2))``, so no
  numerical library is needed);
* an **exact paired permutation test** over sign flips -- with n seeds there are 2^n
  sign assignments, so this is enumerated, not sampled;
* a **percentile bootstrap interval** over seeds.

What this cannot do, and why
----------------------------
Three seeds is a very small sample, and the honest consequence has to be stated rather
than buried. The exact permutation test over 3 paired observations has only 8 possible
sign assignments, so its smallest attainable two-sided p-value is 2/8 = 0.25: **no result
from three seeds can reach p < 0.05 by that test, however large the effect**. The t-test
makes a normality assumption that 3 points cannot support, and a bootstrap resampling 3
values can only ever return combinations of those 3 values.

The statistically meaningful version of this analysis resamples **test utterances**, not
seeds. That needs per-utterance scores, which the current run directories do not store --
they keep per-condition aggregates only. Re-scoring with the saved checkpoints would
produce them. Until then, the numbers below are reported with their limits attached.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.codecs import CODEC_CONDITIONS, PROTOCOL_CONDITIONS  # noqa: E402

SEED_SUFFIX = re.compile(r"_seed(\d+)$")
KEY = "frame_eer"


def arm_and_seed(run_dir: Path) -> Tuple[str, int]:
    m = SEED_SUFFIX.search(run_dir.name)
    if not m:
        raise SystemExit(f"{run_dir.name} does not end in _seed<N>")
    return run_dir.name[: m.start()], int(m.group(1))


def read_eval(run_dir: Path, split: str, key: str) -> Dict[str, float]:
    path = run_dir / f"eval_{split}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found; evaluate that run first")
    out: Dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                out[row["condition"]] = float(row[key])
            except (TypeError, ValueError, KeyError):
                pass
    return out


def t_cdf_df2(t: float) -> float:
    """Exact CDF of Student's t with 2 degrees of freedom."""
    return 0.5 + t / (2.0 * math.sqrt(t * t + 2.0))


def paired_t(diffs: Sequence[float]) -> Tuple[float, float]:
    """Return (t, two-sided p). p is exact for n = 3 only; otherwise None-ish."""
    n = len(diffs)
    mean = statistics.fmean(diffs)
    if n < 2:
        return float("nan"), float("nan")
    sd = statistics.stdev(diffs)
    if sd == 0:
        return (float("inf") if mean != 0 else 0.0), (0.0 if mean != 0 else 1.0)
    t = mean / (sd / math.sqrt(n))
    if n == 3:
        p = 2.0 * (1.0 - t_cdf_df2(abs(t)))
    else:
        p = float("nan")
    return t, p


def exact_sign_permutation(diffs: Sequence[float]) -> Tuple[float, int]:
    """Exact two-sided p over all 2^n sign flips, and the number of assignments."""
    n = len(diffs)
    observed = abs(statistics.fmean(diffs))
    total = 0
    at_least = 0
    for signs in itertools.product((1, -1), repeat=n):
        total += 1
        flipped = [s * d for s, d in zip(signs, diffs)]
        if abs(statistics.fmean(flipped)) >= observed - 1e-15:
            at_least += 1
    return at_least / total, total


def bootstrap_ci(diffs: Sequence[float], draws: int = 20000,
                 alpha: float = 0.05, seed: int = 0) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(draws):
        means.append(statistics.fmean(rng.choice(diffs) for _ in range(n)))
    means.sort()
    lo = means[int(alpha / 2 * draws)]
    hi = means[min(draws - 1, int((1 - alpha / 2) * draws))]
    return lo, hi


def label(condition: str) -> str:
    spec = CODEC_CONDITIONS.get(condition)
    if spec is None or spec.split == "clean":
        return f"`{condition}`"
    return f"`{condition}` ({spec.split})"


def fmt_p(p: float) -> str:
    if p != p:
        return "n/a"
    return f"{p:.3f}"


def analyse(pairs: List[Tuple[str, List[float]]], caption: str) -> str:
    lines = [
        "| Comparison | Mean diff | SD | t | p (t-test) | p (exact perm.) | "
        "95% bootstrap CI | Same sign |",
        "|---|---|---|---|---|---|---|---|",
    ]
    n_perm = None
    for name, diffs in pairs:
        mean = statistics.fmean(diffs)
        sd = statistics.stdev(diffs) if len(diffs) > 1 else float("nan")
        t, p_t = paired_t(diffs)
        p_perm, n_perm = exact_sign_permutation(diffs)
        lo, hi = bootstrap_ci(diffs)
        same = sum(1 for d in diffs if (d > 0) == (mean > 0))
        lines.append(
            f"| {name} | {mean:+.4f} | {sd:.4f} | {t:+.2f} | {fmt_p(p_t)} | "
            f"{fmt_p(p_perm)} | [{lo:+.4f}, {hi:+.4f}] | {same} / {len(diffs)} |"
        )
    floor = 2.0 / n_perm if n_perm else float("nan")
    lines += [
        "",
        caption,
        "",
        f"**Read the p-values with this in mind.** The exact permutation test enumerates "
        f"all {n_perm} sign assignments of {len(pairs[0][1])} paired differences, so its "
        f"smallest attainable two-sided p-value is {floor:.2f}. No comparison at this "
        f"sample size can reach p < 0.05 by that test, whatever the effect size. The "
        f"t-test's p-value assumes normality that three points cannot establish, and the "
        f"bootstrap resamples three values, so its interval is built from at most three "
        f"distinct numbers. These are reported because the protocol asks for them, not "
        f"because they settle anything.",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--key", default=KEY)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "paired_tests.md")
    args = ap.parse_args()

    arms: Dict[str, Dict[int, Dict[str, float]]] = defaultdict(dict)
    for run_dir in args.runs:
        arm, seed = arm_and_seed(run_dir)
        arms[arm][seed] = read_eval(run_dir, args.split, args.key)

    names = sorted(arms)
    if len(names) != 2:
        raise SystemExit(f"expected exactly two arms, found: {names}")
    clean_arm = next((n for n in names if "h1" in n or "clean" in n), names[0])
    aug_arm = [n for n in names if n != clean_arm][0]
    seeds = sorted(set(arms[clean_arm]) & set(arms[aug_arm]))
    if len(seeds) < 2:
        raise SystemExit("need at least two shared seeds")

    blocks = [
        "# Paired significance analysis",
        "",
        "Generated by `scripts/paired_tests.py`. Do not edit by hand.",
        "",
        f"Metric: `{args.key}` (lower is better). Split: `{args.split}`. "
        f"Seeds: {', '.join(str(s) for s in seeds)}.",
        "",
        "## 1. H1 -- each compressed condition against clean, clean-trained model",
        "",
    ]

    h1_pairs = []
    for cond in PROTOCOL_CONDITIONS:
        if cond == "clean":
            continue
        if not all(cond in arms[clean_arm][s] and "clean" in arms[clean_arm][s]
                   for s in seeds):
            continue
        diffs = [arms[clean_arm][s][cond] - arms[clean_arm][s]["clean"] for s in seeds]
        h1_pairs.append((f"{label(cond)} vs `clean`", diffs))
    blocks.append(analyse(
        h1_pairs,
        "Paired within each seed. A positive difference means the compressed condition "
        "is worse than clean, which is what H1 predicts."))

    blocks += ["", "## 2. H2 -- codec augmentation against clean training, per condition", ""]
    h2_pairs = []
    for cond in PROTOCOL_CONDITIONS:
        if not all(cond in arms[clean_arm][s] and cond in arms[aug_arm][s] for s in seeds):
            continue
        diffs = [arms[aug_arm][s][cond] - arms[clean_arm][s][cond] for s in seeds]
        h2_pairs.append((label(cond), diffs))
    blocks.append(analyse(
        h2_pairs,
        "Paired within each seed: seed *k* of both arms shares a data split, a subsample "
        "and an initialisation stream. A negative difference means augmentation helped."))

    blocks += [
        "",
        "## 3. What is missing from this analysis",
        "",
        "A bootstrap over **test utterances** would be far more informative than a "
        "bootstrap over three seeds, because the test set has 250 utterances and 263 "
        "edited regions rather than 3 observations. It is not computed here because the "
        "run directories store per-condition aggregates only, not per-utterance scores. "
        "Producing it requires re-scoring the saved checkpoints with per-file output "
        "retained; the checkpoints (`best.pt` in each run directory) and the frozen "
        "thresholds are present, so nothing has been lost -- the step simply has not been "
        "run.",
        "",
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(blocks), encoding="utf-8")
    print("\n".join(blocks))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
