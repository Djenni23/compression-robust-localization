"""Precompute compressed copies of a dataset, once, with an auditable alignment report.

Compressing on the fly costs two ffmpeg processes per training item, which dominates
everything else in a codec-augmented run. This script does it once per (condition, file)
and writes:

    <out>/<condition>/<subset>/<filename>.wav

The ``<subset>`` level matters: E1 and E2 are built from the same VCTK utterances and
share filenames, so a flat layout would have one subset overwrite the other and half the
dataset would carry the wrong labels. ``src/data.py`` reads this exact layout through
``precomputed_root``.

It also writes a per-file CSV recording the delay removed and the correlation after
realignment. That report is not a by-product: the lag distribution per codec on **real**
data is a number the paper has to state, and a file with a low correlation peak is one
whose alignment should be inspected rather than trusted.

Three properties this script is built around
--------------------------------------------
**Resumable, and suspicious of its own earlier output.** A run over several gigabytes
gets interrupted. On resume, an existing output is re-used only if its header says it has
exactly the same number of samples as the source at 16 kHz. A truncated file left behind
by a kill signal is therefore redone instead of being trusted, which is the failure that
would otherwise corrupt a fraction of the dataset invisibly.

**Parallel, because ffmpeg is the bottleneck.** Each task is one (condition, file) pair
and is independent, so workers scale almost linearly.

**It refuses to start blind.** The disk estimate and the free space are printed first, and
``--dry-run`` shows the whole plan without writing anything.

Examples
--------
    python scripts/make_compressed_set.py --config configs/h2_codec_augmented.yaml --dry-run
    python scripts/make_compressed_set.py --config configs/h2_codec_augmented.yaml \\
        --out data/compressed --workers 8
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.codecs import (  # noqa: E402
    CODEC_CONDITIONS,
    PROTOCOL_CONDITIONS,
    TARGET_SR,
    apply_condition,
    check_conditions,
    ffmpeg_version,
)

REPORT_FIELDS = [
    "condition", "subset", "filename", "n_samples", "lag_samples", "lag_ms",
    "corr_peak", "raw_decoded_samples", "status", "error",
]

LOW_CORRELATION = 0.5
"""Below this, a file's alignment is reported as needing inspection rather than used."""


# ---------------------------------------------------------------------------
# one task, at module level so it can be sent to a worker process
# ---------------------------------------------------------------------------

def _process_one(task: Tuple[str, str, str, str, int]) -> Dict[str, object]:
    """Compress one file under one condition. Never raises; failures come back as rows."""
    condition, subset, src, dst, n_samples = task
    row: Dict[str, object] = {
        "condition": condition, "subset": subset,
        "filename": Path(src).name, "n_samples": n_samples,
        "status": "failed", "error": "",
        "lag_samples": "", "lag_ms": "", "corr_peak": "", "raw_decoded_samples": "",
    }
    try:
        report = apply_condition(src, dst, condition)
        row.update({
            "lag_samples": report["lag_samples"],
            "lag_ms": report["lag_ms"],
            "corr_peak": report["corr_peak"],
            "raw_decoded_samples": report["raw_decoded_samples"],
            "status": "written",
        })
        written = sf.info(str(dst))
        if written.frames != n_samples:
            row["status"] = "failed"
            row["error"] = (f"wrote {written.frames} samples, source has {n_samples}; "
                            "frame labels would be misaligned")
    except Exception as exc:  # noqa: BLE001 - a failed file must not stop the job
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------

def _existing_ancestor(path: Path) -> Path:
    """Nearest existing directory at or above ``path``, for a free-space query.

    The output root usually does not exist yet, and neither may its parent, so asking
    the filesystem about it directly would fail before the disk check could warn us.
    """
    candidate = path.resolve()
    while not candidate.exists():
        if candidate.parent == candidate:
            return candidate
        candidate = candidate.parent
    return candidate


def output_is_valid(dst: Path, n_samples: int) -> bool:
    """Whether an existing output can be trusted on resume.

    Existence is not enough. An interrupted run leaves truncated wav files behind, and a
    truncated file silently shifts every label after the cut. Reading the header costs
    almost nothing and makes resuming safe.
    """
    try:
        info = sf.info(str(dst))
    except Exception:  # noqa: BLE001 - unreadable means redo
        return False
    return info.frames == n_samples and info.samplerate == TARGET_SR


def build_tasks(
    sources: Sequence[Tuple[str, Path, int]],
    conditions: Sequence[str],
    out_root: Path,
    overwrite: bool,
) -> Tuple[List[Tuple[str, str, str, str, int]], int]:
    """Return the tasks still to do, and how many were already valid."""
    tasks: List[Tuple[str, str, str, str, int]] = []
    already = 0
    for condition in conditions:
        for subset, src, n_samples in sources:
            dst = out_root / condition / subset / src.name
            if not overwrite and output_is_valid(dst, n_samples):
                already += 1
                continue
            tasks.append((condition, subset, str(src), str(dst), n_samples))
    return tasks, already


def load_sources_from_config(config_path: Path, limit: Optional[int]
                             ) -> Tuple[List[Tuple[str, Path, int]], Optional[str]]:
    """Read the dataset definition from a training config, so both agree by construction.

    Going through the training config rather than through a directory walk is deliberate:
    the set of files compressed here must be exactly the set the training run will read.
    A separate ``--wav-dir`` path exists for ad hoc use, and it skips the CSV entirely.
    """
    from src.data import load_metadata
    from src.train import load_config

    config = load_config(config_path)
    utterances, report = load_metadata(
        config.data.csv, config.data.dataset_root, subsets=config.data.subsets
    )
    print(f"  {report['matched']} files matched across {report['subsets']}, "
          f"{report['missing_audio']} rows without audio, "
          f"{report['unparsable_rows']} unparsable")
    sources = [(u.subset, u.path, u.n_samples) for u in utterances]
    if limit is not None:
        sources = sources[:limit]
    return sources, config.data.precomputed_root


def load_sources_from_dir(wav_dir: Path, subset: str, limit: Optional[int]
                          ) -> List[Tuple[str, Path, int]]:
    sources: List[Tuple[str, Path, int]] = []
    for path in sorted(wav_dir.rglob("*.wav")):
        try:
            info = sf.info(str(path))
        except Exception as exc:  # noqa: BLE001
            print(f"  skipping unreadable {path.name}: {exc}")
            continue
        if info.samplerate != TARGET_SR:
            raise SystemExit(
                f"{path} is at {info.samplerate} Hz, not {TARGET_SR}. One 20 ms frame is "
                "320 samples only at 16 kHz; convert explicitly first."
            )
        sources.append((subset, path, int(info.frames)))
    if limit is not None:
        sources = sources[:limit]
    return sources


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def read_existing_report(path: Path) -> Dict[Tuple[str, str, str], Dict[str, object]]:
    """Load rows from an earlier run so a resumed job still ends with a complete report."""
    if not path.exists():
        return {}
    rows: Dict[Tuple[str, str, str], Dict[str, object]] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row.get("condition", ""), row.get("subset", ""),
                   row.get("filename", ""))
            rows[key] = row
    return rows


def write_report(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarise(rows: Sequence[Dict[str, object]], conditions: Sequence[str]) -> str:
    """The lag table for the paper, measured on real data this time."""
    lines = []
    header = (f"{'condition':<12} {'files':>7} {'failed':>7} {'lag samples':>13} "
              f"{'lag ms':>8} {'corr mean':>10} {'corr min':>9} {'low corr':>9}")
    lines.append(header)
    lines.append("-" * len(header))
    for condition in conditions:
        subset_rows = [r for r in rows if r.get("condition") == condition]
        if not subset_rows:
            continue
        ok = [r for r in subset_rows if r.get("status") == "written"]
        failed = [r for r in subset_rows if r.get("status") == "failed"]
        if not ok:
            lines.append(f"{condition:<12} {0:>7} {len(failed):>7}"
                         f"{'  all failed':>50}")
            continue
        lags = sorted({int(float(r["lag_samples"])) for r in ok})
        corr = np.array([float(r["corr_peak"]) for r in ok])
        spread = str(lags[0]) if len(lags) == 1 else f"{lags[0]}..{lags[-1]}"
        lines.append(
            f"{condition:<12} {len(ok):>7} {len(failed):>7} {spread:>13} "
            f"{np.mean([float(r['lag_ms']) for r in ok]):>8.2f} "
            f"{corr.mean():>10.3f} {corr.min():>9.3f} "
            f"{int((corr < LOW_CORRELATION).sum()):>9}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path,
                        help="training config, so this and training read the same files")
    source.add_argument("--wav-dir", type=Path, help="ad hoc: a directory of 16 kHz wavs")
    parser.add_argument("--subset", default="E1",
                        help="subset label for --wav-dir (ignored with --config)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output root (default: the config precomputed_root, "
                             "else data/compressed)")
    parser.add_argument("--conditions", nargs="*", default=None,
                        help="default: every protocol condition except clean")
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) // 2))
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N source files, for a trial run")
    parser.add_argument("--overwrite", action="store_true",
                        help="redo files that already exist and look valid")
    parser.add_argument("--report", type=Path,
                        default=ROOT / "results" / "compressed_set_report.csv")
    parser.add_argument("--dry-run", action="store_true",
                        help="show the plan and the disk estimate, write nothing")
    args = parser.parse_args()

    print(ffmpeg_version())

    # ---- conditions -------------------------------------------------
    if args.conditions:
        conditions = list(args.conditions)
    else:
        # 'clean' is excluded on purpose: it is a byte copy of the source, and
        # src/data.py reads the source directly for it. Copying it would double the
        # disk cost for nothing.
        conditions = [c for c in PROTOCOL_CONDITIONS if c != "clean"]
    unknown = [c for c in conditions if c not in CODEC_CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown conditions: {unknown}")
    status = check_conditions(conditions)
    missing = [c for c, ok in status.items() if not ok]
    if missing:
        raise SystemExit(
            f"ffmpeg on this machine cannot produce {missing}. Document the "
            "substitution in environment.md before continuing."
        )
    print(f"conditions: {' '.join(conditions)}")

    # ---- sources ----------------------------------------------------
    print("\nreading the dataset definition")
    config_out: Optional[str] = None
    if args.config is not None:
        sources, config_out = load_sources_from_config(args.config, args.limit)
    else:
        sources = load_sources_from_dir(args.wav_dir, args.subset, args.limit)
    if not sources:
        raise SystemExit("no source files found")

    out_root = args.out or (Path(config_out) if config_out else ROOT / "data" / "compressed")
    out_root = Path(out_root)
    print(f"{len(sources)} source files -> {out_root}")

    # ---- disk -------------------------------------------------------
    source_bytes = sum(n * 2 for _, _, n in sources)  # 16-bit mono output
    needed = source_bytes * len(conditions)
    free = shutil.disk_usage(_existing_ancestor(out_root)).free
    print(f"estimated output: {needed / 1e9:.2f} GB "
          f"({len(conditions)} conditions x {source_bytes / 1e9:.2f} GB)")
    print(f"free on that drive: {free / 1e9:.2f} GB")
    if needed > free:
        raise SystemExit("not enough free space; pass fewer --conditions or use --out")

    # ---- plan -------------------------------------------------------
    tasks, already = build_tasks(sources, conditions, out_root, args.overwrite)
    print(f"\n{len(tasks)} to do, {already} already present and valid")
    if args.dry_run:
        for task in tasks[:5]:
            print(f"  would write {task[3]}")
        if len(tasks) > 5:
            print(f"  ... and {len(tasks) - 5} more")
        print("\ndry run, nothing written")
        return
    if not tasks:
        print("nothing to do")
        return

    for condition in conditions:
        for subset in sorted({s for s, _, _ in sources}):
            (out_root / condition / subset).mkdir(parents=True, exist_ok=True)

    # ---- run --------------------------------------------------------
    known = read_existing_report(args.report)
    started = time.time()
    done = 0
    workers = max(1, args.workers)
    print(f"running with {workers} worker(s)\n")

    def record(row: Dict[str, object]) -> None:
        known[(str(row["condition"]), str(row["subset"]), str(row["filename"]))] = row

    if workers == 1:
        for task in tasks:
            record(_process_one(task))
            done += 1
            if done % 200 == 0:
                write_report(args.report, known.values())
                print(f"  {done}/{len(tasks)} ({time.time() - started:.0f}s)")
    else:
        with mp.Pool(workers) as pool:
            for row in pool.imap_unordered(_process_one, tasks, chunksize=8):
                record(row)
                done += 1
                if done % 200 == 0:
                    # Flushed periodically so a kill does not lose the whole report.
                    write_report(args.report, known.values())
                    rate = done / max(1e-9, time.time() - started)
                    remaining = (len(tasks) - done) / max(1e-9, rate)
                    print(f"  {done}/{len(tasks)}  {rate:.1f} files/s  "
                          f"about {remaining / 60:.0f} min left")

    write_report(args.report, known.values())
    rows = list(known.values())

    # ---- summary ----------------------------------------------------
    failed = [r for r in rows if r.get("status") == "failed"]
    print(f"\nfinished in {(time.time() - started) / 60:.1f} min")
    print()
    print("ALIGNMENT ON REAL DATA")
    print(summarise(rows, conditions))
    print()
    print("  lag samples  the delay removed. One value per condition means a")
    print("               deterministic encoder delay, which is what we expect.")
    print(f"  low corr     files whose correlation after realignment is below "
          f"{LOW_CORRELATION};")
    print("               inspect these rather than training on them.")

    low = sorted(
        (r for r in rows if r.get("status") == "written"
         and float(r["corr_peak"]) < LOW_CORRELATION),
        key=lambda r: float(r["corr_peak"]),
    )
    if low:
        print(f"\n{len(low)} file(s) with low correlation, worst first:")
        for row in low[:10]:
            print(f"  {row['corr_peak']:>8} {row['condition']:<12} "
                  f"{row['subset']}/{row['filename']}")

    if failed:
        print(f"\n{len(failed)} FAILED:")
        for row in failed[:10]:
            print(f"  {row['condition']:<12} {row['subset']}/{row['filename']}: "
                  f"{row['error']}")
        print("\nRe-run the same command to retry only the failures.")

    print(f"\nreport: {args.report}")
    print(f"audio : {out_root}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
