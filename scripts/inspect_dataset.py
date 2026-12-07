"""Discover the structure of a dataset instead of assuming it.

Before writing any data loader, we need to know, from the files themselves:

* what the directory tree looks like and how many audio files it holds;
* which metadata files exist, what their columns are called, and what they contain;
* where the edit timestamps or frame labels actually live, and in what unit
  (seconds? milliseconds? 20 ms frame indices? a string of per-frame labels?);
* the sample rate, channel count and duration of the audio;
* whether speaker identity can be recovered from the filenames, which the protocol
  needs in order to split train/dev/test with no speaker overlap.

Nothing here is specific to PartialEdit. The script prints what it finds and flags what
it could not interpret, so that the loader is written against the real format.

The whole report is also written to ``results/dataset_inspection.txt`` so that the
format we relied on is part of the reproducibility package.

Examples
--------
    python scripts/inspect_dataset.py --root data/PartialEdit
    python scripts/inspect_dataset.py --root data/PartialSpoof --out results/ps.txt
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, TextIO

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".amr"}
METADATA_EXTENSIONS = {".csv", ".tsv", ".txt", ".json", ".lab", ".lst", ".scp", ".md"}

# Column or field names that are likely to carry the information we need.
INTERESTING_FIELD = re.compile(
    r"start|end|onset|offset|time|dur|label|seg|frame|edit|spoof|bona|fake|"
    r"speaker|spk|utt|file|path|id|subset|split|system|method|gener",
    re.IGNORECASE,
)
# VCTK speaker ids look like p225, p226, ... ; PartialEdit is built from VCTK.
VCTK_SPEAKER = re.compile(r"\b(p\d{3})\b|^(p\d{3})_", re.IGNORECASE)

MAX_TREE_ENTRIES = 12
MAX_PREVIEW_ROWS = 5
MAX_UNIQUE_TO_LIST = 12


class Tee:
    """Write to stdout and to a file at the same time."""

    def __init__(self, handle: TextIO) -> None:
        self.handle = handle

    def __call__(self, text: str = "") -> None:
        print(text)
        self.handle.write(text + "\n")


# ---------------------------------------------------------------------------
# directory tree
# ---------------------------------------------------------------------------

def describe_tree(root: Path, out: Tee, max_depth: int = 3) -> List[Path]:
    """Print the directory tree down to ``max_depth`` and return all files found."""
    out("=" * 78)
    out(f"DIRECTORY TREE  (depth {max_depth})  {root}")
    out("=" * 78)

    all_files: List[Path] = []

    def walk(directory: Path, depth: int, prefix: str) -> None:
        try:
            entries = sorted(directory.iterdir(), key=lambda p: (p.is_file(), p.name))
        except PermissionError:
            out(f"{prefix}[permission denied]")
            return

        dirs = [e for e in entries if e.is_dir()]
        files = [e for e in entries if e.is_file()]
        all_files.extend(files)

        shown = files[:MAX_TREE_ENTRIES]
        for f in shown:
            out(f"{prefix}{f.name}  ({f.stat().st_size:,} bytes)")
        if len(files) > len(shown):
            out(f"{prefix}... and {len(files) - len(shown)} more files")

        for d in dirs:
            out(f"{prefix}{d.name}/")
            if depth < max_depth:
                walk(d, depth + 1, prefix + "    ")
            else:
                # Still count files deeper down, without printing them.
                deeper = [p for p in d.rglob("*") if p.is_file()]
                all_files.extend(deeper)
                out(f"{prefix}    [{len(deeper)} files below, not shown]")

    walk(root, 1, "  ")
    return all_files


def summarise_extensions(files: Iterable[Path], out: Tee) -> None:
    counter = Counter(p.suffix.lower() for p in files)
    out()
    out("-" * 78)
    out("FILE TYPES")
    out("-" * 78)
    for ext, count in counter.most_common():
        label = ext or "(no extension)"
        tag = ""
        if ext in AUDIO_EXTENSIONS:
            tag = "  <- audio"
        elif ext in METADATA_EXTENSIONS:
            tag = "  <- possible metadata"
        out(f"  {label:<16} {count:>8,}{tag}")


# ---------------------------------------------------------------------------
# metadata files
# ---------------------------------------------------------------------------

def describe_table(path: Path, out: Tee) -> None:
    """Print the columns, dtypes, a preview and the value ranges of a table file."""
    import pandas as pd

    out()
    out("-" * 78)
    out(f"TABLE  {path}")
    out("-" * 78)

    # Let pandas sniff the separator rather than assuming a comma.
    try:
        df = pd.read_csv(path, sep=None, engine="python")
    except Exception as exc:  # noqa: BLE001 - we want to report, not crash
        out(f"  could not parse as a table: {type(exc).__name__}: {exc}")
        out("  first 3 raw lines:")
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for i, line in enumerate(fh):
                    if i >= 3:
                        break
                    out(f"    {line.rstrip()}")
        except OSError as read_exc:
            out(f"    could not read: {read_exc}")
        return

    out(f"  rows: {len(df):,}   columns: {len(df.columns)}")
    if df.columns.str.match(r"^(Unnamed|\d)").any():
        out("  NOTE: some column names look auto-generated, so this file may have no"
            " header row. Check the raw lines above before trusting these names.")
    out()
    out(f"  {'column':<28} {'dtype':<10} {'n unique':>9} {'nulls':>7}  values")
    for col in df.columns:
        series = df[col]
        n_unique = int(series.nunique(dropna=True))
        nulls = int(series.isna().sum())
        if n_unique <= MAX_UNIQUE_TO_LIST:
            values = ", ".join(str(v) for v in sorted(map(str, series.dropna().unique())))
        elif series.dtype.kind in "iuf":
            values = f"min={series.min()}  max={series.max()}  mean={series.mean():.4g}"
        else:
            sample = list(series.dropna().astype(str).head(2))
            values = " | ".join(s[:40] for s in sample) + "  ..."
        flag = " *" if INTERESTING_FIELD.search(str(col)) else "  "
        out(f" {flag}{str(col):<28} {str(series.dtype):<10} {n_unique:>9,} "
            f"{nulls:>7,}  {values}")

    out()
    out(f"  first {MAX_PREVIEW_ROWS} rows:")
    with_pandas_width(out, df.head(MAX_PREVIEW_ROWS))

    out()
    out("  columns marked * have a name suggesting timestamps, labels, speaker or file"
        " identity. Confirm their unit (seconds, milliseconds, or frame index) before")
    out("  writing the loader: a wrong unit silently shifts every label.")


def with_pandas_width(out: Tee, df) -> None:
    import pandas as pd

    with pd.option_context("display.max_columns", None, "display.width", 200,
                           "display.max_colwidth", 40):
        for line in df.to_string().splitlines():
            out(f"    {line}")


def describe_text_file(path: Path, out: Tee, n_lines: int = 5) -> None:
    out()
    out("-" * 78)
    out(f"TEXT  {path}  ({path.stat().st_size:,} bytes)")
    out("-" * 78)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            lines = [next(fh, None) for _ in range(n_lines)]
    except OSError as exc:
        out(f"  could not read: {exc}")
        return
    for line in lines:
        if line is None:
            break
        out(f"    {line.rstrip()[:160]}")


# ---------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------

def describe_audio(files: List[Path], root: Path, out: Tee, n_sample: int = 8) -> None:
    import soundfile as sf

    audio = [p for p in files if p.suffix.lower() in AUDIO_EXTENSIONS]
    out()
    out("-" * 78)
    out(f"AUDIO  ({len(audio):,} files found, inspecting {min(n_sample, len(audio))})")
    out("-" * 78)
    if not audio:
        out("  no audio files found")
        return

    # Spread the sample over the list so we do not only look at one folder.
    step = max(1, len(audio) // n_sample)
    sampled = audio[::step][:n_sample]

    rates: Counter = Counter()
    channels: Counter = Counter()
    subtypes: Counter = Counter()
    out(f"  {'file (relative to root)':<48} {'sr':>7} {'ch':>3} {'frames':>10} {'sec':>7}  subtype")
    for path in sampled:
        try:
            rel = str(path.relative_to(root))
        except ValueError:
            rel = path.name
        try:
            info = sf.info(str(path))
        except Exception as exc:  # noqa: BLE001
            out(f"  {rel[:48]:<48} could not read: {type(exc).__name__}: {exc}")
            continue
        rates[info.samplerate] += 1
        channels[info.channels] += 1
        subtypes[info.subtype] += 1
        out(f"  {rel[-48:]:<48} {info.samplerate:>7} {info.channels:>3} "
            f"{info.frames:>10,} {info.duration:>7.2f}  {info.subtype}")

    out()
    out(f"  sample rates seen: {dict(rates)}")
    out(f"  channel counts   : {dict(channels)}")
    out(f"  encodings        : {dict(subtypes)}")
    if len(rates) > 1:
        out("  WARNING: more than one sample rate. The codec pipeline requires 16 kHz"
            " mono; convert explicitly with src.codecs.to_mono_16k and record it.")
    elif rates and 16_000 not in rates:
        out(f"  WARNING: audio is not at 16 kHz. One 20 ms frame is"
            f" {list(rates)[0] * 0.02:.0f} samples here, not 320. Convert to 16 kHz"
            " before using the codec pipeline.")


# ---------------------------------------------------------------------------
# speakers
# ---------------------------------------------------------------------------

def describe_speakers(files: List[Path], out: Tee) -> None:
    """Try to recover speaker identities from filenames.

    The protocol requires train/dev/test splits with **no speaker overlap**. If speaker
    identity cannot be recovered here, it must come from a metadata column, and that has
    to be settled before any split is frozen.
    """
    audio = [p for p in files if p.suffix.lower() in AUDIO_EXTENSIONS]
    out()
    out("-" * 78)
    out("SPEAKERS (guessed from filenames)")
    out("-" * 78)
    if not audio:
        out("  no audio files to inspect")
        return

    speakers: Counter = Counter()
    unmatched = 0
    for path in audio:
        match = VCTK_SPEAKER.search(path.stem)
        if match:
            speakers[(match.group(1) or match.group(2)).lower()] += 1
        else:
            unmatched += 1

    if not speakers:
        out("  no VCTK-style speaker id (pNNN) found in any filename.")
        out("  ACTION: find the speaker column in the metadata table above; the")
        out("  speaker-disjoint split cannot be built without it.")
        return

    out(f"  {len(speakers)} speaker ids matched, {unmatched:,} filenames unmatched")
    out(f"  files per speaker: min={min(speakers.values())}"
        f"  max={max(speakers.values())}"
        f"  mean={sum(speakers.values()) / len(speakers):.1f}")
    listed = ", ".join(sorted(speakers)[:20])
    out(f"  ids: {listed}{' ...' if len(speakers) > 20 else ''}")
    if unmatched:
        out("  NOTE: some filenames carry no speaker id. Check whether they belong to a"
            " different subset before assuming the split is complete.")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="dataset root directory to inspect")
    parser.add_argument("--out", type=Path, default=None,
                        help="report path (default results/dataset_inspection.txt)")
    parser.add_argument("--depth", type=int, default=3, help="tree depth to print")
    parser.add_argument("--max-tables", type=int, default=6,
                        help="how many metadata tables to describe in detail")
    args = parser.parse_args()

    root = args.root.expanduser()
    if not root.exists():
        raise SystemExit(
            f"{root} does not exist.\n"
            "Download the dataset first; see data/README.md for the links."
        )

    out_path = args.out or Path(__file__).resolve().parents[1] / "results" / "dataset_inspection.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as handle:
        out = Tee(handle)
        out(f"dataset inspection report for: {root.resolve()}")
        out(f"generated by scripts/inspect_dataset.py")
        out()

        files = describe_tree(root, out, max_depth=args.depth)
        summarise_extensions(files, out)

        tables = [p for p in files if p.suffix.lower() in {".csv", ".tsv"}]
        tables.sort(key=lambda p: p.stat().st_size, reverse=True)
        for path in tables[: args.max_tables]:
            describe_table(path, out)
        if len(tables) > args.max_tables:
            out()
            out(f"  ({len(tables) - args.max_tables} more table files not described;"
                f" raise --max-tables to see them)")

        others = [p for p in files
                  if p.suffix.lower() in {".txt", ".lab", ".lst", ".scp", ".md", ".json"}]
        others.sort(key=lambda p: p.stat().st_size, reverse=True)
        for path in others[:5]:
            describe_text_file(path, out)

        describe_audio(files, root, out)
        describe_speakers(files, out)

        out()
        out("=" * 78)
        out("WHAT TO SETTLE BEFORE WRITING THE LOADER")
        out("=" * 78)
        out("  1. Which file holds the edit boundaries, and in which unit")
        out("     (seconds, milliseconds, or 20 ms frame index)?")
        out("  2. Are labels given per frame, or as segment start/end pairs?")
        out("  3. Is label 1 'manipulated' or 'genuine'? Check against one audio file")
        out("     by listening to the marked region before trusting the convention.")
        out("  4. Where is the bona fide (unedited) audio, and is it the same length")
        out("     as the edited version?")
        out("  5. Which field gives the speaker, for the speaker-disjoint split?")
        out("  6. Which field gives the subset (E1 / E2) and the editing system?")
        out()
        out(f"report written to {out_path}")

    print(f"\nreport written to {out_path}")


if __name__ == "__main__":
    main()
