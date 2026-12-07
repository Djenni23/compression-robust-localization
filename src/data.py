"""Loading PartialEdit: metadata, 20 ms frame labels, speaker-disjoint splits, batches.

Written against the format documented on the Zenodo record, which has **not yet been
checked against the real files**. Every assumption below is therefore enforced at load
time and fails with an explicit message naming what it found, rather than quietly
producing wrong labels. Run ``scripts/inspect_dataset.py`` on the extracted dataset
first; if it disagrees with anything here, change this module and say so in the report.

What the release gives us, and what it does not
-----------------------------------------------
``PartialEdit_E1E2.csv`` holds the edited regions **in seconds**. Its real format,
read from the released file rather than from any description:

* **no header row**; the first line is already data;
* the first field is a path **relative to the dataset root**, e.g.
  ``E1/p237/p237_321_edited_partial_16k.wav``, so the subset is part of it;
* the **last** field is the total duration;
* everything between is start/end pairs, one per edited region.

So the 20 ms frame labels this project trains on are **derived here**, not distributed.
Three consequences drive the design of this module:

* **A file can hold up to three edited regions.** The released file has 84,387 rows with
  one, 615 with two and 5 with three, although the documentation mentions only two.
  Nothing may assume a fixed number of segments per file.
* **A 20 ms frame can be partly edited**, because the boundaries are real-valued seconds
  that do not land on the frame grid. That needs an explicit convention, see
  :func:`regions_to_frame_labels`.
* **The release defines its own speaker splits** (20 train, 20 dev, 70 eval, verified
  disjoint). Use them through :func:`load_speaker_splits`, because results are only
  comparable with the published ones if the split is the published one.

Three decisions recorded here rather than left implicit
-------------------------------------------------------
1. **Frame labelling convention** (``label_mode``). ``"overlap"`` marks a frame as edited
   if the region touches it at all; ``"center"`` marks it if the frame's midpoint falls
   inside the region. They differ by at most one frame per boundary. ``"overlap"`` makes
   segments up to one frame wider at each end, so boundary errors acquire a small outward
   bias; ``"center"`` is unbiased in expectation but labels a frame genuine when it is
   up to half edited. Either is defensible; the choice must be fixed before the final
   runs and stated in the paper, because it moves the boundary-error numbers. It is
   identical across codec conditions, so it cannot create a clean/compressed gap.

2. **Fixed-length crops, never padding.** ``scripts/check_model.py`` measured that
   padding a batch changes wavlm-base-plus features by 0.10 relative at a padding ratio
   of only 1.25x, because its convolutional front end normalises over time. Codecs change
   file lengths, so uncontrolled padding could by itself manufacture a clean-versus-
   compressed difference. Training therefore uses equal-length crops, and files shorter
   than one crop are **dropped and counted**, not zero-padded.

3. **``pos_weight`` comes from the crops, not from the files.** The crop distribution is
   not the file distribution, and the difference does not even go in an obvious
   direction. Measured on the test fixture: every file contains an edited region, yet
   **57% of 30-frame crops contain none at all**, while the positive rate *among* crops
   comes out *higher* than the file-level rate (19.8% against 15.9%), because a region
   that does land inside a short crop fills much of it. So the only safe move is to
   measure the crops the model will actually see. :func:`estimate_positive_rate` does
   that, and also reports the fraction of entirely negative crops, which is the number
   that explains a model collapsing to "genuine everywhere".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

from src.codecs import (
    CODEC_CONDITIONS,
    TARGET_SR,
    apply_condition_to_array,
    read_mono,
    sample_condition,
)
from src.models import (
    SAMPLES_PER_LABEL_FRAME,
    align_encoder_to_labels,
    conv_output_length,
    pad_samples_for_frames,
)

FRAME_S = SAMPLES_PER_LABEL_FRAME / TARGET_SR  # 0.02 s

SPEAKER_PATTERN = re.compile(r"[a-z]{1,2}\d{1,4}", re.IGNORECASE)
"""Shape of a VCTK speaker id: one or two letters then digits.

Deliberately wider than ``pNNN``. The corpus contains ``s5`` as well, and a pattern that
only matched ``pNNN`` rejected every one of that speaker's files."""

LABEL_MODES = ("overlap", "center")


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------

@dataclass
class Utterance:
    """One audio file and the edited regions it contains."""

    filename: str
    path: Path
    speaker: str
    subset: str
    n_samples: int
    regions: List[Tuple[float, float]] = field(default_factory=list)
    csv_duration_s: Optional[float] = None

    @property
    def duration_s(self) -> float:
        return self.n_samples / TARGET_SR

    @property
    def n_label_frames(self) -> int:
        """Frames usable on both sides: the encoder emits fewer than the label grid."""
        return align_encoder_to_labels(self.n_samples)["n_usable"]


AUDIO_SUFFIX = ".wav"


def looks_like_header(line: str) -> bool:
    """Whether a CSV line is a header rather than data.

    The released file has **no header row**: its first line is already an annotation.
    A future version might add one, so this checks rather than assumes, by asking
    whether the first field names a wav file.
    """
    first = line.split(",")[0].strip().strip('"').lower()
    return not first.endswith(AUDIO_SUFFIX)


def parse_annotation_line(line: str) -> Tuple[str, List[Tuple[float, float]], float]:
    """Parse one row of ``PartialEdit_E1E2.csv`` into path, regions and duration.

    The real format, determined from the released file rather than from a description:

    * **no header row**;
    * the first field is a **path relative to the dataset root**, such as
      ``E1/p237/p237_321_edited_partial_16k.wav``, so the subset is part of it;
    * the **last** field is the total duration in seconds;
    * everything between is start/end pairs, in seconds, one pair per edited region.

    Row widths in the released file: 84,387 rows with one region, 615 with two, and
    **5 with three**. The documentation mentions at most two, so this parses any number
    of pairs rather than hardcoding the widths that happen to exist today.

    The position of the duration matters and is easy to get wrong. The Zenodo page for
    version 1.0 described the columns as ``filename, start, end, total duration`` with
    the second region appended *after* the duration, which puts the duration fourth.
    Checked against all 85,007 rows of the released file, **no region boundary ever
    exceeds the last field**, while reading the fourth field as the duration contradicts
    the data on every two-region row. The duration is last.
    """
    fields = [f.strip() for f in line.split(",")]
    if len(fields) < 4:
        raise ValueError(f"expected at least 4 fields, got {len(fields)}: {line!r}")
    rel_path = fields[0].strip('"')
    try:
        numbers = [float(x) for x in fields[1:]]
    except ValueError as exc:
        raise ValueError(f"non-numeric annotation in {line!r}") from exc

    duration = numbers[-1]
    bounds = numbers[:-1]
    if len(bounds) % 2 != 0:
        raise ValueError(
            f"{rel_path}: {len(bounds)} boundary values, which is not a whole number "
            "of start/end pairs"
        )
    regions = [(bounds[i], bounds[i + 1]) for i in range(0, len(bounds), 2)]
    return rel_path, regions, duration


def speaker_of(path: str | Path) -> str:
    """Extract the speaker id, which the speaker-disjoint split needs.

    Most VCTK speakers are named ``pNNN``, but not all: the corpus also contains ``s5``,
    and the release notes mention it alongside ``p225`` and ``p315`` as speakers that sit
    outside the ASVspoof partition. A pattern that only accepted ``pNNN`` refused those
    files outright, which is how this was found; guessing instead would have assigned
    them someone else's identity and quietly broken the speaker-disjoint guarantee.

    Two sources are tried, in order of reliability:

    1. **The parent directory**, because the release stores one folder per speaker
       (``E1/s5/s5_158_edited_partial_16k.wav``). This is authoritative.
    2. **The first underscore-separated token of the filename**, for flat layouts.

    Either way the result must look like a speaker id, one or two letters followed by
    digits, or we raise rather than invent one.
    """
    path = Path(path)
    candidates = []
    if len(path.parts) > 1:
        candidates.append(path.parts[-2])
    candidates.append(path.name.split("_")[0])

    for candidate in candidates:
        if SPEAKER_PATTERN.fullmatch(candidate.strip()):
            return candidate.strip().lower()

    raise ValueError(
        f"no speaker id in {str(path)!r}. Expected a folder or filename prefix like "
        "'p225' or 's5'. The speaker-disjoint split cannot be built without one."
    )


def load_metadata(
    csv_path: str | Path,
    dataset_root: str | Path,
    subsets: Optional[Sequence[str]] = None,
    expected_sr: int = TARGET_SR,
    verify_audio: bool = True,
) -> Tuple[List[Utterance], Dict[str, object]]:
    """Read ``PartialEdit_E1E2.csv`` and pair every row with its audio file.

    ``dataset_root`` is the directory the CSV paths are relative to, i.e. the one
    containing ``E1/`` and ``E2/``. Because the CSV carries the subset inside the path,
    E1 and E2 can be loaded together without the filename collisions a flat index would
    produce; ``subsets`` restricts the load to, say, ``["E1"]``.

    ``verify_audio`` reads each wav header (not its samples) for the true length and
    sample rate. It is on by default: the sample rate is not stated anywhere in the
    release, and one 20 ms frame is 320 samples only at 16 kHz.

    Returns ``(utterances, report)``. The report is meant to be printed and saved: a
    silent partial match is exactly how a dataset gets half loaded without anyone
    noticing.
    """
    csv_path, dataset_root = Path(csv_path), Path(dataset_root)
    lines = [l for l in csv_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        raise ValueError(f"{csv_path} is empty")

    had_header = looks_like_header(lines[0])
    if had_header:
        lines = lines[1:]

    wanted = set(subsets) if subsets else None
    utterances: List[Utterance] = []
    missing_audio: List[str] = []
    bad_rows: List[str] = []
    duration_mismatch: List[Tuple[str, float, float]] = []
    wrong_sr: List[Tuple[str, int]] = []
    region_counts: Dict[int, int] = {}
    skipped_subset = 0

    for line in lines:
        try:
            rel_path, regions, duration = parse_annotation_line(line)
        except ValueError as exc:
            bad_rows.append(f"{line[:60]} ({exc})")
            continue

        parts = Path(rel_path).parts
        subset = parts[0] if len(parts) > 1 else "unknown"
        if wanted is not None and subset not in wanted:
            skipped_subset += 1
            continue

        path = dataset_root / rel_path
        if not path.exists():
            missing_audio.append(rel_path)
            continue

        region_counts[len(regions)] = region_counts.get(len(regions), 0) + 1

        if verify_audio:
            info = sf.info(str(path))
            if info.samplerate != expected_sr:
                wrong_sr.append((rel_path, info.samplerate))
            n_samples = int(info.frames)
            # Half a frame of disagreement is rounding; more means the row and the file
            # are not the same recording, and the labels would be attached to the wrong
            # audio.
            if abs(duration - n_samples / expected_sr) > FRAME_S / 2:
                duration_mismatch.append((rel_path, duration, n_samples / expected_sr))
        else:
            n_samples = int(round(duration * expected_sr))

        utterances.append(Utterance(
            filename=path.name,
            path=path,
            speaker=speaker_of(rel_path),
            subset=subset,
            n_samples=n_samples,
            regions=regions,
            csv_duration_s=duration,
        ))

    if wrong_sr:
        raise ValueError(
            f"{len(wrong_sr)} files are not at {expected_sr} Hz, e.g. {wrong_sr[:3]}. "
            "One 20 ms frame is 320 samples only at 16 kHz; convert explicitly with "
            "src.codecs.to_mono_16k and record it in environment.md."
        )

    report: Dict[str, object] = {
        "csv": str(csv_path),
        "dataset_root": str(dataset_root),
        "had_header_row": had_header,
        "csv_rows": len(lines),
        "matched": len(utterances),
        "missing_audio": len(missing_audio),
        "missing_audio_examples": missing_audio[:5],
        "unparsable_rows": len(bad_rows),
        "unparsable_examples": bad_rows[:3],
        "skipped_other_subset": skipped_subset,
        "subsets": sorted({u.subset for u in utterances}),
        "regions_per_file": dict(sorted(region_counts.items())),
        "with_no_region": sum(1 for u in utterances if not u.regions),
        "duration_mismatches": len(duration_mismatch),
        "duration_mismatch_examples": duration_mismatch[:5],
        "speakers": len({u.speaker for u in utterances}),
    }
    return utterances, report


def load_speaker_splits(spk_root: str | Path) -> Dict[str, List[str]]:
    """Read the official speaker lists shipped as ``PartialEdit_spk.zip``.

    The release defines its own train/dev/eval speaker partition, and using it rather
    than our own random split is what makes our numbers comparable with the paper's.
    Verified on the released lists: 20 train, 20 dev and 70 eval speakers, with **no
    speaker in two splits**.

    Expects ``<spk_root>/train/train.spk`` and the same for ``dev`` and ``eval``, one
    speaker id per line.
    """
    spk_root = Path(spk_root)
    splits: Dict[str, List[str]] = {}
    for split in ("train", "dev", "eval"):
        path = spk_root / split / f"{split}.spk"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Unzip PartialEdit_spk.zip and point spk_root at "
                "the directory containing train/, dev/ and eval/."
            )
        speakers = [l.strip().lower()
                    for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        splits[split] = speakers

    seen: Dict[str, str] = {}
    for name, speakers in splits.items():
        for speaker in speakers:
            previous = seen.setdefault(speaker, name)
            if previous != name:
                raise ValueError(
                    f"speaker {speaker} appears in both {previous} and {name} of the "
                    "official lists; the split would not be speaker-disjoint"
                )
    return splits


def split_by_speaker_lists(
    utterances: Sequence[Utterance],
    speaker_splits: Dict[str, List[str]],
) -> Dict[str, List[Utterance]]:
    """Apply the official speaker lists, renaming ``eval`` to ``test``.

    Utterances whose speaker is in none of the lists go to ``"unassigned"`` rather than
    being dropped silently, so a mismatch between the lists and the audio shows up as a
    number instead of quietly shrinking the data.
    """
    membership = {speaker: name
                  for name, speakers in speaker_splits.items()
                  for speaker in speakers}
    out: Dict[str, List[Utterance]] = {
        "train": [], "dev": [], "test": [], "unassigned": [],
    }
    for utterance in utterances:
        name = membership.get(utterance.speaker)
        if name == "eval":
            name = "test"
        out[name if name in out else "unassigned"].append(utterance)
    return out


# ---------------------------------------------------------------------------
# frame labels
# ---------------------------------------------------------------------------

def regions_to_frame_labels(
    regions: Sequence[Tuple[float, float]],
    n_frames: int,
    mode: str = "overlap",
    frame_s: float = FRAME_S,
) -> np.ndarray:
    """Turn second-valued edited regions into a 0/1 label per 20 ms frame.

    Frame ``i`` spans ``[i * frame_s, (i + 1) * frame_s)``.

    ``mode="overlap"``
        Frame ``i`` is edited if the region overlaps it at all. A region is therefore
        rounded **outward** to whole frames, so a labelled segment can be up to one frame
        longer at each end than the true region.
    ``mode="center"``
        Frame ``i`` is edited if its midpoint ``(i + 0.5) * frame_s`` lies in the region.
        Rounds to the nearest frame, so it is unbiased on average, at the cost of
        labelling a frame genuine when up to half of it is edited.

    The two differ by at most one frame per boundary, i.e. 20 ms. Whichever is chosen must
    be used for the whole project: changing it mid-way would move every boundary-error
    number without any model changing.
    """
    if mode not in LABEL_MODES:
        raise ValueError(f"mode must be one of {LABEL_MODES}, got {mode!r}")
    labels = np.zeros(max(0, int(n_frames)), dtype=np.int64)
    if labels.size == 0:
        return labels

    for start_s, end_s in regions:
        if end_s <= start_s:
            continue
        if mode == "overlap":
            first = int(np.floor(start_s / frame_s))
            last = int(np.ceil(end_s / frame_s))          # exclusive
        else:  # center
            first = int(np.ceil(start_s / frame_s - 0.5))
            last = int(np.ceil(end_s / frame_s - 0.5))    # exclusive
        first = max(0, first)
        last = min(labels.size, last)
        if last > first:
            labels[first:last] = 1
    return labels


# ---------------------------------------------------------------------------
# speaker-disjoint split
# ---------------------------------------------------------------------------

def speaker_split(
    utterances: Sequence[Utterance],
    fractions: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> Dict[str, List[Utterance]]:
    """Split by speaker, with no speaker appearing in two splits.

    Speakers are sorted, then permuted with a seeded generator, so the split is a
    deterministic function of ``(speaker set, fractions, seed)`` and does not depend on
    file order on disk. Splitting by *speaker* count rather than file count keeps the
    guarantee simple; the resulting file counts are reported by :func:`describe_split`
    so any imbalance is visible rather than hidden.

    A speaker-disjoint split is not a nicety here: WavLM features carry speaker identity
    strongly, so a shared speaker lets the model recognise the voice instead of the edit,
    and every score would be optimistic.
    """
    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"fractions must be three values summing to 1, got {fractions}")
    if any(f < 0 for f in fractions):
        raise ValueError("fractions must be non-negative")

    speakers = sorted({u.speaker for u in utterances})
    if len(speakers) < 3:
        raise ValueError(
            f"only {len(speakers)} speakers available; a speaker-disjoint "
            "train/dev/test split needs at least 3"
        )
    order = np.random.default_rng(seed).permutation(len(speakers))
    shuffled = [speakers[i] for i in order]

    n_train = int(round(fractions[0] * len(shuffled)))
    n_dev = int(round(fractions[1] * len(shuffled)))
    # Give every split at least one speaker, taking from train, which is the largest.
    n_train = min(n_train, len(shuffled) - 2)
    n_dev = max(1, min(n_dev, len(shuffled) - n_train - 1))
    assignment = {
        "train": set(shuffled[:n_train]),
        "dev": set(shuffled[n_train:n_train + n_dev]),
        "test": set(shuffled[n_train + n_dev:]),
    }

    splits: Dict[str, List[Utterance]] = {name: [] for name in assignment}
    for utterance in utterances:
        for name, members in assignment.items():
            if utterance.speaker in members:
                splits[name].append(utterance)
                break

    # The guarantee, asserted rather than assumed.
    seen: Dict[str, str] = {}
    for name, items in splits.items():
        for item in items:
            previous = seen.setdefault(item.speaker, name)
            if previous != name:
                raise AssertionError(
                    f"speaker {item.speaker} appears in both {previous} and {name}"
                )
    return splits


def describe_split(splits: Dict[str, List[Utterance]]) -> str:
    """Human-readable summary, to be saved next to every experiment."""
    lines = [f"{'split':<7} {'speakers':>9} {'files':>7} {'hours':>7} "
             f"{'frames':>10} {'edited %':>9} {'2 regions':>10}"]
    lines.append("-" * len(lines[0]))
    for name in ("train", "dev", "test"):
        items = splits.get(name, [])
        if not items:
            lines.append(f"{name:<7} {'0':>9}")
            continue
        n_frames = sum(u.n_label_frames for u in items)
        edited = sum(
            int(regions_to_frame_labels(u.regions, u.n_label_frames).sum())
            for u in items
        )
        hours = sum(u.duration_s for u in items) / 3600
        lines.append(
            f"{name:<7} {len({u.speaker for u in items}):>9} {len(items):>7} "
            f"{hours:>7.2f} {n_frames:>10,} "
            f"{100 * edited / max(1, n_frames):>8.2f}% "
            f"{sum(1 for u in items if len(u.regions) > 1):>10}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------

class PartialEditDataset(torch.utils.data.Dataset):
    """Waveforms and 20 ms frame labels, optionally codec-augmented.

    Parameters
    ----------
    utterances
        Output of :func:`load_metadata`, usually one split of :func:`speaker_split`.
    n_frames
        Length of the fixed crop, in 20 ms frames. ``None`` returns whole files, which is
        the evaluation mode and requires a batch size of 1 (or length-grouped batches).
        With a value set, every item has exactly this many frames, so batches need no
        padding at all. **Files too short for one crop are dropped**, and the count is in
        :attr:`n_dropped`.
    label_mode
        ``"overlap"`` or ``"center"``, see :func:`regions_to_frame_labels`.
    codec_pool
        Conditions to draw from for augmentation, e.g. ``src.codecs.AUGMENTATION_POOL``.
        ``None`` disables augmentation. ``sample_condition`` refuses any pool containing
        an unseen codec, so a leak cannot happen silently.
    forced_condition
        Apply this one condition to every item, with no random draw. This is the
        **evaluation** path, and it is a separate parameter rather than a one-element
        pool on purpose: an unseen codec is exactly what we must be able to test, while
        ``codec_pool`` refuses unseen codecs because they must never reach training.
        Keeping the two apart means a test condition cannot be mistaken for an
        augmentation pool, in either direction. Mutually exclusive with ``codec_pool``.
    precomputed_root
        Directory holding precomputed compressed copies as
        ``<precomputed_root>/<condition>/<subset>/<filename>``. Much faster than
        compressing on the fly, which costs two ffmpeg subprocess calls per item.

        The ``<subset>`` level is not decoration: E1 and E2 are built from the same VCTK
        utterances and therefore share filenames, so a flat layout would have one
        subset's compressed audio silently overwrite the other's, and half the dataset
        would carry the wrong labels.

        When a condition's file is absent, this falls back to on-the-fly compression and
        counts it in :attr:`n_fallback`, so a half-built cache shows up in the log
        instead of quietly halving throughput.
    seed
        Controls both the crop positions and the codec draw, so an epoch is reproducible.
    """

    def __init__(
        self,
        utterances: Sequence[Utterance],
        n_frames: Optional[int] = None,
        label_mode: str = "overlap",
        codec_pool: Optional[List[str]] = None,
        forced_condition: Optional[str] = None,
        precomputed_root: Optional[str | Path] = None,
        seed: int = 0,
    ) -> None:
        if label_mode not in LABEL_MODES:
            raise ValueError(f"label_mode must be one of {LABEL_MODES}")
        if codec_pool and forced_condition:
            raise ValueError(
                "pass codec_pool (training augmentation) or forced_condition "
                "(one test condition), not both"
            )
        if forced_condition is not None and forced_condition not in CODEC_CONDITIONS:
            raise KeyError(
                f"unknown condition {forced_condition!r}; "
                f"known: {sorted(CODEC_CONDITIONS)}"
            )
        self.n_frames = n_frames
        self.label_mode = label_mode
        self.codec_pool = list(codec_pool) if codec_pool else None
        self.forced_condition = forced_condition
        self.precomputed_root = Path(precomputed_root) if precomputed_root else None
        self.seed = int(seed)
        self.epoch = 0
        self.n_fallback = 0

        if n_frames is None:
            self.utterances = list(utterances)
            self.n_dropped = 0
            self.crop_samples = None
        else:
            self.crop_samples = pad_samples_for_frames(n_frames)
            kept = [u for u in utterances
                    if u.n_samples >= self.crop_samples and u.n_label_frames >= n_frames]
            self.n_dropped = len(utterances) - len(kept)
            self.utterances = kept
            if not kept:
                raise ValueError(
                    f"no utterance is long enough for a {n_frames}-frame crop "
                    f"({self.crop_samples:,} samples); lower n_frames"
                )

    def __len__(self) -> int:
        return len(self.utterances)

    def set_epoch(self, epoch: int) -> None:
        """Resample crops and codec draws for a new epoch.

        Call it and every item changes; never call it and every item is **stable for the
        whole run**, which is what makes an encoder-output cache valid: with a frozen
        encoder, item *i* then has exactly one set of features for the entire training.

        That is a real trade-off, not a detail. Stable items make a CPU-scale run
        feasible, because the encoder forward pass happens once instead of once per
        epoch, and they make a run bit-reproducible. Resampling gives the head more
        variety: a different crop position and a different codec each epoch. With a
        769-parameter linear head the variety buys little; when fine-tuning the encoder
        it matters, so ``train.py`` exposes it as ``resample_per_epoch`` and refuses to
        cache features when it is on.
        """
        self.epoch = int(epoch)

    def _condition_for(self, index: int, epoch_rng: np.random.Generator) -> Optional[str]:
        if self.forced_condition is not None:
            return self.forced_condition
        if not self.codec_pool:
            return None
        return sample_condition(epoch_rng, pool=self.codec_pool)

    def _load_audio(self, utterance: Utterance, condition: Optional[str]) -> np.ndarray:
        if condition is None or condition == "clean":
            return read_mono(utterance.path, TARGET_SR)
        if self.precomputed_root is not None:
            cached = (self.precomputed_root / condition
                      / utterance.subset / utterance.filename)
            if cached.exists():
                return read_mono(cached, TARGET_SR)
            self.n_fallback += 1
        signal = read_mono(utterance.path, TARGET_SR)
        augmented, _ = apply_condition_to_array(signal, condition)
        return augmented

    def __getitem__(self, index: int) -> Dict[str, object]:
        utterance = self.utterances[index]
        # A per-item generator keeps items independent of iteration order, so shuffling
        # or using several dataloader workers does not change what an item contains.
        # The epoch is part of the key, so set_epoch() resamples every item at once
        # while leaving items independent of each other.
        rng = np.random.default_rng((self.seed, self.epoch, index))

        condition = self._condition_for(index, rng)
        signal = self._load_audio(utterance, condition)

        # The codec round trip preserves the sample count, so labels stay valid; assert
        # it rather than trust it, because every label depends on it.
        if signal.size != utterance.n_samples and utterance.n_samples:
            raise AssertionError(
                f"{utterance.filename} under {condition}: {signal.size} samples, "
                f"expected {utterance.n_samples}. Frame labels would be misaligned."
            )

        n_usable = align_encoder_to_labels(signal.size)["n_usable"]
        labels = regions_to_frame_labels(utterance.regions, n_usable, self.label_mode)

        start_frame = 0
        if self.n_frames is not None:
            assert self.crop_samples is not None
            max_start = min(
                n_usable - self.n_frames,
                (signal.size - self.crop_samples) // SAMPLES_PER_LABEL_FRAME,
            )
            start_frame = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
            first = start_frame * SAMPLES_PER_LABEL_FRAME
            signal = signal[first:first + self.crop_samples]
            labels = labels[start_frame:start_frame + self.n_frames]
            # Cheap guard against an arithmetic slip in the crop maths.
            if conv_output_length(signal.size) != self.n_frames:
                raise AssertionError(
                    f"crop gives {conv_output_length(signal.size)} encoder frames, "
                    f"expected {self.n_frames}"
                )

        return {
            "waveform": torch.from_numpy(np.ascontiguousarray(signal, dtype=np.float32)),
            "labels": torch.from_numpy(labels),
            "n_frames": int(labels.size),
            "filename": utterance.filename,
            "speaker": utterance.speaker,
            "subset": utterance.subset,
            "condition": condition or "clean",
            "start_frame": start_frame,
        }


def collate_frames(
    batch: Sequence[Dict[str, object]],
    allow_padding: bool = False,
) -> Dict[str, object]:
    """Stack items into a batch, refusing to pad unless explicitly told to.

    Padding is refused by default on purpose. ``results/model_check.txt`` measured that a
    padding ratio of 1.25x already changes wavlm-base-plus features by 0.10 relative,
    because its convolutional front end normalises over time and the attention mask is
    applied only afterwards. Since codecs change file lengths, silent padding could
    produce a clean-versus-compressed difference that has nothing to do with compression.

    So a mixed-length batch raises, and the fix is to use fixed-length crops or a batch
    size of 1. ``allow_padding=True`` exists for grouped evaluation where lengths are
    close, and it then returns a ``frame_mask`` the loss must honour.
    """
    lengths = [int(item["n_frames"]) for item in batch]
    sample_lengths = [int(item["waveform"].numel()) for item in batch]

    if len(set(sample_lengths)) > 1 and not allow_padding:
        raise ValueError(
            f"batch mixes waveform lengths {sorted(set(sample_lengths))}. Padding changes "
            "wavlm-base-plus features (see results/model_check.txt), so use fixed-length "
            "crops, a batch size of 1, or pass allow_padding=True knowingly."
        )

    max_samples = max(sample_lengths)
    max_frames = max(lengths)
    waveforms = torch.zeros(len(batch), max_samples)
    labels = torch.zeros(len(batch), max_frames, dtype=torch.long)
    frame_mask = torch.zeros(len(batch), max_frames)
    attention_mask = torch.zeros(len(batch), max_samples, dtype=torch.long)

    for i, item in enumerate(batch):
        waveform = item["waveform"]
        waveforms[i, : waveform.numel()] = waveform
        attention_mask[i, : waveform.numel()] = 1
        labels[i, : lengths[i]] = item["labels"]
        frame_mask[i, : lengths[i]] = 1.0

    return {
        "waveform": waveforms,
        "labels": labels,
        "frame_mask": frame_mask,
        "attention_mask": attention_mask,
        "n_frames": torch.tensor(lengths, dtype=torch.long),
        "filename": [item["filename"] for item in batch],
        "speaker": [item["speaker"] for item in batch],
        "subset": [item["subset"] for item in batch],
        "condition": [item["condition"] for item in batch],
        "padded": len(set(sample_lengths)) > 1,
    }


def estimate_positive_rate(
    dataset: PartialEditDataset,
    n_samples: int = 200,
    seed: int = 0,
) -> Dict[str, float]:
    """Fraction of edited frames in the **crop** distribution the model will actually see.

    This is the number ``pos_weight`` must be derived from. The crop distribution differs
    from the file distribution, and not in a predictable direction: on the test fixture
    every file contains an edited region, yet 57% of 30-frame crops contain none, while
    the rate among crops is *higher* than the file-level rate because a region landing in
    a short crop fills much of it. A weight computed from whole files would therefore be
    wrong by an unknown factor, and so would the operating point.

    ``empty_crops`` is reported alongside for a reason: a training set where most crops
    are entirely negative pushes the model towards answering "genuine everywhere", and
    that shows up here rather than as a mysterious training failure.

    Reads labels only, not audio, so it is cheap: audio decoding and codec augmentation
    are skipped by going through the utterance metadata directly.
    """
    if len(dataset) == 0:
        return {"positive_rate": 0.0, "n_crops": 0, "empty_crops": 0.0}

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(dataset), size=min(n_samples, 4 * len(dataset)))
    n_positive = 0
    n_total = 0
    n_empty = 0
    for index in indices:
        utterance = dataset.utterances[int(index)]
        item_rng = np.random.default_rng((dataset.seed, dataset.epoch, int(index)))
        if dataset.codec_pool:
            sample_condition(item_rng, pool=dataset.codec_pool)  # keep the rng in step
        n_usable = align_encoder_to_labels(utterance.n_samples)["n_usable"]
        labels = regions_to_frame_labels(
            utterance.regions, n_usable, dataset.label_mode
        )
        if dataset.n_frames is not None and dataset.crop_samples is not None:
            max_start = min(
                n_usable - dataset.n_frames,
                (utterance.n_samples - dataset.crop_samples) // SAMPLES_PER_LABEL_FRAME,
            )
            start = int(item_rng.integers(0, max_start + 1)) if max_start > 0 else 0
            labels = labels[start:start + dataset.n_frames]
        n_positive += int(labels.sum())
        n_total += int(labels.size)
        n_empty += int(labels.sum() == 0)

    rate = n_positive / max(1, n_total)
    return {
        "positive_rate": rate,
        "pos_weight": (1 - rate) / rate if rate > 0 else 1.0,
        "n_crops": int(len(indices)),
        "empty_crops": n_empty / max(1, len(indices)),
    }
