"""Lossy-codec simulation with label-preserving alignment.

Why this module exists
----------------------
We need to test whether a localizer still finds *where* speech was edited after the
audio went through a transmission codec (WhatsApp/Telegram use Opus, phone networks use
AMR-NB, many files are re-encoded as MP3). Simulating that is one ffmpeg call. The hard
part is keeping the **20 ms frame labels valid**.

Encoders do not return the signal sample-aligned:

* ``libmp3lame`` adds an encoder delay (typically 576 + 529 samples at the codec rate)
  and pads the end to a whole number of granules.
* Opus stores a ``pre-skip`` (commonly 312 samples at 48 kHz) that a decoder is supposed
  to discard; whether it actually is discarded depends on the container and the decoder.
* AMR-NB works on 20 ms frames at 8 kHz and pads the tail.

A shift of only 20 ms is exactly one label frame. Left uncorrected, a model trained or
evaluated on the decoded audio would be compared against labels that point at the wrong
frames, and the "drop under compression" we want to measure (hypothesis H1) would be
partly a bug rather than a real effect.

So every decoded file goes through:

1. encode at the codec's native sample rate, then decode back to 16 kHz mono;
2. estimate the lag against the original by normalised cross-correlation;
3. shift by that lag and pad/trim to exactly the original length;
4. record the lag and the correlation peak in a report, per file.

Step 4 is not decoration: the lag distribution per codec goes in the paper, and a low
correlation peak is how we detect a file whose alignment failed instead of silently
training on misaligned labels.

Usage
-----
>>> from src.codecs import apply_condition, CODEC_CONDITIONS
>>> report = apply_condition("clean.wav", "out.wav", "opus_12k")
>>> report["lag_ms"], report["corr_peak"]
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import correlate

TARGET_SR = 16_000
"""Sample rate every file is brought back to, so that 20 ms = 320 samples."""

FRAME_MS = 20.0
SAMPLES_PER_FRAME = int(TARGET_SR * FRAME_MS / 1000)  # 320

FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")


# ---------------------------------------------------------------------------
# codec definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CodecSpec:
    """One transmission condition.

    Attributes
    ----------
    name
        Key used in configs, filenames and result tables. Never change these names
        once results exist, or the result tables stop being traceable.
    encoder
        ffmpeg encoder name passed to ``-c:a``. ``None`` means no compression.
    bitrate
        ffmpeg ``-b:a`` value, e.g. ``"12k"``. ``None`` for uncompressed.
    extension
        Container to encode into. ffmpeg picks the muxer from this extension.
    encode_sr
        Sample rate the codec runs at. AMR-NB only exists at 8 kHz, so the audio is
        downsampled for encoding and upsampled back to 16 kHz after decoding; that
        band limitation is part of the condition we want to test, not a mistake.
    split
        ``"clean"``, ``"seen"`` (also used for training augmentation) or ``"unseen"``
        (test only, never seen during training).
    in_protocol
        ``True`` for the conditions of the frozen protocol. ``False`` marks documented
        fallbacks that are only used if an encoder is unavailable on a given machine.
    note
        Short human-readable description for the paper's condition table.
    """

    name: str
    encoder: Optional[str]
    bitrate: Optional[str]
    extension: str
    encode_sr: int
    split: str
    in_protocol: bool = True
    note: str = ""


_SPECS: List[CodecSpec] = [
    CodecSpec("clean", None, None, "wav", TARGET_SR, "clean",
              note="no compression, reference condition"),
    # ---- seen during training (codec augmentation) and tested -------------
    CodecSpec("opus_12k", "libopus", "12k", "opus", 16_000, "seen",
              note="Opus 12 kbps, low-bitrate voice message"),
    CodecSpec("opus_24k", "libopus", "24k", "opus", 16_000, "seen",
              note="Opus 24 kbps, typical WhatsApp/Telegram voice message"),
    CodecSpec("mp3_32k", "libmp3lame", "32k", "mp3", 16_000, "seen",
              note="MP3 32 kbps"),
    CodecSpec("mp3_64k", "libmp3lame", "64k", "mp3", 16_000, "seen",
              note="MP3 64 kbps"),
    # ---- never seen during training, test only ---------------------------
    CodecSpec("opus_6k", "libopus", "6k", "opus", 16_000, "unseen",
              note="Opus 6 kbps, bitrate below the training range"),
    CodecSpec("amrnb_12k2", "libopencore_amrnb", "12.2k", "amr", 8_000, "unseen",
              note="AMR-NB 12.2 kbps at 8 kHz, GSM telephone network"),
    # ---- documented fallback, used only if AMR-NB is unavailable ---------
    CodecSpec("g711_ulaw", "pcm_mulaw", None, "wav", 8_000, "unseen",
              in_protocol=False,
              note="G.711 mu-law at 8 kHz, fallback unseen condition if AMR-NB is missing"),
]

CODEC_CONDITIONS: Dict[str, CodecSpec] = {s.name: s for s in _SPECS}

PROTOCOL_CONDITIONS: List[str] = [s.name for s in _SPECS if s.in_protocol]
"""All conditions of the frozen protocol, in report order."""

SEEN_CONDITIONS: List[str] = [s.name for s in _SPECS if s.split == "seen"]
"""Conditions allowed as training-time augmentation."""

UNSEEN_CONDITIONS: List[str] = [
    s.name for s in _SPECS if s.split == "unseen" and s.in_protocol
]
"""Conditions that must never be used during training."""

AUGMENTATION_POOL: List[str] = ["clean"] + SEEN_CONDITIONS
"""What a training sample is randomly drawn from: clean, or one of the seen codecs.

Keeping ``clean`` in the pool is what hypothesis H2 requires: codec augmentation must
improve compressed audio *without a significant drop on clean audio*.
"""


# ---------------------------------------------------------------------------
# ffmpeg environment
# ---------------------------------------------------------------------------

def ffmpeg_version() -> str:
    """First line of ``ffmpeg -version``. Recorded in environment.md for the report."""
    out = subprocess.run(
        [FFMPEG, "-hide_banner", "-version"],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.splitlines()[0].strip()


def available_encoders() -> set[str]:
    """Set of encoder names reported by ``ffmpeg -encoders``."""
    out = subprocess.run(
        [FFMPEG, "-hide_banner", "-encoders"],
        capture_output=True, text=True, check=True,
    )
    names: set[str] = set()
    for line in out.stdout.splitlines():
        parts = line.split()
        # encoder lines look like " A....D libopus    libopus Opus (codec opus)"
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0].startswith("A"):
            names.add(parts[1])
    return names


def check_conditions(conditions: Optional[List[str]] = None) -> Dict[str, bool]:
    """Report which requested conditions this machine can actually produce.

    Run this before generating a dataset and save the result: if a codec is missing on
    one machine (Kaggle's ffmpeg build often lacks AMR-NB) the protocol change must be
    documented, not silently worked around.
    """
    conditions = conditions or PROTOCOL_CONDITIONS
    have = available_encoders()
    status: Dict[str, bool] = {}
    for name in conditions:
        spec = CODEC_CONDITIONS[name]
        status[name] = spec.encoder is None or spec.encoder in have
    return status


# ---------------------------------------------------------------------------
# audio io
# ---------------------------------------------------------------------------

def read_mono(path: str | Path, expected_sr: int = TARGET_SR) -> np.ndarray:
    """Read a wav as float32 mono and verify its sample rate.

    We refuse to resample here on purpose. The frame labels are tied to the dataset's
    own sample rate; a silent resample is exactly the kind of change that corrupts
    labels without any error message.
    """
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != expected_sr:
        raise ValueError(
            f"{path} has sample rate {sr}, expected {expected_sr}. "
            f"Convert it explicitly with to_mono_16k() and document that you did."
        )
    return data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]


def to_mono_16k(src: str | Path, dst: str | Path) -> None:
    """Convert any audio file to 16 kHz mono 16-bit wav with ffmpeg.

    Use this once, explicitly, when a source corpus is not already at 16 kHz.
    """
    _run_ffmpeg([
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-ar", str(TARGET_SR), "-ac", "1",
        "-c:a", "pcm_s16le", str(dst),
    ])


def _run_ffmpeg(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "ffmpeg failed\ncommand: " + " ".join(cmd) + "\nstderr:\n" + proc.stderr
        )


# ---------------------------------------------------------------------------
# alignment
# ---------------------------------------------------------------------------

def _best_energy_window(x: np.ndarray, win: int) -> int:
    """Start index of the highest-energy window of length ``win``.

    Cross-correlating over a region of silence gives a meaningless lag, so we always
    measure the lag on the loudest part of the reference.
    """
    if x.size <= win:
        return 0
    energy = np.cumsum(np.concatenate(([0.0], x.astype(np.float64) ** 2)))
    sums = energy[win:] - energy[:-win]
    return int(np.argmax(sums))


MIN_ANALYSIS_SAMPLES = 1_600
"""Shortest window (100 ms at 16 kHz) we accept for a lag measurement.

Below this, a cross-correlation peak is driven by noise rather than by the codec, so we
report lag 0 and let the correlation peak expose the problem instead of guessing.
"""


def _lag_at_window(
    reference: np.ndarray,
    degraded: np.ndarray,
    start: int,
    win: int,
    max_lag: int,
) -> int:
    """Lag, in samples, that best aligns ``degraded`` to one window of ``reference``.

    Cross-correlates ``reference[start:start+win]`` against the corresponding slice of
    ``degraded`` widened by ``max_lag`` on both sides. Restricting the search range
    matters: without it, periodic speech produces spurious peaks a whole pitch period
    away.

    If the degraded slice is shorter than the reference window, the reference window is
    **shortened to match** rather than abandoned. Abandoning it would be a silent
    failure: files shorter than the analysis window would get lag 0 with no warning, and
    their labels would stay misaligned. Utterances of 2 to 5 seconds are common in VCTK,
    so this is the normal case, not an edge case.
    """
    ref_seg = reference[start:start + win]
    lo = max(0, start - max_lag)
    hi = min(degraded.size, start + win + max_lag)
    deg_seg = degraded[lo:hi]

    if deg_seg.size < ref_seg.size:
        ref_seg = ref_seg[: deg_seg.size]
    if ref_seg.size < min(MIN_ANALYSIS_SAMPLES, win) or not np.any(ref_seg):
        return 0

    corr = correlate(deg_seg, ref_seg, mode="full", method="fft")
    # corr index k <-> offset s = k - (len(ref_seg) - 1), meaning
    # deg_seg[s + i] ~= ref_seg[i], i.e. degraded[lo + s + i] ~= reference[start + i].
    offsets = np.arange(corr.size) - (ref_seg.size - 1)
    absolute_lag = lo + offsets - start
    keep = np.abs(absolute_lag) <= max_lag
    if not np.any(keep):
        return 0
    best = int(np.argmax(corr[keep]))
    return int(absolute_lag[keep][best])


def estimate_lag(
    reference: np.ndarray,
    degraded: np.ndarray,
    sr: int = TARGET_SR,
    max_lag_ms: float = 100.0,
    analysis_s: float = 3.0,
) -> Tuple[int, float]:
    """Estimate how many samples ``degraded`` is delayed relative to ``reference``.

    The sign convention is ``degraded[t + lag] ~= reference[t]``: a **positive lag means
    the degraded signal is late**, so the first ``lag`` samples of ``degraded`` must be
    dropped to realign it.

    The lag is measured on the highest-energy window of the reference. Measuring it on a
    region of silence would give a meaningless result, which is why the window is chosen
    by energy rather than taken from the start of the file.

    Returns
    -------
    (lag_samples, corr_peak)
        ``corr_peak`` is a normalised correlation coefficient in [-1, 1] computed on the
        overlapping part at the chosen lag. Values close to 1 mean the alignment is
        trustworthy; a low value means this file must be inspected, not used.
    """
    reference = np.asarray(reference, dtype=np.float64)
    degraded = np.asarray(degraded, dtype=np.float64)
    if reference.size == 0 or degraded.size == 0:
        return 0, 0.0

    max_lag = int(round(max_lag_ms * sr / 1000.0))
    win = min(int(analysis_s * sr), reference.size)
    start = _best_energy_window(reference, win)
    lag = _lag_at_window(reference, degraded, start, win, max_lag)
    return lag, _normalised_corr(reference, degraded, lag)


def _normalised_corr(reference: np.ndarray, degraded: np.ndarray, lag: int) -> float:
    """Pearson-style correlation of the two signals on their overlap at ``lag``."""
    if lag >= 0:
        a = reference[: degraded.size - lag]
        b = degraded[lag : lag + a.size]
    else:
        b = degraded[: reference.size + lag]
        a = reference[-lag : -lag + b.size]
    n = min(a.size, b.size)
    if n == 0:
        return 0.0
    a = np.asarray(a[:n], dtype=np.float64)
    b = np.asarray(b[:n], dtype=np.float64)
    denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(a * b) / denom)


def align_and_fit(degraded: np.ndarray, lag: int, target_len: int) -> np.ndarray:
    """Shift ``degraded`` by ``lag`` and force its length to ``target_len``.

    A positive lag drops samples from the front; a negative lag prepends zeros. The
    result is then zero-padded or trimmed at the end. After this, sample ``i`` of the
    output corresponds to sample ``i`` of the reference, so frame ``i // 320`` of the
    output carries the original label of frame ``i // 320``.
    """
    x = np.asarray(degraded)
    if lag > 0:
        x = x[lag:]
    elif lag < 0:
        x = np.concatenate([np.zeros(-lag, dtype=x.dtype), x])
    if x.size < target_len:
        x = np.concatenate([x, np.zeros(target_len - x.size, dtype=x.dtype)])
    return x[:target_len]


class WindowDelay(NamedTuple):
    """One window of a residual-delay measurement.

    ``correlation`` is measured at ``lag_samples`` and ``correlation_at_zero`` at no
    shift at all, so ``margin`` says how much the measurement actually gained by moving.
    That difference is what separates a real shift from a coin toss on a flat
    correlation surface; see :func:`residual_delay_profile`.
    """

    center_s: float
    lag_samples: int
    correlation: float
    correlation_at_zero: float

    @property
    def margin(self) -> float:
        return self.correlation - self.correlation_at_zero

    def is_significant(self, min_margin: float = 0.05) -> bool:
        return self.lag_samples != 0 and self.margin >= min_margin


def _window_correlation(
    reference: np.ndarray, aligned: np.ndarray, start: int, win: int, lag: int
) -> float:
    """Normalised correlation between one reference window and the shifted signal."""
    ref_seg = reference[start:start + win]
    begin = start + lag
    if begin < 0 or begin + win > aligned.size or ref_seg.size == 0:
        return 0.0
    deg_seg = aligned[begin:begin + win]
    denominator = float(np.sqrt(np.sum(ref_seg * ref_seg) * np.sum(deg_seg * deg_seg)))
    if denominator == 0.0:
        return 0.0
    return float(np.sum(ref_seg * deg_seg) / denominator)


def residual_delay_profile(
    reference: np.ndarray,
    aligned: np.ndarray,
    sr: int = TARGET_SR,
    window_s: float = 0.5,
    hop_s: float = 0.25,
    max_lag_ms: float = 50.0,
    energy_floor: float = 0.1,
) -> List[WindowDelay]:
    """Measure the leftover delay in every window of an already-aligned file.

    :func:`estimate_lag` estimates one global shift from a *single* window. This function
    checks that shift everywhere else: it slides a short window over the reference and
    re-measures the local delay against the aligned signal. If the global correction is
    right, every local delay is 0.

    This is the end-to-end validation of the alignment step. It is also the only way to
    notice a codec that does not merely delay the signal but *warps* it in time, which no
    single global shift could fix and which would silently corrupt the 20 ms labels.

    Why each window also reports its correlation
    --------------------------------------------
    A cross-correlation always returns *some* best lag, even when the surface is flat and
    the answer is arbitrary. Measured on real speech (``p228_015`` of PartialEdit E1
    under Opus at 12 kbps), one window out of 23 reported a 26 ms shift. Its correlation
    at that lag was 0.7694 against 0.7492 at no shift: moving by 415 samples bought
    **2%**. Every other window of that file agreed on zero. A genuine shift gains far
    more than that, so the right test is not "is the correlation low" but "did moving
    actually help".

    Each window therefore reports the correlation at its chosen lag *and* at zero lag,
    and :meth:`WindowDelay.is_significant` applies the margin. Callers that only look at
    ``lag_samples`` will keep counting those coin tosses as residual delay.

    Windows whose reference energy is below ``energy_floor`` times the file's mean window
    energy are skipped: a delay measured on silence carries no information.
    """
    reference = np.asarray(reference, dtype=np.float64)
    aligned = np.asarray(aligned, dtype=np.float64)
    win = int(window_s * sr)
    hop = max(1, int(hop_s * sr))
    max_lag = int(round(max_lag_ms * sr / 1000.0))
    if reference.size < win or aligned.size == 0:
        return []

    starts = list(range(0, reference.size - win + 1, hop))
    energies = np.array([float(np.sum(reference[s:s + win] ** 2)) for s in starts])
    if energies.size == 0 or energies.mean() <= 0:
        return []
    threshold = energy_floor * energies.mean()

    profile: List[WindowDelay] = []
    for s, energy in zip(starts, energies):
        if energy < threshold:
            continue
        lag = _lag_at_window(reference, aligned, s, win, max_lag)
        profile.append(WindowDelay(
            center_s=(s + win / 2) / sr,
            lag_samples=lag,
            correlation=_window_correlation(reference, aligned, s, win, lag),
            correlation_at_zero=_window_correlation(reference, aligned, s, win, 0),
        ))
    return profile


def significant_residuals(
    profile: Sequence[WindowDelay], min_margin: float = 0.05
) -> List[WindowDelay]:
    """Windows whose non-zero lag is supported by a real gain in correlation.

    The default margin of 0.05 sits well clear of both sides of the measurement: the
    spurious window observed on real speech gained 0.02, while an artificially injected
    shift gains more than 0.5 because speech decorrelates quickly.
    """
    return [w for w in profile if w.is_significant(min_margin)]


# ---------------------------------------------------------------------------
# the one function the rest of the project calls
# ---------------------------------------------------------------------------

def apply_condition(
    src_wav: str | Path,
    dst_wav: str | Path,
    condition: str,
    max_lag_ms: float = 100.0,
    tmpdir: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Encode, decode, realign and write one file under one condition.

    ``src_wav`` must already be 16 kHz mono (see :func:`to_mono_16k`). The output has
    exactly the same number of samples as the input, so the original 20 ms labels stay
    valid without any modification.

    Returns a report dict, meant to be appended to a CSV so that the lag distribution
    per codec can be reported and audited:

    ``condition, encoder, bitrate, encode_sr, n_samples, lag_samples, lag_ms,
    corr_peak, raw_decoded_samples``
    """
    if condition not in CODEC_CONDITIONS:
        raise KeyError(
            f"unknown condition {condition!r}; known: {sorted(CODEC_CONDITIONS)}"
        )
    spec = CODEC_CONDITIONS[condition]
    reference = read_mono(src_wav, TARGET_SR)
    dst_wav = Path(dst_wav)
    dst_wav.parent.mkdir(parents=True, exist_ok=True)

    report: Dict[str, object] = {
        "condition": spec.name,
        "encoder": spec.encoder or "none",
        "bitrate": spec.bitrate or "none",
        "encode_sr": spec.encode_sr,
        "n_samples": int(reference.size),
    }

    if spec.encoder is None:
        # Clean condition: copy the audio untouched. We still write it through the same
        # path so that every condition has the same file layout and the same report row.
        sf.write(str(dst_wav), reference, TARGET_SR, subtype="PCM_16")
        report.update(
            lag_samples=0, lag_ms=0.0, corr_peak=1.0,
            raw_decoded_samples=int(reference.size),
        )
        return report

    with tempfile.TemporaryDirectory(dir=str(tmpdir) if tmpdir else None) as tmp:
        encoded = Path(tmp) / f"enc.{spec.extension}"
        decoded = Path(tmp) / "dec.wav"

        encode_cmd = [
            FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(src_wav),
            "-ar", str(spec.encode_sr), "-ac", "1",
            "-c:a", spec.encoder,
        ]
        if spec.bitrate is not None:
            encode_cmd += ["-b:a", spec.bitrate]
        encode_cmd.append(str(encoded))
        _run_ffmpeg(encode_cmd)

        _run_ffmpeg([
            FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(encoded),
            "-ar", str(TARGET_SR), "-ac", "1", "-c:a", "pcm_s16le",
            str(decoded),
        ])

        degraded = read_mono(decoded, TARGET_SR)

    lag, corr_peak = estimate_lag(
        reference, degraded, sr=TARGET_SR, max_lag_ms=max_lag_ms
    )
    aligned = align_and_fit(degraded, lag, reference.size)
    sf.write(str(dst_wav), aligned, TARGET_SR, subtype="PCM_16")

    report.update(
        lag_samples=int(lag),
        lag_ms=float(lag * 1000.0 / TARGET_SR),
        corr_peak=float(corr_peak),
        raw_decoded_samples=int(degraded.size),
    )
    return report


def describe_conditions() -> str:
    """Markdown table of the conditions, for the README and the paper."""
    rows = ["| condition | encoder | bitrate | codec rate | split | note |",
            "|---|---|---|---|---|---|"]
    for spec in _SPECS:
        flag = "" if spec.in_protocol else " (fallback)"
        rows.append(
            f"| `{spec.name}` | {spec.encoder or '-'} | {spec.bitrate or '-'} | "
            f"{spec.encode_sr} Hz | {spec.split}{flag} | {spec.note} |"
        )
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# training-time augmentation (hypothesis H2)
# ---------------------------------------------------------------------------

def sample_condition(
    rng: np.random.Generator,
    pool: Optional[List[str]] = None,
    weights: Optional[Sequence[float]] = None,
) -> str:
    """Draw one condition for a training sample.

    The default pool is :data:`AUGMENTATION_POOL`: ``clean`` plus the four seen codecs,
    drawn uniformly. Two properties of that default are deliberate and must not be
    changed casually, because H2 depends on them.

    * **An unseen codec is never in the pool.** If one leaked in, the unseen-codec
      results would no longer measure generalisation to an unknown channel, and the
      central claim of the project would be void. :func:`sample_condition` rejects any
      pool containing an unseen condition rather than trusting the caller.
    * **``clean`` stays in the pool.** H2 claims codec augmentation helps on compressed
      audio *without* a significant drop on clean audio, which cannot hold if the model
      never sees clean audio during training.

    ``weights`` makes the mixture a tunable hyperparameter: the probability given to
    ``clean`` trades clean accuracy against compressed accuracy. Whatever is used must be
    recorded in the experiment config, since it changes the result.
    """
    pool = list(pool if pool is not None else AUGMENTATION_POOL)
    if not pool:
        raise ValueError("pool is empty")
    unknown = [c for c in pool if c not in CODEC_CONDITIONS]
    if unknown:
        raise KeyError(f"unknown conditions in pool: {unknown}")
    leaked = [c for c in pool if CODEC_CONDITIONS[c].split == "unseen"]
    if leaked:
        raise ValueError(
            f"unseen conditions must never be used for training augmentation: {leaked}. "
            "Including them would invalidate every unseen-codec result."
        )

    if weights is None:
        return str(rng.choice(pool))
    if len(weights) != len(pool):
        raise ValueError(
            f"weights has length {len(weights)} but pool has {len(pool)}"
        )
    probabilities = np.asarray(weights, dtype=np.float64)
    if np.any(probabilities < 0):
        raise ValueError("weights must be non-negative")
    total = probabilities.sum()
    if total <= 0:
        raise ValueError("weights must not sum to zero")
    return str(rng.choice(pool, p=probabilities / total))


def apply_condition_to_array(
    signal: np.ndarray,
    condition: str,
    sr: int = TARGET_SR,
    max_lag_ms: float = 100.0,
    tmpdir: Optional[str | Path] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """In-memory version of :func:`apply_condition`, for on-the-fly augmentation.

    Returns ``(aligned_signal, report)``. The output has exactly as many samples as the
    input, so the caller's frame labels stay valid.

    It still goes through temporary files, because the compression itself is done by
    ffmpeg. That costs two subprocess calls per sample, which is acceptable for a
    validation run but slow for a full training loop: precomputing a pool of compressed
    copies with ``scripts/make_compressed_set.py`` is the faster path and is what the
    final experiments should use.
    """
    if sr != TARGET_SR:
        raise ValueError(f"expected {TARGET_SR} Hz, got {sr}")
    signal = np.asarray(signal)
    with tempfile.TemporaryDirectory(dir=str(tmpdir) if tmpdir else None) as tmp:
        src = Path(tmp) / "in.wav"
        dst = Path(tmp) / "out.wav"
        sf.write(str(src), signal, sr, subtype="PCM_16")
        report = apply_condition(src, dst, condition, max_lag_ms=max_lag_ms)
        out = read_mono(dst, sr)
    return out, report
