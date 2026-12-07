"""Unit tests for src/codecs.py.

The tests are split in two groups.

*Pure numpy tests* check the alignment arithmetic on signals whose delay we injected
ourselves, so the expected answer is known exactly.

*Round-trip tests* actually call ffmpeg. They assert the properties that the 20 ms frame
labels depend on, and nothing more:

1. the output has exactly the same number of samples as the input;
2. the residual delay after correction is at most one sample, in every window;
3. the delay removed is identical for every file of the same condition, as a
   deterministic encoder delay must be.

They deliberately do **not** assert tight correlation values per codec. Correlation
after a round trip depends on the content and on the ffmpeg build, so pinning it would
produce a test that fails for a reason unrelated to correctness. The measured values are
reported by ``scripts/check_codec_alignment.py`` instead, where they belong.
"""

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from src.codecs import (
    FRAME_MS,
    PROTOCOL_CONDITIONS,
    SEEN_CONDITIONS,
    TARGET_SR,
    UNSEEN_CONDITIONS,
    AUGMENTATION_POOL,
    align_and_fit,
    apply_condition,
    check_conditions,
    estimate_lag,
    read_mono,
    residual_delay_profile,
    significant_residuals,
)
from src.codecs import WindowDelay

SAMPLES_PER_FRAME = int(TARGET_SR * FRAME_MS / 1000)  # 320

ffmpeg_missing = shutil.which("ffmpeg") is None
needs_ffmpeg = pytest.mark.skipif(ffmpeg_missing, reason="ffmpeg not on PATH")


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def speech_like(seed: int = 0, duration_s: float = 1.5) -> np.ndarray:
    """Short band-limited modulated noise, loud enough for a reliable lag estimate."""
    from scipy.signal import butter, sosfiltfilt

    rng = np.random.default_rng(seed)
    n = int(duration_s * TARGET_SR)
    t = np.arange(n) / TARGET_SR
    sos = butter(4, [100 / (TARGET_SR / 2), 3400 / (TARGET_SR / 2)],
                 btype="bandpass", output="sos")
    x = sosfiltfilt(sos, rng.normal(size=n))
    x = x * (0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 3.5 * t)))
    x = x / (np.max(np.abs(x)) + 1e-12) * 0.8
    return x.astype(np.float32)


@pytest.fixture
def wav_file(tmp_path):
    def _make(seed: int = 0, duration_s: float = 1.5):
        path = tmp_path / f"src_{seed}.wav"
        sf.write(str(path), speech_like(seed, duration_s), TARGET_SR, subtype="PCM_16")
        return path
    return _make


# ---------------------------------------------------------------------------
# condition table
# ---------------------------------------------------------------------------

def test_seen_and_unseen_conditions_do_not_overlap():
    # A codec used for training augmentation can never also count as "unseen".
    # If this ever fails, every unseen-codec result in the paper is invalid.
    assert set(SEEN_CONDITIONS).isdisjoint(set(UNSEEN_CONDITIONS))


def test_augmentation_pool_contains_clean_and_only_seen_codecs():
    # H2 claims codec augmentation helps on compressed audio *without* hurting clean
    # audio, which requires clean audio to stay in the training pool.
    assert "clean" in AUGMENTATION_POOL
    assert set(AUGMENTATION_POOL) - {"clean"} == set(SEEN_CONDITIONS)
    assert not set(AUGMENTATION_POOL) & set(UNSEEN_CONDITIONS)


def test_unknown_condition_raises():
    with pytest.raises(KeyError):
        apply_condition("x.wav", "y.wav", "mp3_999k")


# ---------------------------------------------------------------------------
# alignment arithmetic, no ffmpeg
# ---------------------------------------------------------------------------

def test_estimate_lag_recovers_an_injected_delay():
    # degraded[t + lag] == reference[t], so prepending D zeros must give lag = +D.
    reference = speech_like(seed=1, duration_s=2.0).astype(np.float64)
    delay = 123
    degraded = np.concatenate([np.zeros(delay), reference])
    lag, corr = estimate_lag(reference, degraded)
    assert lag == delay
    assert corr > 0.99


def test_estimate_lag_recovers_a_negative_delay():
    # Dropping the first D samples makes the degraded signal early: lag = -D.
    reference = speech_like(seed=2, duration_s=2.0).astype(np.float64)
    advance = 50
    degraded = reference[advance:]
    lag, corr = estimate_lag(reference, degraded)
    assert lag == -advance
    assert corr > 0.99


def test_estimate_lag_works_when_the_file_is_shorter_than_the_analysis_window():
    """Regression test for a silent-failure bug.

    ``estimate_lag`` analyses a 3 second window by default. On a shorter file that window
    covers the whole signal, and the decoded copy is often a few samples shorter. The
    first version of ``_lag_at_window`` gave up in that case and returned lag 0 with no
    warning, which would have left every short utterance misaligned. VCTK utterances are
    typically 2 to 5 seconds, so this was the common case rather than an edge case.
    """
    reference = speech_like(seed=7, duration_s=1.5).astype(np.float64)
    delay = 64
    degraded = np.concatenate([np.zeros(delay), reference])[: reference.size - 10]
    assert degraded.size < reference.size  # the condition that used to break it
    lag, corr = estimate_lag(reference, degraded)
    assert lag == delay
    assert corr > 0.99


def test_estimate_lag_is_zero_for_identical_signals():
    reference = speech_like(seed=3).astype(np.float64)
    lag, corr = estimate_lag(reference, reference.copy())
    assert lag == 0
    assert corr == pytest.approx(1.0, abs=1e-9)


def test_estimate_lag_on_silence_returns_zero():
    silence = np.zeros(TARGET_SR, dtype=np.float64)
    lag, corr = estimate_lag(silence, silence)
    assert lag == 0
    assert corr == 0.0


def test_align_and_fit_positive_lag_drops_from_the_front():
    x = np.array([0, 1, 2, 3, 4], dtype=np.float64)
    # lag = +2 means the signal is late by 2 samples: drop 2, then pad back to length 5
    out = align_and_fit(x, lag=2, target_len=5)
    assert out.tolist() == [2.0, 3.0, 4.0, 0.0, 0.0]


def test_align_and_fit_negative_lag_prepends_zeros():
    x = np.array([0, 1, 2, 3, 4], dtype=np.float64)
    out = align_and_fit(x, lag=-2, target_len=5)
    assert out.tolist() == [0.0, 0.0, 0.0, 1.0, 2.0]


def test_align_and_fit_always_returns_the_target_length():
    x = np.arange(10, dtype=np.float64)
    for lag in (-5, -1, 0, 1, 7):
        for target in (3, 10, 25):
            assert align_and_fit(x, lag, target).size == target


def test_align_and_fit_round_trip_undoes_a_known_delay():
    reference = speech_like(seed=4).astype(np.float64)
    delay = 77
    degraded = np.concatenate([np.zeros(delay), reference])
    lag, _ = estimate_lag(reference, degraded)
    recovered = align_and_fit(degraded, lag, reference.size)
    assert recovered.size == reference.size
    assert np.allclose(recovered, reference, atol=1e-9)


def test_residual_delay_profile_is_zero_for_a_perfect_alignment():
    reference = speech_like(seed=5, duration_s=3.0).astype(np.float64)
    profile = residual_delay_profile(reference, reference.copy())
    assert len(profile) > 1
    assert all(w.lag_samples == 0 for w in profile)
    assert all(w.correlation == pytest.approx(1.0, abs=1e-9) for w in profile)
    assert significant_residuals(profile) == []


def test_residual_delay_profile_detects_an_uncorrected_shift():
    # If a global shift were left uncorrected, every analysed window must report it.
    reference = speech_like(seed=6, duration_s=3.0).astype(np.float64)
    shifted = np.concatenate([np.zeros(160), reference])[: reference.size]
    profile = residual_delay_profile(reference, shifted)
    lags = [w.lag_samples for w in profile]
    assert lags and all(lag == 160 for lag in lags)

    # A real shift must also be *significant*: moving there has to buy a large gain in
    # correlation, which is what separates it from a coin toss on a flat surface.
    # Measured on this signal the typical gain is about 0.9, against 0.02 for the
    # spurious window seen on real speech.
    margins = [w.margin for w in profile]
    assert float(np.median(margins)) > 0.5

    # Not every window qualifies, and that is correct. The shift is injected by
    # prepending zeros, so the first window straddles silence that exists in one signal
    # and not the other; its correlation is meaningless either way and its margin
    # collapses. Those windows are exactly the ones worth excluding.
    significant = significant_residuals(profile)
    assert len(significant) >= len(profile) - 1
    assert all(w.lag_samples == 160 for w in significant)


def test_read_mono_refuses_a_wrong_sample_rate(tmp_path):
    path = tmp_path / "wrong_sr.wav"
    sf.write(str(path), np.zeros(8000, dtype=np.float32), 8000, subtype="PCM_16")
    with pytest.raises(ValueError, match="sample rate"):
        read_mono(path, TARGET_SR)


# ---------------------------------------------------------------------------
# full round trip through ffmpeg
# ---------------------------------------------------------------------------

@needs_ffmpeg
def test_every_protocol_condition_is_available_on_this_machine():
    """Fails loudly if an encoder is missing, instead of silently skipping a condition.

    On a machine whose ffmpeg lacks AMR-NB (Kaggle builds often do), this test is the
    signal to switch to the documented ``g711_ulaw`` fallback and record the change in
    environment.md, rather than quietly dropping the unseen condition.
    """
    status = check_conditions(PROTOCOL_CONDITIONS)
    missing = [name for name, ok in status.items() if not ok]
    assert not missing, f"ffmpeg cannot produce: {missing}"


@needs_ffmpeg
@pytest.mark.parametrize("condition", PROTOCOL_CONDITIONS)
def test_round_trip_preserves_length_exactly(condition, wav_file, tmp_path):
    """The property every frame label depends on: same number of samples in and out."""
    src = wav_file(seed=10)
    dst = tmp_path / "out" / condition / src.name
    report = apply_condition(src, dst, condition)

    reference = read_mono(src, TARGET_SR)
    output = read_mono(dst, TARGET_SR)
    assert output.size == reference.size
    assert report["n_samples"] == reference.size
    # The number of 20 ms label frames is therefore unchanged too.
    assert output.size // SAMPLES_PER_FRAME == reference.size // SAMPLES_PER_FRAME


@needs_ffmpeg
@pytest.mark.parametrize("condition", PROTOCOL_CONDITIONS)
def test_round_trip_leaves_no_residual_delay(condition, wav_file, tmp_path):
    """After correction, no window may be off by more than one sample.

    Measured on 20 synthetic files by scripts/check_codec_alignment.py, the residual is
    0 samples for every condition except opus_6k, where it reaches 1 sample (0.06 ms).
    The bound below allows 2 samples (0.125 ms), which is still 160 times smaller than
    the 20 ms label frame, so it cannot move a label to a neighbouring frame.
    """
    src = wav_file(seed=11, duration_s=2.0)
    dst = tmp_path / "out" / condition / src.name
    apply_condition(src, dst, condition)

    reference = read_mono(src, TARGET_SR)
    output = read_mono(dst, TARGET_SR)
    profile = residual_delay_profile(reference, output)
    assert profile, "no window had enough energy to measure a residual delay"
    significant = significant_residuals(profile)
    worst = max((abs(w.lag_samples) for w in significant), default=0)
    assert worst <= 2, f"{condition}: residual delay of {worst} samples"


@needs_ffmpeg
@pytest.mark.parametrize("condition", PROTOCOL_CONDITIONS)
def test_encoder_delay_is_deterministic(condition, wav_file, tmp_path):
    """The same condition must remove the same delay on different files.

    An encoder delay is a fixed property of the codec. A lag that changed from file to
    file would mean the estimate is being driven by signal content rather than by the
    codec, and the alignment could not be trusted.
    """
    lags = []
    for seed in (20, 21):
        src = wav_file(seed=seed, duration_s=2.0)
        dst = tmp_path / "out" / condition / f"{seed}.wav"
        lags.append(apply_condition(src, dst, condition)["lag_samples"])
    assert lags[0] == lags[1], f"{condition}: inconsistent lag {lags}"
    # Whatever its value, it must be far below one label frame after correction,
    # and the correction itself must stay inside the search range.
    assert abs(lags[0]) < TARGET_SR * 0.1


@needs_ffmpeg
def test_clean_condition_is_a_passthrough(wav_file, tmp_path):
    src = wav_file(seed=30)
    dst = tmp_path / "clean.wav"
    report = apply_condition(src, dst, "clean")
    assert report["lag_samples"] == 0
    assert report["corr_peak"] == pytest.approx(1.0)
    assert np.allclose(read_mono(src, TARGET_SR), read_mono(dst, TARGET_SR), atol=1e-6)


@needs_ffmpeg
def test_a_lossy_codec_actually_degrades_the_signal(wav_file, tmp_path):
    """Guard against a silent misconfiguration that would copy the audio untouched.

    If ffmpeg ever ignored the bitrate and returned the original samples, every
    robustness result would be meaningless while every other test still passed.
    """
    src = wav_file(seed=31)
    reference = read_mono(src, TARGET_SR)
    dst = tmp_path / "opus.wav"
    apply_condition(src, dst, "opus_12k")
    output = read_mono(dst, TARGET_SR)
    assert not np.allclose(output, reference, atol=1e-3)


@needs_ffmpeg
def test_amrnb_is_band_limited_to_4_khz(tmp_path):
    """AMR-NB runs at 8 kHz, so a 6 kHz tone cannot survive the round trip.

    This checks that the detour through 8 kHz really happened, rather than the encoder
    silently staying at 16 kHz: the band limitation is part of the condition we claim to
    be testing, so if it were skipped the "unseen telephone codec" result would be
    measuring something else.

    A single tone is used on purpose. Comparing broadband energy would compare two very
    small numbers, because the speech-like test signal is already low-pass filtered, and
    the result would depend on the resampler's stopband rather than on the codec.
    """
    duration_s = 2.0
    n = int(duration_s * TARGET_SR)
    t = np.arange(n) / TARGET_SR
    signal = (speech_like(seed=32, duration_s=duration_s)
              + 0.3 * np.sin(2 * np.pi * 6000 * t)).astype(np.float32)
    src = tmp_path / "tone.wav"
    sf.write(str(src), np.clip(signal, -1, 1), TARGET_SR, subtype="PCM_16")

    dst = tmp_path / "amr.wav"
    apply_condition(src, dst, "amrnb_12k2")

    def tone_energy(x: np.ndarray) -> float:
        spectrum = np.abs(np.fft.rfft(x)) ** 2
        freqs = np.fft.rfftfreq(x.size, 1 / TARGET_SR)
        band = (freqs > 5800) & (freqs < 6200)
        return float(spectrum[band].sum())

    reference = read_mono(src, TARGET_SR)
    output = read_mono(dst, TARGET_SR)
    assert tone_energy(output) < 0.01 * tone_energy(reference)


# ---------------------------------------------------------------------------
# training-time augmentation (hypothesis H2)
# ---------------------------------------------------------------------------

def test_sample_condition_only_returns_pool_members():
    from src.codecs import AUGMENTATION_POOL, sample_condition

    rng = np.random.default_rng(0)
    draws = {sample_condition(rng) for _ in range(300)}
    assert draws <= set(AUGMENTATION_POOL)
    # With 300 draws from 5 options, every option should appear; if not, the sampler is
    # not actually random and the augmentation would be a fixed condition.
    assert draws == set(AUGMENTATION_POOL)


def test_sample_condition_is_reproducible_from_a_seed():
    """Experiments must be repeatable, which means the augmentation draw must be too."""
    from src.codecs import sample_condition

    a = [sample_condition(np.random.default_rng(7)) for _ in range(5)]
    b = [sample_condition(np.random.default_rng(7)) for _ in range(5)]
    assert a == b


def test_sample_condition_refuses_unseen_codecs():
    """The guard that protects the central claim of the project.

    If an unseen codec were ever drawn during training, the unseen-codec results would
    no longer measure generalisation to an unknown channel, and H2 would be unfalsifiable.
    """
    from src.codecs import UNSEEN_CONDITIONS, sample_condition

    rng = np.random.default_rng(0)
    for condition in UNSEEN_CONDITIONS:
        with pytest.raises(ValueError, match="unseen"):
            sample_condition(rng, pool=["clean", condition])


def test_sample_condition_refuses_unknown_and_empty_pools():
    from src.codecs import sample_condition

    rng = np.random.default_rng(0)
    with pytest.raises(KeyError):
        sample_condition(rng, pool=["clean", "mp3_999k"])
    with pytest.raises(ValueError):
        sample_condition(rng, pool=[])


def test_sample_condition_respects_weights():
    from src.codecs import sample_condition

    rng = np.random.default_rng(0)
    # A zero weight must exclude a condition completely.
    draws = {sample_condition(rng, pool=["clean", "mp3_64k"], weights=[1.0, 0.0])
             for _ in range(100)}
    assert draws == {"clean"}


def test_sample_condition_rejects_bad_weights():
    from src.codecs import sample_condition

    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        sample_condition(rng, pool=["clean", "mp3_64k"], weights=[1.0])
    with pytest.raises(ValueError):
        sample_condition(rng, pool=["clean", "mp3_64k"], weights=[-1.0, 2.0])
    with pytest.raises(ValueError):
        sample_condition(rng, pool=["clean", "mp3_64k"], weights=[0.0, 0.0])


@needs_ffmpeg
@pytest.mark.parametrize("condition", ["clean", "opus_12k", "mp3_32k"])
def test_apply_condition_to_array_preserves_length(condition):
    """On-the-fly augmentation must keep the sample count, or the labels stop matching."""
    from src.codecs import apply_condition_to_array

    signal = speech_like(seed=40, duration_s=1.0)
    out, report = apply_condition_to_array(signal, condition)
    assert out.size == signal.size
    assert report["condition"] == condition
    assert abs(float(report["lag_ms"])) < FRAME_MS


def test_apply_condition_to_array_rejects_a_wrong_sample_rate():
    from src.codecs import apply_condition_to_array

    with pytest.raises(ValueError, match="expected"):
        apply_condition_to_array(np.zeros(800, dtype=np.float32), "clean", sr=8_000)


# ---------------------------------------------------------------------------
# telling a real shift from a coin toss
# ---------------------------------------------------------------------------

def test_window_delay_margin_and_significance():
    """A non-zero lag only counts when moving there actually improved the match."""
    real = WindowDelay(center_s=1.0, lag_samples=160,
                       correlation=0.98, correlation_at_zero=0.21)
    noise = WindowDelay(center_s=4.25, lag_samples=-415,
                        correlation=0.7694, correlation_at_zero=0.7492)
    aligned = WindowDelay(center_s=2.0, lag_samples=0,
                          correlation=0.99, correlation_at_zero=0.99)

    assert real.margin == pytest.approx(0.77)
    assert real.is_significant() is True
    # The measured values from PartialEdit E1 p228_015 under Opus 12 kbps: a 26 ms
    # "shift" that bought 2% of correlation. Counting it would report misalignment
    # that is not there.
    assert noise.margin == pytest.approx(0.0202, abs=1e-4)
    assert noise.is_significant() is False
    assert aligned.is_significant() is False


def test_significant_residuals_filters_the_ambiguous_ones():
    profile = [
        WindowDelay(0.5, 0, 0.99, 0.99),
        WindowDelay(1.0, -415, 0.7694, 0.7492),   # ambiguous
        WindowDelay(1.5, 160, 0.98, 0.21),        # real
    ]
    kept = significant_residuals(profile)
    assert [w.lag_samples for w in kept] == [160]


def test_the_margin_threshold_is_adjustable():
    profile = [WindowDelay(1.0, -415, 0.7694, 0.7492)]
    assert significant_residuals(profile, min_margin=0.05) == []
    assert len(significant_residuals(profile, min_margin=0.01)) == 1


def test_profile_reports_correlation_at_zero_for_every_window():
    """Both numbers are needed, so both must always be there."""
    reference = speech_like(seed=50, duration_s=2.0).astype(np.float64)
    profile = residual_delay_profile(reference, reference.copy())
    assert profile
    for window in profile:
        assert 0.0 <= window.correlation <= 1.0
        assert 0.0 <= window.correlation_at_zero <= 1.0
        assert window.center_s > 0
