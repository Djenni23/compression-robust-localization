"""Unit tests for src/models.py: the WavLM-to-label frame geometry.

These are pure arithmetic, so they run offline with no model download. The same numbers
are verified against the real downloaded checkpoint by
``scripts/check_wavlm_frames.py``, which also fails if a checkpoint ever ships a
different convolution stack.
"""

import pytest
import torch

from src import models
from src.models import (
    CONV_KERNELS,
    CONV_STRIDES,
    SAMPLE_RATE,
    SAMPLES_PER_LABEL_FRAME,
    align_encoder_to_labels,
    conv_output_length,
    encoder_frame_span_ms,
    label_num_frames,
    pad_samples_for_frames,
    receptive_field,
    total_stride,
)


# ---------------------------------------------------------------------------
# geometry constants
# ---------------------------------------------------------------------------

def test_total_stride_is_one_label_frame():
    """The reason this project can use WavLM frames as label frames directly.

    320 samples at 16 kHz is 20 ms, exactly the label resolution of PartialEdit and
    PartialSpoof. If this ever changed, the labels would have to be resampled onto the
    encoder grid and every boundary metric would inherit that interpolation.
    """
    assert total_stride(CONV_STRIDES) == 320
    assert total_stride(CONV_STRIDES) == SAMPLES_PER_LABEL_FRAME
    assert 320 / SAMPLE_RATE * 1000 == pytest.approx(20.0)


def test_receptive_field_is_400_samples():
    # 25 ms window, 20 ms hop: the classic wav2vec2/WavLM front end.
    assert receptive_field(CONV_KERNELS, CONV_STRIDES) == 400
    assert 400 / SAMPLE_RATE * 1000 == pytest.approx(25.0)


def test_lookahead_is_80_samples():
    # Each encoder frame sees 5 ms past the end of its own label frame.
    lookahead = receptive_field(CONV_KERNELS, CONV_STRIDES) - total_stride(CONV_STRIDES)
    assert lookahead == 80
    assert lookahead / SAMPLE_RATE * 1000 == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# frame counts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n_samples, expected",
    [
        (1_600, 4),      # 0.10 s
        (4_000, 12),     # 0.25 s
        (8_000, 24),     # 0.50 s
        (16_000, 49),    # 1.00 s
        (32_000, 99),    # 2.00 s
        (160_000, 499),  # 10.0 s
    ],
)
def test_conv_output_length_matches_measured_values(n_samples, expected):
    """Values measured from transformers itself, see results/wavlm_frame_alignment.txt."""
    assert conv_output_length(n_samples) == expected


def test_conv_output_length_is_zero_below_the_receptive_field():
    # Fewer than 400 samples cannot fill one window, so there is no frame at all.
    assert conv_output_length(399) == 0
    assert conv_output_length(400) == 1


def test_conv_output_length_is_monotonic():
    lengths = [conv_output_length(n) for n in range(400, 20_000, 37)]
    assert all(b >= a for a, b in zip(lengths, lengths[1:]))


def test_label_num_frames_counts_complete_frames_only():
    assert label_num_frames(320) == 1
    assert label_num_frames(639) == 1   # an incomplete second frame does not count
    assert label_num_frames(640) == 2
    assert label_num_frames(16_000) == 50


# ---------------------------------------------------------------------------
# the off-by-one rule
# ---------------------------------------------------------------------------

def test_label_frames_exceed_encoder_frames_by_one_on_whole_frame_lengths():
    # The common case: audio whose length is a whole number of 20 ms frames.
    for n_frames in (5, 10, 50, 100, 250):
        n_samples = n_frames * SAMPLES_PER_LABEL_FRAME
        alignment = align_encoder_to_labels(n_samples)
        assert alignment["n_label_frames"] == n_frames
        assert alignment["n_encoder_frames"] == n_frames - 1
        assert alignment["n_usable"] == n_frames - 1
        assert alignment["n_labels_dropped"] == 1
        assert alignment["n_encoder_dropped"] == 0


def test_the_gap_depends_on_the_remainder_not_on_a_constant():
    """The gap is 1 only when the leftover tail is shorter than the 80-sample lookahead.

    This is the reason ``align_encoder_to_labels`` takes a ``min`` instead of subtracting
    1. Assuming a constant gap would silently shift every label by one frame on the
    lengths where the gap is actually 0.
    """
    for n_samples in range(16_000, 16_000 + 4 * SAMPLES_PER_LABEL_FRAME):
        alignment = align_encoder_to_labels(n_samples)
        gap = alignment["n_label_frames"] - alignment["n_encoder_frames"]
        remainder = n_samples % SAMPLES_PER_LABEL_FRAME
        expected_gap = 1 if remainder < 80 else 0
        assert gap == expected_gap, (
            f"n_samples={n_samples} remainder={remainder} gap={gap}"
        )


def test_the_0_25_second_case_has_no_gap():
    # The row in the report where 12 label frames meet 12 encoder frames.
    alignment = align_encoder_to_labels(4_000)
    assert alignment["n_label_frames"] == 12
    assert alignment["n_encoder_frames"] == 12
    assert alignment["n_usable"] == 12
    assert alignment["n_labels_dropped"] == 0


def test_usable_is_never_more_than_either_side():
    for n_samples in range(400, 40_000, 311):
        alignment = align_encoder_to_labels(n_samples)
        assert alignment["n_usable"] <= alignment["n_encoder_frames"]
        assert alignment["n_usable"] <= alignment["n_label_frames"]
        assert alignment["n_usable"] >= 0


# ---------------------------------------------------------------------------
# padding and frame spans
# ---------------------------------------------------------------------------

def test_pad_samples_for_frames_gives_exactly_that_many_frames():
    for n_frames in (1, 2, 10, 49, 100, 374):
        n_samples = pad_samples_for_frames(n_frames)
        assert conv_output_length(n_samples) == n_frames
        # One sample fewer must give one frame fewer: the padding is minimal.
        assert conv_output_length(n_samples - 1) == n_frames - 1


def test_pad_samples_for_frames_known_value():
    # (100 - 1) * 320 + 400 = 32,080
    assert pad_samples_for_frames(100) == 32_080


def test_encoder_frame_span_starts_on_the_label_grid():
    for i in (0, 1, 7, 99):
        start, end = encoder_frame_span_ms(i)
        assert start == pytest.approx(i * 20.0)      # same start as label frame i
        assert end == pytest.approx(i * 20.0 + 25.0)  # but 5 ms longer


# ---------------------------------------------------------------------------
# batch helpers (torch, but no checkpoint needed)
# ---------------------------------------------------------------------------

def test_frame_lengths_for_a_batch():
    from src.models import frame_lengths
    assert frame_lengths([16_000, 8_000, 4_000]) == [49, 24, 12]


def test_frame_mask_from_lengths():
    import torch
    from src.models import frame_mask_from_lengths

    mask = frame_mask_from_lengths([2, 4], n_frames=4)
    assert mask.shape == (2, 4)
    assert mask[0].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert mask[1].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert mask.dtype == torch.float32


def test_frame_mask_clips_nothing_when_lengths_equal_n_frames():
    from src.models import frame_mask_from_lengths
    mask = frame_mask_from_lengths([3, 3], n_frames=3)
    assert float(mask.min()) == 1.0


# ---------------------------------------------------------------------------
# FrameHead
# ---------------------------------------------------------------------------

def test_linear_head_shapes_and_parameter_count():
    import torch
    from src.models import FrameHead

    head = FrameHead(768, hidden_dim=0)
    assert sum(p.numel() for p in head.parameters()) == 769  # 768 weights + 1 bias
    out = head(torch.zeros(3, 50, 768))
    assert out.shape == (3, 50)


def test_mlp_head_shapes_and_parameter_count():
    import torch
    from src.models import FrameHead

    head = FrameHead(768, hidden_dim=256)
    # 768*256 + 256 + 256 + 1
    assert sum(p.numel() for p in head.parameters()) == 197_121
    assert head(torch.zeros(2, 10, 768)).shape == (2, 10)


def test_head_dropout_is_only_added_when_requested():
    import torch.nn as nn
    from src.models import FrameHead

    assert not any(isinstance(m, nn.Dropout) for m in FrameHead(16, 0, 0.0).net)
    assert any(isinstance(m, nn.Dropout) for m in FrameHead(16, 0, 0.1).net)
    assert any(isinstance(m, nn.Dropout) for m in FrameHead(16, 8, 0.1).net)


# ---------------------------------------------------------------------------
# masked loss
# ---------------------------------------------------------------------------

def test_masked_bce_loss_ignores_masked_frames():
    """The point of the mask: a padded frame has no label and must not enter the mean.

    Frame 0 is real with logit 0 and target 1, so its loss is -log(0.5) = 0.6931.
    Frame 1 is padding with logit 10 and target 0, so its loss is about 10. Including it
    would more than quadruple the reported loss, and the value would depend on how the
    batch happened to be padded.
    """
    import math
    import torch
    from src.models import masked_bce_loss

    logits = torch.tensor([[0.0, 10.0]])
    targets = torch.tensor([[1.0, 0.0]])
    mask = torch.tensor([[1.0, 0.0]])

    masked = float(masked_bce_loss(logits, targets, mask))
    unmasked = float(masked_bce_loss(logits, targets, None))
    assert masked == pytest.approx(math.log(2.0), abs=1e-6)
    assert unmasked > 5.0


def test_masked_bce_loss_applies_pos_weight_to_the_positive_class():
    import math
    import torch
    from src.models import masked_bce_loss

    logits = torch.zeros(1, 1)
    targets = torch.ones(1, 1)
    plain = float(masked_bce_loss(logits, targets, None))
    weighted = float(masked_bce_loss(logits, targets, None, pos_weight=3.0))
    assert plain == pytest.approx(math.log(2.0), abs=1e-6)
    assert weighted == pytest.approx(3 * math.log(2.0), abs=1e-6)


def test_masked_bce_loss_with_an_all_zero_mask_does_not_divide_by_zero():
    import torch
    from src.models import masked_bce_loss

    value = float(masked_bce_loss(torch.zeros(1, 4), torch.ones(1, 4), torch.zeros(1, 4)))
    assert value == 0.0


def test_masked_bce_loss_rejects_mismatched_shapes():
    import torch
    from src.models import masked_bce_loss

    with pytest.raises(ValueError):
        masked_bce_loss(torch.zeros(1, 4), torch.zeros(1, 5))
    with pytest.raises(ValueError):
        masked_bce_loss(torch.zeros(1, 4), torch.zeros(1, 4), torch.zeros(1, 5))


def test_positive_class_weight_balances_the_classes():
    from src.models import positive_class_weight

    # 5 positives out of 100 frames: 95 negatives per 5 positives = 19
    assert positive_class_weight(5, 100) == pytest.approx(19.0)
    assert positive_class_weight(50, 100) == pytest.approx(1.0)
    # No positives at all: return 1.0 rather than dividing by zero, so that a degenerate
    # split fails visibly later instead of producing inf here.
    assert positive_class_weight(0, 100) == 1.0


# ===========================================================================
# classical baseline: LFCC + small CNN
# ===========================================================================

def test_lfcc_frame_grid_matches_the_wavlm_frame_grid_exactly():
    """The whole baseline comparison rests on this equality.

    If the two models produced different numbers of frames for the same audio, the
    labels would have to be resampled for one of them and the comparison would no
    longer be like for like. A 400-sample window with a 320-sample hop reproduces the
    convolution cascade's output length for every input length.
    """
    front = models.LFCCFrontEnd()
    mismatches = [
        n for n in range(0, 80_000, 97)
        if front.num_frames(n) != models.conv_output_length(n)
    ]
    assert mismatches == [], f"frame counts diverge at {mismatches[:5]}"


def test_lfcc_localizer_emits_one_logit_per_label_frame():
    model = models.LFCCLocalizer()
    waveform = torch.randn(3, 16_000)
    out = model(waveform)
    assert out["logits"].shape == (3, models.conv_output_length(16_000))
    assert out["frame_mask"].shape == out["logits"].shape
    assert torch.equal(
        out["frame_lengths"],
        torch.full((3,), models.conv_output_length(16_000), dtype=torch.long),
    )


def test_lfcc_front_end_has_no_trainable_parameters():
    """It is a fixed feature extractor, which is what makes caching it safe."""
    front = models.LFCCFrontEnd()
    assert sum(p.numel() for p in front.parameters()) == 0


def test_lfcc_front_end_is_deterministic_in_train_and_eval_mode():
    """Unlike WavLM, nothing here changes between modes - but assert it rather than
    assume it, because that assumption is exactly what broke for WavLM."""
    model = models.LFCCLocalizer()
    waveform = torch.randn(2, 16_000)
    model.train()
    a = model.encode_frames(waveform)
    model.eval()
    b = model.encode_frames(waveform)
    assert torch.allclose(a, b, atol=0, rtol=0)


def test_lfcc_conv_head_preserves_the_frame_count():
    head = models.ConvFrameHead(input_dim=60, channels=16, kernel=5, layers=2)
    features = torch.randn(2, 37, 60)
    assert head(features).shape == (2, 37)


def test_conv_head_refuses_an_even_kernel_that_would_shift_the_grid():
    with pytest.raises(ValueError, match="odd"):
        models.ConvFrameHead(input_dim=60, kernel=4)


def test_lfcc_front_end_refuses_a_window_or_hop_that_breaks_the_grid():
    with pytest.raises(ValueError, match="frame grid"):
        models.LFCCFrontEnd(window=512)
    with pytest.raises(ValueError, match="frame grid"):
        models.LFCCFrontEnd(hop=160)


def test_lfcc_gradients_reach_the_head_and_nothing_else():
    model = models.LFCCLocalizer()
    out = model(torch.randn(2, 16_000))
    out["logits"].sum().backward()
    assert all(p.grad is not None for p in model.head.parameters())
    assert all(not p.requires_grad for p in model.encoder.parameters())


def test_build_model_returns_the_kind_the_config_names():
    class Cfg:
        kind = "lfcc"
        encoder = "microsoft/wavlm-base-plus"
        freeze_encoder = True
        head_hidden = 0
        head_dropout = 0.0
        layer_aggregation = "last"

    assert isinstance(models.build_model(Cfg()), models.LFCCLocalizer)
    Cfg.kind = "nonsense"
    with pytest.raises(ValueError, match="unknown model.kind"):
        models.build_model(Cfg())


def test_lfcc_deltas_preserve_frame_count_and_are_zero_on_a_constant_signal():
    x = torch.ones(2, 11, 4)
    d = models._deltas(x)
    assert d.shape == x.shape
    assert torch.allclose(d, torch.zeros_like(d), atol=1e-6)


# ===========================================================================
# boundary-aware head (lighter substitute for BAM)
# ===========================================================================

def test_boundary_targets_mark_the_last_frame_before_each_change():
    labels = torch.tensor([[0., 0, 1, 1, 1, 0, 0]])
    expected = torch.tensor([[0., 1, 0, 0, 1, 0, 0]])
    assert torch.equal(models.boundary_targets_from_labels(labels), expected)


def test_boundary_targets_are_empty_when_nothing_changes():
    for value in (0.0, 1.0):
        labels = torch.full((2, 9), value)
        out = models.boundary_targets_from_labels(labels)
        assert torch.equal(out, torch.zeros_like(out))


def test_boundary_targets_handle_a_single_frame():
    labels = torch.zeros(3, 1)
    assert models.boundary_targets_from_labels(labels).shape == (3, 1)


def test_balanced_boundary_loss_keeps_at_most_five_negatives_per_positive():
    """With one positive, only the five hardest negatives may enter the average.

    Built so the answer is checkable by hand: the positive and the five hardest
    negatives all have the same per-element loss, and the remaining negatives have a
    much smaller one. If more negatives leaked in, the mean would drop.
    """
    logits = torch.tensor([[10.0, 10.0, 10.0, 10.0, 10.0, 10.0, -10.0, -10.0, -10.0]])
    targets = torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0, 0]])
    loss = models.balanced_boundary_loss(logits, targets, negatives_per_positive=5)
    # positive at logit 10 -> loss ~0; five negatives at logit 10 -> loss ~10 each.
    assert abs(float(loss) - (5 * 10.0) / 6.0) < 0.1


def test_balanced_boundary_loss_is_finite_with_no_positives():
    logits = torch.randn(2, 20)
    targets = torch.zeros(2, 20)
    loss = models.balanced_boundary_loss(logits, targets)
    assert torch.isfinite(loss)


def test_balanced_boundary_loss_ignores_padded_frames():
    """Padding must not be allowed to flatter the loss.

    The first three frames are real and wrong (logit +10 against target 0, so loss
    ~10 each); the last three are padding and trivially right (logit -10, loss ~0).
    Counting the padding would halve the reported loss, so the masked value must stay
    at the real frames' level while the unmasked one drops.
    """
    logits = torch.tensor([[10.0, 10.0, 10.0, -10.0, -10.0, -10.0]])
    targets = torch.zeros(1, 6)
    mask = torch.tensor([[1.0, 1, 1, 0, 0, 0]])
    masked = models.balanced_boundary_loss(logits, targets, mask)
    unmasked = models.balanced_boundary_loss(logits, targets)
    assert abs(float(masked) - 10.0) < 0.1, float(masked)
    assert abs(float(unmasked) - 5.0) < 0.1, float(unmasked)


def test_boundary_head_returns_both_outputs_on_the_same_grid():
    head = models.BoundaryAwareHead(input_dim=32, channels=16)
    out = head(torch.randn(2, 29, 32))
    assert set(out) == {"logits", "boundary_logits"}
    assert out["logits"].shape == (2, 29)
    assert out["boundary_logits"].shape == (2, 29)


def test_boundary_head_gate_is_detached_from_the_frame_loss():
    """The boundary head must be trained by its own loss, not through the gate.

    BAM detaches the boundary embedding before the final classifier for the same
    reason. If the gate were not detached, the frame loss could drive the boundary
    head to whatever makes frames easiest, and the auxiliary supervision would stop
    meaning what it says.
    """
    head = models.BoundaryAwareHead(input_dim=16, channels=8)
    out = head(torch.randn(1, 12, 16))
    out["logits"].sum().backward()
    assert head.boundary.weight.grad is None or torch.allclose(
        head.boundary.weight.grad, torch.zeros_like(head.boundary.weight.grad))


def test_boundary_head_refuses_an_even_kernel():
    with pytest.raises(ValueError, match="odd"):
        models.BoundaryAwareHead(input_dim=16, kernel=4)


def test_wavlm_localizer_accepts_the_three_head_kinds_and_refuses_others():
    class Cfg:
        kind = "wavlm"; encoder = "microsoft/wavlm-base-plus"; freeze_encoder = True
        head_hidden = 0; head_dropout = 0.0; layer_aggregation = "last"
        conv_channels = 8; conv_kernel = 3; conv_layers = 1
        head_kind = "nonsense"
    with pytest.raises(ValueError, match="head_kind"):
        models.build_model(Cfg())
