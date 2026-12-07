"""Tests for WavLMLocalizer that need the real checkpoint.

These are slower than the rest of the suite because they load 94 million parameters, so
they are separated from the pure-arithmetic tests in ``test_models.py``. The checkpoint
is loaded once for the whole module.

If the checkpoint cannot be loaded (no network and nothing cached), the whole module
skips rather than failing: a missing download is not a broken implementation.
"""

import numpy as np
import pytest
import torch

from src.models import (
    SAMPLE_RATE,
    WavLMLocalizer,
    conv_output_length,
    masked_bce_loss,
)


@pytest.fixture(scope="module")
def model():
    try:
        return WavLMLocalizer(freeze_encoder=True, head_hidden=0).eval()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"wavlm-base-plus not available: {type(exc).__name__}: {exc}")


def noise(n_samples: int, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.from_numpy((rng.normal(size=n_samples) * 0.3).astype(np.float32))


# ---------------------------------------------------------------------------
# freezing
# ---------------------------------------------------------------------------

def test_frozen_encoder_has_no_trainable_parameters(model):
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["head.net.0.weight", "head.net.0.bias"]


def test_linear_head_on_768_dims_has_769_parameters(model):
    counts = model.count_parameters()
    # 768 weights + 1 bias. If this number changes, the "simple baseline" of the
    # protocol is no longer what the paper will describe.
    assert counts["head"] == 769
    assert counts["trainable"] == 769
    assert counts["frozen"] == counts["total"] - 769


def test_train_keeps_a_frozen_encoder_in_eval_mode(model):
    """A frozen encoder in training mode would apply dropout, layerdrop and SpecAugment.

    WavLM ships with ``apply_spec_augment=True`` and ``mask_time_length=10`` frames, i.e.
    200 ms spans. Our edited segments are 200 to 600 ms, so that masking would remove
    the evidence while the labels still asserted it was there.
    """
    model.train()
    try:
        assert model.training is True
        assert model.encoder.training is False
        assert model.encoder.config.apply_spec_augment is False
        assert model.encoder.config.layerdrop == 0.0
    finally:
        model.eval()


def test_forward_is_deterministic_in_training_mode(model):
    model.train()
    try:
        waveform = noise(SAMPLE_RATE, seed=1).unsqueeze(0)
        with torch.no_grad():
            a = model(waveform)["logits"]
            b = model(waveform)["logits"]
        assert torch.equal(a, b)
    finally:
        model.eval()


# ---------------------------------------------------------------------------
# frame geometry on the real model
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_samples", [8_000, 16_000, 32_000, 50_720])
def test_output_frame_count_matches_the_arithmetic(model, n_samples):
    with torch.no_grad():
        logits = model(noise(n_samples).unsqueeze(0))["logits"]
    assert logits.shape == (1, conv_output_length(n_samples))


def test_n_frames_for_agrees_with_the_forward_pass(model):
    n_samples = 24_000
    with torch.no_grad():
        logits = model(noise(n_samples).unsqueeze(0))["logits"]
    assert model.n_frames_for(n_samples) == logits.shape[1]


# ---------------------------------------------------------------------------
# batching
# ---------------------------------------------------------------------------

def test_batch_position_does_not_change_the_features(model):
    """Within one batch, where an item sits must make no difference at all.

    This one is exact, so it is asserted exactly. It rules out any position-dependent
    behaviour before the next test looks at batch *size*.
    """
    a = noise(SAMPLE_RATE, seed=2)
    b = noise(SAMPLE_RATE, seed=3)
    with torch.no_grad():
        b_first = model.encoder(torch.stack([b, a])).last_hidden_state[0]
        b_second = model.encoder(torch.stack([a, b])).last_hidden_state[1]
    assert torch.equal(b_first, b_second)


def test_equal_length_batching_matches_single_item_inference(model):
    """The control that makes the padding measurement in results/model_check.txt mean
    something.

    Two different utterances of the same length, batched together, must give each item
    the features it gets alone. The agreement is not bit-exact, and that is expected:
    a batch of 2 and a batch of 1 take different matrix-multiplication kernels, so
    float32 results differ in the last digits. Measured here, that residual is about
    1e-5 in relative L2 per frame.

    What matters is the ratio to the effect we are trying to detect. The *mildest*
    padding case in ``scripts/check_model.py`` (1.25x) gives a relative error of 0.10,
    four orders of magnitude larger. So the tolerance below is loose enough to ignore
    float noise and still a hundred times tighter than the smallest padding effect.
    Asserting bit-equality here would make the test fail on a different BLAS library
    while telling us nothing about the encoder.
    """
    a = noise(SAMPLE_RATE, seed=2)
    b = noise(SAMPLE_RATE, seed=3)
    with torch.no_grad():
        batched = model.encoder(torch.stack([a, b])).last_hidden_state[0]
        alone = model.encoder(a.unsqueeze(0)).last_hidden_state[0]

    relative = (batched - alone).norm(dim=-1) / alone.norm(dim=-1)
    cosine = torch.nn.functional.cosine_similarity(batched, alone, dim=-1)
    assert float(relative.mean()) < 1e-3
    assert float(relative.max()) < 1e-3
    assert float(cosine.min()) > 0.9999


def test_single_item_inference_is_bit_reproducible(model):
    """Running the same waveform twice must give identical numbers.

    Without this, none of the comparisons above could be trusted: a difference could
    always be blamed on run-to-run variation.
    """
    a = noise(SAMPLE_RATE, seed=4)
    with torch.no_grad():
        first = model.encoder(a.unsqueeze(0)).last_hidden_state
        second = model.encoder(a.unsqueeze(0)).last_hidden_state
    assert torch.equal(first, second)


def test_frame_mask_reports_the_real_frame_count_for_a_padded_batch(model):
    n_short, n_long = SAMPLE_RATE, 2 * SAMPLE_RATE
    waveform = torch.zeros(2, n_long)
    waveform[0, :n_short] = noise(n_short, seed=4)
    waveform[1] = noise(n_long, seed=5)
    mask = torch.zeros(2, n_long, dtype=torch.long)
    mask[0, :n_short] = 1
    mask[1] = 1

    with torch.no_grad():
        out = model(waveform, attention_mask=mask)

    assert int(out["frame_lengths"][0]) == conv_output_length(n_short)
    assert int(out["frame_lengths"][1]) == conv_output_length(n_long)
    # The mask must be 1 exactly on the real frames of the short item.
    expected = conv_output_length(n_short)
    assert out["frame_mask"][0, :expected].min() == 1
    assert out["frame_mask"][0, expected:].max() == 0


def test_without_a_mask_every_frame_counts_as_real(model):
    waveform = noise(SAMPLE_RATE, seed=6).unsqueeze(0)
    with torch.no_grad():
        out = model(waveform)
    assert out["frame_mask"].min() == 1
    assert int(out["frame_lengths"][0]) == out["logits"].shape[1]


def test_forward_rejects_a_one_dimensional_waveform(model):
    with pytest.raises(ValueError, match="batch, samples"):
        model(noise(1_600))


# ---------------------------------------------------------------------------
# gradients
# ---------------------------------------------------------------------------

def test_gradients_reach_the_head_and_not_the_encoder(model):
    model.train()
    try:
        waveform = noise(SAMPLE_RATE, seed=7).unsqueeze(0)
        model.zero_grad(set_to_none=True)
        out = model(waveform)
        targets = torch.zeros_like(out["logits"])
        masked_bce_loss(out["logits"], targets, out["frame_mask"]).backward()

        assert model.head.net[0].weight.grad is not None
        encoder_with_grad = [
            name for name, p in model.encoder.named_parameters() if p.grad is not None
        ]
        assert encoder_with_grad == []
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()


# ---------------------------------------------------------------------------
# predict_scores
# ---------------------------------------------------------------------------

def test_predict_scores_returns_probabilities(model):
    with torch.no_grad():
        out = model.predict_scores(noise(SAMPLE_RATE, seed=8).unsqueeze(0))
    scores = out["scores"]
    assert scores.shape == out["logits"].shape
    assert float(scores.min()) >= 0.0
    assert float(scores.max()) <= 1.0


def test_predict_scores_restores_the_previous_training_mode(model):
    model.train()
    try:
        model.predict_scores(noise(8_000, seed=9).unsqueeze(0))
        assert model.training is True
        # and a frozen encoder is still kept in eval by our train() override
        assert model.encoder.training is False
    finally:
        model.eval()


# ---------------------------------------------------------------------------
# configuration variants
# ---------------------------------------------------------------------------

def test_invalid_layer_aggregation_is_rejected_before_any_download():
    with pytest.raises(ValueError, match="layer_aggregation"):
        WavLMLocalizer(layer_aggregation="average")


def test_weighted_layer_aggregation_trains_one_weight_per_layer():
    try:
        weighted = WavLMLocalizer(freeze_encoder=True, layer_aggregation="weighted")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"wavlm-base-plus not available: {type(exc).__name__}: {exc}")

    # 12 transformer layers plus the projected conv output.
    assert weighted.layer_weights is not None
    assert weighted.layer_weights.numel() == 13
    assert weighted.count_parameters()["trainable"] == 769 + 13

    weighted.train()
    waveform = noise(SAMPLE_RATE, seed=10).unsqueeze(0)
    weighted.zero_grad(set_to_none=True)
    out = weighted(waveform)
    masked_bce_loss(out["logits"], torch.zeros_like(out["logits"]),
                    out["frame_mask"]).backward()
    # The layer weights sit outside the no-grad encoder block precisely so that they
    # can still be learned while the encoder stays frozen.
    assert weighted.layer_weights.grad is not None
    assert float(weighted.layer_weights.grad.abs().sum()) > 0

    encoder_with_grad = [
        name for name, p in weighted.encoder.named_parameters() if p.grad is not None
    ]
    assert encoder_with_grad == []


def test_mlp_head_parameter_count():
    try:
        mlp = WavLMLocalizer(freeze_encoder=True, head_hidden=256)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"wavlm-base-plus not available: {type(exc).__name__}: {exc}")
    # 768*256 + 256 + 256*1 + 1 = 197,121
    assert mlp.count_parameters()["head"] == 197_121
