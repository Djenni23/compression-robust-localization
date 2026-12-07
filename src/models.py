"""WavLM frame geometry, and the frame-level localizer built on top of it.

Part 1, the geometry
--------------------
WavLM (like wav2vec2) turns waveform samples into frames with a stack of strided 1-D
convolutions. Two numbers come out of that stack:

* **total stride = 320 samples = 20.0 ms at 16 kHz.** This is a lucky match: it is
  exactly the label resolution of PartialEdit and PartialSpoof, so one encoder frame
  corresponds to one label frame with no resampling of the labels.
* **receptive field = 400 samples = 25.0 ms.** This is *not* 320, and that is where the
  trap is. A frame needs a full 400-sample window to exist, so the encoder generally
  produces one frame *fewer* than ``n_samples // 320``. For one second of audio there are
  50 label frames but only 49 encoder frames.

  The gap is not always 1. It is 1 when ``n_samples % 320 < 80`` and 0 otherwise, because
  a leftover tail of at least 80 samples is enough to complete one more 400-sample
  window. That is why :func:`align_encoder_to_labels` takes a ``min`` of the two counts
  instead of subtracting a constant.

If that off-by-one is ignored, every label is shifted by one frame relative to the
encoder output, and the shift is silent: the tensors still broadcast, training still
runs, and the boundary error is simply wrong by 20 ms everywhere.

The geometry functions are pure arithmetic, so they can be unit tested with no model
download. ``scripts/check_wavlm_frames.py`` checks them against the real downloaded
checkpoint and fails loudly if a checkpoint ever uses a different convolution stack.

Part 2, the localizer
---------------------
:class:`WavLMLocalizer` is a WavLM encoder plus a per-frame binary classifier. It covers
both the simple baseline of the protocol (frozen encoder, single linear layer) and the
stronger variants (small MLP head, learned layer weights, fine-tuned encoder), so that
the ablation compares configurations of one model rather than different codebases.

Two defaults in the published WavLM config are deliberately turned **off** here, because
leaving them on would quietly corrupt frame-level training:

* ``apply_spec_augment=True`` with ``mask_time_length=10``. In training mode WavLM masks
  spans of 10 consecutive frames, which is **200 ms**. The edited segments this project
  has to localize are themselves roughly 200 to 600 ms, so this masking would erase
  exactly the evidence the model is supposed to find, while the labels kept claiming it
  was there.
* ``layerdrop=0.05``, which randomly skips transformer layers during training and makes
  the representation non-deterministic.

Both only activate in training mode, so they are also the reason :meth:`train` keeps a
frozen encoder in eval mode: a "frozen" encoder left in training mode is not frozen at
all, it is a noisy feature extractor.
"""

from __future__ import annotations

import contextlib
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16_000
FRAME_MS = 20.0
SAMPLES_PER_LABEL_FRAME = int(SAMPLE_RATE * FRAME_MS / 1000)  # 320

DEFAULT_ENCODER = "microsoft/wavlm-base-plus"

# Convolutional feature extractor of wavlm-base-plus and wavlm-large. Identical in both,
# which is why moving from Base+ to Large does not change any of this alignment logic.
# These are defaults, not assumptions: scripts/check_wavlm_frames.py reads the real
# values from the downloaded config and refuses to continue if they differ.
CONV_KERNELS: Tuple[int, ...] = (10, 3, 3, 3, 3, 2, 2)
CONV_STRIDES: Tuple[int, ...] = (5, 2, 2, 2, 2, 2, 2)


# ===========================================================================
# Part 1: geometry (pure arithmetic, no torch needed to reason about it)
# ===========================================================================

def total_stride(strides: Sequence[int] = CONV_STRIDES) -> int:
    """Samples between the starts of two consecutive encoder frames."""
    out = 1
    for s in strides:
        out *= s
    return out


def receptive_field(
    kernels: Sequence[int] = CONV_KERNELS,
    strides: Sequence[int] = CONV_STRIDES,
) -> int:
    """Number of input samples that one encoder frame looks at.

    Computed by walking the convolution stack backwards: a single output of the last
    layer needs ``kernel`` inputs from the layer below, each of which is ``stride``
    apart, and so on down to the waveform.
    """
    field = 1
    for kernel, stride in zip(reversed(list(kernels)), reversed(list(strides))):
        field = (field - 1) * stride + kernel
    return field


def conv_output_length(
    n_samples: int,
    kernels: Sequence[int] = CONV_KERNELS,
    strides: Sequence[int] = CONV_STRIDES,
) -> int:
    """Encoder frames produced for ``n_samples`` input samples.

    Applies the standard convolution output formula once per layer, with no padding:
    ``out = floor((in - kernel) / stride) + 1``. This is the same computation that
    transformers performs in ``_get_feat_extract_output_lengths``; the script compares
    the two so that the two never drift apart.
    """
    length = int(n_samples)
    for kernel, stride in zip(kernels, strides):
        if length < kernel:
            return 0
        length = (length - kernel) // stride + 1
    return max(0, length)


def label_num_frames(
    n_samples: int,
    samples_per_frame: int = SAMPLES_PER_LABEL_FRAME,
) -> int:
    """Number of complete 20 ms label frames in ``n_samples`` samples."""
    return int(n_samples) // samples_per_frame


def align_encoder_to_labels(
    n_samples: int,
    kernels: Sequence[int] = CONV_KERNELS,
    strides: Sequence[int] = CONV_STRIDES,
    samples_per_frame: int = SAMPLES_PER_LABEL_FRAME,
) -> Dict[str, int]:
    """Decide how many frames to keep so that encoder output and labels correspond.

    The mapping is ``encoder frame i <-> label frame i``, because both start at sample
    ``i * 320``: the stride equals the label frame length, so the starts coincide exactly
    and no interpolation is needed.

    The encoder frame also extends 80 samples (5 ms) past the end of its label frame,
    since the receptive field is 400 samples rather than 320. That is a genuine
    limitation to state in the paper rather than hide: each prediction sees 5 ms of the
    following label frame, so a detected boundary can legitimately arrive up to 5 ms
    early. It is a quarter of one frame and it is identical in every condition, so it
    cannot explain a difference between clean and compressed audio.

    Returns
    -------
    dict with
        ``n_encoder_frames``  frames the encoder will output,
        ``n_label_frames``    complete 20 ms label frames in the waveform,
        ``n_usable``          ``min`` of the two: how many frames to keep on both sides,
        ``n_labels_dropped``  label frames discarded from the end,
        ``n_encoder_dropped`` encoder frames discarded from the end.
    """
    n_encoder = conv_output_length(n_samples, kernels, strides)
    n_label = label_num_frames(n_samples, samples_per_frame)
    n_usable = min(n_encoder, n_label)
    return {
        "n_samples": int(n_samples),
        "n_encoder_frames": n_encoder,
        "n_label_frames": n_label,
        "n_usable": n_usable,
        "n_labels_dropped": n_label - n_usable,
        "n_encoder_dropped": n_encoder - n_usable,
    }


def encoder_frame_span_ms(
    frame_index: int,
    kernels: Sequence[int] = CONV_KERNELS,
    strides: Sequence[int] = CONV_STRIDES,
) -> Tuple[float, float]:
    """Time span in ms that encoder frame ``frame_index`` covers, as ``(start, end)``."""
    stride = total_stride(strides)
    field = receptive_field(kernels, strides)
    start = frame_index * stride / SAMPLE_RATE * 1000.0
    end = (frame_index * stride + field) / SAMPLE_RATE * 1000.0
    return start, end


def pad_samples_for_frames(
    n_frames: int,
    kernels: Sequence[int] = CONV_KERNELS,
    strides: Sequence[int] = CONV_STRIDES,
) -> int:
    """Smallest number of samples whose encoder output has at least ``n_frames`` frames.

    Useful when a batch must be padded so that every item yields a known frame count,
    rather than discovering the count after the forward pass.
    """
    stride = total_stride(strides)
    field = receptive_field(kernels, strides)
    if n_frames <= 0:
        return 0
    return (n_frames - 1) * stride + field


def frame_lengths(
    sample_lengths: Sequence[int],
    kernels: Sequence[int] = CONV_KERNELS,
    strides: Sequence[int] = CONV_STRIDES,
) -> List[int]:
    """Per-item encoder frame counts for a batch of unpadded sample lengths."""
    return [conv_output_length(int(n), kernels, strides) for n in sample_lengths]


def frame_mask_from_lengths(
    lengths: Sequence[int],
    n_frames: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a ``(batch, n_frames)`` mask that is 1 on real frames and 0 on padding.

    The loss must never be averaged over padded frames: with variable-length utterances
    a padded frame carries no label, and including it would make the loss depend on how
    the batch happened to be assembled.
    """
    lengths_t = torch.as_tensor(list(lengths), dtype=torch.long, device=device)
    positions = torch.arange(n_frames, device=device).unsqueeze(0)
    return (positions < lengths_t.unsqueeze(1)).to(dtype)


# ===========================================================================
# Part 2: the model
# ===========================================================================

class FrameHead(nn.Module):
    """Per-frame binary classifier on top of encoder features.

    ``hidden_dim == 0`` gives a single linear layer, which is the simple baseline of the
    protocol: frozen WavLM features plus a linear frame classifier. A positive
    ``hidden_dim`` gives the small MLP variant. Both are exposed from one class so the
    ablation changes a hyperparameter rather than a code path.

    Output is **logits**, not probabilities, so the loss can use the numerically stable
    ``binary_cross_entropy_with_logits``.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 0, dropout: float = 0.0) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        layers: List[nn.Module] = []
        if self.hidden_dim > 0:
            layers += [nn.Linear(self.input_dim, self.hidden_dim), nn.GELU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(self.hidden_dim, 1))
        else:
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(self.input_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """``(batch, frames, dim)`` features -> ``(batch, frames)`` logits."""
        return self.net(features).squeeze(-1)


class WavLMLocalizer(nn.Module):
    """WavLM encoder plus a per-frame classifier, with the frame grid kept intact.

    Parameters
    ----------
    encoder_name
        Hugging Face id, e.g. ``microsoft/wavlm-base-plus`` or ``microsoft/wavlm-large``.
    freeze_encoder
        ``True`` (default) is the lighter option the course recommends when no GPU is
        available: the encoder is a fixed feature extractor and only the head trains.
    head_hidden
        ``0`` for a linear head, a positive value for a small MLP.
    layer_aggregation
        ``"last"`` uses the final hidden state. ``"weighted"`` learns one softmax weight
        per layer and sums them, which is the standard way to use a *frozen* self-
        supervised encoder: the most useful information for a given task is usually not
        in the last layer. Which one to use is an ablation, not a guess.
    spec_augment, layerdrop
        Both default to off. See the module docstring: WavLM enables them by default and
        they would silently destroy frame-level supervision.
    """

    def __init__(
        self,
        encoder_name: str = DEFAULT_ENCODER,
        freeze_encoder: bool = True,
        head_hidden: int = 0,
        head_dropout: float = 0.0,
        layer_aggregation: str = "last",
        spec_augment: bool = False,
        layerdrop: float = 0.0,
    ) -> None:
        super().__init__()
        if layer_aggregation not in {"last", "weighted"}:
            raise ValueError(
                f"layer_aggregation must be 'last' or 'weighted', got {layer_aggregation!r}"
            )

        from transformers import AutoConfig, WavLMModel

        config = AutoConfig.from_pretrained(encoder_name)
        # Neutralise the two training-mode behaviours that would corrupt frame labels.
        config.apply_spec_augment = bool(spec_augment)
        config.layerdrop = float(layerdrop)

        self.encoder_name = encoder_name
        self.encoder = WavLMModel.from_pretrained(encoder_name, config=config)
        self.freeze_encoder = bool(freeze_encoder)
        self.layer_aggregation = layer_aggregation
        self.spec_augment = bool(spec_augment)

        hidden_size = int(config.hidden_size)
        self.hidden_size = hidden_size

        if layer_aggregation == "weighted":
            # One weight per layer, plus one for the projected conv output.
            self.layer_weights = nn.Parameter(torch.zeros(config.num_hidden_layers + 1))
        else:
            self.layer_weights = None

        self.head = FrameHead(hidden_size, head_hidden, head_dropout)

        if self.freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad_(False)
            self.encoder.eval()

        # Verify that the checkpoint really has the convolution stack this project's
        # label alignment assumes. A mismatch here would shift every label silently.
        kernels, strides = tuple(config.conv_kernel), tuple(config.conv_stride)
        if kernels != CONV_KERNELS or strides != CONV_STRIDES:
            raise ValueError(
                f"{encoder_name} has conv_kernel={kernels}, conv_stride={strides}, but "
                f"this project's frame alignment assumes {CONV_KERNELS} / {CONV_STRIDES}. "
                "Re-derive the label alignment before using this checkpoint."
            )

    # -- training mode ----------------------------------------------------

    def train(self, mode: bool = True) -> "WavLMLocalizer":
        """Put the module in training mode, but keep a frozen encoder in eval mode.

        Without this override, calling ``model.train()`` would re-enable WavLM's dropout,
        layerdrop and SpecAugment inside an encoder that is supposed to be a fixed
        feature extractor. The features would then differ from one epoch to the next and
        from training to evaluation, which is not what "frozen" means.
        """
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    # -- geometry ---------------------------------------------------------

    def n_frames_for(self, n_samples: int) -> int:
        """Number of frames this model will output for ``n_samples`` input samples."""
        return conv_output_length(n_samples)

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        head = sum(p.numel() for p in self.head.parameters())
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
            "head": head,
        }

    # -- forward ----------------------------------------------------------

    def forward(
        self,
        waveform: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run the model on a batch of waveforms.

        Parameters
        ----------
        waveform
            ``(batch, samples)`` float tensor at 16 kHz.
        attention_mask
            ``(batch, samples)`` with 1 on real samples and 0 on padding. Pass it
            whenever the batch contains utterances of different lengths; omit it only
            when every item has the same length.

        Returns
        -------
        dict with
            ``logits``        ``(batch, frames)`` per-frame logits for "manipulated",
            ``frame_mask``    ``(batch, frames)`` 1 on real frames, 0 on padded frames,
            ``frame_lengths`` ``(batch,)`` number of real frames per item.
        """
        if waveform.dim() != 2:
            raise ValueError(f"waveform must be (batch, samples), got {tuple(waveform.shape)}")

        need_hidden_states = self.layer_aggregation == "weighted"

        # With a frozen encoder nothing downstream of it needs gradients, so skipping the
        # graph saves a large amount of memory and time. The layer weights, which are
        # trainable, are applied *outside* this block so they still receive gradients.
        context = torch.no_grad() if self.freeze_encoder else contextlib.nullcontext()
        with context:
            encoded = self.encoder(
                waveform,
                attention_mask=attention_mask,
                output_hidden_states=need_hidden_states,
            )

        if need_hidden_states:
            stacked = torch.stack(encoded.hidden_states, dim=0)  # (L+1, B, T, D)
            weights = F.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
            features = (stacked * weights).sum(dim=0)
        else:
            features = encoded.last_hidden_state

        logits = self.head(features)
        n_frames = logits.shape[1]

        if attention_mask is None:
            lengths = torch.full(
                (waveform.shape[0],), n_frames, dtype=torch.long, device=logits.device
            )
            frame_mask = torch.ones_like(logits)
        else:
            sample_lengths = attention_mask.sum(dim=-1).tolist()
            lengths_list = frame_lengths(sample_lengths)
            # An item can never have more real frames than the padded batch provides.
            lengths_list = [min(n, n_frames) for n in lengths_list]
            lengths = torch.as_tensor(lengths_list, dtype=torch.long, device=logits.device)
            frame_mask = frame_mask_from_lengths(
                lengths_list, n_frames, device=logits.device, dtype=logits.dtype
            )

        return {"logits": logits, "frame_mask": frame_mask, "frame_lengths": lengths}

    @torch.no_grad()
    def predict_scores(
        self,
        waveform: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Probabilities of "manipulated" per frame, for use with :mod:`src.metrics`.

        Runs in eval mode and restores the previous mode afterwards, so that calling it
        in the middle of training cannot leave the model in the wrong state.
        """
        was_training = self.training
        self.eval()
        try:
            out = self.forward(waveform, attention_mask)
            out["scores"] = torch.sigmoid(out["logits"])
        finally:
            self.train(was_training)
        return out


# ===========================================================================
# loss
# ===========================================================================

def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    pos_weight: Optional[torch.Tensor | float] = None,
) -> torch.Tensor:
    """Binary cross-entropy over real frames only.

    Parameters
    ----------
    logits, targets, mask
        All ``(batch, frames)``. ``targets`` holds 0/1 labels; ``mask`` is 1 on real
        frames. The returned loss is the mean over real frames, so it does not depend on
        how much padding a batch happened to contain.
    pos_weight
        Weight applied to the positive (manipulated) class. Edited regions cover a small
        fraction of each utterance, so without a weight the model can reach a very low
        loss by predicting "genuine" everywhere. Set it from the training split's actual
        class ratio and record the value in the experiment config, since it changes the
        operating point and therefore every threshold-dependent metric.
    """
    if logits.shape != targets.shape:
        raise ValueError(
            f"logits {tuple(logits.shape)} and targets {tuple(targets.shape)} must match"
        )
    weight = None
    if pos_weight is not None:
        weight = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)

    per_frame = F.binary_cross_entropy_with_logits(
        logits, targets.to(logits.dtype), reduction="none", pos_weight=weight
    )
    if mask is None:
        return per_frame.mean()
    if mask.shape != logits.shape:
        raise ValueError(
            f"mask {tuple(mask.shape)} and logits {tuple(logits.shape)} must match"
        )
    mask = mask.to(per_frame.dtype)
    denominator = mask.sum().clamp(min=1.0)
    return (per_frame * mask).sum() / denominator


def positive_class_weight(n_positive: int, n_total: int) -> float:
    """``pos_weight`` that balances the two classes: negatives per positive.

    Returns 1.0 when there are no positives, rather than dividing by zero, so that a
    degenerate split fails visibly later instead of producing ``inf`` here.
    """
    n_negative = max(0, int(n_total) - int(n_positive))
    if n_positive <= 0:
        return 1.0
    return n_negative / n_positive
