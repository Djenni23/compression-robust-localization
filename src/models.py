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
import math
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
        head_kind: str = "mlp",
        conv_channels: int = 64,
        conv_kernel: int = 5,
        conv_layers: int = 2,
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

        # "mlp" is a per-frame classifier: each prediction sees one frame, and all the
        # temporal context comes from inside the frozen encoder. "conv" adds 1-D
        # convolutions over the frame axis, so predictions can also use their
        # neighbours. Which of the two to use is an ablation, and it is the direct test
        # of whether this model's fragmented output is a missing-context problem.
        if head_kind == "mlp":
            self.head = FrameHead(hidden_size, head_hidden, head_dropout)
        elif head_kind == "conv":
            self.head = ConvFrameHead(
                hidden_size, channels=conv_channels, kernel=conv_kernel,
                layers=conv_layers, dropout=head_dropout,
            )
        elif head_kind == "boundary":
            self.head = BoundaryAwareHead(
                hidden_size, channels=conv_channels, kernel=conv_kernel,
                layers=conv_layers, dropout=head_dropout,
            )
        else:
            raise ValueError(
                f"head_kind must be 'mlp', 'conv' or 'boundary', got {head_kind!r}")
        self.head_kind = head_kind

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

        head_out = self.head(features)
        extra: Dict[str, torch.Tensor] = {}
        if isinstance(head_out, dict):
            logits = head_out["logits"]
            extra = {k: v for k, v in head_out.items() if k != "logits"}
        else:
            logits = head_out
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

        return {"logits": logits, "frame_mask": frame_mask,
                "frame_lengths": lengths, **extra}

    def encode_frames(
        self,
        waveform: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Frozen encoder features, ``(batch, frames, dim)``, with no gradient graph.

        Only valid for ``layer_aggregation="last"``: the weighted variant combines the
        whole layer stack with trainable weights, so its output cannot be cached without
        storing every layer. This refuses that case rather than returning something that
        merely has the right shape. Both localizers expose this method, which is what lets
        the training loop cache features without knowing which model it holds.
        """
        if self.layer_aggregation != "last":
            raise AssertionError(
                "encode_frames is only for layer_aggregation='last'; the weighted path "
                "must go through model(waveform) so its layer weights receive gradients"
            )
        with torch.no_grad():
            return self.encoder(waveform, attention_mask=attention_mask).last_hidden_state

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
# classical baseline: LFCC + small CNN
# ===========================================================================
#
# The protocol asks for a comparison against "at least one simple/classical model".
# Frozen WavLM plus a linear head would be a poor choice for that role: it shares the
# foundation model with the proposed method, so it measures the head, not the encoder.
# LFCC features with a small convolutional classifier is the standard classical baseline
# in the spoofing literature and shares no component with WavLM, so the comparison
# actually tests whether the pretrained encoder is doing the work.
#
# The frame grid is the point on which this comparison stands or falls. Framing the
# waveform with a 400-sample window and a 320-sample hop reproduces the WavLM frame count
# exactly, for every input length -- the cascade of convolutions with total stride 320 and
# receptive field 400 has output length floor((n - 400)/320) + 1, which is the same
# formula. ``tests/test_models.py`` checks the two against each other over a range of
# lengths. Because the grids coincide, the labels, crops, metrics and threshold procedure
# are reused unchanged and nothing has to be resampled.


def _linear_triangular_filterbank(
    n_filters: int = 20,
    n_fft: int = 512,
    sample_rate: int = SAMPLE_RATE,
) -> torch.Tensor:
    """Triangular filters evenly spaced on a **linear** frequency axis.

    This is what makes the feature LFCC rather than MFCC. A mel scale compresses high
    frequencies, which is appropriate for speech content but not here: codec artefacts and
    editing seams are not distributed like phonetic information, and the spoofing
    literature finds linear spacing to work better for this family of tasks.
    """
    n_bins = n_fft // 2 + 1
    edges = torch.linspace(0.0, sample_rate / 2.0, n_filters + 2)
    bins = torch.floor((n_fft + 1) * edges / sample_rate).long().clamp(0, n_bins - 1)
    fb = torch.zeros(n_filters, n_bins)
    for m in range(1, n_filters + 1):
        left, centre, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if centre == left:
            centre = left + 1
        if right <= centre:
            right = centre + 1
        if right > n_bins - 1:
            right = n_bins - 1
        if centre >= right or centre <= left:
            continue
        rise = torch.arange(left, centre, dtype=torch.float32)
        fb[m - 1, left:centre] = (rise - left) / float(centre - left)
        fall = torch.arange(centre, right, dtype=torch.float32)
        fb[m - 1, centre:right] = 1.0 - (fall - centre) / float(right - centre)
    return fb


def _dct_matrix(n_out: int, n_in: int) -> torch.Tensor:
    """Orthonormal DCT-II matrix, shape ``(n_out, n_in)``."""
    n = torch.arange(n_in, dtype=torch.float32)
    k = torch.arange(n_out, dtype=torch.float32).unsqueeze(1)
    m = torch.cos(math.pi / n_in * (n + 0.5) * k)
    m = m * math.sqrt(2.0 / n_in)
    m[0] = m[0] / math.sqrt(2.0)
    return m


def _deltas(x: torch.Tensor, width: int = 2) -> torch.Tensor:
    """Regression deltas along the frame axis of ``(batch, frames, dim)``.

    Edges are handled by replicating the first and last frame, so the output has exactly
    as many frames as the input and the grid is preserved.
    """
    if x.shape[1] == 1:
        return torch.zeros_like(x)
    padded = F.pad(x.transpose(1, 2), (width, width), mode="replicate").transpose(1, 2)
    out = torch.zeros_like(x)
    denominator = 2.0 * sum(n * n for n in range(1, width + 1))
    for n in range(1, width + 1):
        ahead = padded[:, width + n: width + n + x.shape[1], :]
        behind = padded[:, width - n: width - n + x.shape[1], :]
        out = out + n * (ahead - behind)
    return out / denominator


class LFCCFrontEnd(nn.Module):
    """Linear-frequency cepstral coefficients on the project's 20 ms frame grid.

    Deterministic and parameter-free: it is a fixed feature extractor, so it can be
    cached exactly like the frozen WavLM encoder and costs nothing to train.

    Output is ``(batch, frames, 3 * n_ceps)``: the cepstra plus their first and second
    time derivatives, which is the usual LFCC-60 configuration.
    """

    def __init__(
        self,
        n_ceps: int = 20,
        n_filters: int = 20,
        n_fft: int = 512,
        window: int = 400,
        hop: int = SAMPLES_PER_LABEL_FRAME,
        sample_rate: int = SAMPLE_RATE,
        deltas: bool = True,
        cmvn: bool = True,
    ) -> None:
        super().__init__()
        if window != receptive_field() or hop != total_stride():
            # Not fatal, but it breaks the equality the comparison relies on.
            raise ValueError(
                f"window={window}, hop={hop} would not reproduce the encoder frame grid "
                f"(expected window={receptive_field()}, hop={total_stride()})"
            )
        self.n_ceps = int(n_ceps)
        self.n_fft = int(n_fft)
        self.window_size = int(window)
        self.hop = int(hop)
        self.use_deltas = bool(deltas)
        self.cmvn = bool(cmvn)
        self.output_dim = self.n_ceps * (3 if deltas else 1)

        self.register_buffer("window", torch.hamming_window(window), persistent=False)
        self.register_buffer(
            "filterbank", _linear_triangular_filterbank(n_filters, n_fft, sample_rate),
            persistent=False,
        )
        self.register_buffer("dct", _dct_matrix(n_ceps, n_filters), persistent=False)

    def num_frames(self, n_samples: int) -> int:
        if n_samples < self.window_size:
            return 0
        return (n_samples - self.window_size) // self.hop + 1

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() != 2:
            raise ValueError(f"waveform must be (batch, samples), got {tuple(waveform.shape)}")
        n_frames = self.num_frames(waveform.shape[1])
        if n_frames <= 0:
            return waveform.new_zeros((waveform.shape[0], 0, self.output_dim))

        frames = waveform.unfold(1, self.window_size, self.hop)      # (B, T, 400)
        frames = frames * self.window
        spectrum = torch.fft.rfft(frames, n=self.n_fft, dim=-1)
        power = spectrum.real.pow(2) + spectrum.imag.pow(2)          # (B, T, bins)
        energies = torch.matmul(power, self.filterbank.t())          # (B, T, filters)
        log_energies = torch.log(energies + 1e-10)
        cepstra = torch.matmul(log_energies, self.dct.t())           # (B, T, n_ceps)

        if self.use_deltas:
            d1 = _deltas(cepstra)
            d2 = _deltas(d1)
            cepstra = torch.cat([cepstra, d1, d2], dim=-1)

        if self.cmvn:
            # Per utterance, which is what a deployed system could also do. It removes a
            # constant channel offset, so it does *not* hand the model the codec identity.
            mean = cepstra.mean(dim=1, keepdim=True)
            std = cepstra.std(dim=1, keepdim=True).clamp_min(1e-5)
            cepstra = (cepstra - mean) / std

        return cepstra


class ConvFrameHead(nn.Module):
    """Small 1-D CNN over the frame axis, then a per-frame linear classifier.

    The convolutions give the classical baseline the temporal context that a transformer
    gets from self-attention, without which the comparison would be unfair in the other
    direction. ``padding = kernel // 2`` with an odd kernel preserves the frame count, so
    the output grid still matches the labels.
    """

    def __init__(
        self,
        input_dim: int,
        channels: int = 64,
        kernel: int = 5,
        layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError(f"kernel must be odd to preserve the frame count, got {kernel}")
        self.input_dim = int(input_dim)
        blocks: List[nn.Module] = []
        in_channels = int(input_dim)
        for _ in range(max(1, int(layers))):
            blocks.append(nn.Conv1d(in_channels, channels, kernel, padding=kernel // 2))
            blocks.append(nn.GELU())
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
            in_channels = channels
        self.conv = nn.Sequential(*blocks)
        self.classifier = nn.Linear(in_channels, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.conv(features.transpose(1, 2)).transpose(1, 2)
        return self.classifier(x).squeeze(-1)


class LFCCLocalizer(nn.Module):
    """The classical baseline: fixed LFCC features plus a small CNN frame classifier.

    Deliberately mirrors :class:`WavLMLocalizer`'s interface -- ``encoder``, ``head``,
    ``forward`` returning ``logits``/``frame_mask``/``frame_lengths``, ``encode_frames``
    and ``count_parameters`` -- so the training loop, the evaluation path and the metrics
    are shared rather than reimplemented. Only the model differs between the two arms.
    """

    def __init__(
        self,
        n_ceps: int = 20,
        channels: int = 64,
        kernel: int = 5,
        conv_layers: int = 2,
        head_dropout: float = 0.0,
        deltas: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = LFCCFrontEnd(n_ceps=n_ceps, deltas=deltas)
        self.hidden_size = self.encoder.output_dim
        self.head = ConvFrameHead(
            self.encoder.output_dim, channels=channels, kernel=kernel,
            layers=conv_layers, dropout=head_dropout,
        )
        # The front end has no parameters, so it is frozen by construction. These two
        # attributes exist because the training loop reads them to decide whether feature
        # caching is safe; for this model it always is.
        self.freeze_encoder = True
        self.layer_aggregation = "last"
        self.layer_weights = None
        self.encoder_name = "lfcc"

    def encode_frames(
        self,
        waveform: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            return self.encoder(waveform)

    def forward(
        self,
        waveform: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if waveform.dim() != 2:
            raise ValueError(f"waveform must be (batch, samples), got {tuple(waveform.shape)}")
        features = self.encode_frames(waveform)
        logits = self.head(features)
        n_frames = logits.shape[1]

        if attention_mask is None:
            lengths = torch.full(
                (waveform.shape[0],), n_frames, dtype=torch.long, device=logits.device
            )
            frame_mask = torch.ones_like(logits)
        else:
            sample_lengths = attention_mask.sum(dim=-1).tolist()
            lengths_list = [min(self.encoder.num_frames(int(n)), n_frames)
                            for n in sample_lengths]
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
        was_training = self.training
        self.eval()
        try:
            out = self.forward(waveform, attention_mask)
            out["scores"] = torch.sigmoid(out["logits"])
        finally:
            self.train(was_training)
        return out

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}



# ===========================================================================
# boundary-aware head: a lighter substitute for BAM
# ===========================================================================
#
# The protocol asks for a comparison against "one recent competitive model", and names
# BAM (Zhong, Li & Yi, Interspeech 2024). Running the authors' implementation at this
# project's 20 ms resolution needs about 2.6 GB of activation memory and 1,600 ResNet
# passes per optimisation step (measured from their tensor shapes in
# docs/bam_reproduction_notes.md), which is a GPU workload. The course allows a lighter
# substitute when a part needs more compute than is available, so this module
# reimplements BAM's *mechanism* at the scale this project runs at.
#
# What is reproduced
# ------------------
# BAM's contribution is a boundary head whose output **gates message passing between
# frames**: the model is told where the segment edges probably are and stops mixing
# information across them. That is what this implements -- a boundary logit per frame,
# a gate derived from it, and several rounds of neighbour mixing scaled by that gate,
# trained with the auxiliary boundary loss added to the frame loss.
#
# What is NOT reproduced, and must not be claimed
# -----------------------------------------------
# This is not BAM. It uses our frozen WavLM-Base+ rather than their fine-tuned
# WavLM-Large; it mixes neighbours with convolutions rather than with graph-attention
# layers; it has roughly 10^5 parameters against their 10^7; and it has not been
# validated against their published numbers. It supports the claim "a boundary-aware
# mechanism does/does not help at this scale", and no claim about BAM itself.
# docs/bam_reproduction_notes.md records what running the real thing would take.


def boundary_targets_from_labels(labels: torch.Tensor) -> torch.Tensor:
    """Mark the last frame before every change of label.

    ``labels`` is ``(batch, frames)`` with values in {0, 1}; the result has the same
    shape and is 1 where the next frame has a different label. Symmetric by
    construction, which differs slightly from BAM's own asymmetric convention; since
    this is a reimplementation of the mechanism rather than a port of their code, the
    symmetric choice is the defensible one and it is stated rather than hidden.
    """
    out = torch.zeros_like(labels)
    if labels.shape[1] > 1:
        out[:, :-1] = (labels[:, 1:] != labels[:, :-1]).to(labels.dtype)
    return out


def balanced_boundary_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    negatives_per_positive: int = 5,
) -> torch.Tensor:
    """BCE over all boundary frames plus the hardest few non-boundary frames.

    Boundary frames are extremely rare -- two per edited region against hundreds of
    frames -- so an unweighted BCE is minimised by predicting "no boundary" everywhere.
    BAM handles this with hard-negative mining, keeping at most five negatives per
    positive; the same idea is used here. With no positives in the batch the loss falls
    back to the mean over the negatives, which keeps it finite and defined.
    """
    per_element = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if mask is not None:
        per_element = per_element * mask
        valid = mask > 0
    else:
        valid = torch.ones_like(per_element, dtype=torch.bool)

    positive = (targets > 0.5) & valid
    negative = (targets <= 0.5) & valid
    n_positive = int(positive.sum())

    if n_positive == 0:
        denominator = negative.sum().clamp_min(1)
        return (per_element * negative).sum() / denominator

    keep = min(int(negative.sum()), n_positive * negatives_per_positive)
    positive_loss = per_element[positive].sum()
    if keep > 0:
        negative_losses = per_element[negative]
        hardest, _ = torch.topk(negative_losses, keep)
        return (positive_loss + hardest.sum()) / float(n_positive + keep)
    return positive_loss / float(n_positive)


class BoundaryAwareHead(nn.Module):
    """Frame classifier whose neighbour mixing is gated by a boundary detector.

    Returns a dict rather than a tensor, because it has two outputs; the training loop
    checks for that and adds the auxiliary boundary loss when it is present.

    The gate is ``1 - sigmoid(boundary_logit)``: close to zero where the model believes
    a segment edge sits, so the mixing step there contributes almost nothing and
    information does not flow across the edge. ``padding = kernel // 2`` with odd
    kernels preserves the frame count at every layer.
    """

    def __init__(
        self,
        input_dim: int,
        channels: int = 64,
        kernel: int = 5,
        layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError(f"kernel must be odd to preserve the frame count, got {kernel}")
        self.input_dim = int(input_dim)
        self.project = nn.Conv1d(input_dim, channels, kernel, padding=kernel // 2)
        self.boundary = nn.Conv1d(channels, 1, kernel, padding=kernel // 2)
        self.mixers = nn.ModuleList(
            [nn.Conv1d(channels, channels, 3, padding=1) for _ in range(max(1, int(layers)))]
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.classifier = nn.Linear(channels, 1)

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = F.gelu(self.project(features.transpose(1, 2)))          # (B, C, T)
        boundary_logits = self.boundary(x).squeeze(1)               # (B, T)

        # Detached in the gate so the frame loss cannot train the boundary head through
        # this path: the boundary head is supervised by its own loss, exactly as in BAM,
        # where the boundary embedding is detached before the final classifier.
        flow = (1.0 - torch.sigmoid(boundary_logits.detach())).unsqueeze(1)  # (B, 1, T)

        for mixer in self.mixers:
            x = F.gelu(x + flow * mixer(x))
            if self.dropout is not None:
                x = self.dropout(x)

        logits = self.classifier(x.transpose(1, 2)).squeeze(-1)
        return {"logits": logits, "boundary_logits": boundary_logits}

# ===========================================================================
# model factory
# ===========================================================================

def build_model(config) -> nn.Module:
    """Build the localizer named by a ``ModelConfig``.

    One factory used by both ``src.train`` and ``src.evaluate``, so a run can never be
    trained as one model and scored as another.
    """
    kind = getattr(config, "kind", "wavlm")
    if kind == "wavlm":
        return WavLMLocalizer(
            encoder_name=config.encoder,
            freeze_encoder=config.freeze_encoder,
            head_hidden=config.head_hidden,
            head_dropout=config.head_dropout,
            layer_aggregation=config.layer_aggregation,
            head_kind=getattr(config, "head_kind", "mlp"),
            conv_channels=getattr(config, "conv_channels", 64),
            conv_kernel=getattr(config, "conv_kernel", 5),
            conv_layers=getattr(config, "conv_layers", 2),
        )
    if kind == "lfcc":
        return LFCCLocalizer(
            n_ceps=getattr(config, "lfcc_n_ceps", 20),
            channels=getattr(config, "conv_channels", 64),
            kernel=getattr(config, "conv_kernel", 5),
            conv_layers=getattr(config, "conv_layers", 2),
            head_dropout=config.head_dropout,
        )
    raise ValueError(f"unknown model.kind {kind!r}; expected 'wavlm' or 'lfcc'")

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
