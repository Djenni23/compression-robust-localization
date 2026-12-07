"""Check that WavLM frames really line up with the 20 ms label grid.

``src/models.py`` computes the encoder frame count with plain arithmetic. That
arithmetic is only useful if it matches the model we actually run, so this script
verifies it three ways against the downloaded checkpoint:

1. the convolution kernels and strides in the real config equal the values hardcoded in
   ``src/models.py`` (if a checkpoint ever differs, the whole alignment logic is wrong
   and the script stops);
2. our ``conv_output_length`` agrees with the frame count transformers itself computes,
   over a range of input lengths;
3. a real forward pass produces exactly that many frames.

It also prints the preprocessing settings that have to be identical between training and
evaluation, and the hidden size the classification head must expect.

The report is written to ``results/wavlm_frame_alignment.txt``.

Examples
--------
    python scripts/check_wavlm_frames.py
    python scripts/check_wavlm_frames.py --model microsoft/wavlm-large
    python scripts/check_wavlm_frames.py --no-forward      # config only, no weights
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, TextIO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import (  # noqa: E402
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

TEST_DURATIONS_S = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0]


class Tee:
    def __init__(self, handle: TextIO) -> None:
        self.handle = handle

    def __call__(self, text: str = "") -> None:
        print(text)
        self.handle.write(text + "\n")


def check_config(model_name: str, out: Tee) -> tuple:
    """Verify the real convolution stack, and return (kernels, strides) from the config."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_name)
    kernels = tuple(config.conv_kernel)
    strides = tuple(config.conv_stride)

    out("=" * 78)
    out(f"MODEL CONFIG  {model_name}")
    out("=" * 78)
    out(f"  conv kernels        {kernels}")
    out(f"  conv strides        {strides}")
    out(f"  hidden size         {config.hidden_size}   <- input dim of the frame head")
    out(f"  encoder layers      {config.num_hidden_layers}")
    out(f"  feat extract norm   {config.feat_extract_norm}")
    out()

    if kernels != tuple(CONV_KERNELS) or strides != tuple(CONV_STRIDES):
        out("  MISMATCH with src/models.py:")
        out(f"    src/models.py expects kernels {tuple(CONV_KERNELS)}"
            f" strides {tuple(CONV_STRIDES)}")
        raise SystemExit(
            "This checkpoint uses a different convolution stack, so the frame alignment "
            "in src/models.py does not apply to it. Update CONV_KERNELS/CONV_STRIDES "
            "and re-derive the label alignment before training anything."
        )
    out("  OK: matches CONV_KERNELS / CONV_STRIDES in src/models.py")

    stride = total_stride(strides)
    field = receptive_field(kernels, strides)
    out()
    out(f"  total stride        {stride} samples = "
        f"{stride / SAMPLE_RATE * 1000:.2f} ms at {SAMPLE_RATE} Hz")
    out(f"  receptive field     {field} samples = "
        f"{field / SAMPLE_RATE * 1000:.2f} ms")
    out(f"  label frame         {SAMPLES_PER_LABEL_FRAME} samples = "
        f"{SAMPLES_PER_LABEL_FRAME / SAMPLE_RATE * 1000:.2f} ms")
    if stride == SAMPLES_PER_LABEL_FRAME:
        out("  OK: the encoder stride equals the label frame length, so encoder frame i")
        out("      and label frame i start at the same sample. No label resampling.")
    else:
        out("  WARNING: stride differs from the label frame length. Labels would have to")
        out("      be resampled onto the encoder grid, which this project does not do.")
    out(f"  lookahead           {field - stride} samples = "
        f"{(field - stride) / SAMPLE_RATE * 1000:.2f} ms past the end of its label frame")
    return kernels, strides


def check_frame_counts(model_name: str, kernels, strides, out: Tee) -> None:
    """Compare our arithmetic with the frame count transformers computes."""
    from transformers import AutoConfig
    from transformers.models.wavlm.modeling_wavlm import WavLMModel

    config = AutoConfig.from_pretrained(model_name)

    out()
    out("-" * 78)
    out("FRAME COUNTS  ours vs transformers, and vs the 20 ms label grid")
    out("-" * 78)
    out(f"  {'duration':>9} {'samples':>9} {'labels':>7} {'encoder':>8} "
        f"{'transformers':>13} {'diff':>5} {'usable':>7}")

    mismatches: List[str] = []
    for duration in TEST_DURATIONS_S:
        n_samples = int(duration * SAMPLE_RATE)
        ours = conv_output_length(n_samples, kernels, strides)
        theirs = int(
            WavLMModel._get_feat_extract_output_lengths(_ConfigOnly(config), n_samples)
        )
        alignment = align_encoder_to_labels(n_samples, kernels, strides)
        n_labels = alignment["n_label_frames"]
        diff = n_labels - ours
        flag = "" if ours == theirs else "  <- MISMATCH"
        if ours != theirs:
            mismatches.append(f"{duration}s: ours={ours} transformers={theirs}")
        out(f"  {duration:>8.2f}s {n_samples:>9,} {n_labels:>7} {ours:>8} "
            f"{theirs:>13} {diff:>5} {alignment['n_usable']:>7}{flag}")

    out()
    if mismatches:
        raise SystemExit("our frame count disagrees with transformers: "
                         + "; ".join(mismatches))
    out("  OK: our conv_output_length agrees with transformers on every length tested.")
    out()
    out("  'diff' is how many more label frames than encoder frames there are. It is 1")
    out("  on most lengths, because the encoder needs a full 400-sample window to emit a")
    out("  frame while the label grid only needs 320 samples, so the last label frame has")
    out("  no encoder frame. But it is 0 whenever n_samples mod 320 >= 80: the leftover")
    out("  tail is then long enough to complete one more 400-sample window. See the")
    out("  0.25 s row above, where 12 label frames meet 12 encoder frames.")
    out("  This is why the loader must keep min(n_encoder, n_label) rather than assume")
    out("  'n_label - 1'. Getting it wrong shifts every label by one 20 ms frame,")
    out("  silently: the tensors still line up and training still runs.")


class _ConfigOnly:
    """Minimal stand-in that lets us call transformers' length helper on its own.

    ``_get_feat_extract_output_lengths`` reads nothing but ``self.config``, so passing
    this instead of a real model avoids allocating 94 million random parameters just to
    compute a frame count. We deliberately call *their* implementation rather than
    reimplementing it, since agreeing with it is the whole point of the check.
    """

    def __init__(self, config) -> None:
        self.config = config


def check_forward(model_name: str, out: Tee) -> None:
    """Run the real model once and confirm the output frame count."""
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel

    out()
    out("-" * 78)
    out("FORWARD PASS  real weights")
    out("-" * 78)

    extractor = AutoFeatureExtractor.from_pretrained(model_name)
    out(f"  sampling_rate           {extractor.sampling_rate}")
    out(f"  do_normalize            {extractor.do_normalize}")
    out(f"  return_attention_mask   {extractor.return_attention_mask}")
    out("  These preprocessing settings must be identical in training and evaluation.")
    if extractor.sampling_rate != SAMPLE_RATE:
        raise SystemExit(
            f"the model expects {extractor.sampling_rate} Hz but the pipeline produces "
            f"{SAMPLE_RATE} Hz audio"
        )

    model = WavLMModel.from_pretrained(model_name)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    out(f"  parameters              {n_params:,}")

    out()
    out(f"  {'duration':>9} {'samples':>9} {'predicted':>10} {'actual':>8} {'hidden':>7}")
    for duration in (0.5, 1.0, 2.0, 3.17):
        n_samples = int(duration * SAMPLE_RATE)
        waveform = torch.zeros(1, n_samples)
        # A constant input is enough: the frame count depends only on the geometry.
        with torch.no_grad():
            hidden = model(waveform).last_hidden_state
        predicted = conv_output_length(n_samples)
        actual = hidden.shape[1]
        flag = "" if predicted == actual else "  <- MISMATCH"
        out(f"  {duration:>8.2f}s {n_samples:>9,} {predicted:>10} {actual:>8} "
            f"{hidden.shape[2]:>7}{flag}")
        if predicted != actual:
            raise SystemExit(
                f"forward pass produced {actual} frames, we predicted {predicted}"
            )
    out()
    out("  OK: the real model produces exactly the predicted number of frames.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="microsoft/wavlm-base-plus")
    parser.add_argument("--no-forward", action="store_true",
                        help="skip the forward pass, so no weights are downloaded")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out or ROOT / "results" / "wavlm_frame_alignment.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as handle:
        out = Tee(handle)
        out(f"WavLM frame alignment report for {args.model}")
        out("generated by scripts/check_wavlm_frames.py")
        out()

        kernels, strides = check_config(args.model, out)
        check_frame_counts(args.model, kernels, strides, out)
        if args.no_forward:
            out()
            out("  forward pass skipped (--no-forward)")
        else:
            check_forward(args.model, out)

        out()
        out("=" * 78)
        out("PRACTICAL CONSEQUENCES FOR THE LOADER")
        out("=" * 78)
        stride = total_stride(strides)
        field = receptive_field(kernels, strides)
        out(f"  1. Encoder frame i and label frame i both start at sample i * {stride}.")
        out(f"     Use that mapping directly; do not resample the labels.")
        out(f"  2. Keep min(n_encoder_frames, n_label_frames) frames. In practice that")
        out(f"     drops the final label frame of every utterance.")
        out(f"  3. Each encoder frame sees {field - stride} samples "
            f"({(field - stride) / SAMPLE_RATE * 1000:.1f} ms) beyond its label frame.")
        out(f"     Report this as a limitation on boundary precision. It is the same in")
        out(f"     every codec condition, so it cannot create a clean/compressed gap.")
        out(f"  4. To guarantee exactly n frames, pad the waveform to "
            f"pad_samples_for_frames(n)")
        out(f"     = (n - 1) * {stride} + {field} samples.")
        example_frames = 100
        out(f"     Example: {example_frames} frames needs "
            f"{pad_samples_for_frames(example_frames, kernels, strides):,} samples.")
        span = encoder_frame_span_ms(0, kernels, strides)
        out(f"  5. Frame 0 covers {span[0]:.1f}-{span[1]:.1f} ms; "
            f"frame i covers i*{stride / SAMPLE_RATE * 1000:.0f} ms to "
            f"i*{stride / SAMPLE_RATE * 1000:.0f}+{field / SAMPLE_RATE * 1000:.0f} ms.")

    print(f"\nreport written to {out_path}")


if __name__ == "__main__":
    main()
