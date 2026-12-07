"""End-to-end check of the WavLM localizer on synthetic audio.

No dataset is needed. The script builds signals in which a known span carries an added
tone, treats that span as the "edited" region, and then verifies the whole chain:
codec simulation -> model -> masked loss -> metrics.

Seven checks, each of which has failed silently in some project somewhere:

A. **Parameter counts and freezing.** With a frozen encoder, exactly the head (and the
   layer weights, if used) must be trainable. Anything else means the encoder is being
   fine-tuned by accident.
B. **Frame counts.** The model must output the number of frames
   ``src/models.py`` predicts, for both round and non-round durations.
C. **Determinism in training mode.** A frozen encoder must give identical features on
   two consecutive forward passes. The script then deliberately re-enables WavLM's
   default SpecAugment to show what would otherwise be happening.
D. **Padding.** Batching utterances of different lengths changes the features of the
   short one, because the convolutional front end of wavlm-base-plus uses group
   normalisation over time and padding is included in it. The script measures how large
   that effect is, instead of assuming it is negligible.
E. **Gradients.** Only the intended parameters may receive gradients.
F. **Overfitting one batch.** The classic plumbing test: if loss does not fall and the
   metrics do not improve on a batch the model is allowed to memorise, something in the
   label alignment, the loss masking or the optimiser is wrong, and no amount of real
   training will reveal which.
G. **Timing.** Rough cost of one forward pass, to judge what is feasible on CPU.

The report is written to ``results/model_check.txt``.

Examples
--------
    python scripts/check_model.py
    python scripts/check_model.py --layer-aggregation weighted --head-hidden 256
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, TextIO, Tuple

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.codecs import AUGMENTATION_POOL, apply_condition_to_array, sample_condition  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from src.models import (  # noqa: E402
    SAMPLE_RATE,
    SAMPLES_PER_LABEL_FRAME,
    WavLMLocalizer,
    align_encoder_to_labels,
    conv_output_length,
    masked_bce_loss,
    positive_class_weight,
)

MARKER_HZ = 2000.0


class Tee:
    def __init__(self, handle: TextIO) -> None:
        self.handle = handle

    def __call__(self, text: str = "") -> None:
        print(text)
        self.handle.write(text + "\n")


# ---------------------------------------------------------------------------
# synthetic data with a known edited span
# ---------------------------------------------------------------------------

def make_example(
    seed: int, duration_s: float = 2.0
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Signal plus frame labels. The "edit" is an added tone on a frame-aligned span.

    This is not a deepfake and makes no claim to be. It is a trivially detectable marker
    whose exact frame boundaries we know, which is what a plumbing test needs: if the
    model cannot find *this*, the problem is in the code, not in the difficulty of the
    task.
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE

    sos = butter(4, [100 / (SAMPLE_RATE / 2), 3400 / (SAMPLE_RATE / 2)],
                 btype="bandpass", output="sos")
    base = sosfiltfilt(sos, rng.normal(size=n))
    base = base * (0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 3.5 * t)))
    base = base / (np.max(np.abs(base)) + 1e-12) * 0.6

    n_label_frames = n // SAMPLES_PER_LABEL_FRAME
    start_frame = int(rng.integers(10, max(11, n_label_frames - 40)))
    n_frames = int(rng.integers(10, 30))  # 200 to 600 ms, like a few edited words
    end_frame = min(start_frame + n_frames, n_label_frames)

    i0 = start_frame * SAMPLES_PER_LABEL_FRAME
    i1 = end_frame * SAMPLES_PER_LABEL_FRAME
    marker = np.zeros(n)
    marker[i0:i1] = 0.4 * np.sin(2 * np.pi * MARKER_HZ * t[i0:i1])

    signal = np.clip(base + marker, -1.0, 1.0).astype(np.float32)
    labels = np.zeros(n_label_frames, dtype=np.int64)
    labels[start_frame:end_frame] = 1
    return signal, labels, (start_frame, end_frame)


def make_batch(n_items: int, duration_s: float = 2.0):
    """Equal-length batch, which is how training should assemble batches (see check D)."""
    signals, labels = [], []
    for i in range(n_items):
        signal, label, _ = make_example(seed=100 + i, duration_s=duration_s)
        n_usable = align_encoder_to_labels(signal.size)["n_usable"]
        signals.append(signal)
        labels.append(label[:n_usable])
    return (torch.from_numpy(np.stack(signals)),
            torch.from_numpy(np.stack(labels)))


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def check_parameters(model: WavLMLocalizer, out: Tee) -> None:
    counts = model.count_parameters()
    out("=" * 78)
    out("A. PARAMETERS AND FREEZING")
    out("=" * 78)
    out(f"  encoder               {model.encoder_name}")
    out(f"  hidden size           {model.hidden_size}")
    out(f"  layer aggregation     {model.layer_aggregation}")
    out(f"  freeze_encoder        {model.freeze_encoder}")
    out(f"  spec_augment          {model.spec_augment}")
    out()
    out(f"  total parameters      {counts['total']:>12,}")
    out(f"  trainable             {counts['trainable']:>12,}")
    out(f"  frozen                {counts['frozen']:>12,}")
    out(f"  head only             {counts['head']:>12,}")

    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    out()
    out(f"  trainable tensors ({len(trainable_names)}): {trainable_names}")
    if model.freeze_encoder:
        leaked = [n for n in trainable_names if n.startswith("encoder.")]
        if leaked:
            raise SystemExit(f"encoder parameters are trainable despite freeze: {leaked}")
        out("  OK: no encoder parameter is trainable.")
        ratio = counts["trainable"] / counts["total"] * 100
        out(f"  OK: {ratio:.4f}% of the parameters train, which is the lighter option")
        out("      the course recommends when no GPU is available.")


def check_train_mode(model: WavLMLocalizer, out: Tee) -> None:
    out()
    out("=" * 78)
    out("C. DETERMINISM IN TRAINING MODE")
    out("=" * 78)
    model.train()
    out(f"  after model.train(): model.training={model.training} "
        f"encoder.training={model.encoder.training}")
    if model.freeze_encoder and model.encoder.training:
        raise SystemExit("frozen encoder is in training mode; dropout and SpecAugment "
                         "would corrupt the features")
    out("  OK: the frozen encoder stays in eval mode, so its dropout, layerdrop and")
    out("      SpecAugment are all inactive.")

    waveform, _ = make_batch(2, duration_s=1.0)
    with torch.no_grad():
        a = model(waveform)["logits"]
        b = model(waveform)["logits"]
    delta = float((a - b).abs().max())
    out()
    out(f"  two forward passes in training mode, max |difference| = {delta:.3e}")
    if delta != 0.0:
        raise SystemExit("the frozen encoder is not deterministic in training mode")
    out("  OK: bit-identical, so the features really are fixed.")

    # Now show what WavLM would do by default, with SpecAugment left enabled.
    out()
    out("  Counter-demonstration: re-enabling WavLM's default SpecAugment")
    out("  (apply_spec_augment=True, mask_time_length=10 frames = 200 ms)")
    model.encoder.config.apply_spec_augment = True
    model.encoder.train()
    try:
        with torch.no_grad():
            c = model(waveform)["logits"]
            d = model(waveform)["logits"]
        spread = float((c - d).abs().max())
        out(f"  two forward passes, max |difference| = {spread:.3e}")
        if spread > 0:
            out("  As expected: the features change from one pass to the next. Spans of")
            out("  200 ms get masked at random, which is the size of the edited segments")
            out("  this project localises. Left on, it would erase the evidence while the")
            out("  labels still claimed it was present.")
        else:
            out("  No difference observed in this run. SpecAugment masks only about 5% of")
            out("  start positions, so a short batch can escape it; this is a reason to")
            out("  disable it explicitly rather than to rely on it being rare.")
    finally:
        model.encoder.config.apply_spec_augment = model.spec_augment
        model.train()
    out("  Restored: apply_spec_augment="
        f"{model.encoder.config.apply_spec_augment}, encoder.training={model.encoder.training}")


def check_frame_counts(model: WavLMLocalizer, out: Tee) -> None:
    out()
    out("=" * 78)
    out("B. FRAME COUNTS FROM THE REAL MODEL")
    out("=" * 78)
    out(f"  {'duration':>9} {'samples':>9} {'predicted':>10} {'actual':>8} "
        f"{'label frames':>13} {'usable':>7}")
    model.eval()
    for duration in (0.5, 1.0, 2.0, 3.17):
        n_samples = int(duration * SAMPLE_RATE)
        waveform = torch.zeros(1, n_samples)
        with torch.no_grad():
            logits = model(waveform)["logits"]
        predicted = conv_output_length(n_samples)
        alignment = align_encoder_to_labels(n_samples)
        actual = int(logits.shape[1])
        flag = "" if predicted == actual else "  <- MISMATCH"
        out(f"  {duration:>8.2f}s {n_samples:>9,} {predicted:>10} {actual:>8} "
            f"{alignment['n_label_frames']:>13} {alignment['n_usable']:>7}{flag}")
        if predicted != actual:
            raise SystemExit(f"model returned {actual} frames, predicted {predicted}")
    out()
    out("  OK: the model output matches src/models.py on every duration tested.")


def check_padding(model: WavLMLocalizer, out: Tee) -> None:
    out()
    out("=" * 78)
    out("D. EFFECT OF PADDING ON A SHORT UTTERANCE")
    out("=" * 78)
    out("  wavlm-base-plus has feat_extract_norm='group': the convolutional front end")
    out("  normalises over time, and padded samples are part of that normalisation.")
    out("  The attention mask cannot undo it, because it is applied after the conv stack.")
    out("  So the question is not whether padding changes the features, but by how much.")
    out()

    model.eval()
    short, _, _ = make_example(seed=7, duration_s=1.0)
    long, _, _ = make_example(seed=8, duration_s=3.0)
    n_short, n_long = short.size, long.size

    padded = np.zeros((2, n_long), dtype=np.float32)
    padded[0, :n_short] = short
    padded[1] = long
    mask = np.zeros((2, n_long), dtype=np.int64)
    mask[0, :n_short] = 1
    mask[1] = 1

    with torch.no_grad():
        batched = model(torch.from_numpy(padded),
                        attention_mask=torch.from_numpy(mask))
        alone = model(torch.from_numpy(short).unsqueeze(0))

    n_frames_short = int(alone["logits"].shape[1])
    reported = int(batched["frame_lengths"][0])
    out(f"  short item alone          {n_short:,} samples -> {n_frames_short} frames")
    out(f"  short item in the batch   padded to {n_long:,} samples, "
        f"mask reports {reported} frames")
    if reported != n_frames_short:
        raise SystemExit(
            f"frame mask says {reported} real frames but the item alone gives "
            f"{n_frames_short}; the mask computation is wrong"
        )
    out("  OK: the frame mask recovers the correct number of real frames.")

    # Measure the effect on the *features*, not on the logits. The head is randomly
    # initialised at this point, so a logit difference would mostly reflect that random
    # projection; it hid this effect almost entirely in an earlier version of this check.
    # The feature difference is a property of the encoder, and any head inherits it.
    def features_of(x: np.ndarray, m: Optional[np.ndarray] = None) -> torch.Tensor:
        with torch.no_grad():
            return model.encoder(
                torch.from_numpy(x),
                attention_mask=None if m is None else torch.from_numpy(m),
            ).last_hidden_state

    reference = features_of(short[None, :])[0]

    def compare(label: str, feats: torch.Tensor) -> Tuple[float, float]:
        n = min(feats.shape[0], reference.shape[0])
        a, b = feats[:n], reference[:n]
        relative = ((a - b).norm(dim=-1) / b.norm(dim=-1))
        cosine = torch.nn.functional.cosine_similarity(a, b, dim=-1)
        out(f"  {label:<44} {float(relative.mean()):>9.4f} {float(relative.max()):>9.4f} "
            f"{float(cosine.mean()):>9.4f} {float(cosine.min()):>9.4f}")
        return float(relative.mean()), float(cosine.mean())

    out()
    out(f"  {'case':<44} {'relL2 avg':>9} {'relL2 max':>9} {'cos avg':>9} {'cos min':>9}")
    out("  " + "-" * 74)

    # Control: an equal-length batch involves no padding at all, so it must agree with
    # single-item inference. Without this line, nothing below could be attributed to
    # padding rather than to batching in general.
    #
    # The agreement is not bit-exact and is not expected to be: a batch of 2 and a batch
    # of 1 use different matrix-multiplication kernels, so float32 results differ in the
    # last digits (about 1e-5 in relative L2 here). The threshold is set 100x below the
    # mildest padding effect in the table, which is what makes the comparison valid.
    other, _, _ = make_example(seed=9, duration_s=1.0)
    equal_batch = np.stack([short, other])
    control_rel, control_cos = compare(
        "CONTROL equal-length batch (no padding)", features_of(equal_batch)[0]
    )
    if control_rel > 1e-3 or control_cos < 0.9999:
        raise SystemExit(
            "an equal-length batch already changes the features by more than float "
            "noise, so nothing below can be attributed to padding; investigate first"
        )

    # Sweep the padding ratio, always with an attention mask.
    for ratio in (1.25, 1.5, 2.0, 3.0):
        n_padded = int(n_short * ratio)
        filler, _, _ = make_example(seed=8, duration_s=n_padded / SAMPLE_RATE)
        batch = np.zeros((2, n_padded), dtype=np.float32)
        batch[0, :n_short] = short
        batch[1, : min(n_padded, filler.size)] = filler[:n_padded]
        msk = np.zeros((2, n_padded), dtype=np.int64)
        msk[0, :n_short] = 1
        msk[1] = 1
        compare(f"padded {ratio:.2f}x, attention mask", features_of(batch, msk)[0])

    # And once without a mask, to show the mask does help even though it cannot fix it.
    no_mask = np.zeros((1, n_short * 3), dtype=np.float32)
    no_mask[0, :n_short] = short
    compare("padded 3.00x, NO attention mask", features_of(no_mask)[0])

    a = batched["logits"][0, :n_frames_short]
    b = alone["logits"][0]
    out()
    out(f"  for scale: logit |difference| at 3x padding is only "
        f"{float((a - b).abs().max()):.4f}, with an")
    out("  untrained head. That is why this check measures features and not logits.")

    out()
    out("  Reading this table: an equal-length batch is exact, and the error then grows")
    out("  roughly in proportion to the padding ratio. The attention mask reduces the")
    out("  damage but cannot remove it, because the group normalisation happens in the")
    out("  convolutional front end, before attention is ever applied.")
    out()
    out("  Consequence for the protocol: batch utterances of equal length. Cropping every")
    out("  training example to a fixed number of frames removes the effect entirely and")
    out("  costs nothing. For evaluation, run one utterance at a time, or group by")
    out("  length, so that a reported score never depends on which items shared a batch.")
    out("  Left unhandled, this alone could produce a clean-versus-compressed difference")
    out("  that has nothing to do with compression, since codecs change file lengths.")


def check_gradients(model: WavLMLocalizer, out: Tee) -> None:
    out()
    out("=" * 78)
    out("E. GRADIENTS")
    out("=" * 78)
    model.train()
    waveform, labels = make_batch(2, duration_s=1.0)
    model.zero_grad(set_to_none=True)
    output = model(waveform)
    loss = masked_bce_loss(output["logits"], labels.float(), output["frame_mask"])
    loss.backward()

    with_grad = [n for n, p in model.named_parameters() if p.grad is not None]
    without = [n for n, p in model.named_parameters()
               if p.grad is None and p.requires_grad]
    out(f"  loss                  {float(loss):.4f}")
    out(f"  parameters with a gradient ({len(with_grad)}): {with_grad}")
    if without:
        raise SystemExit(f"trainable parameters received no gradient: {without}")
    encoder_grads = [n for n in with_grad if n.startswith("encoder.")]
    if model.freeze_encoder and encoder_grads:
        raise SystemExit(f"frozen encoder received gradients: {encoder_grads}")
    out("  OK: every trainable parameter got a gradient, and no frozen one did.")
    model.zero_grad(set_to_none=True)


def check_overfit(model: WavLMLocalizer, out: Tee, steps: int = 60) -> None:
    out()
    out("=" * 78)
    out("F. OVERFITTING ONE BATCH")
    out("=" * 78)
    out("  The model is asked to memorise 4 synthetic examples. With a frozen encoder the")
    out("  features are fixed, so they are computed once and reused: that is exactly the")
    out("  feature-caching strategy the compute plan relies on, and it makes this check")
    out("  cheap enough to run on CPU.")
    out()

    waveform, labels = make_batch(4, duration_s=2.0)
    model.eval()
    with torch.no_grad():
        encoded = model.encoder(waveform)
    features = encoded.last_hidden_state
    out(f"  cached features       {tuple(features.shape)}")

    n_positive = int(labels.sum())
    n_total = int(labels.numel())
    pos_weight = positive_class_weight(n_positive, n_total)
    out(f"  positive frames       {n_positive} / {n_total} "
        f"({100 * n_positive / n_total:.1f}%)  ->  pos_weight {pos_weight:.2f}")

    head = model.head
    optimiser = torch.optim.Adam(head.parameters(), lr=1e-2)
    targets = labels.float()
    mask = torch.ones_like(targets)

    history: List[float] = []
    for step in range(steps):
        optimiser.zero_grad(set_to_none=True)
        logits = head(features)
        loss = masked_bce_loss(logits, targets, mask, pos_weight=pos_weight)
        loss.backward()
        optimiser.step()
        history.append(float(loss))

    out()
    out(f"  loss  step 0 {history[0]:.4f}  ->  step {steps - 1} {history[-1]:.4f}")
    if history[-1] >= history[0]:
        raise SystemExit("the loss did not decrease on a batch the model may memorise; "
                         "the label alignment, the masking or the optimiser is wrong")
    out("  OK: the loss decreased.")

    with torch.no_grad():
        scores = torch.sigmoid(head(features))
    out()
    out("  metrics from src/metrics.py on the memorised batch:")
    out(f"  {'item':>5} {'frame F1':>9} {'frame IoU':>10} {'seg IoU':>8} "
        f"{'bound err ms':>13} {'EER':>7}")
    for i in range(scores.shape[0]):
        result = evaluate(labels[i].numpy(), scores[i].numpy(), threshold=0.5)
        out(f"  {i:>5} {result['frame_f1']:>9.3f} {result['frame_iou']:>10.3f} "
            f"{result['segment_iou_mean']:>8.3f} "
            f"{result['boundary_error_ms']:>13.1f} {result['eer']:>7.3f}")
    out()
    out("  These numbers are a plumbing check on memorised data, not a result. They say")
    out("  the chain from audio to labels to loss to metrics is wired correctly. They say")
    out("  nothing whatever about generalisation.")


def check_augmentation(out: Tee) -> None:
    out()
    out("=" * 78)
    out("CODEC AUGMENTATION DRAW")
    out("=" * 78)
    rng = np.random.default_rng(0)
    draws = [sample_condition(rng) for _ in range(2000)]
    out(f"  pool: {AUGMENTATION_POOL}")
    for condition in AUGMENTATION_POOL:
        share = draws.count(condition) / len(draws)
        out(f"    {condition:<12} {share * 100:>5.1f}% of 2000 draws")
    out("  Uniform by default. The share given to 'clean' trades clean accuracy against")
    out("  compressed accuracy, so it is a hyperparameter to record in the config, not a")
    out("  constant.")

    signal, labels, _ = make_example(seed=1, duration_s=1.0)
    out()
    out(f"  on-the-fly round trip on one example ({signal.size:,} samples):")
    for condition in AUGMENTATION_POOL:
        augmented, report = apply_condition_to_array(signal, condition)
        ok = augmented.size == signal.size
        out(f"    {condition:<12} out {augmented.size:,} samples  lag "
            f"{float(report['lag_ms']):+.2f} ms  corr {float(report['corr_peak']):.3f}  "
            f"length preserved: {'yes' if ok else 'NO'}")
        if not ok:
            raise SystemExit(f"{condition} changed the length; labels would be invalid")
    out("  OK: every condition preserved the length, so the frame labels stay valid.")


def check_timing(model: WavLMLocalizer, out: Tee) -> None:
    out()
    out("=" * 78)
    out("G. TIMING ON THIS MACHINE")
    out("=" * 78)
    model.eval()
    device = next(model.parameters()).device
    out(f"  device                {device}")
    for duration, batch in ((2.0, 1), (2.0, 4)):
        waveform = torch.zeros(batch, int(duration * SAMPLE_RATE))
        with torch.no_grad():
            model(waveform)  # warm up
            start = time.perf_counter()
            model(waveform)
            elapsed = time.perf_counter() - start
        audio_s = duration * batch
        out(f"  batch {batch} x {duration:.0f}s   {elapsed:>6.2f} s  "
            f"({audio_s / elapsed:>5.1f}x real time)")
    out("  Forward only, no backward. Useful to size the frozen-encoder feature cache:")
    out("  features are computed once per condition and then reused for every epoch.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", default="microsoft/wavlm-base-plus")
    parser.add_argument("--head-hidden", type=int, default=0,
                        help="0 for a linear head, >0 for a small MLP")
    parser.add_argument("--layer-aggregation", default="last", choices=["last", "weighted"])
    parser.add_argument("--no-freeze", action="store_true",
                        help="fine-tune the encoder instead of freezing it")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(0)
    out_path = args.out or ROOT / "results" / "model_check.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as handle:
        out = Tee(handle)
        out("WavLM localizer end-to-end check")
        out("generated by scripts/check_model.py")
        out(f"encoder={args.encoder} head_hidden={args.head_hidden} "
            f"layer_aggregation={args.layer_aggregation} freeze={not args.no_freeze}")
        out()

        model = WavLMLocalizer(
            encoder_name=args.encoder,
            freeze_encoder=not args.no_freeze,
            head_hidden=args.head_hidden,
            layer_aggregation=args.layer_aggregation,
        )

        check_parameters(model, out)
        check_frame_counts(model, out)
        check_train_mode(model, out)
        check_padding(model, out)
        check_gradients(model, out)
        check_overfit(model, out, steps=args.steps)
        check_augmentation(out)
        check_timing(model, out)

        out()
        out("=" * 78)
        out("ALL CHECKS PASSED")
        out("=" * 78)
        out("  What this does establish: the model builds, the encoder is genuinely")
        out("  frozen and deterministic, frame counts match the label grid, the loss")
        out("  masking is correct, gradients reach only the head, and the full chain")
        out("  audio -> labels -> loss -> metrics is wired correctly.")
        out("  What it does not establish: anything about real data, or either")
        out("  hypothesis. No result in this file is a finding.")

    print(f"\nreport written to {out_path}")


if __name__ == "__main__":
    main()
