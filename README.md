# Compression-Robust Localization of Partially Edited Speech in Voice Messages

A neural speech editor can replace a few words inside a real recording. This project
asks whether we can still find **where** the edit is, its start and end time, after the
audio has been compressed the way a WhatsApp voice message or a phone call is.

Advanced Artificial Intelligence, Istanbul Atlas University. Individual project.

## Research question

Does frame-level localization of edited speech remain reliable when the audio is
compressed by lossy codecs, including codecs never seen during training? Can training
with codec augmentation recover the lost performance?

**H1.** Localization models trained on clean audio lose a large part of their
performance under Opus, MP3 and AMR-NB compression.

**H2.** Training a WavLM-based localizer with randomized codec augmentation improves
Frame F1, Segment IoU and boundary error on compressed audio, including on unseen
codecs, without a significant drop on clean audio.

Both hypotheses have been tested. **H1 is supported; H2 is rejected.** See the status
table below.

## Why this is not already answered

**First, a word that means two different things.** In the PartialEdit paper, "codec"
means a *neural* codec, Encodec, used for resynthesis **inside** the speech editor: its
`E1-Codec` and `E2-Codec` subsets are the editor's output before the final cut-and-paste
step, so their unedited regions also went through Encodec. This project studies
**transmission codecs** applied to a finished file: Opus, MP3 and AMR-NB, the compression
a voice message or a phone call actually goes through. The two conditions are unrelated
and are never conflated here. See [docs/partialedit_paper_notes.md](docs/partialedit_paper_notes.md).

With that distinguished, the gap is:

- PartialEdit does evaluate **localization**, with BAM on a WavLM-Large front end at a
  20 ms resolution, reporting **frame-level EER only**. No segment IoU, no frame F1, no
  boundary error in milliseconds.
- It reports no result under any transmission codec, and does not discuss compression,
  transmission channels or channel robustness, including in its limitations.
- Its clean in-domain frame-level EER is roughly 3.6 to 3.8% on E1 and E2, while transfer
  across editing methods degrades sharply. Clean in-domain localization is close to
  solved; robustness is not.

So the contribution is not a better score on clean audio. It is (a) robustness of
localization to transmission compression, including unseen codecs and bitrates, and (b)
segment-level and boundary-level metrics that the prior work does not report.

**One honest qualification.** PartialEdit already shows that including codec-processed
bona fide audio in training improves localization of edited regions. H2 is therefore not
novel in *form* — "train with codec data, localize better under codec conditions" has a
precedent. It is novel in *domain*: lossy transmission codecs on a finished file, and
generalisation to codecs and bitrates never seen in training. The paper will say this
plainly rather than wait for a reviewer to say it.

## Status

Honest state of the repository. Nothing is reported as a result unless it is in
`results/` and reproducible by a command in this README.

**Both hypotheses have been tested.** H1 is supported; H2 is rejected. The tables are in
[`results/paper_tables.md`](results/paper_tables.md), generated from six run directories
by `scripts/aggregate_seeds.py`, and the write-up is [`paper/paper.md`](paper/paper.md).

| Component | State |
|---|---|
| Metrics (EER, Frame F1, Segment IoU, Boundary Error) | implemented, 28 unit tests |
| Codec pipeline with label-preserving alignment | implemented, 54 unit tests |
| Alignment validated on synthetic audio | **done**, see `results/codec_alignment_synthetic.csv` |
| Alignment validated on real dataset audio | **done**, 7 conditions, zero windows above half a label frame |
| WavLM frame geometry vs the 20 ms label grid | **done**, verified against the real checkpoint, see `results/wavlm_frame_alignment.txt` |
| Localizer (frozen WavLM + frame head), loss, codec augmentation | **done**, see `results/model_check.txt` |
| PartialEdit data | **downloaded and verified locally**: 42,471 E1 rows, 109 speakers, 0 missing, 0 unparsable, 0 duration mismatches |
| Data loader, frame-label derivation, speaker-disjoint splits | **done and corrected against the real CSV**, 61 unit tests |
| Training loop, evaluation, experiment configs | **done**, 18 real runs completed on CPU (5 arms x 3 seeds, plus the augmented arm) |
| Precomputed compressed pool | **done**, resumable, validates its own earlier output |
| H1: degradation under compression | **supported**, 3 seeds × 7 conditions, see `results/paper_tables.md` |
| H2: codec augmentation recovers it | **rejected**, 3 seeds, paired ablation, see `results/paper_tables.md` |
| Demo figure for the final presentation | **done**, see `results/figures/demo_h1.png` |
| Written paper | **done**, `paper/paper.md` (source), `paper/paper.docx` (editable Word, 15 pages of body), `paper/paper.pdf` |
| Final presentation | **done**, `paper/presentation.pptx` (18 slides, speaker notes on every slide), `paper/presentation.pdf` |
| Intermediate presentation | **done**, `paper/presentation_intermediate.pptx` (10 slides), `.pdf` |
| Classical baseline (LFCC + CNN) | **done**, and the 2x2 that separates features from context, see `results/model_comparison.md` |
| PartialEdit paper read and positioned against | notes taken, **numbers still to confirm against the published PDF**, see `docs/partialedit_paper_notes.md` |
| Competitive baseline (BAM) | **lighter substitute run** (`configs/cpu_b1_boundary.yaml`, never to be reported as a BAM result); the real thing is `notebooks/kaggle_run_bam.py`, **written, never executed**, see `docs/bam_reproduction_notes.md` |

307 unit tests pass. Three of them run the full chain: a
real batch from the loader through the model, the loss and the metrics; a complete
training run that writes a real run directory; and a precompute-then-load round trip.

### Headline numbers

Frame EER, mean over 3 seeds, on a speaker-balanced 250-utterance sample of the official
69-speaker evaluation split (70,586 frames, 263 edited regions). The decision threshold
is chosen once on clean dev and frozen for every condition.

| | clean | opus_12k | amrnb_12k2 (unseen) | opus_6k (unseen) |
|---|---|---|---|---|
| Clean-trained | 0.2101 | 0.2201 | 0.2297 | 0.2381 |
| Codec-augmented | 0.2147 | 0.2215 | 0.2317 | 0.2353 |

Degradation is monotone in bitrate within each codec family. The mechanism is
over-triggering, not blindness: frame recall *rises* (0.689 → 0.764) while precision
collapses (0.451 → 0.337), and the model misses 1 of 263 regions on clean audio and 0
under `opus_6k`. Codec augmentation helps consistently only at `opus_6k` (−0.0028 EER,
3/3 seeds) and costs +0.0045 on clean audio, which is the drop H2 explicitly disallowed.

**The sharpest result is the model comparison.** A classical baseline (LFCC + a small
CNN, 40,000 parameters, no pretraining) **beats the WavLM arm on clean audio** — frame
EER 0.1484 against 0.2101 — **and collapses eleven times harder under compression**
(+0.3015 against +0.0280 at worst). Evaluated on clean audio alone, the two model
families rank in the opposite order from how they rank under any codec in the protocol.
A 2x2 over features and temporal context separates the two factors; a boundary-aware
head, a lighter substitute for BAM, adds nothing the convolution does not already give.
All five arms across all seven conditions: `results/model_comparison.md`.

**Two caveats that belong next to these numbers.** First, the model emits roughly eleven
predicted segments per true edited region, on clean audio as much as compressed — a
larger problem than anything compression does, and the next thing to fix. Second, segment
IoU and boundary error *appear* to improve under compression because they are computed on
matched segments and compression makes the model emit more of them; the frame-level
metrics carry the conclusions. Both are discussed in `paper/paper.md` §5 and §6.

## Repository layout

```
.
├── src/
│   ├── codecs.py        encode / decode / realign, and the condition table
│   ├── data.py          metadata, 20 ms frame labels, speaker splits, batching
│   ├── metrics.py       EER, Frame F1, Segment IoU, Boundary Error
│   ├── models.py        frame geometry, the localizers, the heads, the losses
│   ├── train.py         config-driven training, one traceable run directory each
│   └── evaluate.py      scoring, threshold selection, per-condition tables
├── scripts/
│   ├── run_all.sh                 reproduces the results: smoke | main | tables
│   ├── check_paper_numbers.py     re-derives every figure quoted in the paper
│   ├── check_codec_alignment.py   validates that codecs do not shift the 20 ms labels
│   ├── check_wavlm_frames.py      validates the frame mapping against the real model
│   ├── check_model.py             end-to-end check of the localizer on synthetic audio
│   ├── make_compressed_set.py     precomputes the compressed pool, resumable
│   ├── inspect_dataset.py         discovers a dataset's real format, assumes nothing
│   ├── aggregate_seeds.py         mean +/- sd per arm, and the paired ablation
│   ├── paired_tests.py            paired t-test, exact permutation test, bootstrap
│   ├── model_comparison.py        the 2x2: features crossed with temporal context
│   ├── deck_style.py              shared palette and layout for both slide decks
│   ├── build_final_deck.py        rebuilds paper/presentation.pptx
│   ├── build_intermediate_deck.py rebuilds paper/presentation_intermediate.pptx
│   └── md_to_docx.py              rebuilds the Word versions of the paper and status
├── tests/               307 unit tests
├── configs/             one YAML per experiment; arms differ in one block only
│   ├── cpu_smoke.yaml              smallest run that exercises everything
│   ├── cpu_h1_clean.yaml           WavLM + per-frame head, trained clean   (H1 arm)
│   ├── cpu_h2_augmented.yaml       identical plus codec augmentation       (H2 arm)
│   ├── cpu_h1_clean_conv.yaml      WavLM + convolutional head             (context control)
│   ├── cpu_b0_lfcc.yaml            LFCC + CNN, no pretraining       (classical baseline)
│   ├── cpu_b0_lfcc_nocontext.yaml  LFCC + per-frame head                  (context control)
│   └── cpu_b1_boundary.yaml        boundary-aware head      (lighter substitute for BAM)
├── demo/
│   └── localize.py      the presentation figure: clean against compressed
├── notebooks/
│   ├── kaggle_fetch_partialedit.py  downloads the corpus on Kaggle
│   └── kaggle_run_bam.py            runs the real BAM on a GPU (written, never executed)
├── paper/
│   ├── paper.md / .docx / .pdf                    the written paper
│   ├── presentation.pptx / .pdf                   final presentation, 18 slides
│   ├── presentation_intermediate.pptx / .pdf      intermediate presentation, 10 slides
│   └── PROJECT-STATUS.md / .docx / .pdf           what is done and what is not
├── docs/                reading notes, one file per paper actually read
├── results/             result tables and reports, each traceable to a command
├── data/                datasets, not committed; see data/README.md
├── requirements.txt     pinned versions
└── environment.md       machines, ffmpeg builds, encoder availability
```

Every arm's configuration differs from `cpu_h1_clean.yaml` in exactly one block, and the
comparison scripts assert it. The decks and the Word documents are generated from source
rather than edited by hand, so they can be rebuilt after any change to the results.

## Setup

Requires Python 3.12 and **ffmpeg on the PATH** with `libopus`, `libmp3lame` and
`libopencore_amrnb`.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Windows
.venv/bin/python     -m pip install -r requirements.txt      # Linux / macOS
```

Check that this machine can produce every compression condition:

```
.venv/Scripts/python -c "from src.codecs import check_conditions, ffmpeg_version; print(ffmpeg_version()); print(check_conditions())"
```

If a condition reports `False`, read `environment.md` before continuing: the protocol
change has to be documented, not worked around.

`requirements.txt` pins the CPU build of torch, which is what PyPI serves on Windows and
what the frame-geometry checks and a frozen-encoder baseline on a data subset need. On a
GPU machine (Kaggle, Colab), install the torch build matching that machine's CUDA version
instead of the pinned line, and add a section to `environment.md` recording it.

If `pip` or a model download fails with `CERTIFICATE_VERIFY_FAILED`, an antivirus or a
corporate proxy is inspecting HTTPS traffic. `environment.md` has the fix that keeps
certificate verification on rather than disabling it.

## Reproducing what exists today

Run the tests:

```
.venv/Scripts/python -m pytest tests/ -q
```

Validate that the codec pipeline preserves the 20 ms label grid. No dataset needed,
takes under a minute, and writes `results/codec_alignment_synthetic.csv`:

```
.venv/Scripts/python scripts/check_codec_alignment.py --synthetic 20
```

Verify that WavLM frames land on the 20 ms label grid. Downloads the checkpoint on
first run and writes `results/wavlm_frame_alignment.txt`:

```
.venv/Scripts/python scripts/check_wavlm_frames.py
.venv/Scripts/python scripts/check_wavlm_frames.py --no-forward   # config only, no weights
```

Check the localizer end to end on synthetic audio: freezing, frame counts,
determinism, the padding effect, gradients, overfitting one batch, and timing. Writes
`results/model_check.txt`:

```
.venv/Scripts/python scripts/check_model.py
```

Run the smallest real training run, which exercises the whole chain on a data subset.
Needs the dataset:

```
python -m src.train --config configs/cpu_smoke.yaml
```

Once the dataset is downloaded, discover its real format and run the same validation on
real audio:

```
.venv/Scripts/python scripts/inspect_dataset.py --root data/PartialEdit
.venv/Scripts/python scripts/check_codec_alignment.py --wav-dir data/PartialEdit --limit 20
```

## Compression conditions

Simulated with ffmpeg: encode at the codec's native rate, decode back to 16 kHz mono,
then realign. `seen` conditions are also used as training-time augmentation; `unseen`
conditions are test-only and must never be used during training.

| condition | encoder | bitrate | codec rate | split | note |
|---|---|---|---|---|---|
| `clean` | - | - | 16000 Hz | clean | no compression, reference condition |
| `opus_12k` | libopus | 12k | 16000 Hz | seen | Opus 12 kbps, low-bitrate voice message |
| `opus_24k` | libopus | 24k | 16000 Hz | seen | Opus 24 kbps, typical WhatsApp/Telegram voice message |
| `mp3_32k` | libmp3lame | 32k | 16000 Hz | seen | MP3 32 kbps |
| `mp3_64k` | libmp3lame | 64k | 16000 Hz | seen | MP3 64 kbps |
| `opus_6k` | libopus | 6k | 16000 Hz | unseen | Opus 6 kbps, bitrate below the training range |
| `amrnb_12k2` | libopencore_amrnb | 12.2k | 8000 Hz | unseen | AMR-NB 12.2 kbps at 8 kHz, GSM telephone network |
| `g711_ulaw` | pcm_mulaw | - | 8000 Hz | unseen (fallback) | G.711 mu-law at 8 kHz, fallback if AMR-NB is missing |

### The alignment problem, and why it is checked

Codecs do not return the signal sample-aligned. MP3 adds an encoder delay, Opus stores a
pre-skip, and AMR-NB pads to whole 20 ms frames. A shift of a single 20 ms frame is
enough to make every label in the dataset point at the wrong frame, and the resulting
drop under compression would be a bug rather than a finding.

So every decoded file is realigned against the original by cross-correlation, then
padded or trimmed to exactly the original length, and the lag is logged per file.

Measured on 20 **real** PartialEdit utterances with ffmpeg 9.0.2 (Machine A in
`environment.md`), which is what `results/codec_alignment_real.csv` records:

| condition | delay removed | extra frames trimmed | residual after correction | windows over half a frame |
|---|---|---|---|---|
| `clean`, `mp3_32k`, `mp3_64k` | 0 samples | 0 | 0.00 ms | **0** |
| `opus_12k`, `opus_24k` | 0 samples | 0 | 0.00 ms | **0** |
| `opus_6k` | 1–2 samples | 0 | 0.06 ms | **0** |
| `amrnb_12k2` | **77–79 samples (4.91 ms)** | **1 frame** | 5.44 ms worst case | **0** |

Two things real speech showed that synthetic signals did not. AMR-NB's delay is **not
quite constant**: it varies between 77 and 79 samples across files, and within a file the
residual reaches 5.44 ms, so the per-file correction is doing work a fixed constant could
not. And no condition ever moved a window by more than half a label frame, which is the
threshold that would start reassigning labels.

### Telling a real shift from a coin toss

A cross-correlation always returns *some* best lag, even when the surface is flat. On one
real file under Opus at 12 kbps, one window out of 23 reported a 26 ms shift while the
other 22 agreed on zero. Its correlation at that lag was 0.7694 against 0.7492 at no
shift: moving by 415 samples bought **2%**. An injected, genuine shift gains about 0.9 on
the same measurement.

So each window now reports its correlation at the chosen lag *and* at zero lag, and only
a gain above a margin counts as residual delay. The alignment report lists the rest
separately as "ambiguous", with their largest margin, so a heavily degraded condition
shows up as flat correlation rather than as misalignment that is not there. Under Opus at
6 kbps 110 windows out of 421 are ambiguous, with a largest margin of 0.048; none of them
is a shift.

The earlier synthetic measurement, for comparison:

| condition | delay removed | extra frames trimmed | residual delay after correction |
|---|---|---|---|
| `clean` | 0 samples | 0 | 0.00 ms |
| `opus_12k` | 0 samples | 0 | 0.00 ms |
| `opus_24k` | 0 samples | 0 | 0.00 ms |
| `mp3_32k` | 0 samples | 0 | 0.00 ms |
| `mp3_64k` | 0 samples | 0 | 0.00 ms |
| `opus_6k` | 1 to 2 samples (0.12 ms) | 0 | 0.06 ms worst case |
| `amrnb_12k2` | **80 samples (5.00 ms)** | **1 frame** | 0.00 ms |

Two things to read from this table. First, AMR-NB really does shift the signal by 5 ms
and append a whole 20 ms frame, so the alignment step is doing necessary work. Second,
this ffmpeg build already compensates the MP3 and Opus delays, but another build may
not, which is exactly why the lag is measured and logged on every machine instead of
being assumed.

The residual delay column is the stronger check. The global correction is estimated from
a single window per file; the residual is then re-measured in every window of the
corrected file. Across 300 windows per condition, no window was off by more than one
sample, and none exceeded half a label frame.

## WavLM frames and the 20 ms label grid

`microsoft/wavlm-base-plus`, verified against the downloaded checkpoint by
`scripts/check_wavlm_frames.py`. 94,381,936 parameters, hidden size 768, 12 layers.

| property | value |
|---|---|
| total stride of the conv front end | 320 samples = **20.00 ms** |
| receptive field of one frame | 400 samples = 25.00 ms |
| lookahead past its own label frame | 80 samples = 5.00 ms |
| `do_normalize` | `False` |
| `return_attention_mask` | `True` |

The stride is exactly one label frame, so **encoder frame `i` and label frame `i` start
at the same sample** and the labels never need resampling. That is the convenient part.

The inconvenient part is the receptive field. A frame needs a full 400-sample window to
exist, while the label grid only needs 320, so the encoder usually emits one frame fewer
than `n_samples // 320`:

| duration | samples | label frames | encoder frames | usable |
|---|---|---|---|---|
| 0.10 s | 1,600 | 5 | 4 | 4 |
| 0.25 s | 4,000 | 12 | **12** | 12 |
| 1.00 s | 16,000 | 50 | 49 | 49 |
| 2.00 s | 32,000 | 100 | 99 | 99 |
| 10.0 s | 160,000 | 500 | 499 | 499 |

Note the 0.25 s row: the gap is **not** a constant. It is 1 when `n_samples % 320 < 80`
and 0 otherwise, because a leftover tail of at least 80 samples completes one more
window. The loader therefore keeps `min(n_encoder, n_label)` frames rather than
subtracting 1.

This matters because getting it wrong fails silently. The tensors still have compatible
shapes, training still converges, and every boundary is simply reported 20 ms off. A
2 second utterance would be one frame out of a hundred; on the short edited segments this
project measures, that is a large fraction of the quantity of interest.

**Limitation to report.** Each encoder frame sees 5 ms beyond the end of its own label
frame, so a detected boundary can legitimately arrive up to 5 ms early. This is a
quarter of one frame and it is identical in every codec condition, so it cannot by itself
produce a gap between clean and compressed audio.

The same convolution stack is used by `wavlm-large`, so moving to the larger model does
not change any of this.

## The localizer

`src/models.py` holds `WavLMLocalizer`: a WavLM encoder plus a per-frame binary
classifier. One class covers the simple baseline of the protocol and the stronger
variants, so the ablation changes a hyperparameter instead of switching codebase.

| configuration | total parameters | trainable |
|---|---|---|
| frozen encoder, linear head | 94,382,705 | **769** (0.0008%) |
| frozen encoder, linear head, learned layer weights | 94,382,718 | 782 |
| frozen encoder, MLP head (256 units) | 94,579,057 | 197,121 |

Training 769 parameters on cached features is the lighter substitute the course asks for
when no GPU is available. On this machine a forward pass runs at about 10x real time on
CPU.

### Two WavLM defaults that had to be turned off

The published `wavlm-base-plus` config enables both of these, and both only activate in
training mode, so they would have corrupted training without any error message:

- **`apply_spec_augment=True` with `mask_time_length=10`.** In training mode WavLM masks
  spans of 10 consecutive frames, which is **200 ms**. The edited segments this project
  localizes are themselves 200 to 600 ms, so the masking would erase exactly the
  evidence the model has to find while the labels still asserted it was present.
  Re-enabling it in `scripts/check_model.py` makes two consecutive forward passes differ
  by up to 0.31 in logit, which is the counter-demonstration printed in the report.
- **`layerdrop=0.05`**, which randomly skips transformer layers and makes the
  representation non-deterministic.

This is also why `WavLMLocalizer.train()` keeps a frozen encoder in eval mode. A frozen
encoder left in training mode is not frozen: it is a noisy feature extractor. With the
override, two forward passes in training mode are bit-identical.

### Variable-length batching corrupts the features

`wavlm-base-plus` has `feat_extract_norm="group"`: the convolutional front end
normalizes over time, and padded samples are included in that normalization. The
attention mask cannot undo it, because it is applied after the conv stack. Measured
difference between a 1 s utterance inside a padded batch and the same utterance alone:

| case | relative L2 error per frame | cosine similarity |
|---|---|---|
| equal-length batch (control) | 0.0000 | 1.0000 |
| padded 1.25x, with attention mask | 0.100 | 0.995 |
| padded 1.50x, with attention mask | 0.193 | 0.981 |
| padded 2.00x, with attention mask | 0.360 | 0.934 |
| padded 3.00x, with attention mask | 0.552 | 0.839 |
| padded 3.00x, no attention mask | 0.656 | 0.777 |

The control matters: an equal-length batch agrees with single-item inference to about
1e-5 relative, which is float32 kernel noise, and batch *position* makes no difference
at all. So the degradation above is caused by padding, and it grows roughly in
proportion to the padding ratio.

**Protocol consequence.** Training examples are cropped to a fixed number of frames so
that every batch has equal lengths, and evaluation runs one utterance at a time or
groups by length. This is not a refinement: codecs change file lengths, so uncontrolled
padding could by itself produce a clean-versus-compressed difference that has nothing to
do with compression, and H1 would be measuring an artefact.

### Loss

`masked_bce_loss` is binary cross-entropy averaged over real frames only, so the value
never depends on how much padding a batch contained. `pos_weight` compensates the class
imbalance: edited regions cover a small fraction of each utterance, and without a weight
the model reaches a low loss by answering "genuine" everywhere. The weight is computed
from the training split's actual ratio and recorded in the experiment config, because it
moves the operating point and therefore every threshold-dependent metric.

### Codec augmentation

`sample_condition` draws one condition per training sample from `clean` plus the four
seen codecs. Two properties are enforced in code rather than left to discipline:

- an **unseen** condition in the pool raises an error, because a leak would make the
  unseen-codec results meaningless and H2 unfalsifiable;
- `clean` stays in the pool, since H2 claims codec augmentation helps on compressed audio
  *without* a significant drop on clean audio.

The mixture weights are a hyperparameter, not a constant: the share given to `clean`
trades clean accuracy against compressed accuracy, so whatever is used goes in the config.

## The data loader

`src/data.py` turns the release into training batches. It is written against the format
documented on the Zenodo record and **corrected against the real CSV** (see
`results/dataset_inspection.txt`); every assumption is still enforced at load time and
fails with a message naming what it found. On a fresh copy of the data run
`scripts/inspect_dataset.py` first; where it disagrees, change the module and say so.

### Frame labels are derived, not distributed

The CSV gives the edited regions in **seconds**; the 20 ms labels are computed here.

The format was corrected once the real file arrived, and the published description had
two errors that would each have produced wrong labels. There is **no header row**; the
first field is a path relative to the dataset root (`E1/p237/...`), so the subset comes
from it; the **last** field is the total duration, not the fourth as the version 1.0
Zenodo page said; and the boundaries in between are one start/end pair per region. Of the
85,007 rows, 84,387 have one region, 615 have two and **5 have three**, although the
documentation mentions at most two. All of this was verified by parsing the whole file:
no region boundary anywhere exceeds the last field, which is what settles the column
order. Details in [data/README.md](data/README.md).

Because a real-valued boundary does not land on the frame grid, a frame can be partly
edited, which needs a stated convention:

| `label_mode` | a frame is edited when | effect |
|---|---|---|
| `overlap` (default) | the region touches it at all | segments up to one frame wider at each end, so boundary error gains a small outward bias |
| `center` | its midpoint falls inside the region | unbiased on average, but labels a frame genuine when up to half of it is edited |

The two differ by at most one frame (20 ms) per boundary, and `overlap` labels are always
a superset of `center` labels. Either is defensible; the choice is fixed before the final
runs and stated in the paper, because it moves the boundary-error numbers without any
model changing. It is identical across codec conditions, so it cannot create a
clean-versus-compressed gap.

### Three design decisions worth defending

**Fixed-length crops, never silent padding.** Since padding changes WavLM features (see
above), training uses equal-length crops of `n_frames`, and a crop is cut so that the
encoder emits exactly `n_frames`. Files shorter than one crop are **dropped and counted**
in `n_dropped`, not zero-padded. `collate_frames` *refuses* a mixed-length batch unless
`allow_padding=True` is passed deliberately. Codecs change file lengths, so a mixed batch
is easy to assemble by accident, and that accident could manufacture an H1 result.

**`pos_weight` comes from the crops, not the files.** The crop distribution differs from
the file distribution, and not in a predictable direction. Measured on the test fixture:
every file contains an edited region, yet **57% of 30-frame crops contain none**, while
the positive rate *among* crops is *higher* than the file-level rate (19.8% against
15.9%), because a region that does land inside a short crop fills much of it.
`estimate_positive_rate` therefore samples the real crop distribution and reports the
fraction of entirely negative crops, which is what explains a model collapsing to
"genuine everywhere". Computing the weight from whole files would be wrong by an unknown
factor, and so would every threshold-dependent metric.

**The release's own speaker splits, preferred over ours.** PartialEdit ships a speaker
partition (20 train, 20 dev, 70 eval) in `PartialEdit_spk.zip`, and `data.speaker_lists`
selects it. A result is only comparable with the published ones when the split is the
published one. Our own seeded speaker-disjoint split remains available for PartialSpoof
or an ad hoc corpus, and is a deterministic function of `(speakers, fractions, seed)` so
it never depends on file order on disk.

Either way the disjointness is **checked and raises if violated**, including on the
official lists. This matters more than usual here: WavLM features carry speaker identity
strongly, so a shared speaker lets the model recognise the voice instead of the edit, and
every score would be optimistic.

### Integrity checks performed at load time

The loader refuses to continue, or reports, rather than loading half a dataset quietly:

- a malformed annotation row is counted and sampled in the report rather than skipped
  silently, and an odd number of boundary values raises;
- audio not at 16 kHz raises, since one 20 ms frame is 320 samples only at 16 kHz;
- E1 and E2 share VCTK filenames, so paths rather than basenames identify a file, and
  the same applies to the precomputed compressed pool;
- a CSV duration disagreeing with the real file header by more than half a frame is
  counted as a mismatch, because that row is probably describing a different recording;
- rows whose audio is missing are counted and sampled in the report;
- after codec augmentation, a changed sample count raises, since labels would shift.

## Training and evaluation

A run is described by one YAML file plus a seed, and nothing else. `src/train.py` turns
that into a directory under `results/runs/<name>_seed<n>/` containing the resolved
config, the environment, a per-epoch log, the split summary, the checkpoint and a
summary. That is what makes a number in a table traceable back to the run that produced
it, which the course grades.

```
python -m src.train    --config configs/h1_baseline_clean.yaml --seed 0
python -m src.evaluate --run results/runs/cpu_h1_clean_seed0 --split dev
```

### What the code refuses to do

Each of these is a config that would run happily and produce a number nobody could trust.
They raise instead, and there is a test for each one.

| Refused | Why |
|---|---|
| an unseen codec in `training.codec_pool` | training on it makes every unseen-codec result meaningless, and nothing about the run would look wrong |
| an unknown key in any section | a misspelled key falls back to a default while the config file claims otherwise |
| `n_frames: null` with `batch_size > 1` | whole files have different lengths, so the batch would be padded, and padding changes WavLM features |
| `cache_features` with `resample_per_epoch` | resampling changes every item each epoch, so cached features would be stale |
| `cache_features` with a trainable encoder | features change after every optimiser step |
| writing into an existing run directory | overwriting silently is how a table ends up describing a run that no longer exists |
| scoring the test split without `--confirm-test` | the protocol scores test once, at the end; an easy flag stops it becoming a second dev set |
| evaluating a checkpoint with no saved threshold | that run did not finish, and scoring it at an arbitrary 0.5 would look like a result |

One more guard lives in the tests rather than the code: `test_h1_and_h2_differ_only_in_the_augmentation`
asserts that the two configs differ **only** in `name` and `training.codec_pool`. H2
claims codec augmentation is what helps; if someone also changes the learning rate, the
comparison measures the sum of both changes and the ablation is worthless.

### The threshold is chosen once

It is selected on the development set under `clean` at the end of training, saved in the
checkpoint, and reused unchanged for every test condition. Re-tuning it per condition
would hide exactly what H1 measures: a model whose scores collapsed under compression can
still look acceptable at a threshold fitted to that collapse.

That choice has a consequence worth stating in the paper: the reported drop under
compression mixes a genuine loss of discriminability with a threshold that no longer
fits. Which is why **frame EER is always reported next to F1, IoU and boundary error**.
EER needs no threshold, so the pair separates the two causes. Either alone misleads.

Early stopping also watches dev frame EER rather than the loss or F1, so model selection
does not depend on a threshold that has not been chosen yet.

### Making a CPU run feasible

With a frozen encoder and `resample_per_epoch: false`, the dataset returns the same crop
and the same codec for item *i* in every epoch, so its encoder output never changes.
`train.py` caches those outputs in RAM as float16, together with the labels, and a cache
hit then costs no audio decoding and no ffmpeg at all. On the end-to-end synthetic run,
the first epoch took 9 s and every later epoch 4 s.

The trade-off is explicit: stable items make the run cacheable and bit-reproducible, but
the head sees one fixed crop per file instead of a new one each epoch. With a
769-parameter linear head that costs little; when fine-tuning the encoder it matters, so
set `resample_per_epoch: true` and the cache is refused rather than silently stale.

### Precomputing the compressed pool

Compressing on the fly costs two ffmpeg processes per training item, which dominates
everything else in the H2 arm. `scripts/make_compressed_set.py` does it once:

```
python scripts/make_compressed_set.py --config configs/h2_codec_augmented.yaml --dry-run
python scripts/make_compressed_set.py --config configs/h2_codec_augmented.yaml --out data/compressed --workers 8
```

It takes the dataset definition from the **training config**, not from a directory walk,
so the files it compresses are exactly the files training will read. Output layout:

```
data/compressed/<condition>/<subset>/<filename>.wav
```

The `<subset>` level is load-bearing. E1 and E2 are built from the same VCTK utterances
and share filenames, so a flat layout would have one subset overwrite the other and half
the dataset would be paired with the wrong labels. `clean` is skipped: it is a byte copy
of the source, and the loader reads the source directly for it.

**Resumable, and suspicious of its own earlier output.** A run over several gigabytes
gets interrupted. On resume, an existing file is re-used only if its header reports
exactly the same number of samples as the source at 16 kHz; a truncated file left behind
by a kill signal is redone. Trusting it because the path exists would shift every label
after the cut, on an unknown subset of the data, with nothing to show it happened.
Verified in the tests, and by hand: truncating one output and re-running reports
`1 to do, 15 already present and valid`.

A failed file produces a row in the report instead of ending the job, and re-running the
same command retries only the failures.

**The report is a deliverable, not a by-product.** It records the delay removed and the
correlation after realignment, per file, so the lag distribution per codec on *real* data
can go in the paper, and files whose correlation is below 0.5 are listed for inspection
rather than silently trained on. The same table that
`scripts/check_codec_alignment.py` produces on synthetic audio, measured on the real
dataset.

If the loader cannot find a precomputed file it compresses on the fly and increments
`n_fallback`, which appears in the run log. A half-built pool therefore shows up as a
number rather than as a run that is mysteriously slow.

### Micro and macro are both reported

`frame_f1_micro` pools every frame, so long utterances dominate. `frame_f1_macro`
averages per file, so each utterance counts once. A large gap between them means the
conclusion depends on utterance length, which is worth knowing before drawing one.
Segment counts (`n_missed`, `n_false_alarm`, `files_with_no_prediction`) sit next to the
boundary error in every table, because a model that predicts almost nothing otherwise
shows an excellent boundary error computed on its few lucky segments.

## The demo

`demo/localize.py` is the figure for the final presentation. It takes one utterance, runs
the **same** trained model with the **same** frozen threshold under several conditions,
and plots what changes:

```
python demo/localize.py --run results/runs/cpu_h1_clean_seed0 --from-dataset 0 --split test
python demo/localize.py --run results/runs/cpu_h1_clean_seed0 --audio voice.wav --true-region 1.20 1.75
python demo/localize.py --run results/runs/cpu_smoke_seed0 --synthetic
```

The first two need the dataset in `data/PartialEdit`. The third does not, but
`cpu_smoke_seed0` is not committed: produce it first with `bash scripts/run_all.sh smoke`,
or point `--run` at any directory in `results/runs/`, which are committed.

Each condition gets two stacked panels on a shared time axis: the waveform with the true
region outlined in blue and hatched and the predicted region filled in red, and below it
the per-frame probability with the frozen threshold drawn as a dashed line. The second
panel matters as much as the first: it shows whether a miss was the scores collapsing or
just the threshold no longer fitting, which is the same distinction the results tables
make with EER against F1.

Defaults are `clean` and `opus_24k`, the typical WhatsApp voice-message bitrate, so the
default figure is the project's central claim in one picture.

Three choices worth mentioning:

- **Blue hatching for the truth, red fill for the prediction.** The brief asks for the
  prediction in red, so red it is; the truth is blue rather than green because red
  against green is the one pair a noticeable share of any audience cannot separate, and
  this gets projected on a screen.
- **`--from-dataset` is the preferred path**, because the true regions then come from the
  dataset rather than from whatever was typed on the command line.
- **No ground truth means no metrics.** Scoring against all-genuine labels would print an
  F1 that reads like a measurement of the model and is not one, so the panel title
  describes the predicted regions instead and says plainly that nothing is being measured.

`--synthetic` renders the whole figure with no dataset at all, which is how it was
checked before the data arrived. Its "edit" is an added tone, not a deepfake, and the
script says so on screen.

## Metrics

Positive class is "manipulated". Scores are higher for frames more likely to be edited.

- **EER** over 20 ms frames, swept over distinct score values so that score ties do not
  create operating points the model cannot reach.
- **Frame F1**, precision and recall on the manipulated class.
- **Frame IoU** over all manipulated frames, and **Segment IoU** with greedy matching of
  predicted to true segments.
- **Boundary Error** in ms on matched segments, reported both as a mean absolute error
  and as a signed bias, so a systematic shift caused by a codec cannot hide inside an
  absolute value.
- Segment counts (`n_missed`, `n_false_alarm`) are always reported next to the boundary
  error, because a model that predicts almost nothing would otherwise show an excellent
  boundary error computed on one lucky segment.

Every metric is reported per condition, together with the drop relative to `clean`.

## Experimental protocol

Splits are fixed by speaker, with no speaker overlap between train, dev and test. The
decision threshold is chosen once on the dev set and then kept fixed for every test
condition; choosing it per condition would make the compression comparison meaningless.
Batches contain equal-length crops, for the reason measured above.

1. Clean, in-domain: train on E1+E2, test clean. Sanity check.
2. H1: models trained on clean audio, tested on every codec condition.
3. H2: same models trained with codec augmentation, tested on clean and all conditions.
4. Unseen editing method: train on E1, test on E2, and the reverse, clean and compressed.
5. Cross-dataset: test on PartialSpoof, clean and compressed.

Ablation: with vs without codec augmentation; seen vs unseen codecs; Opus-only vs
Opus+MP3 augmentation. At least 3 seeds per main configuration, reported as mean and
standard deviation, with a paired test or bootstrap confidence intervals on the key
comparison.

## Data

Not committed. See [data/README.md](data/README.md) for download links and the expected
layout.

- **PartialEdit** (Interspeech 2025), subsets E1 (VoiceCraft) and E2 (SSR-Speech),
  built from VCTK, labels at 20 ms resolution. Main dataset.
- **PartialSpoof**, 20 ms segment labels. Cross-dataset evaluation only, and the dataset
  BAM was published on, so a BAM reproduction starts from it too.

## References

Read before citing. No reference is listed here that has not been read.

- Zhang et al., *PartialEdit: Identifying Partial Deepfakes in the Era of Neural Speech
  Editing*, Interspeech 2025. arXiv:2506.02958
- Zhong, Li, Yi, *Enhancing Partially Spoofed Audio Localization with Boundary-aware
  Attention Mechanism*, Interspeech 2024. arXiv:2407.21611, code:
  https://github.com/media-sec-lab/BAM — read at commit `55f3fb9e`, see
  [docs/bam_reproduction_notes.md](docs/bam_reproduction_notes.md). **That repository has
  no licence file**, so its code must not be copied into this one.
- Fursule et al., *Towards Robust Partial-Edit Deepfake Localization: An Edit and
  Generator Conditioned Analysis*, arXiv:2611.26903
- Chen et al., *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech
  Processing*, 2022
