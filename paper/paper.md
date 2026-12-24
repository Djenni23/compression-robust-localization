# Compression-Robust Localization of Partially Edited Speech

**Djeneba Diallo**
Student number 262168023
Master's programme in Artificial Intelligence and Intelligent Systems
Istanbul Atlas University
Advanced Artificial Intelligence (3000004032), Section 1

---

## Abstract

Neural speech editing systems can replace a few words inside an otherwise authentic
recording. Detecting that an utterance has been edited is a studied problem; finding
*where* the edit is, at frame resolution, is studied only on clean audio. Yet the
recordings that matter in practice, voice messages and phone calls, are always lossily
compressed before they are ever examined.

This paper asks whether frame-level localization of edited speech survives lossy
transmission codecs, including codecs and bitrates absent from training, and whether
randomized codec augmentation recovers what is lost. We build a label-preserving
compression pipeline over the PartialEdit corpus covering Opus, MP3 and AMR-NB, and
report frame-level EER alongside segment IoU and boundary error in milliseconds, metrics
prior work on this corpus does not provide.

Over three seeds, **compression degrades localization monotonically with bitrate**:
frame EER rises from 0.2101 on clean audio to 0.2381 under an unseen Opus at 6 kbit/s.
The mechanism is not blindness but over-triggering — the model almost never misses an
edited region (1 of 263 on clean), while frame precision falls from 0.451 to 0.337 as
the bitrate drops. **Codec augmentation did not recover the loss**: it helped
consistently in only the most extreme condition (-0.0028 EER at 6 kbit/s, 3 of 3 seeds)
and cost +0.0045 EER on clean audio, so our second hypothesis is rejected on its own
terms. A classical baseline — LFCC features with a small CNN, 40,000 parameters and no
pretraining — gives the sharpest result: **on clean audio it wins on every metric**
(frame EER 0.1484 against 0.2101), **and under compression it collapses eleven times
harder** (+0.3015 against +0.0280 at worst). Evaluated on clean audio alone, the two
model families rank in the opposite order from how they rank under any codec in the
protocol. We also report a larger problem compression does not cause: the model emits
roughly eleven predicted segments per true edited region, and its predictions sit inside
the true span. Temporal coherence, not channel robustness, is the binding constraint on
this task at this scale.

## 1. Research question and hypotheses

**Question.** Does frame-level localization of edited speech remain reliable when the
audio is compressed by lossy transmission codecs, including codecs never seen during
training? Can training with codec augmentation recover the lost performance?

**H1.** A localizer trained on clean audio loses a substantial part of its performance
under Opus, MP3 and AMR-NB compression.

**H2.** Training the same localizer with randomized codec augmentation improves frame F1,
segment IoU and boundary error on compressed audio, including on codecs and bitrates
never seen in training, without a significant drop on clean audio.

Both are falsifiable in the obvious way: H1 fails if the gap between clean and compressed
conditions is small, and H2 fails if augmentation does not close it, or if it closes it
at the cost of clean-audio performance.

## 2. Why this question is open

### 2.1 Two different things called "codec"

The term is ambiguous in this literature and the ambiguity matters here.

A **neural codec** such as Encodec is used *inside* a speech editing system: the waveform
is encoded into discrete tokens, some tokens are replaced, and the sequence is decoded
back to audio. The PartialEdit corpus ships `E1-Codec` and `E2-Codec` subsets which are
exactly this: the editor's output before its final cut-and-paste step, so that the
unedited regions have also passed through Encodec.

A **transmission codec** such as Opus, MP3 or AMR-NB is applied to a *finished* file, to
make it small enough to send. This is what a WhatsApp voice message or a GSM call does,
and it is what this paper studies.

The two conditions are unrelated, and we never conflate them. Where this paper says
"compression" it always means the second.

### 2.2 What the prior work does and does not cover

PartialEdit [1] introduces the corpus and evaluates localization with BAM [2] on a
WavLM-Large front end at 20 ms resolution. It reports **frame-level EER only**: no
segment IoU, no frame F1, no boundary error in milliseconds. Its in-domain clean EER is
roughly 3.6–3.8% on the E1 and E2 subsets, while transfer across editing systems degrades
sharply. It reports no result under any transmission codec, and does not discuss
compression, transmission channels or channel robustness, including in its limitations.

BAM [2] introduces the boundary-aware attention mechanism this corpus is usually
localized with. Its released implementation reports frame-level EER, accuracy, precision,
recall and F1, and is configured by default for 160 ms segments on PartialSpoof.

So the opening is specific: **localization under transmission compression is not
evaluated anywhere**, and the segment-level and boundary-level metrics that would
describe *how* a localizer fails are not reported even on clean audio.

### 2.3 One honest qualification

PartialEdit's own conclusion states that including codec-processed bona fide audio in
training improves localization of content-edited regions. H2 is therefore **not novel in
form** — "train with codec data, localize better under codec conditions" has a precedent
in that paper. It is novel in domain (lossy transmission codecs applied to a finished
file) and in requiring generalisation to codecs and bitrates never seen in training. We
state this rather than wait for a reviewer to.

## 3. Data

### 3.1 Corpus

PartialEdit [1], version 1.1 (Zenodo record 18829689). Built from VCTK. Two subsets are
public: **E1** (edited with VoiceCraft) and **E2** (SSR-Speech); E3 and E4 are withheld
for licensing reasons. Audio is 16 kHz mono, which we verify from the file headers rather
than assume, since one 20 ms frame is 320 samples only at that rate.

We use version 1.1 rather than 1.0 deliberately. Every checksum differs between the two,
and the `E2` and `E2-Codec` archive sizes are swapped, which suggests the two were
mislabelled in the first release.

### 3.2 Annotations, and two corrections to the published description

The annotation file gives each edited region in seconds. Its real format, determined by
parsing all 85,007 rows rather than from the record description, is: no header row; a
subset-qualified path as the first field; the **total duration as the last field**; and
one start/end pair per region in between.

Over the E1 subset specifically, 42,140 files carry one edited region, 328 carry two and
3 carry three.

Two properties contradict the published description of version 1.0, and either would have
produced systematically wrong labels:

1. **The duration is the last field, not the fourth.** No region boundary in any of the
   85,007 rows exceeds the last field, whereas reading the fourth field as the duration
   contradicts the data on every two-region row.
2. **Some files carry three edited regions**, not at most two: 84,387 rows have one
   region, 615 have two and 5 have three.

### 3.3 Frame labels

The 20 ms frame labels are **derived** by us; they are not distributed. A real-valued
boundary does not land on the frame grid, so a frame can be partly edited and the
convention must be stated. We mark a frame as edited if the region overlaps it at all,
which rounds each region outward to whole frames and so gives boundary errors a small
outward bias of at most one frame. The alternative, marking a frame by whether its
midpoint falls inside the region, is unbiased on average but labels a frame genuine when
up to half of it is edited. The two differ by at most 20 ms per boundary, the choice is
fixed before any final run, and it is identical in every codec condition, so it cannot
produce a difference between clean and compressed audio.

### 3.4 Splits

We use the corpus's **own speaker partition**, so that results are comparable with
published ones, and we verify at load time that no speaker appears in two splits rather
than trusting the claim. A speaker-disjoint split matters more than usual here: WavLM
features carry speaker identity strongly, so a shared speaker would let the model
recognise the voice instead of the edit.

Loaded over the E1 subset, the partition gives:

| Split | Speakers | Utterances | Hours |
|---|---|---|---|
| train | 20 | 7,850 | 7.8 |
| dev | 20 | 7,780 | 7.8 |
| test | 69 | 26,841 | 26.3 |

All 42,471 annotation rows for E1 matched an audio file, with no unparsable row and no
disagreement between the annotated duration and the file header.

One detail is worth recording because it is the kind that silently breaks a
speaker-disjoint guarantee. Most VCTK speakers are named `pNNN`, but the corpus also
contains one called **`s5`**. Code matching only `pNNN` refused those files outright,
which is how this was noticed; code that had instead fallen back to a nearby match would
have filed them under another speaker with no symptom. We read the speaker from the
per-speaker directory the release provides, and raise rather than guess.

## 4. Method

### 4.1 Compression conditions

Each condition encodes at the codec's native rate and decodes back to 16 kHz mono.
Conditions marked *seen* are also used as training-time augmentation; *unseen* conditions
are test-only and never reach training. The code refuses an unseen condition in a
training pool rather than relying on discipline.

| Condition | Encoder | Bitrate | Codec rate | Split |
|---|---|---|---|---|
| `clean` | — | — | 16 kHz | reference |
| `opus_24k` | libopus | 24 kbps | 16 kHz | seen |
| `opus_12k` | libopus | 12 kbps | 16 kHz | seen |
| `mp3_64k` | libmp3lame | 64 kbps | 16 kHz | seen |
| `mp3_32k` | libmp3lame | 32 kbps | 16 kHz | seen |
| `opus_6k` | libopus | 6 kbps | 16 kHz | **unseen** |
| `amrnb_12k2` | libopencore_amrnb | 12.2 kbps | 8 kHz | **unseen** |

`opus_24k` approximates a typical voice-message bitrate; `amrnb_12k2` at 8 kHz
approximates a GSM telephone channel, and is unseen in both codec family and sampling
rate.

### 4.2 Label-preserving alignment

Codecs do not return the signal sample-aligned. A shift of a single 20 ms frame would
make every label point at the wrong frame, and the resulting "drop under compression"
would be an artefact rather than a finding.

Every decoded file is therefore realigned against its original by normalised
cross-correlation, measured on the highest-energy window, then padded or trimmed to
exactly the original sample count. The delay removed is logged per file.

Measured on 20 real utterances with ffmpeg 9.0.2:

| Condition | Delay removed | Extra frames trimmed | Residual after correction |
|---|---|---|---|
| `clean`, `mp3_32k`, `mp3_64k` | 0 samples | 0 | 0.00 ms |
| `opus_12k`, `opus_24k` | 0 samples | 0 | 0.00 ms |
| `opus_6k` | 1–2 samples | 0 | 0.06 ms |
| `amrnb_12k2` | **77–79 samples (4.91 ms)** | **1 frame** | 5.44 ms worst case |

*(`results/codec_alignment_real.csv`)*

Two observations. AMR-NB genuinely delays the signal by about 5 ms and appends a whole
20 ms frame, and its delay is **not quite constant**: it varies between 77 and 79 samples
across files, so a fixed constant would not correct it. And no window in any condition
ended up more than half a label frame away from its correct position, which is the
threshold at which labels would start being reassigned.

Validating this required one methodological care. A cross-correlation always returns
*some* best lag, even where a low bitrate has flattened the signal and the answer is
arbitrary. On one real file under Opus at 12 kbps, one window out of 23 reported a 26 ms
shift while the other 22 agreed on zero; its correlation at that lag was 0.7694 against
0.7492 at no shift, a gain of 2%, where an injected genuine shift gains about 0.9. We
therefore require a minimum gain in correlation before a non-zero lag counts as a
residual, and report the remaining windows separately as ambiguous.

### 4.3 Model

A frozen **WavLM-Base+** encoder with a per-frame binary classifier: one hidden layer of
256 units, GELU, dropout 0.1, and a single output. 94.6M parameters in total, of which
**197k train**. Freezing the encoder is the lighter substitute the course allows in the
absence of a GPU, and it makes the encoder output cacheable.

The encoder's convolutional front end has a total stride of **320 samples, exactly
20 ms**, so encoder frame *i* and label frame *i* begin at the same sample and no label
resampling is needed. Its receptive field is 400 samples, so each frame also sees 5 ms
beyond the end of its own label frame; a detected boundary can legitimately arrive up to
5 ms early. That is a quarter of one frame and is identical in every condition.

Because the receptive field exceeds the stride, the encoder emits one frame fewer than
`n_samples // 320` for most lengths and exactly the same number for some, so we keep
`min(n_encoder_frames, n_label_frames)` rather than subtracting a constant. Checked
against the checkpoint itself, our frame count agrees with the library's on every length
tested.

Two defaults in the published WavLM configuration are turned off, and both only activate
in training mode, so neither would have announced itself:

- `apply_spec_augment` with `mask_time_length=10`, which masks spans of **200 ms**. The
  edited segments this work localizes are 0.66 s in the median, so this masking would
  erase the evidence while the labels continued to assert it was present.
- `layerdrop`, which randomly skips transformer layers and makes the representation
  non-deterministic.

### 4.4 Batching

Batches contain equal-length crops, and mixed-length batches are refused by the code.
This is not a refinement. WavLM-Base+ normalises over time in its convolutional front
end, so padding changes the features of the padded item: measured, a padding ratio of
only 1.25 already shifts them by 0.10 in relative L2 and a ratio of 3 by 0.55, while an
equal-length batch agrees with single-item inference to within float noise. Since codecs
change file lengths, uncontrolled padding could by itself manufacture a difference
between clean and compressed audio.

*(`results/model_check.txt`)*

### 4.5 Loss

Binary cross-entropy averaged over real frames only, with a positive-class weight
measured from the **crop** distribution rather than the file distribution. These differ,
and not in an obvious direction: every file contains an edited region, yet a large
fraction of short random crops contain none, while the positive rate among crops can be
*higher* than the file-level rate because a region that does land in a short crop fills
much of it.

### 4.6 Metrics

The positive class is "manipulated". We report, per condition and as a change against
clean:

- **Frame EER**, threshold-free, over 20 ms frames, swept over distinct score values so
  that score ties do not create operating points the model cannot reach.
- **Frame F1**, precision and recall, micro-averaged over frames and macro-averaged over
  files; the gap between the two says whether a conclusion depends on utterance length.
- **Frame IoU** and **segment IoU**, the latter with greedy matching of predicted to true
  segments.
- **Boundary error** in milliseconds on matched segments, reported both as a mean
  absolute error and as a **signed bias**, because a codec that shifts predictions
  systematically would be invisible in an absolute value.
- **Segment counts**: missed segments, false alarms, and files with no prediction at all.
  These accompany the boundary error in every table, since a model that predicts almost
  nothing would otherwise show an excellent boundary error computed on its few lucky
  segments.

Reporting EER alongside the threshold-dependent metrics is deliberate. The decision
threshold is chosen once, on the development set under the clean condition, and reused
unchanged for every test condition; re-tuning it per condition would hide exactly what H1
measures. The consequence is that the threshold-dependent metrics mix a genuine loss of
discriminability with a threshold that no longer fits, and only EER separates the two.

## 5. Results

All numbers below are the mean and standard deviation over **three seeds** per
configuration, produced by `scripts/aggregate_seeds.py` into
[`results/paper_tables.md`](../results/paper_tables.md). The test set is a
**speaker-balanced sample of 250 utterances** from the official 69-speaker evaluation
split: 70,586 frames, 263 annotated edited regions, 13.78 % positive frames. The sample
is drawn round-robin across speakers so that all 69 appear (3 to 4 files each); drawing
the first 250 rows instead would have covered 4 speakers, and an earlier version of this
work did exactly that before the error was caught.

The decision threshold is selected once per run on the clean development set and reused
unchanged for all seven test conditions.

### 5.1 Clean, in-domain

| Metric | Clean-trained |
|---|---|
| Frame EER | 0.2101 ± 0.0048 |
| Frame F1 (micro) | 0.5449 ± 0.0031 |
| Frame F1 (macro over files) | 0.5321 |
| Frame precision / recall | 0.451 / 0.689 |
| Frame IoU | 0.3744 ± 0.0029 |
| Boundary error | 206.5 ± 12.0 ms |

Micro and macro F1 differ by 0.013, so none of the conclusions below depends on
utterance length.

Two properties of this operating point matter more than the headline numbers.

**Detection is close to saturated; delimitation is not.** Of 263 annotated edited
regions, the clean-trained model misses **1**, and there is **no** file for which it
predicts nothing at all. Finding *that* an edit is present is, at this scale, almost
solved. But the model emits **3,018 predicted segments** for those 263 true ones — about
eleven fragments per region, and 2,756 segments that match nothing. Frame recall (0.689)
is well above frame precision (0.451) for the same reason.

**The predicted region sits inside the true one.** The signed boundary biases are
**+162 ms at the start** and **-194 ms at the end**: predictions begin late and stop
early, shrinking each region by roughly 350 ms on average. An absolute boundary error
would have hidden this, which is why Section 4.6 reports the signed bias as well.

Together these say the model has learned a frame-wise cue that fires in bursts inside an
edited region rather than a region-level representation with boundaries. This is the
dominant error mode of the system, larger than anything compression does to it, and
Section 6 returns to it.

### 5.2 H1: degradation under compression

**H1 is supported.** Every one of the six compressed conditions is worse than clean on
frame EER, F1 and IoU, for all three seeds, and the degradation is larger than the
seed-to-seed spread.

| Condition | Bitrate | Frame EER | Change vs clean | Frame F1 | Change vs clean | p (paired t) |
|---|---|---|---|---|---|---|
| `clean` | — | 0.2101 ± 0.0048 | — | 0.5449 | — | — |
| `mp3_64k` (seen) | 64 k | 0.2133 ± 0.0045 | +0.0032 | 0.5378 | -0.0070 | 0.078 |
| `opus_24k` (seen) | 24 k | 0.2142 ± 0.0045 | +0.0041 | 0.5370 | -0.0079 | 0.015 |
| `mp3_32k` (seen) | 32 k | 0.2199 ± 0.0042 | +0.0098 | 0.5149 | -0.0300 | 0.008 |
| `opus_12k` (seen) | 12 k | 0.2201 ± 0.0047 | +0.0100 | 0.5152 | -0.0297 | 0.001 |
| `amrnb_12k2` (**unseen**) | 12.2 k | 0.2297 ± 0.0032 | +0.0196 | 0.5073 | -0.0376 | 0.002 |
| `opus_6k` (**unseen**) | 6 k | 0.2381 ± 0.0032 | +0.0280 | 0.4677 | -0.0772 | 0.001 |

Three things are worth stating precisely.

**The loss is monotone in bitrate, within each codec family.** Opus: +0.0041 at 24 k,
+0.0100 at 12 k, +0.0280 at 6 k. MP3: +0.0032 at 64 k, +0.0098 at 32 k. The effect is
therefore not an artefact of one particular encoder; it tracks how much information the
codec discards.

**The mechanism is over-triggering, not blindness.** As the bitrate falls, frame
**recall rises** (0.689 clean to 0.764 at `opus_6k`) while frame **precision collapses**
(0.451 to 0.337), and the number of predicted segments grows from 3,018 to 4,010. The
compressed signal does not hide the edit; it makes the model's frame-wise cue fire in
more places. Missed regions go *down* under compression (1.0 to 0.0), not up.

**On unseen conditions, one comparison is controlled and one is not.** `amrnb_12k2`
(12.2 kbit/s) loses roughly twice what `opus_12k` (12 kbit/s) loses, at essentially the
same bitrate — this is the cleanest unseen-versus-seen contrast available here. It is
still not decisive, because AMR-NB is narrowband (8 kHz sampling) while Opus at 12 k is
not, so *unseen codec* and *reduced bandwidth* are not separated. `opus_6k` is the worst
condition overall, but it is both unseen **and** the lowest bitrate tested, so it cannot
be used to argue that unseen-ness as such is what hurts.

**Paired statistics.** Differencing each condition against clean *within* each seed
removes the shared seed variation, and the remaining differences are stable: the paired
standard deviation is 0.0006 to 0.0017 against mean differences of 0.0032 to 0.0280. The
p-values in the last column come from a paired t-test over seeds, and the percentile
bootstrap interval excludes zero for all six conditions. They rest on a normality
assumption three points cannot establish, and the exact permutation test over 2^3 = 8
sign assignments has a floor of p = 0.25, so none of this reaches conventional
significance at this sample size. What it shows is that the H1 effect is large relative
to its own seed-to-seed variation, which is the strongest statement three seeds support.
Full output: `results/paired_tests.md`.

**A warning about two of our own metrics.** Segment IoU and boundary error appear to
*improve* under compression (segment IoU 0.4731 clean to 0.5000 at `mp3_32k`; boundary
error 206.5 ms to 197.2 ms). This is not an improvement. Both are computed on *matched*
segments, and compression makes the model emit more of them, so a true region is likelier
to be covered by something and the matched candidate likelier to lie near a boundary.
They are confounded by the predicted-segment count and must be read next to it; the
frame-level metrics are not affected by matching and carry the H1 conclusion alone.

### 5.3 H2: codec augmentation

**H2 is not supported.** As stated in Section 1, H2 required augmentation to improve
compressed-condition performance *including on unseen codecs* and *without a significant
drop on clean audio*. Neither half holds.

| Condition | Clean-trained EER | Augmented EER | Difference | Seeds improved |
|---|---|---|---|---|
| `clean` | 0.2101 ± 0.0048 | 0.2147 ± 0.0018 | **+0.0045** ± 0.0066 | 0 / 3 |
| `opus_12k` (seen) | 0.2201 ± 0.0047 | 0.2215 ± 0.0007 | +0.0014 ± 0.0055 | 2 / 3 |
| `opus_24k` (seen) | 0.2142 ± 0.0045 | 0.2179 ± 0.0014 | +0.0038 ± 0.0059 | 1 / 3 |
| `mp3_32k` (seen) | 0.2199 ± 0.0042 | 0.2209 ± 0.0006 | +0.0010 ± 0.0038 | 2 / 3 |
| `mp3_64k` (seen) | 0.2133 ± 0.0045 | 0.2164 ± 0.0012 | +0.0031 ± 0.0056 | 1 / 3 |
| `opus_6k` (unseen) | 0.2381 ± 0.0032 | 0.2353 ± 0.0012 | **-0.0028** ± 0.0025 | **3 / 3** |
| `amrnb_12k2` (unseen) | 0.2297 ± 0.0032 | 0.2317 ± 0.0012 | +0.0021 ± 0.0030 | 1 / 3 |

Differences are taken **within each seed** and then averaged, because seed *k* of both
arms shares a data split, a subsample and an initialisation stream; differencing first
removes that shared variation. A negative difference means augmentation helped.

**The only condition where augmentation helps consistently is `opus_6k`**: -0.0028 EER,
in all three seeds. That is the most severe condition in the protocol, and it is the one
case where the pre-registered prediction survives. Even there the effect is small — the
spread (0.0025) is nearly as large as the mean (0.0028), so with three seeds this is a
consistent *direction*, not a measured magnitude.

**Everywhere else augmentation is neutral or mildly harmful.** On the four seen
conditions the difference is positive (worse) in the mean, with 1 to 2 of 3 seeds
improving — indistinguishable from noise. On clean audio augmentation costs +0.0045 EER
and no seed improves, which is the clean-audio drop H2 explicitly disallowed. On the
other unseen condition, `amrnb_12k2`, augmentation is slightly worse.

This is a negative result, and we report it as one. The part worth keeping is that it is
not uniform: augmentation buys something exactly where the distortion is most extreme,
and buys nothing at bitrates where the clean-trained model already copes.

**What the paired statistics add.** Unlike H1, no H2 comparison approaches
significance: the best case, `opus_6k`, gives p = 0.187, and the rest fall between 0.358
and 0.698. Two details survive that. The clean-audio *cost* of augmentation has a
bootstrap interval of [+0.0005, +0.0122] that excludes zero, so the harm is better
evidenced than the help; `opus_6k` is the only condition whose interval excludes zero in
the helpful direction, [-0.0049, -0.0001], and it only just does, from a bootstrap of
three values that is anti-conservative.

**One observation we deliberately do not promote to a finding.** The augmented arm has a
*smaller* seed-to-seed standard deviation than the clean-trained arm in **all seven**
conditions (for example 0.0007 against 0.0047 at `opus_12k`). Codec augmentation may act
as a regulariser that stabilises the solution rather than improving it. But a standard
deviation estimated from three seeds is itself very noisy, so we record this as something
to test with more seeds, not as a result.

The augmented arm also shows an unstable threshold: the clean-dev threshold was 0.5364,
0.5453 and 0.7244 across the three seeds, against 0.6317, 0.6621 and 0.6564 for the
clean-trained arm. Seed 2's outlying threshold is visible in its segment-level numbers.
Since the threshold is selected on clean dev and then frozen, this instability propagates
into every threshold-dependent metric for that seed — another reason the EER column,
which is threshold-free, is the one we draw conclusions from.

### 5.4 Ablation

The experiment above **is** the ablation. The two arms differ in exactly one line of
configuration, `training.codec_pool`; `configs/cpu_h1_clean.yaml` and
`configs/cpu_h2_augmented.yaml` are otherwise identical apart from `name`, and a check
asserts it. Architecture, head size, crop length, schedule, class weight, data subset,
seeds, threshold procedure and test sample are all held fixed, and the comparison is
paired by seed, so it isolates codec augmentation alone.

### 5.5 Comparison with a classical baseline

The protocol requires a comparison against at least one simple or classical model. We use
**LFCC features with a small 1-D CNN frame classifier**: 20 linear-frequency cepstral
coefficients with deltas and delta-deltas, two convolutions of kernel 5, about 40,000
trainable parameters, and no pretraining of any kind.

We deliberately did *not* use "frozen WavLM plus a linear head" for this role, although
the brief offers it: that model keeps the foundation model and varies only the head, so
it measures the head. Only a model without WavLM can say whether the pretrained encoder
is doing the work.

The comparison rests on one equality. Framing the waveform with a 400-sample window and
a 320-sample hop reproduces the encoder's frame count for **every** input length, since
the convolution cascade has receptive field 400 and total stride 320 and so output
length `floor((n - 400)/320) + 1` — the same formula, verified over 28,572 lengths and
held by a regression test. The two models therefore sit on an identical frame grid, and
the labels, crops, metrics and threshold procedure are reused unchanged; the
configurations differ only in their model block, and a check asserts it.

#### The first result inverted the expected ranking

| Clean audio, 3 seeds | Frame EER | Frame F1 | Segment IoU | Boundary (ms) | Pred. segments |
|---|---|---|---|---|---|
| WavLM + per-frame MLP | 0.2101 ± 0.0048 | 0.5449 | 0.4731 | 206.5 | 3,018 |
| LFCC + CNN | **0.1484 ± 0.0049** | **0.6253** | **0.6685** | **131.9** | **1,933** |

On clean audio the classical baseline is better on every metric we report, by margins far
larger than the seed spread. Taken alone, this would say the foundation model is not
earning its place.

#### Features and context were varying together

Before drawing that conclusion we have to account for a confound we introduced ourselves.
The baseline's head is two convolutions of kernel 5, so each prediction sees nine frames
(180 ms) of context. The WavLM arm's head is a per-frame MLP: WavLM's own self-attention
provides context *inside* the frozen encoder, but the trainable part sees one frame at a
time. The two arms differ in their features **and** in the context available to the part
that learns.

Two controls complete the grid, holding everything else fixed:

| Clean frame EER | no context | context (180 ms) | context is worth |
|---|---|---|---|
| **WavLM features** | 0.2101 ± 0.0048 | 0.1893 ± 0.0095 | −0.0208 (3/3 seeds) |
| **LFCC features** | 0.2343 ± 0.0039 | 0.1484 ± 0.0049 | −0.0860 (3/3 seeds) |
| *features are worth* | *+0.0242 (0/3)* | *−0.0410 (3/3)* | |

Differences are paired within seed; negative favours the second arm. Context helps both
families, and it helps the classical one **four times more**. The consequence is an
interaction rather than a main effect: **which feature family is better on clean audio
depends on how much context the trainable part is given.** Without context WavLM wins by
0.0242; with the same convolutional head LFCC wins by 0.0410, in every seed both times.
Our first reading of the two-arm result — that the baseline's clean win was simply a
context effect — is therefore too simple, and the four-cell design is what corrects it.

#### The robustness gap is a feature effect, and it is large

Context does not rescue the classical model under compression. Worst-case degradation
against each arm's own clean score:

| Arm | Clean EER | Worst condition | Degradation | Mean over 6 conditions |
|---|---|---|---|---|
| WavLM + MLP | 0.2101 | `opus_6k` | **+0.0280** | +0.0124 |
| WavLM + conv | 0.1893 | `opus_6k` | +0.0368 | +0.0175 |
| LFCC + MLP | 0.2343 | `amrnb_12k2` | +0.1997 | +0.1675 |
| LFCC + CNN | 0.1484 | `amrnb_12k2` | **+0.3015** | +0.2387 |

The classical features collapse with or without context: **eleven times** the WavLM + MLP
arm's worst-case loss, and still **eight times** that of the WavLM arm matched to it for
context. By `mp3_32k` the baseline's EER has reached 0.4162 — close to the 0.5 of a coin
toss — while the WavLM arms are at 0.2199 and 0.2040. Context buys clean-audio accuracy
in both families and buys robustness in neither: adding it to WavLM slightly *increases*
the degradation (+0.0368 against +0.0280).

A mechanism is consistent with the pattern, though we have not tested it directly. A
neural edit leaves a local spectral discontinuity at the splice; LFCC reads the spectrum
almost directly and detects it sharply, which is why it wins on clean audio. A
transmission codec re-quantises the spectrum, and that discontinuity is exactly the fine
structure re-quantisation discards, while WavLM's representations encode coarser
structure that survives.

One asymmetry is worth recording. The WavLM arm degrades monotonically with bitrate
inside each codec family (Section 5.2); the baseline does not. MP3 at 64 kbit/s —
nearly transparent perceptually, and the mildest condition in the protocol — costs it
+0.2782, *more* than Opus at 6 kbit/s does (+0.2630), and within MP3 the loss is flat
across a factor of two in bitrate while within Opus it scales. MDCT quantisation appears
to damage cepstra structurally rather than in proportion to the information discarded,
which cautions against treating "bitrate" as a single axis of difficulty; isolating it
would need a dedicated experiment. Per-condition figures for every arm are in
`results/model_comparison.md`.

#### A boundary-aware mechanism does not add to this

Section 6 argues that temporal coherence, not channel robustness, is the binding
constraint here, and a mechanism built for coherence is the direct test. BAM [2], the
model this corpus is usually localized with, predicts a boundary per frame and uses that
prediction to gate message passing between neighbours, so information stops mixing
across an edge the model believes in. Running their network at 20 ms needs a GPU, so we
reimplemented the mechanism at our scale: the same gating and the same auxiliary
boundary loss at weight 0.5, on our frozen WavLM and the same convolutional head. **This
is a lighter substitute; no number from it may be read as a BAM result.**

| Clean audio, 3 seeds | Frame EER | Frame F1 | Pred. segments | Boundary (ms) |
|---|---|---|---|---|
| WavLM + conv head | 0.1893 ± 0.0095 | 0.5649 | 1,690 | 168.4 |
| WavLM + boundary-aware head | 0.1929 ± 0.0137 | 0.5708 | **1,623** | 176.5 |

Paired by seed, the gate costs +0.0036 EER on clean audio (1 of 3 seeds improved) and
+0.0034 at `opus_6k` (0 of 3) — no gain, and both differences are smaller than the seed
spread. It does emit the fewest segments of any arm, 1,623 for 263 true regions, but
only 4 % fewer than a plain convolutional head. At this scale the gating adds nothing
the convolution does not already provide; whether it would at BAM's scale is untested,
and `notebooks/kaggle_run_bam.py` exists to settle that on a GPU.

#### What this says about the research question

This comparison is the strongest justification the project has produced for asking the
question at all:

> **Evaluated on clean audio alone, the two model families rank in the opposite order
> from how they rank under any compression.** A reader of the clean-only table would
> conclude that a 40,000-parameter classical model beats a 94-million-parameter
> pretrained encoder at this task. Under the mildest codec in the protocol that reverses.

Every published localization result on this corpus is a clean-audio result. We do not
claim those results are wrong; we show that the ordering they induce between model
families does not survive the channel real voice messages pass through — a different
and more consequential claim than "accuracy drops".

## 6. Discussion and limitations

The two hypotheses came out differently, and the asymmetry is the main thing this study
has to say.

**H1 held, but not for the reason the hypothesis implied.** Compression does degrade
frame-level localization, monotonically with bitrate and in both codec families. The
failure is not that the model stops seeing the edit — it almost never misses an edited
region in any condition — but that its frame-wise cue fires in more places, so precision
falls while recall rises. Compression makes the localizer *noisier*, not *blinder*. For
an application that must point at a span of audio that is still a real failure, but it
suggests different remedies (score smoothing, per-condition calibration) than simply
training on more distortion.

**H2 did not hold, and the way it failed is the useful part.** Randomized codec
augmentation is the standard answer to channel mismatch and it works in speaker
verification and anti-spoofing; here it helped consistently in exactly one condition and
cost performance on clean audio, which the hypothesis had explicitly ruled out. Two
readings are possible and this study cannot separate them. Either augmentation genuinely
has little to offer this task, or the capacity available to exploit it is too small: a
frozen encoder with a two-layer head may have nowhere to put an invariance that the
encoder's own representations do not already provide. The second reading is testable by
unfreezing the top encoder layers, and that is the single experiment we would run next
if compute allowed. The variance observation in Section 5.3 points the same way: a
regulariser's signature rather than a learned invariance.

**The dominant error is not compression at all.** The model emits roughly eleven
predicted segments per true edited region, and its predictions sit inside the true span
(start late by ~162 ms, end early by ~194 ms). Compression moves the frame EER by 0.003
to 0.028; fragmentation is a first-order problem present already on clean audio. The
system as built is a frame classifier that happens to be evaluated as a localizer, and
no amount of channel-robustness work will fix that. The obvious next step is to make the
output temporally coherent — median filtering or morphological closing on the score
sequence as a baseline, a CRF or a segment-level objective as the proper version.
Section 5.5 is the first evidence along that path, and it is the reason we did not stop
at the two pre-registered arms.

**What the headline numbers mean.** A frame EER of 0.21 on clean audio is far from
deployable, and we do not present it as a competitive result; it is a CPU-scale pilot
(Section 6.1). The claim this study supports is about the *shape* of the comparison —
the direction and ordering of the degradation across seven conditions under a frozen
threshold — not about absolute accuracy.

### 6.1 Limitations of scale

The experiments reported here are a **CPU-scale pilot**: a frozen encoder, a small
head, a subset of one editing system (E1), a 250-utterance test sample and three seeds —
the lighter substitute the course permits in the absence of a GPU. Absolute performance
is therefore below what a fine-tuned WavLM-Large would reach, and three seeds give the
direction of an effect and whether it was consistent, not a meaningful p-value. What the
design preserves is the *shape* of the comparison: the same model, the same frozen
threshold and the same metrics across all seven conditions, paired by seed.

One consequence deserves stating plainly. The H2 effects are of the same order as the
seed-to-seed spread, so this study can establish that codec augmentation produced no
large, reliable gain here — a defensible negative claim — but not that the true effect
is zero. If codec augmentation helps this task, it helps by less than this experiment
can resolve.

### 6.2 Limitations of design

- **One editing system.** Results on E1 (VoiceCraft) need not transfer to E2
  (SSR-Speech), and prior work finds cross-system transfer to be the hard case.
- **No deletions.** The corpus contains substitutions only.
- **Simulated channels.** ffmpeg round trips approximate transmission codecs; they do not
  reproduce packet loss, jitter concealment, or the automatic gain control and noise
  suppression a real messaging application applies before encoding.
- **Read speech.** VCTK is read speech in quiet conditions.
- **Unseen-ness is partly confounded with severity.** Of the two unseen conditions, one
  (`opus_6k`) is also the lowest bitrate tested, and the other (`amrnb_12k2`) is also the
  only narrowband one. Section 5.2 states which comparison is controlled and which is not.
- **Encoder lookahead.** Each predicted frame sees 5 ms beyond its own label frame, so
  boundaries can legitimately be reported up to 5 ms early (Section 4.3).
- **Two metrics are confounded by segment count.** Segment IoU and boundary error are
  computed on matched segments and so reward a model that emits more of them (Section
  5.2). We report them anyway, next to the predicted-segment count, rather than dropping
  them after the fact, and draw conclusions from the frame-level metrics.

### 6.3 Threats to validity we checked and ruled out

Three mechanisms could each have produced a clean-versus-compressed difference with no
relation to compression, and each was measured rather than assumed: codec delay shifting
the labels (Section 4.2), variable-length padding altering the features (Section 4.4),
and a class weight computed from the wrong distribution (Section 4.5).

A fourth was found only after a first set of results existed, and is recorded here
because it changed the numbers. The test sample was originally the first 250 rows of the
evaluation split; that split is ordered by speaker, so it covered **4 of 69 speakers**
while being reported as a test-set result. Those results were discarded and the sampler
replaced by a round-robin over speakers (`sample_across_speakers` in `src/evaluate.py`,
with regression tests). A speaker-disjoint protocol is only as good as the sampling that
feeds it, and this failure was silent.

## 7. Ethical considerations

This work studies the detection and localization of manipulated speech. The capability
is defensive: given a recording, say which part of it was altered. It does not produce
edited speech and adds nothing to the ability to create a deepfake. The corpus is
released under CC BY 4.0 and derives from VCTK, whose speakers consented to research
use; no new speech was recorded and no personal data beyond the corpus was handled.

Two risks deserve naming. A localizer accurate on clean audio and silently degraded on
compressed audio is worse than no localizer, because its output still looks confident —
measuring that degradation is the point of this paper. And any such system could be used
to cast doubt on authentic recordings, so reported performance should always be stated
with the conditions under which it was measured.

## 8. Reproducibility

Every result comes from one configuration file and one run directory containing the
resolved configuration, the environment (library versions, ffmpeg build, available
encoders, git commit), a per-epoch log, the split summary and a checkpoint carrying the
frozen threshold.

The code refuses several configurations that would run happily and produce untraceable
numbers: an unseen codec in a training pool, an unknown key in any configuration
section, a mixed-length batch, writing into an existing run directory, scoring the test
split without an explicit flag, and evaluating a checkpoint that carries no threshold.
The repository carries 307 unit tests, including an end-to-end run from the loader
through the model, the loss and the metrics. Every figure quoted in Section 5 was
transcribed by hand from the generated tables, so `scripts/check_paper_numbers.py`
re-derives all 33 of them from the run directories and fails on any that has drifted.

## 9. Contribution statement

All code, experiments and writing are my own work, carried out with an AI coding
assistant used interactively for implementation, for checking the dataset format against
the released files, and for drafting. All experimental design decisions, all
interpretations and all claims in this paper are mine, and every number reported is
traceable to a run directory in this repository.

## References

[1] Y. Zhang, B. Tian, L. Zhang, Z. Duan. *PartialEdit: Identifying Partial Deepfakes in
the Era of Neural Speech Editing.* Proc. Interspeech 2025, pp. 5353–5357.
doi:10.21437/Interspeech.2025-942

[2] J. Zhong, B. Li, J. Yi. *Enhancing Partially Spoofed Audio Localization with
Boundary-aware Attention Mechanism.* Proc. Interspeech 2024. arXiv:2407.21611

[3] S. Chen et al. *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech
Processing.* IEEE JSTSP, 2022.

[4] A. Défossez, J. Copet, G. Synnaeve, Y. Adi. *High Fidelity Neural Audio Compression.*
TMLR, 2023.

> **Note on references.** [1] and [2] have been read, [1] in its arXiv HTML version and
> [2] through its released code; the figures quoted from [1] in Section 2.2 should be
> confirmed against the published PDF. [3] and [4] are cited for the components used.
