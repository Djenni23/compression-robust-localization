# Project Status and Handover

Compression-Robust Localization of Partially Edited Speech in Voice Messages
Advanced Artificial Intelligence - Istanbul Atlas University
Status as of 8 December 2026

---

## 1. Short answer

**Everything that can be finished on this machine is finished.** Three things remain, and
all three need a decision or an account that only the owner has: the push to GitHub, the
conference submission, and the name on the title page.

| Measure | Where it stands |
|---|---|
| Requirements met | 13 of 14 (req. 12, the submission, is open) |
| Protocol experiments run | 3 of 5 (the two optional ones are not run - see Section 5) |
| Model arms trained and evaluated | 5, three seeds each, 18 run directories |
| Seeds per configuration | 3 (as required) |
| Paper length | 15 pages of body, references on a 16th |
| Unit tests passing | 307 |

---

## 2. What the project asked

Neural speech editors can replace a few words inside an otherwise authentic recording.
Detecting *that* a file was edited is studied; finding *where* the edit is, at 20 ms
resolution, has only ever been measured on clean studio audio. Every voice message that
matters in practice has been compressed first - Opus on WhatsApp, AMR on a phone call.

**Research question.** Does frame-level localization of edited speech survive lossy
transmission codecs, including codecs never seen in training, and does codec augmentation
recover what is lost?

Two hypotheses were written down **before** any experiment was run:

1. **H1** - a localizer trained on clean audio loses a substantial part of its
   performance under Opus, MP3 and AMR-NB.
2. **H2** - training with randomized codec augmentation improves compressed-audio
   performance, including on unseen codecs, *without a drop on clean audio*.

---

## 3. What the project found

### H1 is supported

Compression degrades localization, and the loss tracks the bitrate. Frame EER, mean over
three seeds, against a frozen decision threshold:

| Condition | Bitrate | Frame EER | Change vs clean | p (paired t) |
|---|---|---|---|---|
| `clean` | - | 0.2101 | - | - |
| `mp3_64k` (seen) | 64k | 0.2133 | +0.0032 | 0.078 |
| `opus_24k` (seen) | 24k | 0.2142 | +0.0041 | 0.015 |
| `mp3_32k` (seen) | 32k | 0.2199 | +0.0098 | 0.008 |
| `opus_12k` (seen) | 12k | 0.2201 | +0.0100 | 0.001 |
| `amrnb_12k2` (**unseen**) | 12.2k | 0.2297 | +0.0196 | 0.002 |
| `opus_6k` (**unseen**) | 6k | 0.2381 | +0.0280 | 0.001 |

The mechanism was not what we expected. Compression does not make the model blind - it
makes it **over-trigger**. As the bitrate falls, frame recall *rises* (0.689 to 0.764)
while precision collapses (0.451 to 0.337), and missed regions go *down* (1 of 263 to 0).

### H2 is rejected

Codec augmentation helped consistently in exactly **one** condition, the most severe one
(`opus_6k`: -0.0028 EER, 3 of 3 seeds). Everywhere else it was neutral or slightly
harmful, and on clean audio it cost **+0.0045 EER with no seed improving** - which is the
clean-audio drop H2 explicitly disallowed. A negative result, reported as one.

**The paired statistics sharpen this.** No H2 comparison approaches significance
(t-test p = 0.187 at best). But the clean-audio *cost* has a bootstrap interval of
[+0.0005, +0.0122] that excludes zero, while the `opus_6k` *benefit* only just clears it
at [-0.0049, -0.0001]. The harm is better evidenced than the help.

### The sharpest result: the ranking between model families reverses

A classical baseline - LFCC features, a small CNN, 40,000 parameters, no pretraining -
was added for requirement 6. Running it honestly needed four arms rather than two,
because the obvious two-arm comparison confounds *what the features are* with *how much
temporal context the trainable part sees*. Clean frame EER, three seeds:

| | no context | context (180 ms) | context is worth |
|---|---|---|---|
| **WavLM features** | 0.2101 | 0.1893 | -0.0208 (3/3 seeds) |
| **LFCC features** | 0.2343 | 0.1484 | -0.0860 (3/3 seeds) |
| *features are worth* | *+0.0242 (0/3)* | *-0.0410 (3/3)* | |

Context helps both families and helps the classical one four times more, so **which
feature family looks better on clean audio depends on how much context the head is
given**. That is an interaction, and only the four-cell design shows it.

Under compression there is no ambiguity. Worst-case degradation against each arm's own
clean score:

| Arm | Clean EER | Worst case | Mean over 6 conditions |
|---|---|---|---|
| WavLM + MLP | 0.2101 | +0.0280 | +0.0124 |
| WavLM + conv | 0.1893 | +0.0368 | +0.0175 |
| LFCC + CNN | 0.1484 | **+0.3015** | +0.2387 |

The classical model collapses **eleven times harder** than the WavLM arm, and eight times
harder than the WavLM arm matched to it for context. By MP3 at 64 kbit/s - the mildest
condition in the protocol - it is already behind. Every published localization result on
this corpus is a clean-audio result, and the ordering those results induce between model
families does not survive the channel a real voice message passes through. **This is the
strongest justification the project produced for asking the question at all.**

### The boundary-aware mechanism adds nothing at this scale

BAM (Interspeech 2024) is the "recent competitive model" the brief names. Running the
authors' network at 20 ms needs about 2.6 GB of activations and 1,600 ResNet passes per
optimisation step, measured from their own tensor shapes - a GPU workload. The course
allows a lighter substitute, so the mechanism was reimplemented at CPU scale: the same
boundary gating, the same auxiliary loss at weight 0.5, on our frozen encoder.

| Clean audio, 3 seeds | Frame EER | Pred. segments | Boundary error |
|---|---|---|---|
| WavLM + conv head | 0.1893 | 1,690 | 168.4 ms |
| WavLM + boundary gate | 0.1929 | **1,623** | 176.5 ms |

Paired by seed the gate costs +0.0036 EER on clean audio (1 of 3 seeds improved) and
+0.0034 at `opus_6k` (0 of 3). It emits the fewest segments of any arm but only 4 % fewer
than a plain convolution. **This is a substitute and no number from it may be reported as
a BAM result.** `notebooks/kaggle_run_bam.py` runs the real thing on a GPU; it is written
and pinned to their commit, and it has never been executed, which it says at the top.

### A fourth finding, larger than either hypothesis

The model emits roughly **eleven predicted segments per true edited region**, and its
predictions sit *inside* the true span (+162 ms late at the start, -194 ms early at the
end). This is already true on clean audio. Compression moves frame EER by 0.003 to 0.028;
fragmentation is a first-order failure. **Temporal coherence, not channel robustness, is
the binding constraint on this task at this scale** - and the context arms above are the
first evidence on the fix, cutting 3,018 segments to 1,690.

---

## 4. Deliverables - finished and ready to send

| File | What it is |
|---|---|
| `paper/paper.docx` | The paper, editable Word, 15 pages of body |
| `paper/paper.pdf` | The paper, read-only |
| `paper/paper.md` | Markdown source |
| `paper/presentation.pptx` | Final presentation, 18 slides, speaker notes on every slide |
| `paper/presentation.pdf` | The same deck as PDF |
| `paper/presentation_intermediate.pptx` | Intermediate presentation, 10 slides (req. 9) |
| `paper/presentation_intermediate.pdf` | The same deck as PDF |
| `results/paper_tables.md` | H1 and H2 tables, generated by script |
| `results/model_comparison.md` | All five arms across all seven conditions |
| `results/paired_tests.md` | Paired t-tests, exact permutation tests, bootstrap intervals |
| `scripts/run_all.sh` | Reproduces the results; `smoke` stage needs no dataset |
| `scripts/build_final_deck.py`, `build_intermediate_deck.py`, `md_to_docx.py` | The deliverables above are generated from source, not hand-edited |
| `notebooks/kaggle_run_bam.py` | The real BAM on a GPU - written, never run, says so |
| `results/figures/demo_h1.png` | The demo figure |
| `results/runs/` | 18 run directories (5 arms x 3 seeds, plus the augmented arm) |
| `README.md`, `environment.md`, `src/`, `tests/` | Code, 307 passing tests |

Every number in the paper is traceable to a run directory, and
`python scripts/check_paper_numbers.py` re-derives all 33 quoted figures and
fails on any that has drifted.

**One note on reproducibility.** The paper, the decks and the Word files rebuild from the
repository with `python scripts/...`. The **PDF exports do not**: they were produced
through Microsoft Office automation on Windows, and the repository alone cannot make
them. `environment.md` records this.

---

## 5. What remains

### Needs the owner, not the machine

| # | Task | Requirement |
|---|---|---|
| 1 | **Push to GitHub.** Done on 18 December 2026. The repository is public at https://github.com/Djenni23/compression-robust-localization, local and remote are at the same commit (48791cc), nothing pending. Verified again on 25 December 2026. | req. 10 |
| 2 | **Submit the paper** to a conference, and keep proof of submission. Target: IEEE SIU 2027, deadline 1 February 2027, 23:59 Turkey time, via CMT (https://cmt3.research.microsoft.com/SIU2027). The anonymised 4-page PDF is ready. Still to be done by the author. | req. 12 |
| 3 | **Decide the name** on the title page and in the contribution statement. Settled on 25 December 2026: the title page now reads *Djeneba Diallo, student number 262168023, Istanbul Atlas University, Advanced Artificial Intelligence (3000004032), Section 1*. | - |

### Optional, and deliberately not run

Requirement 13 says to start with one dataset and *optionally* add a second. These two
were treated as optional and are not blocking:

| # | Task | Reference |
|---|---|---|
| 4 | **Unseen editing method**: train on E1, test on E2 and the reverse. Only E1 was run. | protocol 8.4 |
| 5 | **Cross-dataset test on PartialSpoof.** Never implemented. | protocol 8.5 |

### Small and quick

| # | Task |
|---|---|
| 6 | **Confirm the PartialEdit figures** quoted in Section 2.2 against the published PDF; they were read from the arXiv HTML version. |
| 7 | **Clean up `data/`** - 4.6 GB; the project itself is about 7 MB. Left untouched on purpose: deleting it is irreversible and re-downloading takes hours. |
| 8 | **The per-utterance bootstrap.** The bootstrap in `results/paired_tests.md` is over three seeds, which is weak. A bootstrap over the 250 test utterances would be far more informative; it needs the saved checkpoints re-scored with per-file output retained. The checkpoints and the frozen thresholds are all present, so nothing has been lost. |

---

## 6. Things that should not be taken on trust

This section exists because the grading criteria reward separating measured findings from
speculation.

- **The two unseen conditions are partly confounded.** `opus_6k` is both unseen *and* the
  lowest bitrate; `amrnb_12k2` is both unseen *and* the only narrowband one. Only the
  `opus_12k` against `amrnb_12k2` comparison is controlled by bitrate.
- **Two of our own metrics mislead.** Segment IoU and boundary error appear to *improve*
  under compression. They are computed on matched segments, and compression makes the
  model emit more segments. The frame-level metrics carry the conclusions.
- **H2's effects are the size of the noise.** We can say augmentation did not produce a
  large reliable gain. We cannot say the true effect is zero.
- **The boundary arm is not BAM.** Frozen WavLM-Base+ rather than fine-tuned Large,
  convolutions rather than graph attention, about 10^5 parameters rather than 10^7, and
  never validated against their published numbers. It supports the claim "a
  boundary-aware mechanism does or does not help at this scale" and nothing more.
- **An error was found and corrected during the work.** The test sample was originally the
  first 250 rows of the evaluation split, which is ordered by speaker - so it covered
  4 of 69 speakers while being reported as a test-set result. Those results were
  discarded, the sampler was replaced by a round-robin over speakers with regression
  tests, and everything was re-run with three seeds. Every number here is from after that
  fix.
- **Deadlines, now verified.** The venue was changed to IEEE SIU 2027 (35th Signal
  Processing and Communications Applications Conference), the venue the instructor
  names as an example. Its deadline, 1 February 2027 at 23:59 Turkey time, was checked
  against the official site siu2027.medipol.edu.tr on 25 December 2026, together with
  the four-page limit, the double-blind rule and the six tracks. Submission goes through
  CMT; papers sent by e-mail are not accepted. EUSIPCO 2027 (6 February 2027) and
  Interspeech 2027 (9 February 2027) remain as alternatives, and their dates come from
  the brief rather than from the official sites.
- **That ambiguity is now resolved.** In his message of 13 December 2026 the instructor
  settled it himself: "This submission is mandatory [...] The requirement is to submit
  the work; acceptance or publication is not guaranteed and is not a course
  requirement." So submitting is required, being accepted is not. The same message
  states that the course is assessed on two components only, one final exam and one
  project evaluation, and that the course submission deadline will be announced
  separately.

---

## 7. If more time becomes available

In the order that would most improve the work:

1. **Unfreeze the top encoder layers.** Section 6 of the paper argues that H2 may have
   failed for lack of capacity rather than lack of signal, and this is the single
   experiment that would separate the two readings.
2. **Add temporal coherence** - median filtering or morphological closing as a baseline,
   a CRF or a segment-level objective properly. Fragmentation is the first-order failure
   and nothing in the current design addresses it directly.
3. **Run the real BAM on Kaggle** with `notebooks/kaggle_run_bam.py`. Treat the first run
   as a debugging session, not a reproduction.
4. **The per-utterance bootstrap** (task 8 above).
5. **E2 and PartialSpoof** (tasks 4 and 5 above).
