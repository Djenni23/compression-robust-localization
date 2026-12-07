# Reproducing BAM: what it will actually take

Zhong, Li, Yi. *Enhancing Partially Spoofed Audio Localization with Boundary-aware
Attention Mechanism.* Interspeech 2024. arXiv:2407.21611
Code: https://github.com/media-sec-lab/BAM

BAM is the "recent competitive model" the project brief requires, and it is what the
PartialEdit paper used for its own localization experiments. This file records what
reproducing it will cost, assessed by reading the code rather than by guessing.

## How this was assessed

Cloned at depth 1 on **2026-11-29**, commit `55f3fb9e` (last commit 2024-08-16, so the
repository is not actively maintained). **The code was read, not executed.** It is
downloaded third-party code and nothing in it was run; every claim below comes from
reading the source, except the dependency resolution and the memory arithmetic, which
were computed separately. 23 files, cleanly organised, readable.

## Verdict

**Feasible, and less painful than the repository's own `requirements.txt` suggests.**
The feared blocker, a fairseq dependency, does not exist. The real work is four small
source edits and an adapter that writes our labels in their format. Budget a day or two,
not a week.

## What BAM is

A two-headed model on top of a frozen-or-finetuned SSL encoder:

1. **Boundary head.** Predicts, per segment, whether a genuine/spoofed transition occurs
   there. Trained with a balanced BCE that keeps at most 5 negatives per positive by
   hard-negative mining (`BalanceBCELoss`), because boundary frames are extremely rare.
2. **Spoof head.** A stack of graph-attention layers (`MessageControlGraphAttentionLayer`)
   whose message passing is **gated by the boundary head's binary output**. That gating is
   the paper's contribution: the model is told where the segment edges probably are and
   stops mixing information across them.

Loss is `spoof_loss + 0.5 * boundary_loss`. The boundary embedding is detached before
being concatenated into the final classifier, so the spoof head cannot backpropagate into
the boundary head through that path.

Two feature blocks feed the boundary head:

- `inter_frame_attention`: pairwise attention over frames. It materialises a
  `(batch, T, T, 1024)` tensor, so its memory is **quadratic in the number of frames**.
- `intra_frame_attention`: a 1D ResNet applied to **each frame separately**, treating the
  1024-dim embedding as a signal. Its projection layer alone is `Linear(32768, 1024)`,
  33.6M parameters.

## Can it run at our 20 ms resolution?

**Yes, natively.** From `models/bam.py`:

```python
self.pool_frame_num = int(args.resolution // 0.02)
```

The model pools WavLM's native 20 ms frames into groups of `resolution / 0.02`. At the
repository default of `0.16` that is groups of 8. At `0.02` it is **groups of 1, i.e. no
pooling at all**, and the model outputs one prediction per 20 ms frame. The same
resolution feeds `ps_preprocess.py`, whose `get_boundary_labels` already defaults to
`resolution=0.02`; only its `__main__` block hardcodes `0.16`.

This matters because the PartialEdit paper states it trained BAM "at a 20 ms resolution",
so the published comparison is at 20 ms, not at the repository's default.

## The four edits that are actually required

### 1. `--resolution` cannot be passed on the command line

```python
parser.add_argument('--resolution', type=int, default=0.16, ...)
parser.add_argument('--base_lr',    type=int, default=1e-5, ...)
parser.add_argument('--weight_decay', type=int, default=1e-4, ...)
```

`type=int` with a float default. argparse does not coerce defaults, so the default works
— but `--resolution 0.02` calls `int("0.02")` and raises `ValueError`. The same holds for
the learning rate and weight decay. **Change these three to `type=float`.** Without this,
the one thing we need to change cannot be changed from the command line.

### 2. `label_maxlength` is in segments, not seconds

Default `25`. At 0.16 s that is a 4 second crop. At 0.02 s it would be **0.5 seconds**,
far too short for the task. Set it to `200` for 4 second crops at 20 ms, and expect the
memory cost in the table below.

### 3. The pinned requirements are stale and not binding

`requirements.txt` pins Python 3.8, `torch==1.12.0+cu113`, `numpy==1.24.4`,
`transformers==4.41.2`. None of that installs on a current machine, and none of it is
needed: the model code is plain PyTorch.

Checked by dependency resolution on this project's Python 3.12 environment:
**`s3prl` resolves to 0.4.18 and would install**, pulling only `torchaudio`, `omegaconf`,
`protobuf`, `requests` and `certifi`. Lightning would also be needed. The rest of the
pinned list is incidental.

### 4. No fairseq is needed, despite the call signature

`models/bam.py` calls `getattr(hub, 'wavlm_local')(ckpt=..., fairseq=True)`, which looks
like it requires fairseq. It does not. s3prl **vendors Microsoft's own WavLM
implementation** (`s3prl/upstream/wavlm/WavLM.py`), and `wavlm_local` simply loads a
`.pt` file. The `fairseq=True` keyword falls through `**kwargs` into
`UpstreamBase.__init__`, which accepts and ignores it. This removes the single biggest
risk in the whole exercise.

Better still, the checkpoint does not have to be hunted down: s3prl exposes
`wavlm_large()`, which downloads from
`https://huggingface.co/s3prl/converted_ckpts/resolve/main/wavlm_large.pt`. Either call
that instead of `wavlm_local`, or fetch that file once and point `ssl_ckpt` at it.

## The data interface we have to produce

BAM reads three things. All are easy to generate from our `Utterance` list, which is why
an adapter is the right integration path rather than rewriting their loader.

| What | Where | Format |
|---|---|---|
| audio | `data/raw/<split>/*.wav` | flat directory, 16 kHz mono |
| segment labels | `data/<split>_seglab_<resolution>.npy` | pickled dict `{utt_id: int array, one value per segment}` |
| boundary labels | `data/boundary_<resolution>_labels/<split>/<utt_id>_boundary.npy` | int array, 1 at each transition |

The boundary labels are derived, not independent: `get_boundary_labels` walks the segment
labels and marks each index where the value changes. We already have the segment labels,
from `src.data.regions_to_frame_labels`, so the adapter is roughly thirty lines.

One detail to copy exactly: at a `0 -> 1` transition they mark index `i - 1`, and at a
`1 -> 0` transition they mark index `i`. In other words the boundary frame is always the
**last frame before the change**. Getting this convention wrong shifts every boundary
label by one frame and quietly degrades the boundary head.

## Feasibility on a Kaggle GPU

The quadratic attention is the thing to size. Computed from the tensor shapes in
`models/bam.py`, for `D = 1024` in float32, forward pass only (training roughly doubles
it for the backward pass):

| crop | resolution | frames T | batch | forward |
|---|---|---|---|---|
| 4 s | 0.16 (their default) | 25 | 8 | 0.04 GB |
| 4 s | **0.02 (our grid)** | 200 | 8 | **2.62 GB** |
| 4 s | 0.02 | 200 | 4 | 1.31 GB |
| 4 s | 0.02 | 200 | 2 | 0.66 GB |

Going from 160 ms to 20 ms multiplies this by 64, but from a very small base, so it lands
at a few gigabytes rather than at something impossible. **A 16 GB T4 can train at 20 ms
with 4 second crops at batch 4 to 8.** Their README quotes about 4 GB for evaluation at
0.16; expect noticeably more at 0.02.

Throughput is the real cost, not memory. `intra_frame_attention` runs its 1D ResNet once
per frame: at 4 s and batch 8, that is 200 ResNet passes per step at 0.16 and **1,600 at
0.02**. Plan for roughly eight times their published training time per epoch, and do a
timing measurement on one epoch before committing to a full schedule.

## What BAM reports, and what we add

BAM logs **frame-level EER, accuracy, precision, recall and F1**, and nothing else
(`train.py`, `evaluation_on_epoch_end`). No segment IoU, no boundary error in
milliseconds, despite the model having an explicit boundary head.

So our segment-level and boundary-level metrics are genuinely additional, even on clean
audio, and the comparison can be made fairly: run their model, score it with
`src/evaluate.py`, and report the same metrics for both systems.

## Four places where BAM independently confirms our choices

Useful in the report, because they turn "we decided" into "the reference implementation
does the same".

1. **20 ms is WavLM's native stride.** s3prl's `get_downsample_rates` returns 320, exactly
   our `SAMPLES_PER_LABEL_FRAME`.
2. **SpecAugment off.** s3prl calls `extract_features(..., mask=False)`.
3. **Layerdrop off.** s3prl sets `self.model.encoder.layerdrop = 0.0`.
4. **Fixed-length crops for training, batch size 1 for evaluation.** Their
   `PartialSpoofDataset.pad` crops to `label_maxlength` segments, and their
   `val_dataloader` and `test_dataloader` both use `batch_size=1`. Same conclusion we
   reached from the padding measurement in `results/model_check.txt`, reached
   independently.

And one place where we are stricter. BAM handles the encoder/label off-by-one by padding
the waveform with 256 zero samples (`F.pad(x,(0,256))` in `models/bam.py`). Checked
against our frame arithmetic, that gives exactly `n_samples // 320` frames **only when
`n_samples % 320 < 144`**; otherwise it over-counts by one frame. It holds for
PartialSpoof, whose audio is padded to whole segments, but not for arbitrary lengths. Our
`min(n_encoder_frames, n_label_frames)` is correct in every case. Worth one sentence in
the methods section.

## The licence problem

**There is no LICENSE file in the repository.** No licence means default copyright: the
code may be read and used for research, but redistributing it, including vendoring it
into our GitHub repository, is not clearly permitted.

Practical consequences:

- Do **not** copy their files into this repository.
- Keep BAM in a separate clone, record the commit hash in `environment.md`, and script
  the adapter so the reproduction is repeatable without redistributing their code.
- Their README says to contact them; asking for a licence is a one-line email and would
  settle it. Worth doing early, because the answer affects what can be released with the
  paper.

## Suggested plan

The cheap, low-risk order:

1. Ask the authors about the licence. Do this first; it costs nothing and gates step 5.
2. Separate environment: a second venv with `s3prl`, `lightning`, a current `torch`. Do
   not add these to this project's environment; the version pressure is theirs, not ours.
3. Reproduce **their** published result first, on PartialSpoof at 0.16, with their
   checkpoint. If that number does not come out, nothing downstream is interpretable.
4. Only then change the resolution to 0.02 and the four items above, and check the
   timing on one epoch.
5. Write the adapter that exports PartialEdit in their format, train on our splits, and
   score the output with `src/evaluate.py` so both systems are measured identically.
6. Run it under the codec conditions, which is the actual contribution.

A reasonable fallback if step 3 or 4 stalls: report the frozen-WavLM localizer against
the PartialEdit paper's **published** BAM numbers rather than against our own
reproduction, and say plainly that the comparison is to published figures. That is weaker
than a reproduction and should be stated as such, but it is honest and it is not a dead
end.

## Still unverified

- Nothing in BAM was executed, so no claim here about whether it trains.
- The quoted memory figures are arithmetic on tensor shapes, not measurements.
- Whether `s3prl` 0.4.18 actually *runs* on torch 2.x was not tested; only that pip
  resolves it for Python 3.12.
- Their reported numbers were not re-read from the paper in this pass; see
  `docs/partialedit_paper_notes.md` for the PartialEdit paper's BAM results, which are
  themselves still to be confirmed against the PDF.
