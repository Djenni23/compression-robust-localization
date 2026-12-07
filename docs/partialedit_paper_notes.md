# Reading notes: PartialEdit (Interspeech 2025)

Zhang, Tian, Zhang, Duan. *PartialEdit: Identifying Partial Deepfakes in the Era of
Neural Speech Editing.* Proc. Interspeech 2025, pp. 5353–5357.
DOI `10.21437/Interspeech.2025-942`, arXiv:2506.02958.

## Status of these notes

> **These notes are second-hand and must be checked before anything here is cited.**
> They were produced on 2026-11-29 from the arXiv HTML version
> (`arxiv.org/html/2506.02958v1`) by an automated read inside a Claude Code session, not
> by reading the PDF directly. Numbers transcribed from HTML tables are the least
> reliable part: one table came through garbled and is flagged below.
>
> Before any of this goes into the report: open the PDF or the ISCA version, confirm each
> number against the printed table, and change the status line of each claim below to
> "verified in the PDF" with the table and page number. The course requires that every
> cited paper has actually been read; these notes are a starting point for that reading,
> not a substitute for it.

| Claim | Status |
|---|---|
| What the `-Codec` subsets are | quoted from the body text, high confidence |
| Model and metric used for localization | quoted from the body text, high confidence |
| Detection EERs (Table 2) | transcribed from HTML, **re-check in the PDF** |
| Localization EERs (Tables 3 and 4) | partly garbled in HTML, **re-check in the PDF** |
| Absence of transmission codecs | based on the full body text; a negative claim, so re-check |

## What the paper does

The dataset is built from VCTK in three steps:

1. edit the transcript with GPT-4o-mini, changing one word;
2. run a neural speech editor, which encodes the waveform into discrete tokens with
   **Encodec**, predicts tokens for the edited span, and decodes the whole sequence back
   to a waveform;
3. cut the edited part out and paste it into the original recording.

Four subsets: E1 (VoiceCraft), E2 (SSR-Speech), E3 (Audiobox-Speech), E4 (Audiobox). All
four editors use Encodec with different configurations. **E3 and E4 are not released**
because of Audiobox's licence, so only E1 and E2 are public.

`PartialEdit-Codec` is the step-2 output, kept as an intermediate version. The paper's
distinguishing question is "whether the content-unedited parts have passed through the
neural codec". In the final `PartialEdit`, the unedited regions come from the original
recording; in `PartialEdit-Codec`, they have been through Encodec too.

The paper argues this matters for how labels should be defined: codec-processed but
content-unedited audio counts as **bona fide**, because deepfake segments "should only
refer to those whose content has been modified".

> Note on names: the paper says `PartialEdit-Codec`; the Zenodo record has folders called
> `E1-Codec` and `E2-Codec`. That these are the same thing is an inference. Neither
> source states it. Confirm from the extracted files.

### Two tasks

- **Utterance-level detection.** Model XLSR-SLS, metric EER only.
- **Segment-level localization.** Model **BAM** (Zhong et al., Interspeech 2024) with a
  **WavLM-Large** front end, trained "at a 20 ms resolution", metric **frame-level EER at
  20 ms**.

## Numbers (re-check all of these in the PDF)

Detection, utterance-level EER in %, Table 2. Rows are the training set, columns the test
set: I = PartialSpoof, II = PartialEdit-Codec, III = PartialEdit.

| trained on | test II | test III |
|---|---|---|
| I (PartialSpoof) | 12.95 | 23.72 |
| II (PartialEdit-Codec) | 0.13 | 27.59 |
| III (PartialEdit) | 0.41 | 2.14 |
| I + III | 0.64 | 2.61 |

The paper reads this as: EERs on `PartialEdit` are consistently higher than on
`PartialEdit-Codec`. The codec-only version is the **easier** one; performance does not
drop on it. The cut-and-paste step removes the Encodec artefacts that otherwise give the
detector an easy cue, which is exactly why the authors added step 3.

Localization, frame-level EER in %, Table 3: E1-trained tested on E1 gives 3.80 and on E2
gives 3.61; E2-trained on E2 gives 3.57. Cross-algorithm transfer is much worse, e.g.
E3-trained tested on E1 gives 22.35.

Table 4 (E2 only) compares `PartialEdit-Codec` against CodecFake as a bona fide source.
The four values are 3.57, 47.14, 10.73 and 5.30, but **the mapping of values to cells
could not be verified** from the HTML. The paper's text says the EER is close to 50% when
training on one and testing on the other, and below 6% on the diagonal. The conclusion
states that including codec-processed bona fide examples in training can improve
localization of content-edited regions.

## What the paper does NOT do

These are the openings this project is built on. Each is a negative claim, so each must be
re-confirmed when the PDF is read.

1. **No transmission or telephony codecs.** Opus, MP3, AAC, AMR and G.711 are not
   mentioned. Compression for transmission, real-world channels and codec robustness as a
   robustness axis are not discussed, including in the limitations.
2. **Only frame-level EER for localization.** No segment IoU, no frame F1, no boundary
   error in milliseconds. So this project's segment-level and boundary metrics add
   information the paper does not report, even on clean audio.
3. **No deletions.** The paper notes SSR-Speech can delete or insert, but that
   `PartialEdit-E2` does not contain those operations; deletion localization is future
   work.
4. **The released CSV format is not described in the paper.** The second-valued region
   boundaries in `PartialEdit_E1E2.csv` are a property of the release, not of the paper.

## Consequences for this project

**The research gap holds, but the positioning has to be precise.** The risk is not that
the work is already done; it is that a reviewer reads "codec" and assumes it is this
paper's Table 4. Mitigations:

- Never write "codec" unqualified. Use **"transmission codec"** or **"channel
  compression"** for Opus, MP3 and AMR-NB, and say explicitly in the related-work section
  that PartialEdit's `-Codec` subsets mean *neural codec resynthesis inside the
  generator*, which is a different condition.
- Cite the Table 4 result honestly as the closest prior finding. The paper already shows
  that training with codec-processed bona fide audio improves localization. H2 is
  therefore **not novel in form** — "train with codec data, localize better under codec
  conditions" has a precedent. It is novel in **domain**: lossy transmission codecs
  applied to a finished file, unseen codecs, and unseen bitrates. Say this in the paper
  before a reviewer says it.

**Baseline choices this settles.**

- The competitive baseline is **BAM with a WavLM-Large front end at 20 ms**, which is what
  the paper used. Our `WavLMLocalizer` supports `microsoft/wavlm-large`; the default is
  `wavlm-base-plus`, so any comparison against the paper's numbers must switch to Large
  and say so.
- Their clean in-domain frame-level EER is around 3.6 to 3.8% on E1 and E2. That is the
  order of magnitude a correct clean reproduction should reach. A clean-condition result
  far from it means the reproduction is wrong, not that we found something.
- Their large cross-algorithm drops (E1 to E2 and worse across generators) support the
  brief's point that in-domain clean localization is close to solved while transfer is
  not.

**Experimental design this affects.**

- Training with `E1`/`E2` only, on 20 ms labels derived from the CSV, reproduces their
  localization setting. The `-Codec` archives are not needed for H1 or H2.
- An optional extra axis, once H1 and H2 are done: does transmission compression behave
  differently on audio that already carries Encodec artefacts? That is `E1-Codec` and
  `E2-Codec` crossed with our conditions. Worth one table if time allows, and a clean
  answer to "why didn't you use the -Codec data?".

## Still to read

- Zhong, Li, Yi, *BAM*, arXiv:2407.21611, and its code at `github.com/media-sec-lab/BAM`.
- Fursule et al., arXiv:2611.26903.
- The survey cited in the brief as arXiv:2610.37640 — the claim that compression is
  missing from current benchmarks comes from it and underpins the gap statement, so it
  must be read and the claim quoted accurately.
