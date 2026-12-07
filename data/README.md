# Data directory

Audio data is **not** committed to git. Download it here.

Everything below was verified against the real release on 2026-11-29: the file list and
checksums come from the Zenodo API, and the annotation format was measured by parsing the
actual CSV, not read from a description. Where the two disagree, the measurement wins,
and the disagreements are recorded.

## PartialEdit — use version 1.1

| | |
|---|---|
| Current record | **https://zenodo.org/records/18829689** (version 1.1, 2026-03-02) |
| Superseded | https://zenodo.org/records/15519188 (version 1.0, 2025-05-26) |
| Licence | CC BY 4.0 |
| Contact | You Zhang, `you.zhang@rochester.edu` |

**Version 1.0 is not merely repackaged.** Every checksum changed, including the
annotation file, and three files were added. Two subset sizes also swapped:

| File | v1.0 | v1.1 |
|---|---|---|
| `E2.tar.gz` | 5.155 GB | **8.656 GB** |
| `E2-Codec.tar.gz` | 8.996 GB | **4.884 GB** |

In v1.1, `E1` is larger than `E1-Codec` and `E2` is larger than `E2-Codec`, which is the
consistent pattern. In v1.0 that held for E1 but was reversed for E2. That is an
inference from the file sizes, not a statement from the authors, but it is reason enough
to use v1.1 and to distrust any earlier result built on v1.0's E2.

### File manifest for v1.1 (20.2 GB in total)

| File | Size | MD5 | Needed? |
|---|---|---|---|
| `PartialEdit_E1E2.csv` | 4.7 MB | `3ff74c4e5cab69013d1d9c4a30f59cae` | **yes**, the labels |
| `PartialEdit_spk.zip` | 11 KB | `09b1e6e2e345918ee8250b547dcd67ba` | **yes**, the official splits |
| `README.md` | 6 KB | `14f0fee2123e6b31ef9e36f3377c00f0` | yes, free |
| `E1.tar.gz` | 3.372 GB | `1f489d2ff488ddd6c9b655127725af2f` | **yes**, VoiceCraft subset |
| `E2.tar.gz` | 8.656 GB | `0e2cb7ba075b301de55ab8657cfa7631` | **yes**, SSR-Speech subset |
| `txt.tar.gz` | 1.7 MB | `5191f55b438d71cb47f07ccd75eddb43` | yes, free |
| `modified_txt.tar.gz` | 1.7 MB | `108934d45414c92c1bd14c9dc89b227b` | yes, free |
| `E1-Codec.tar.gz` | 3.276 GB | `a0c0904eaa7a079c825ab733ae69f700` | later, optional |
| `E2-Codec.tar.gz` | 4.884 GB | `e1e2fbfd2c145c24bf3d3a07068b06a5` | later, optional |

**The marked files come to about 12.0 GB instead of 20.2.** They are enough for the whole
protocol. Download URLs follow the pattern
`https://zenodo.org/records/18829689/files/<name>?download=1`.

### What `-Codec` means, and why it is optional

`E1-Codec` and `E2-Codec` are **not** transmission-compressed audio. They are the
intermediate output of the editing pipeline, before its final step: the whole waveform
has passed through **Encodec**, the neural codec inside VoiceCraft and SSR-Speech. In the
released `E1`/`E2`, only the edited region has.

This project studies **transmission codecs** applied to a finished file (Opus, MP3,
AMR-NB). The two are different conditions and must never be conflated, in the code or in
the paper. The `-Codec` archives are worth fetching later as a bonus axis: does
transmission compression behave differently on audio that already carries neural-codec
artefacts? That is not part of H1 or H2.

## The annotation file: measured, not assumed

`PartialEdit_E1E2.csv`, 85,007 rows, parsed in full by `src/data.py`.

**There is no header row.** The first line is already data:

```
E1/p237/p237_321_edited_partial_16k.wav,1.0,1.44,3.2
```

The layout is: **path, then every region boundary, then the total duration**, all in
seconds. The path is relative to the dataset root and carries the subset, so E1 and E2
never collide despite sharing VCTK filenames.

| Fields | Rows | Meaning |
|---|---|---|
| 4 | 84,387 | `path, start, end, duration` |
| 6 | 615 | `path, start1, end1, start2, end2, duration` |
| 8 | **5** | three edited regions |

Two corrections to the published description, both of which would have produced wrong
labels:

1. **The duration is last, not fourth.** The v1.0 Zenodo page listed the columns as
   `filename, start, end, total duration` with the second region appended afterwards.
   Checked against all 85,007 rows, **no region boundary ever exceeds the last field**,
   while reading the fourth field as the duration contradicts the data on every
   two-region row. The v1.1 README has it right.
2. **Some files have three regions**, not at most two. Only five, but code that assumes
   two would silently drop a third of the edited speech in those files.

Row counts per subset: E1 42,471 and E2 42,536. The v1.1 README says 43,358 utterances
per subset, so roughly 900 per subset are absent from the annotation file. Not yet
explained; `scripts/inspect_dataset.py` on the extracted audio will show whether the
audio exists for them.

## Official speaker splits — use them

`PartialEdit_spk.zip` contains the release's own partition, and it is what makes a result
comparable with the published ones.

| Split | Speakers |
|---|---|
| `spk/train/train.spk` | 20 |
| `spk/dev/dev.spk` | 20 |
| `spk/eval/eval.spk` | 70 |

Verified: **no speaker appears in two splits**. `src/data.py` re-checks this at load time
rather than trusting it.

Note the v1.1 README says 68 evaluation speakers while the list has 70. The `spk/README`
explains it: the partition follows ASVspoof 2019, which covers 107 speakers, while VCTK
has 110; the three extras (`p225`, `p315`, `s5`) were added to the evaluation set.

Configure it with `data.speaker_lists: data/PartialEdit/spk`. Leaving it null falls back
on our own seeded speaker-disjoint split, which is correct but not comparable.

## Expected layout after extraction

```
data/PartialEdit/
├── PartialEdit_E1E2.csv
├── spk/            train/train.spk, dev/dev.spk, eval/eval.spk, vctk/
├── E1/             p225/ p226/ ...   speaker folders
├── E2/             p225/ p226/ ...
├── modified_txt/   p225/p225_001_modified.txt ...
├── txt/
├── E1-Codec/       (optional)
└── E2-Codec/       (optional)
```

## After downloading

Verify the archives before extracting. On Windows PowerShell:

```powershell
Get-FileHash -Algorithm MD5 .\E1.tar.gz, .\E2.tar.gz | Format-Table Hash, Path
```

Compare against the table above, extract, then:

```
python scripts/inspect_dataset.py --root data/PartialEdit
python scripts/check_codec_alignment.py --wav-dir data/PartialEdit/E1 --limit 20
```

Commit the resulting `results/dataset_inspection.txt`.

The `.tar.gz` archives can be deleted once extraction is verified: the checksums are
recorded above and the files can be fetched again.

## Bona fide audio is not included

The release contains only `*_edited_partial_16k.wav`. The paper states VCTK is the source
of bona fide speech; the record links "is derived from" DOI `10.7488/ds/2645` (VCTK).

For **localization** this is not blocking: each edited file contains both genuine and
manipulated frames, so the negative class is already there. VCTK is only needed if the
experiments also use fully genuine files.

## Sample rate

Not stated in words anywhere in the release. The `_16k` in the filenames suggests 16 kHz,
and `src/data.py` **verifies it from the wav headers and raises if it differs**, because
one 20 ms frame is 320 samples only at 16 kHz.

## PartialSpoof

Second test domain, cross-dataset evaluation only (experiment 5). Also the dataset BAM
was published on, so a BAM reproduction starts from it. Not yet obtained.

## Generated data

Compressed copies written by `scripts/make_compressed_set.py` go to
`data/compressed/<condition>/<subset>/<filename>.wav`. Budget roughly one copy of the
source audio per condition.
