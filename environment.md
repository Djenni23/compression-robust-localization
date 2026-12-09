# Environment

Everything in `results/` was produced in the environment recorded here. Record a new
section whenever the machine changes, and never edit an old one: a result table is only
traceable if the environment it came from is still written down.

## Machine A — local development (Windows)

Used for: metrics, the codec pipeline, and the alignment validation in
`results/codec_alignment_synthetic.csv`.

| Item | Value |
|---|---|
| OS | Windows 11 Pro, 10.0.26300 |
| Python | 3.12.2 |
| Virtual environment | `.venv` at the repository root |
| Packages | exactly as pinned in `requirements.txt` |
| ffmpeg | `9.0.2-full_build-www.gyan.dev` |
| torch | `2.15.0+cpu` (PyPI Windows wheel, CPU only) |
| transformers | `5.24.1` |
| GPU | none; `torch.cuda.is_available()` is `False` on this machine |

### ffmpeg audio encoders available on Machine A

Checked with `ffmpeg -encoders`. All conditions of the frozen protocol are available:

| encoder | used for |
|---|---|
| `libopus` | `opus_24k`, `opus_12k`, `opus_6k` |
| `libmp3lame` | `mp3_64k`, `mp3_32k` |
| `libopencore_amrnb` | `amrnb_12k2` |
| `pcm_mulaw` | `g711_ulaw` (documented fallback, not in the protocol) |

`libopencore_amrnb` is **present** on this machine. This matters: Kaggle's ffmpeg build
often lacks it. If a machine cannot produce `amrnb_12k2`, `scripts/check_codec_alignment.py`
stops with an explicit error rather than skipping the condition, and the substitution has
to be recorded in a new section here.

Verify on any machine with:

```
python -c "from src.codecs import check_conditions, ffmpeg_version; print(ffmpeg_version()); print(check_conditions())"
```

### ffmpeg 9.1 puts the MP3 delay above one label frame

Measured on 10 December 2026 on a second Windows machine (Windows 11 Pro 10.0.22000,
Python 3.13, packages not pinned) carrying `9.1-full_build-www.gyan.dev` instead of the
`9.0.2` every result in this repository was produced with. The MP3 conditions now come
back 529 samples late — 33.06 ms at 16 kHz, the classical MP3 decoder delay. ffmpeg
9.0.2 compensated it; 9.1 does not.

| condition | lag under 9.1 | correlation peak | length preserved |
|---|---|---|---|
| `clean` | 0.0000 ms | 1.000 | yes |
| `opus_24k` | 0.0000 ms | 0.968 | yes |
| `opus_12k` | 0.0000 ms | 0.824 | yes |
| `opus_6k` | 0.1250 ms | 0.358 | yes |
| `amrnb_12k2` | 5.0000 ms | 0.800 | yes |
| `mp3_64k` | **33.0625 ms** | 1.000 | yes |
| `mp3_32k` | **33.0625 ms** | 0.985 | yes |

**No result here is affected.** Every run in `results/runs/` was produced under 9.0.2,
and the alignment step of Section 4.2 corrects the lag it *measures* rather than assuming
one. Under 9.1 it detects the 529 samples at a correlation peak of 0.985 and above — well
clear of the margin test — shifts them back, and returns the original sample count, so the
frame labels stay valid. Regenerating the compressed pool under 9.1 is therefore safe for
label alignment, but it is not byte-identical to the pool the published numbers came from,
and anything re-derived from it should say which ffmpeg produced it.

What does change is one test. `test_apply_condition_to_array_preserves_length[mp3_32k]`
asserts that a condition's own delay stays below one 20 ms label frame. That holds under
9.0.2 and fails under 9.1. **The assertion has not been relaxed.** A guard that fires when
the encoding environment changes underneath the protocol is doing exactly what it was
written for; silencing it would remove the only automatic signal that the channel being
simulated is no longer the channel that was measured. On a 9.1 machine, expect this single
failure and read it as a version marker rather than a defect.

### Local quirk: TLS interception by antivirus

On Machine A, Avast re-signs HTTPS traffic with its own root certificate
(`CN=Avast Web/Mail Shield Root`). Windows trusts it, but Python ships its own
certificate list, so `pip install` fails with
`CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate`.

Fixed by giving pip a bundle containing the standard authorities **plus** the Avast root,
rather than by disabling certificate verification:

```
python -c "import pip._vendor.certifi as c; print(c.where())"    # locate the base bundle
# concatenate that file and C:\ProgramData\Avast Software\Avast\wscert.pem
python -m pip install --cert C:\Users\<user>\.certs\ca-bundle-avast.pem -r requirements.txt
```

The same interception also blocks Hugging Face model downloads, which go through
`requests` rather than pip. Point those at the same bundle before downloading a
checkpoint:

```powershell
$env:SSL_CERT_FILE = "C:\Users\<user>\.certs\ca-bundle-avast.pem"
$env:REQUESTS_CA_BUNDLE = $env:SSL_CERT_FILE
$env:CURL_CA_BUNDLE = $env:SSL_CERT_FILE
```

This is specific to this machine and is not needed on Kaggle or Colab. It is recorded
because it changes the install command, and the install command has to be reproducible.

### WavLM checkpoint

`microsoft/wavlm-base-plus` is cached by Hugging Face under `~/.cache/huggingface` and
is not committed. The frame geometry the project depends on was verified against this
checkpoint; see `results/wavlm_frame_alignment.txt` and reproduce with:

```
.venv/Scripts/python scripts/check_wavlm_frames.py
```

Add `--no-forward` to check the geometry from the config alone, without downloading the
weights.

## Machine B — Kaggle / Colab GPU

To be filled in when GPU training starts. Record: Python version, `pip freeze` of the
relevant packages, `ffmpeg -version`, the output of `check_conditions()`, the GPU model,
and whether the compressed audio was generated there or copied from Machine A.

## The environment was rebuilt, and that is itself a finding

On 8 December 2026 the project's `.venv` was found **deleted** - most likely by a disk
cleanup, since `data/` (4.6 GB of audio) was untouched. The experiments in
`results/runs/` had already been produced, so no result was lost, but the Sprint B
requirement to *reproduce one main result from a clean environment* had never been
exercised and could no longer be taken for granted.

It was rebuilt from `requirements.txt` alone:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
bash scripts/run_all.sh smoke
```

Measured after the rebuild, on Machine A:

| | |
|---|---|
| Python | 3.12.2 |
| torch | 2.15.0+cpu |
| transformers | 5.24.1 |
| numpy / scipy | 2.5.5 / 1.18.1 |
| ffmpeg | `ffmpeg version 9.0.2-full_build-www.gyan.dev Copyright (c) 2000-2026 t` |
| unit tests | 307 passed |

The pinned requirements installed without edit and the smoke stage ran end to end, so
the environment specification is now known to be sufficient rather than merely written
down. Two packages were added at the same time, `python-pptx` and `python-docx`, because
the paper and both slide decks are generated by scripts in `scripts/` rather than edited
by hand; without them the deliverables cannot be rebuilt from source.

### Exports that are not reproducible from this repository alone

The `.pdf` versions of the paper and the decks were produced by driving the locally
installed Microsoft Word and PowerPoint through COM automation, because neither pandoc
nor LibreOffice is present on Machine A. The `.docx` and `.pptx` files themselves **are**
reproducible from source with the scripts above; only the PDF conversion depends on
Office being installed. On a machine with LibreOffice, `soffice --headless --convert-to
pdf` produces the same files.
