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
