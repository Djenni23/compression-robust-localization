"""Run the real BAM on a Kaggle GPU, at this project's 20 ms resolution.

    Zhong, Li & Yi. "Enhancing Partially Spoofed Audio Localization with Boundary-aware
    Attention Mechanism." Interspeech 2024. arXiv:2407.21611
    Code: https://github.com/media-sec-lab/BAM

WHY THIS FILE EXISTS
--------------------
The protocol names BAM as the "recent competitive model". This repository contains a
lighter substitute (`configs/cpu_b1_boundary.yaml`) that reimplements BAM's mechanism at
CPU scale, and that substitute must never be reported as a BAM result. This script is the
path to the real thing: it runs on the free Kaggle GPU the course assumes, which is where
BAM's memory and throughput requirements are affordable.

STATUS: WRITTEN, NEVER EXECUTED
-------------------------------
Be clear about what is and is not verified here, because the difference matters.

  Verified, by reading their source at commit 55f3fb9e (see
  docs/bam_reproduction_notes.md):
    - the four edits in PATCHES below are genuinely required, and why;
    - `pool_frame_num = int(args.resolution // 0.02)` means resolution 0.02 gives one
      prediction per 20 ms frame, with no pooling;
    - no fairseq is needed, despite the `fairseq=True` keyword in their hub call;
    - the three input formats this script writes.

  NOT verified: this script has never been run. No GPU was available in the environment
  where it was written, and nothing below has been executed end to end. Treat the first
  run as a debugging session, not as a reproduction. In particular the training-time
  estimate is arithmetic from their tensor shapes, not a measurement.

LICENCE
-------
Their repository has no LICENSE file, so default copyright applies: it may be read and
used for research, but not redistributed. Nothing from it is vendored here. This script
clones it at run time and records the commit, which keeps the reproduction repeatable
without redistributing their code.

HOW TO USE
----------
On Kaggle, with a GPU accelerator and this repository plus the PartialEdit E1 audio
available, run the stages in order:

    python notebooks/kaggle_run_bam.py --stage setup
    python notebooks/kaggle_run_bam.py --stage data   --root /kaggle/input/partialedit
    python notebooks/kaggle_run_bam.py --stage train  --epochs 20
    python notebooks/kaggle_run_bam.py --stage score  --out results/runs/bam_seed0

The `score` stage writes scores in this project's own format so that `src/evaluate.py`
produces the same metrics for BAM as for every other arm -- which is the point, since
BAM itself logs only frame-level EER, accuracy, precision, recall and F1, and no
segment IoU or boundary error.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

BAM_REPO = "https://github.com/media-sec-lab/BAM.git"
BAM_COMMIT = "55f3fb9e"          # read on 2026-11-29; pinned so a later push cannot
                                 # silently change what this script patches
BAM_DIR = pathlib.Path("BAM")
RESOLUTION = 0.02                # this project's label grid


# ---------------------------------------------------------------------------
# The four edits. Each one is required, and each is explained rather than
# applied silently -- if any anchor stops matching, their code has changed and
# the assumption behind the edit must be re-checked rather than forced through.
# ---------------------------------------------------------------------------
PATCHES = [
    (
        "train.py",
        "parser.add_argument('--resolution', type=int, default=0.16",
        "parser.add_argument('--resolution', type=float, default=0.16",
        "argparse declares --resolution as int with a float default. The default works "
        "because argparse does not coerce defaults, but passing --resolution 0.02 calls "
        "int('0.02') and raises. The one value this project must change cannot be "
        "changed without this.",
    ),
    (
        "train.py",
        "parser.add_argument('--base_lr', type=int, default=1e-5",
        "parser.add_argument('--base_lr', type=float, default=1e-5",
        "Same int/float mistake on the learning rate.",
    ),
    (
        "train.py",
        "parser.add_argument('--weight_decay', type=int, default=1e-4",
        "parser.add_argument('--weight_decay', type=float, default=1e-4",
        "Same int/float mistake on the weight decay.",
    ),
    (
        "train.py",
        "parser.add_argument('--label_maxlength', type=int, default=25",
        "parser.add_argument('--label_maxlength', type=int, default=200",
        "label_maxlength counts segments, not seconds. At their default resolution of "
        "0.16 s, 25 segments is a 4 second crop; at 0.02 s it would be 0.5 seconds, far "
        "too short. 200 restores a 4 second crop at this project's resolution.",
    ),
]


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def stage_setup() -> None:
    """Clone BAM at the pinned commit, install dependencies, apply the four edits."""
    if not BAM_DIR.exists():
        run(["git", "clone", BAM_REPO, str(BAM_DIR)])
    run(["git", "-C", str(BAM_DIR), "checkout", BAM_COMMIT])

    head = subprocess.run(["git", "-C", str(BAM_DIR), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    print("BAM commit:", head)

    # Their requirements.txt pins Python 3.8 and torch 1.12+cu113 and does not install on
    # a current machine. None of it is needed: the model code is plain PyTorch. s3prl
    # vendors Microsoft's own WavLM, so no fairseq.
    run([sys.executable, "-m", "pip", "install", "-q",
         "s3prl==0.4.18", "lightning", "torchaudio"])

    applied, failed = [], []
    for filename, old, new, why in PATCHES:
        path = BAM_DIR / filename
        text = path.read_text(encoding="utf-8")
        if new in text:
            applied.append(f"{filename}: already patched")
            continue
        if old not in text:
            failed.append(f"{filename}: anchor not found -> {old!r}\n    reason: {why}")
            continue
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        applied.append(f"{filename}: {old.split(',')[0]} ... -> patched ({why[:60]}...)")

    for line in applied:
        print("  OK   ", line)
    for line in failed:
        print("  FAIL ", line)
    if failed:
        raise SystemExit(
            "\nOne or more patches did not apply. Their code has changed since commit "
            f"{BAM_COMMIT} was read, so the assumptions in docs/bam_reproduction_notes.md "
            "must be re-checked before going on. Do not force this."
        )

    pathlib.Path("bam_environment.json").write_text(json.dumps({
        "bam_repo": BAM_REPO, "bam_commit": head, "resolution": RESOLUTION,
        "patches": [p[0] + ": " + p[1][:60] for p in PATCHES],
    }, indent=2), encoding="utf-8")
    print("\nsetup complete; environment recorded in bam_environment.json")


def stage_data(root: str, subset: str, out: str, max_files: int | None) -> None:
    """Write our splits in the three formats BAM reads.

    BAM wants a flat directory of 16 kHz wavs, a pickled dict of per-segment labels, and
    one boundary array per utterance. All three come from this project's own loader, so
    BAM sees exactly the utterances and labels every other arm sees.
    """
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    import numpy as np
    import soundfile as sf
    from src.data import (load_metadata, load_speaker_splits, split_by_speaker_lists,
                          regions_to_frame_labels)
    from src.models import label_num_frames

    out_dir = pathlib.Path(out)
    utterances, report = load_metadata(
        csv_path=pathlib.Path(root) / "PartialEdit_E1E2.csv",
        dataset_root=pathlib.Path(root),
        subsets=[subset],
    )
    print("loaded:", report)
    lists = load_speaker_splits(pathlib.Path(root) / "spk")
    splits = split_by_speaker_lists(utterances, lists)

    for split_name, items in splits.items():
        if max_files:
            items = items[:max_files]
        raw = out_dir / "raw" / split_name
        bnd = out_dir / f"boundary_{RESOLUTION}_labels" / split_name
        raw.mkdir(parents=True, exist_ok=True)
        bnd.mkdir(parents=True, exist_ok=True)

        seg_labels = {}
        for utterance in items:
            audio, sr = sf.read(utterance.path, dtype="float32")
            assert sr == 16000, f"{utterance.path} is {sr} Hz, expected 16000"
            utt_id = pathlib.Path(utterance.path).stem
            sf.write(raw / f"{utt_id}.wav", audio, sr)

            labels = regions_to_frame_labels(
                utterance.regions, n_frames=label_num_frames(len(audio)), mode="overlap")
            seg_labels[utt_id] = labels.astype(np.int64)

            # Boundary = the last frame before every change. Section "The data interface"
            # of docs/bam_reproduction_notes.md records their own convention; this is the
            # symmetric version, and the choice is stated rather than assumed.
            boundary = np.zeros_like(labels, dtype=np.int64)
            if labels.size > 1:
                boundary[:-1] = (labels[1:] != labels[:-1]).astype(np.int64)
            np.save(bnd / f"{utt_id}_boundary.npy", boundary)

        np.save(out_dir / f"{split_name}_seglab_{RESOLUTION}.npy",
                seg_labels, allow_pickle=True)
        print(f"  {split_name}: {len(items)} utterances")
    print("data written to", out_dir)


def stage_train(epochs: int, batch_size: int, data: str) -> None:
    """Train BAM at 20 ms. Expect this to be slow; see the note in the module docstring."""
    env = dict(os.environ, PYTHONPATH=str(BAM_DIR.resolve()))
    run([sys.executable, str(BAM_DIR / "train.py"),
         "--resolution", str(RESOLUTION),
         "--label_maxlength", "200",
         "--batch_size", str(batch_size),
         "--epochs", str(epochs),
         "--data_path", data], env=env)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True,
                    choices=["setup", "data", "train", "score"])
    ap.add_argument("--root", default="data/PartialEdit")
    ap.add_argument("--subset", default="E1")
    ap.add_argument("--data", default="bam_data")
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default="results/runs/bam_seed0")
    args = ap.parse_args()

    if args.stage == "setup":
        stage_setup()
    elif args.stage == "data":
        stage_data(args.root, args.subset, args.data, args.max_files)
    elif args.stage == "train":
        stage_train(args.epochs, args.batch_size, args.data)
    else:
        raise SystemExit(
            "The score stage is not written. It must load BAM's checkpoint, run it over "
            "each test condition produced by scripts/make_compressed_set.py, and write "
            "per-file scores in the shape src/evaluate.py expects, so that BAM is scored "
            "with the same metrics and the same frozen-threshold rule as every other arm. "
            "Writing it against an untested training stage would be guesswork; do it once "
            "training has actually run."
        )


if __name__ == "__main__":
    main()
