"""Tests for src/data.py, against a fake dataset built in a temporary directory.

The real PartialEdit files are about 12 GB and are not needed here. What has to be
tested is the logic that turns second-valued region boundaries into frame labels, the
speaker-disjoint split, and the crop arithmetic, and all of that is testable on a few
seconds of synthetic audio with labels we chose ourselves.

The fake dataset mirrors the **measured** layout of the release, not the published
description of it: no header row, a subset-qualified path as the first field, the total
duration as the last field, and a variable number of start/end pairs in between. The
annotation examples quoted in the parsing tests are real lines from
`PartialEdit_E1E2.csv`.
"""

import numpy as np
import pytest
import soundfile as sf
import torch

from src.codecs import AUGMENTATION_POOL, TARGET_SR
from pathlib import Path

from src.data import (
    FRAME_S,
    PartialEditDataset,
    Utterance,
    collate_frames,
    describe_split,
    estimate_positive_rate,
    load_metadata,
    regions_to_frame_labels,
    speaker_of,
    speaker_split,
)
from src.models import SAMPLES_PER_LABEL_FRAME, conv_output_length, pad_samples_for_frames

from src.data import (
    looks_like_header,
    load_speaker_splits,
    parse_annotation_line,
    split_by_speaker_lists,
)


# ---------------------------------------------------------------------------
# parsing the annotation file
# ---------------------------------------------------------------------------

def test_parse_a_one_region_row():
    # The real first line of the released file.
    line = "E1/p237/p237_321_edited_partial_16k.wav,1.0,1.44,3.2"
    rel, regions, duration = parse_annotation_line(line)
    assert rel == "E1/p237/p237_321_edited_partial_16k.wav"
    assert regions == [(1.0, 1.44)]
    assert duration == pytest.approx(3.2)


def test_parse_a_two_region_row_puts_the_duration_last():
    """The column order that the version 1.0 description got wrong.

    That description listed ``filename, start, end, total duration`` with the second
    region appended afterwards, which would make 3.00 the duration here. It is not: the
    second region runs to 3.78, past that value, and 4.88 is the duration. Checked
    against all 85,007 released rows, no region boundary ever exceeds the last field.
    """
    line = "E1/p237/p237_279_edited_partial_16k.wav,1.22,2.08,3.00,3.78,4.88"
    _, regions, duration = parse_annotation_line(line)
    assert regions == [(1.22, 2.08), (3.00, 3.78)]
    assert duration == pytest.approx(4.88)
    assert all(end <= duration for _, end in regions)


def test_parse_a_three_region_row():
    """Five rows of the released file have three regions, which the docs do not mention."""
    line = "E1/p228/p228_267_edited_partial_16k.wav,1.08,1.64,1.84,2.42,3.0,3.36,4.98"
    _, regions, duration = parse_annotation_line(line)
    assert len(regions) == 3
    assert regions[-1] == (3.0, 3.36)
    assert duration == pytest.approx(4.98)


def test_parse_rejects_an_odd_number_of_boundaries():
    """Valid widths leave an even number of boundaries once the duration is removed.

    Three numbers is one region, five is two, seven is three. Four numbers leaves three
    boundaries, which is not a whole number of start/end pairs and means the row is
    malformed rather than merely unfamiliar.
    """
    with pytest.raises(ValueError, match="start/end pairs"):
        parse_annotation_line("E1/p1/a.wav,1.0,2.0,3.0,4.0")
    # and the valid widths must not raise
    for line in ("E1/p1/a.wav,1.0,2.0,9.0",
                 "E1/p1/a.wav,1.0,2.0,3.0,4.0,9.0",
                 "E1/p1/a.wav,1.0,2.0,3.0,4.0,5.0,6.0,9.0"):
        parse_annotation_line(line)


def test_parse_rejects_a_short_or_non_numeric_row():
    with pytest.raises(ValueError, match="at least 4 fields"):
        parse_annotation_line("E1/p1/a.wav,1.0,2.0")
    with pytest.raises(ValueError, match="non-numeric"):
        parse_annotation_line("E1/p1/a.wav,1.0,oops,3.0")


def test_header_detection():
    """The released file has no header; a future version might add one."""
    assert looks_like_header("filename,start,end,duration") is True
    assert looks_like_header("E1/p237/p237_321_edited_partial_16k.wav,1.0,1.44,3.2") is False


def test_speaker_of_extracts_the_vctk_id():
    assert speaker_of("p225_001_edited_partial_16k.wav") == "p225"
    assert speaker_of("E1/p314/p314_099_edited_partial_16k.wav") == "p314"
    with pytest.raises(ValueError, match="speaker"):
        speaker_of("utterance_001.wav")


# ---------------------------------------------------------------------------
# frame labels
# ---------------------------------------------------------------------------

def test_region_on_frame_boundaries_is_exact_in_both_modes():
    # [0.02, 0.06) is exactly frames 1 and 2 at 20 ms
    expected = [0, 1, 1, 0, 0]
    assert regions_to_frame_labels([(0.02, 0.06)], 5, "overlap").tolist() == expected
    assert regions_to_frame_labels([(0.02, 0.06)], 5, "center").tolist() == expected


def test_the_two_modes_differ_on_a_partly_covered_frame():
    """[0.035, 0.055) covers frame 1 only from 0.035, and frame 2 only to 0.055.

    overlap: both frames touched  -> [0,1,1,0,0]
    center : frame 1 midpoint is 0.03 (outside), frame 2 midpoint is 0.05 (inside)
             -> [0,0,1,0,0]
    """
    assert regions_to_frame_labels([(0.035, 0.055)], 5, "overlap").tolist() == [0, 1, 1, 0, 0]
    assert regions_to_frame_labels([(0.035, 0.055)], 5, "center").tolist() == [0, 0, 1, 0, 0]


def test_overlap_labels_are_always_a_superset_of_center_labels():
    """The invariant that makes the two modes comparable: overlap rounds outward."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        start = float(rng.uniform(0, 1.5))
        end = start + float(rng.uniform(0.01, 0.5))
        a = regions_to_frame_labels([(start, end)], 100, "overlap")
        b = regions_to_frame_labels([(start, end)], 100, "center")
        assert np.all(a >= b), (start, end)


def test_two_regions_are_both_labelled():
    labels = regions_to_frame_labels([(0.0, 0.02), (0.06, 0.08)], 5, "overlap")
    assert labels.tolist() == [1, 0, 0, 1, 0]


def test_regions_are_clipped_to_the_available_frames():
    # A region running past the end of the file must not raise or wrap around.
    labels = regions_to_frame_labels([(0.06, 10.0)], 5, "overlap")
    assert labels.tolist() == [0, 0, 0, 1, 1]
    # And one entirely beyond the end contributes nothing.
    assert regions_to_frame_labels([(5.0, 6.0)], 5, "overlap").sum() == 0


def test_empty_and_degenerate_regions_give_no_labels():
    assert regions_to_frame_labels([], 5, "overlap").sum() == 0
    assert regions_to_frame_labels([(0.05, 0.05)], 5, "overlap").sum() == 0
    assert regions_to_frame_labels([(0.08, 0.02)], 5, "overlap").sum() == 0
    assert regions_to_frame_labels([(0.0, 1.0)], 0, "overlap").size == 0


def test_unknown_label_mode_is_rejected():
    with pytest.raises(ValueError, match="mode"):
        regions_to_frame_labels([(0.0, 0.1)], 10, "majority")


def test_frame_duration_constant():
    assert FRAME_S == pytest.approx(0.02)
    assert SAMPLES_PER_LABEL_FRAME == 320


# ---------------------------------------------------------------------------
# load_metadata
# ---------------------------------------------------------------------------

def test_load_metadata_matches_every_row(fake_dataset, utterances):
    _, _, spec = fake_dataset
    assert len(utterances) == len(spec)
    by_name = {u.filename: u for u in utterances}
    for rel_path, truth in spec.items():
        item = by_name[Path(rel_path).name]
        assert item.subset == truth["subset"]
        assert item.n_samples == truth["n_samples"]
        assert item.speaker == truth["speaker"]
        assert len(item.regions) == len(truth["regions"])


def test_load_metadata_reads_every_region(utterances):
    with_two = [u for u in utterances if len(u.regions) == 2]
    assert len(with_two) == 6          # one file in three in the fixture
    for item in with_two:
        assert item.regions[0][1] <= item.regions[1][0]


def test_load_metadata_report_contents(fake_dataset):
    csv_path, dataset_root, spec = fake_dataset
    _, report = load_metadata(csv_path, dataset_root)
    assert report["had_header_row"] is False
    assert report["csv_rows"] == len(spec)
    assert report["matched"] == len(spec)
    assert report["missing_audio"] == 0
    assert report["unparsable_rows"] == 0
    assert report["regions_per_file"] == {1: 12, 2: 6}
    assert report["speakers"] == 6
    assert report["subsets"] == ["E1"]


def test_load_metadata_can_restrict_to_a_subset(tmp_path):
    """E1 and E2 share VCTK filenames, so the subset must come from the path."""
    from conftest import build_fake_partialedit

    csv_path, dataset_root, _ = build_fake_partialedit(
        tmp_path / "two", n_speakers=3, n_per_speaker=2, subsets=("E1", "E2")
    )
    both, report_both = load_metadata(csv_path, dataset_root)
    assert sorted(report_both["subsets"]) == ["E1", "E2"]

    only_e1, report_e1 = load_metadata(csv_path, dataset_root, subsets=["E1"])
    assert report_e1["subsets"] == ["E1"]
    assert len(only_e1) == len(both) // 2
    assert report_e1["skipped_other_subset"] == len(both) // 2
    # The same basename exists in both subsets and must map to different files.
    paths = {u.path for u in both}
    assert len(paths) == len(both)


def test_load_metadata_flags_a_duration_that_disagrees_with_the_audio(tmp_path):
    """A row whose duration does not match the file is almost certainly the wrong file,
    which would attach labels to the wrong audio."""
    rel = "E1/p225/p225_001_edited_partial_16k.wav"
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    sf.write(str(path), np.zeros(TARGET_SR, dtype=np.float32), TARGET_SR,
             subtype="PCM_16")
    csv_path = tmp_path / "meta.csv"
    csv_path.write_text(f"{rel},0.10,0.30,9.00\n", encoding="utf-8")  # the file is 1.0 s

    _, report = load_metadata(csv_path, tmp_path)
    assert report["duration_mismatches"] == 1


def test_load_metadata_rejects_a_wrong_sample_rate(tmp_path):
    rel = "E1/p225/p225_001_edited_partial_16k.wav"
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    sf.write(str(path), np.zeros(8_000, dtype=np.float32), 8_000, subtype="PCM_16")
    csv_path = tmp_path / "meta.csv"
    csv_path.write_text(f"{rel},0.10,0.30,1.00\n", encoding="utf-8")

    with pytest.raises(ValueError, match="16 kHz|Hz"):
        load_metadata(csv_path, tmp_path)


def test_load_metadata_counts_rows_whose_audio_is_missing(fake_dataset, tmp_path):
    csv_path, dataset_root, _ = fake_dataset
    extended = csv_path.read_text(encoding="utf-8").rstrip("\n").splitlines()
    extended.append("E1/p999/p999_001_edited_partial_16k.wav,0.10,0.20,1.00")
    new_csv = tmp_path / "with_missing.csv"
    new_csv.write_text("\n".join(extended) + "\n", encoding="utf-8")

    items, report = load_metadata(new_csv, dataset_root)
    assert report["missing_audio"] == 1
    assert "E1/p999/p999_001_edited_partial_16k.wav" in report["missing_audio_examples"]
    assert len(items) == report["matched"]


def test_load_metadata_skips_a_header_row_if_one_appears(fake_dataset, tmp_path):
    csv_path, dataset_root, spec = fake_dataset
    with_header = "filename,start,end,duration\n" + csv_path.read_text(encoding="utf-8")
    new_csv = tmp_path / "with_header.csv"
    new_csv.write_text(with_header, encoding="utf-8")

    _, report = load_metadata(new_csv, dataset_root)
    assert report["had_header_row"] is True
    assert report["matched"] == len(spec)


# ---------------------------------------------------------------------------
# the official speaker lists
# ---------------------------------------------------------------------------

def test_official_speaker_lists_load_and_are_disjoint(fake_dataset):
    _, dataset_root, _ = fake_dataset
    splits = load_speaker_splits(dataset_root / "spk")
    assert set(splits) == {"train", "dev", "eval"}
    members = [set(v) for v in splits.values()]
    assert members[0] & members[1] == set()
    assert members[0] & members[2] == set()
    assert members[1] & members[2] == set()


def test_official_lists_raise_when_a_speaker_is_in_two_splits(tmp_path):
    """The guarantee the release makes, checked rather than trusted."""
    for split, members in (("train", ["p225", "p226"]), ("dev", ["p226"]),
                           ("eval", ["p227"])):
        folder = tmp_path / split
        folder.mkdir(parents=True)
        (folder / f"{split}.spk").write_text("\n".join(members), encoding="utf-8")
    with pytest.raises(ValueError, match="appears in both"):
        load_speaker_splits(tmp_path)


def test_missing_speaker_lists_say_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="PartialEdit_spk.zip"):
        load_speaker_splits(tmp_path)


def test_split_by_speaker_lists_renames_eval_to_test(fake_dataset, utterances):
    _, dataset_root, _ = fake_dataset
    splits = split_by_speaker_lists(utterances,
                                    load_speaker_splits(dataset_root / "spk"))
    assert set(splits) == {"train", "dev", "test", "unassigned"}
    assert splits["unassigned"] == []
    assert sum(len(v) for v in splits.values()) == len(utterances)
    sets = {k: {u.speaker for u in v} for k, v in splits.items() if v}
    assert sets["train"] & sets["dev"] == set()
    assert sets["train"] & sets["test"] == set()


def test_split_by_speaker_lists_counts_unknown_speakers(utterances):
    """A mismatch between the lists and the audio must surface as a number."""
    partial = {"train": ["p225"], "dev": ["p226"], "eval": ["p227"]}
    splits = split_by_speaker_lists(utterances, partial)
    assert len(splits["unassigned"]) > 0
    assert sum(len(v) for v in splits.values()) == len(utterances)


# ---------------------------------------------------------------------------
# speaker split
# ---------------------------------------------------------------------------

def test_speaker_split_is_disjoint(utterances):
    splits = speaker_split(utterances, (0.5, 0.25, 0.25), seed=0)
    sets = {name: {u.speaker for u in items} for name, items in splits.items()}
    assert sets["train"] & sets["dev"] == set()
    assert sets["train"] & sets["test"] == set()
    assert sets["dev"] & sets["test"] == set()
    # every utterance lands in exactly one split
    assert sum(len(v) for v in splits.values()) == len(utterances)


def test_speaker_split_is_deterministic(utterances):
    a = speaker_split(utterances, seed=3)
    b = speaker_split(utterances, seed=3)
    assert {k: [u.filename for u in v] for k, v in a.items()} == \
           {k: [u.filename for u in v] for k, v in b.items()}


def test_speaker_split_changes_with_the_seed(utterances):
    a = speaker_split(utterances, (0.5, 0.25, 0.25), seed=1)
    b = speaker_split(utterances, (0.5, 0.25, 0.25), seed=2)
    assert {u.speaker for u in a["test"]} != {u.speaker for u in b["test"]}


def test_every_split_gets_at_least_one_speaker(utterances):
    # Even an extreme request must not leave dev or test empty, which would silently
    # turn the protocol into train/test only.
    splits = speaker_split(utterances, (0.98, 0.01, 0.01), seed=0)
    for name in ("train", "dev", "test"):
        assert len({u.speaker for u in splits[name]}) >= 1


def test_speaker_split_rejects_bad_fractions(utterances):
    with pytest.raises(ValueError):
        speaker_split(utterances, (0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        speaker_split(utterances, (1.2, -0.1, -0.1))


def test_speaker_split_needs_at_least_three_speakers(utterances):
    only_two = [u for u in utterances if u.speaker in {"p225", "p226"}]
    with pytest.raises(ValueError, match="at least 3"):
        speaker_split(only_two)


def test_describe_split_reports_counts(utterances):
    text = describe_split(speaker_split(utterances, (0.5, 0.25, 0.25), seed=0))
    assert "train" in text and "dev" in text and "test" in text
    assert "edited %" in text


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------

def test_full_file_mode_returns_every_usable_frame(utterances):
    dataset = PartialEditDataset(utterances, n_frames=None)
    assert len(dataset) == len(utterances)
    item = dataset[0]
    expected = conv_output_length(dataset.utterances[0].n_samples)
    assert item["n_frames"] == expected
    assert item["labels"].numel() == expected
    assert item["condition"] == "clean"


def test_crop_mode_gives_exactly_n_frames(utterances):
    n_frames = 40
    dataset = PartialEditDataset(utterances, n_frames=n_frames, seed=0)
    for index in range(len(dataset)):
        item = dataset[index]
        assert item["n_frames"] == n_frames
        assert item["labels"].numel() == n_frames
        # The whole point of the crop: the encoder will emit exactly n_frames, so no
        # padding is ever needed and the group-norm problem cannot arise.
        assert conv_output_length(item["waveform"].numel()) == n_frames
        assert item["waveform"].numel() == pad_samples_for_frames(n_frames)


def test_crop_mode_drops_files_that_are_too_short(utterances):
    # The fixture has files from 1.5 s to 3.5 s. A 150-frame crop needs 3.0 s, so the
    # shorter files must be dropped and counted rather than zero-padded.
    dataset = PartialEditDataset(utterances, n_frames=150)
    assert dataset.n_dropped > 0
    assert len(dataset) + dataset.n_dropped == len(utterances)
    for utterance in dataset.utterances:
        assert utterance.n_samples >= pad_samples_for_frames(150)


def test_crop_mode_raises_when_nothing_is_long_enough(utterances):
    with pytest.raises(ValueError, match="long enough"):
        PartialEditDataset(utterances, n_frames=10_000)


def test_crop_labels_match_the_full_file_labels_at_the_crop_offset(utterances):
    """The alignment that everything depends on: crop label j is global label start+j."""
    n_frames = 30
    dataset = PartialEditDataset(utterances, n_frames=n_frames, seed=5)
    for index in range(len(dataset)):
        item = dataset[index]
        utterance = dataset.utterances[index]
        full = regions_to_frame_labels(
            utterance.regions, conv_output_length(utterance.n_samples), "overlap"
        )
        start = item["start_frame"]
        assert item["labels"].numpy().tolist() == \
               full[start:start + n_frames].tolist()


def test_dataset_items_are_reproducible(utterances):
    a = PartialEditDataset(utterances, n_frames=30, seed=11)
    b = PartialEditDataset(utterances, n_frames=30, seed=11)
    for index in range(len(a)):
        assert a[index]["start_frame"] == b[index]["start_frame"]
        assert torch.equal(a[index]["labels"], b[index]["labels"])


def test_dataset_items_do_not_depend_on_access_order(utterances):
    """A per-item generator, so shuffling or several dataloader workers change nothing."""
    dataset = PartialEditDataset(utterances, n_frames=30, seed=12)
    forward = [dataset[i]["start_frame"] for i in range(len(dataset))]
    backward = [dataset[i]["start_frame"] for i in reversed(range(len(dataset)))]
    assert forward == list(reversed(backward))


def test_center_mode_labels_no_more_frames_than_overlap_mode(utterances):
    overlap = PartialEditDataset(utterances, n_frames=None, label_mode="overlap")
    center = PartialEditDataset(utterances, n_frames=None, label_mode="center")
    for index in range(len(overlap)):
        assert int(center[index]["labels"].sum()) <= int(overlap[index]["labels"].sum())


@pytest.mark.parametrize("condition", ["clean", "mp3_32k"])
def test_codec_augmentation_keeps_the_frame_count(utterances, condition):
    """Augmentation must not change the sample count, or labels stop matching."""
    dataset = PartialEditDataset(utterances, n_frames=30, codec_pool=[condition], seed=0)
    item = dataset[0]
    assert item["condition"] == condition
    assert item["n_frames"] == 30
    assert conv_output_length(item["waveform"].numel()) == 30


def test_codec_pool_cannot_contain_an_unseen_condition(utterances):
    dataset = PartialEditDataset(utterances, n_frames=30, codec_pool=["clean", "opus_6k"])
    with pytest.raises(ValueError, match="unseen"):
        dataset[0]


def test_default_augmentation_pool_is_accepted(utterances):
    dataset = PartialEditDataset(utterances, n_frames=30,
                                 codec_pool=list(AUGMENTATION_POOL), seed=0)
    item = dataset[0]
    assert item["condition"] in AUGMENTATION_POOL


# ---------------------------------------------------------------------------
# collate
# ---------------------------------------------------------------------------

def test_collate_stacks_equal_length_crops(utterances):
    dataset = PartialEditDataset(utterances, n_frames=30, seed=0)
    batch = collate_frames([dataset[i] for i in range(4)])
    assert batch["waveform"].shape == (4, pad_samples_for_frames(30))
    assert batch["labels"].shape == (4, 30)
    assert float(batch["frame_mask"].min()) == 1.0
    assert batch["padded"] is False


def test_collate_refuses_to_pad_by_default(utterances):
    """The guard that keeps the padding effect out of the experiments.

    Codecs change file lengths, so a mixed-length batch is easy to assemble by accident.
    Padding one would alter wavlm-base-plus features and could manufacture a
    clean-versus-compressed difference, so it must be an explicit decision.
    """
    dataset = PartialEditDataset(utterances, n_frames=None)
    lengths = {dataset[i]["waveform"].numel() for i in range(len(dataset))}
    assert len(lengths) > 1, "fixture should contain different durations"
    with pytest.raises(ValueError, match="padding|lengths"):
        collate_frames([dataset[0], dataset[1]])


def test_collate_pads_and_masks_when_explicitly_allowed(utterances):
    dataset = PartialEditDataset(utterances, n_frames=None)
    items = [dataset[0], dataset[1]]
    batch = collate_frames(items, allow_padding=True)
    assert batch["padded"] is True
    for i, item in enumerate(items):
        n = item["n_frames"]
        assert float(batch["frame_mask"][i, :n].min()) == 1.0
        if n < batch["frame_mask"].shape[1]:
            assert float(batch["frame_mask"][i, n:].max()) == 0.0
        assert int(batch["attention_mask"][i].sum()) == item["waveform"].numel()


def test_collate_of_a_single_item_never_pads(utterances):
    dataset = PartialEditDataset(utterances, n_frames=None)
    batch = collate_frames([dataset[0]])
    assert batch["padded"] is False
    assert batch["waveform"].shape[0] == 1


# ---------------------------------------------------------------------------
# positive rate
# ---------------------------------------------------------------------------

def test_estimate_positive_rate_measures_the_crop_distribution(utterances):
    """pos_weight has to come from the crops the model sees, not from whole files.

    A random crop of a long utterance often contains no edited frame at all, so the crop
    positive rate is lower than the file-level one, and a weight computed from files
    would be wrong.
    """
    dataset = PartialEditDataset(utterances, n_frames=30, seed=0)
    stats = estimate_positive_rate(dataset, n_samples=200, seed=0)
    assert 0.0 <= stats["positive_rate"] <= 1.0
    assert stats["n_crops"] > 0
    assert 0.0 <= stats["empty_crops"] <= 1.0
    if stats["positive_rate"] > 0:
        expected = (1 - stats["positive_rate"]) / stats["positive_rate"]
        assert stats["pos_weight"] == pytest.approx(expected)


def test_crops_are_often_entirely_negative_although_no_file_is(utterances):
    """The reason estimate_positive_rate exists, stated as the property that holds.

    An earlier version of this test asserted that the crop positive rate is *lower* than
    the file-level rate. That is false, and measuring it showed why: when a region does
    land inside a short crop it fills much of it, so the rate among crops comes out
    higher (19.8% against 15.9% on this fixture). The real difference is the one below:
    every file contains an edited region, yet most short crops contain none. That is what
    makes a file-level pos_weight wrong, and what explains a model drifting towards
    "genuine everywhere".
    """
    whole = PartialEditDataset(utterances, n_frames=None)
    files_without_positive = sum(
        1 for i in range(len(whole)) if int(whole[i]["labels"].sum()) == 0
    )
    assert files_without_positive == 0

    stats = estimate_positive_rate(
        PartialEditDataset(utterances, n_frames=30, seed=0), n_samples=400, seed=0
    )
    assert stats["empty_crops"] > 0.25


def test_shorter_crops_are_more_often_entirely_negative(utterances):
    """A monotone relation, which is what a reader would expect and can check.

    The shorter the crop, the likelier it misses the edited region entirely.
    """
    empty = []
    for n_frames in (30, 60, 100):
        dataset = PartialEditDataset(utterances, n_frames=n_frames, seed=0)
        empty.append(estimate_positive_rate(dataset, n_samples=400, seed=0)["empty_crops"])
    assert empty[0] > empty[1] > empty[2]


def test_crop_and_file_positive_rates_differ(utterances):
    """Whatever the direction, the two are not interchangeable."""
    whole = PartialEditDataset(utterances, n_frames=None)
    file_rate = (sum(int(whole[i]["labels"].sum()) for i in range(len(whole)))
                 / sum(int(whole[i]["n_frames"]) for i in range(len(whole))))
    crop_rate = estimate_positive_rate(
        PartialEditDataset(utterances, n_frames=30, seed=0), n_samples=400, seed=0
    )["positive_rate"]
    assert abs(crop_rate - file_rate) > 0.01


def test_set_epoch_resamples_every_item(utterances):
    """Calling set_epoch must change the crops; never calling it must not.

    The second half is what makes an encoder-output cache valid, so it is asserted
    rather than assumed.
    """
    dataset = PartialEditDataset(utterances, n_frames=30, seed=0)
    first = [dataset[i]["start_frame"] for i in range(len(dataset))]
    again = [dataset[i]["start_frame"] for i in range(len(dataset))]
    assert first == again  # stable while the epoch is unchanged

    dataset.set_epoch(1)
    after = [dataset[i]["start_frame"] for i in range(len(dataset))]
    assert after != first

    dataset.set_epoch(0)
    assert [dataset[i]["start_frame"] for i in range(len(dataset))] == first


def test_estimate_positive_rate_on_an_empty_dataset():
    stats = estimate_positive_rate(PartialEditDataset([], n_frames=None))
    assert stats["n_crops"] == 0
    assert stats["positive_rate"] == 0.0


# ---------------------------------------------------------------------------
# integration: loader -> model -> loss -> metrics
# ---------------------------------------------------------------------------

def test_loader_feeds_the_model_and_the_metrics(utterances):
    """The only test that exercises the whole chain in one go.

    Each piece is already tested on its own, but the interfaces between them are where
    a frame offset or a shape mismatch would hide. This runs a real batch from the real
    loader through the real model, through the masked loss, into the real metrics.

    Skipped when the WavLM checkpoint is not available locally.
    """
    from src.metrics import evaluate
    from src.models import WavLMLocalizer, masked_bce_loss

    try:
        model = WavLMLocalizer(freeze_encoder=True).eval()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"wavlm-base-plus not available: {type(exc).__name__}: {exc}")

    n_frames = 40
    dataset = PartialEditDataset(utterances, n_frames=n_frames,
                                 codec_pool=["clean", "mp3_64k"], seed=0)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=4, shuffle=False, collate_fn=collate_frames
    )
    batch = next(iter(loader))

    # The loader produced an unpadded, equal-length batch, as the protocol requires.
    assert batch["padded"] is False
    assert batch["waveform"].shape == (4, pad_samples_for_frames(n_frames))
    assert batch["labels"].shape == (4, n_frames)

    with torch.no_grad():
        output = model(batch["waveform"])

    # The model's frame count equals the loader's label count. If this ever fails, every
    # label is offset and no metric means anything.
    assert output["logits"].shape == batch["labels"].shape

    loss = masked_bce_loss(output["logits"], batch["labels"].float(),
                           batch["frame_mask"])
    assert torch.isfinite(loss)
    assert float(loss) > 0

    scores = torch.sigmoid(output["logits"])
    for i in range(scores.shape[0]):
        result = evaluate(batch["labels"][i].numpy(), scores[i].numpy(), threshold=0.5)
        # An untrained head gives meaningless values; what is checked is that every
        # metric is computable on real loader output and stays in range.
        assert 0.0 <= result["frame_f1"] <= 1.0
        assert 0.0 <= result["frame_iou"] <= 1.0
        assert result["n_true"] >= 0


def test_speaker_of_accepts_vctk_speakers_that_are_not_named_pNNN():
    """VCTK contains a speaker called `s5`, and the release notes name it explicitly.

    An earlier pattern accepted only `pNNN` and refused every one of that speaker's
    files. Refusing was the right behaviour given the pattern, but the pattern was
    wrong; guessing would have assigned those files someone else's identity and quietly
    broken the speaker-disjoint guarantee.
    """
    assert speaker_of("E1/s5/s5_158_edited_partial_16k.wav") == "s5"
    assert speaker_of("s5_158_edited_partial_16k.wav") == "s5"


def test_speaker_of_prefers_the_speaker_folder():
    """The release stores one folder per speaker, which is more reliable than a name."""
    assert speaker_of("E1/p225/p225_001_edited_partial_16k.wav") == "p225"
    assert speaker_of("E2/p314/p314_099_edited_partial_16k.wav") == "p314"
    # and falls back to the filename when there is no folder
    assert speaker_of("p276_010_edited_partial_16k.wav") == "p276"


def test_speaker_of_still_refuses_a_file_with_no_identifiable_speaker():
    for name in ("recording.wav", "utterance_001.wav", "audio/take3.wav"):
        with pytest.raises(ValueError, match="no speaker id"):
            speaker_of(name)
