"""Tests for src/evaluate.py: threshold selection and aggregation.

These run on hand-built ``FileResult`` objects rather than on a model, so the expected
values can be computed by hand and written in the comments. The two things that must be
right are the threshold being chosen once on dev, and the aggregation reporting enough
for a reader to tell a loss of discriminability from a loss of calibration.
"""

import math

import numpy as np
import pytest

from src.evaluate import (
    FileResult,
    aggregate,
    condition_table,
    pool,
    select_threshold,
)


def result(labels, scores, condition="clean", filename="f.wav") -> FileResult:
    return FileResult(
        filename=filename, speaker="p225", subset="E1", condition=condition,
        labels=np.asarray(labels, dtype=np.int64),
        scores=np.asarray(scores, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# pooling
# ---------------------------------------------------------------------------

def test_pool_concatenates_every_file():
    labels, scores = pool([result([0, 1], [0.1, 0.9]), result([1, 1], [0.8, 0.7])])
    assert labels.tolist() == [0, 1, 1, 1]
    assert scores.tolist() == [0.1, 0.9, 0.8, 0.7]


def test_pool_of_nothing_is_empty():
    labels, scores = pool([])
    assert labels.size == 0 and scores.size == 0


# ---------------------------------------------------------------------------
# threshold selection
# ---------------------------------------------------------------------------

def test_f1_criterion_finds_a_separating_threshold():
    # Perfectly separable: every edited frame scores 0.9, every genuine frame 0.1.
    results = [result([0, 0, 1, 1], [0.1, 0.1, 0.9, 0.9])]
    info = select_threshold(results, criterion="f1")
    assert 0.1 < info["threshold"] <= 0.9
    assert info["dev_frame_f1_micro"] == pytest.approx(1.0)
    assert info["dev_frame_eer"] == pytest.approx(0.0)


def test_eer_criterion_reports_the_eer_threshold():
    results = [result([0, 0, 1, 1], [0.1, 0.3, 0.7, 0.9])]
    info = select_threshold(results, criterion="eer")
    assert info["criterion"] == "eer"
    assert info["threshold"] == pytest.approx(info["dev_eer_threshold"])


def test_the_two_criteria_can_disagree():
    """Worth knowing, since the choice is recorded in the config and affects F1.

    With a class imbalance, the EER point and the F1-optimal point are different
    operating points, so F1 reported at the EER threshold looks worse than it could.
    """
    rng = np.random.default_rng(0)
    labels = (rng.random(400) < 0.1).astype(np.int64)   # 10% positive
    scores = rng.normal(size=400) * 0.4 + labels        # informative but overlapping
    scores = 1 / (1 + np.exp(-scores))
    results = [result(labels, scores)]
    f1_info = select_threshold(results, criterion="f1")
    eer_info = select_threshold(results, criterion="eer")
    assert f1_info["threshold"] != eer_info["threshold"]
    at_f1 = aggregate(results, f1_info["threshold"])["frame_f1_micro"]
    at_eer = aggregate(results, eer_info["threshold"])["frame_f1_micro"]
    assert at_f1 >= at_eer


def test_select_threshold_rejects_a_single_class_dev_set():
    """A dev set with no edited frame cannot define an operating point, and silently
    returning 0.5 would hide a broken split or a broken label derivation."""
    with pytest.raises(ValueError, match="only one class"):
        select_threshold([result([0, 0, 0], [0.1, 0.2, 0.3])])


def test_select_threshold_rejects_an_empty_dev_set():
    with pytest.raises(ValueError, match="no results"):
        select_threshold([])


def test_unknown_criterion_is_rejected():
    with pytest.raises(ValueError, match="criterion"):
        select_threshold([result([0, 1], [0.1, 0.9])], criterion="accuracy")


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def test_aggregate_on_a_perfect_prediction():
    # true segment is frames 2..5, predicted identically at threshold 0.5
    results = [result([0, 0, 1, 1, 1, 0], [0.1, 0.2, 0.9, 0.8, 0.7, 0.1])]
    metrics = aggregate(results, threshold=0.5)
    assert metrics["frame_eer"] == pytest.approx(0.0)
    assert metrics["frame_f1_micro"] == pytest.approx(1.0)
    assert metrics["frame_iou"] == pytest.approx(1.0)
    assert metrics["segment_iou_mean"] == pytest.approx(1.0)
    assert metrics["boundary_error_ms"] == pytest.approx(0.0)
    assert metrics["n_matched"] == 1
    assert metrics["n_missed"] == 0 and metrics["n_false_alarm"] == 0


def test_aggregate_reports_a_one_frame_shift_as_20_ms():
    # true frames 2..5, predicted 3..6: one frame late at both boundaries
    results = [result([0, 0, 1, 1, 1, 0, 0],
                      [0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.1])]
    metrics = aggregate(results, threshold=0.5)
    assert metrics["start_bias_ms"] == pytest.approx(20.0)
    assert metrics["end_bias_ms"] == pytest.approx(20.0)
    assert metrics["boundary_error_ms"] == pytest.approx(20.0)
    # IoU of [2,5) and [3,6): intersection 2, union 4 -> 0.5
    assert metrics["segment_iou_mean"] == pytest.approx(0.5)


def test_signed_bias_separates_early_from_late():
    """A codec that shifts predictions systematically must be visible.

    The absolute boundary error is identical for an early and a late prediction, so only
    the signed bias can tell the two apart.
    """
    late = aggregate([result([0, 1, 1, 0], [0.1, 0.1, 0.9, 0.9])], 0.5)
    early = aggregate([result([0, 0, 1, 1], [0.1, 0.9, 0.9, 0.1])], 0.5)
    assert late["start_bias_ms"] == pytest.approx(20.0)
    assert early["start_bias_ms"] == pytest.approx(-20.0)
    assert late["boundary_error_ms"] == pytest.approx(early["boundary_error_ms"])


def test_micro_and_macro_f1_differ_when_lengths_differ():
    """Micro pools frames so long files dominate; macro gives every file one vote.

    The gap between them says whether a conclusion depends on utterance length.
    """
    long_good = result([1] * 50 + [0] * 50, [0.9] * 50 + [0.1] * 50, filename="long.wav")
    short_bad = result([1, 1, 0, 0], [0.1, 0.1, 0.9, 0.9], filename="short.wav")
    metrics = aggregate([long_good, short_bad], threshold=0.5)
    assert metrics["frame_f1_micro"] > metrics["frame_f1_macro"]


def test_counts_expose_a_model_that_predicts_almost_nothing():
    """The reason n_missed and files_with_no_prediction sit next to the boundary error.

    Here one file is localised exactly and two are missed entirely. The boundary error
    looks perfect, because it is computed on the single lucky segment; only the counts
    reveal what happened.
    """
    good = result([0, 1, 1, 0], [0.1, 0.9, 0.9, 0.1], filename="a.wav")
    silent_1 = result([0, 1, 1, 0], [0.1, 0.1, 0.1, 0.1], filename="b.wav")
    silent_2 = result([0, 1, 1, 0], [0.1, 0.1, 0.1, 0.1], filename="c.wav")
    metrics = aggregate([good, silent_1, silent_2], threshold=0.5)
    assert metrics["boundary_error_ms"] == pytest.approx(0.0)  # looks perfect
    assert metrics["n_missed"] == 2                            # but two were missed
    assert metrics["files_with_no_prediction"] == 2
    assert metrics["frame_recall"] == pytest.approx(2 / 6)


def test_aggregate_handles_a_file_with_no_matched_segment():
    metrics = aggregate([result([0, 1, 1, 0], [0.1, 0.1, 0.1, 0.1])], threshold=0.5)
    assert metrics["n_matched"] == 0
    assert math.isnan(metrics["segment_iou_mean"])
    assert math.isnan(metrics["boundary_error_ms"])


def test_aggregate_records_the_threshold_it_used():
    metrics = aggregate([result([0, 1], [0.2, 0.8])], threshold=0.37)
    assert metrics["threshold"] == pytest.approx(0.37)


def test_aggregate_of_nothing_is_empty():
    assert aggregate([], threshold=0.5) == {}


def test_frame_eer_does_not_depend_on_the_threshold():
    """The point of reporting EER alongside F1: it isolates discriminability."""
    results = [result([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])]
    a = aggregate(results, threshold=0.2)
    b = aggregate(results, threshold=0.8)
    assert a["frame_eer"] == pytest.approx(b["frame_eer"])
    assert a["frame_f1_micro"] != b["frame_f1_micro"]


# ---------------------------------------------------------------------------
# condition table
# ---------------------------------------------------------------------------

def test_condition_table_shows_the_change_against_clean():
    rows = [
        {"condition": "clean", "frame_eer": 0.05, "frame_f1_micro": 0.90,
         "frame_iou": 0.8, "segment_iou_mean": 0.7, "boundary_error_ms": 20.0},
        {"condition": "opus_6k", "frame_eer": 0.20, "frame_f1_micro": 0.60,
         "frame_iou": 0.5, "segment_iou_mean": 0.4, "boundary_error_ms": 60.0},
    ]
    text = condition_table(rows)
    assert "clean" in text and "opus_6k" in text
    assert "+0.1500" in text      # EER rose by 0.15
    assert "-0.3000" in text      # F1 fell by 0.30
    # both changes are degradations, so both must be flagged
    assert text.count("!") >= 4


def test_condition_table_marks_only_the_worse_direction():
    rows = [
        {"condition": "clean", "frame_eer": 0.20, "frame_f1_micro": 0.60},
        {"condition": "mp3_64k", "frame_eer": 0.10, "frame_f1_micro": 0.70},
    ]
    text = condition_table(rows, metrics=("frame_eer", "frame_f1_micro"))
    improved_line = [line for line in text.splitlines() if "mp3_64k" in line][0]
    # EER fell and F1 rose: both are improvements, so nothing is flagged
    assert "!" not in improved_line


def test_condition_table_of_nothing():
    assert condition_table([]) == "(no results)"


# ---------------------------------------------------------------------------
# choosing which files to score
# ---------------------------------------------------------------------------

class _Utt:
    """Just enough of an Utterance for the sampler."""

    def __init__(self, speaker, name):
        self.speaker = speaker
        self.filename = name


def test_sampling_covers_every_speaker():
    """The bug this guards against was a real one, and it was invisible.

    The annotation file is ordered by speaker, so taking the first n files of a
    69-speaker test split covered four speakers. The scores then described four people
    while the table said "test set", and nothing in the output hinted at it.
    """
    from src.evaluate import sample_across_speakers

    utterances = [_Utt(f"p{200 + s}", f"p{200 + s}_{i:03d}.wav")
                  for s in range(69) for i in range(80)]
    sample = sample_across_speakers(utterances, 250)

    assert len(sample) == 250
    assert len({u.speaker for u in sample}) == 69
    counts = {}
    for u in sample:
        counts[u.speaker] = counts.get(u.speaker, 0) + 1
    # Round-robin, so no speaker may be over-represented by more than one file.
    assert max(counts.values()) - min(counts.values()) <= 1


def test_sampling_is_deterministic():
    """Two runs must score the same files, or their numbers are not comparable."""
    from src.evaluate import sample_across_speakers

    utterances = [_Utt(f"p{200 + s}", f"p{200 + s}_{i:03d}.wav")
                  for s in range(10) for i in range(20)]
    a = [u.filename for u in sample_across_speakers(utterances, 40)]
    b = [u.filename for u in sample_across_speakers(utterances, 40)]
    assert a == b


def test_sampling_returns_everything_when_the_budget_is_large():
    from src.evaluate import sample_across_speakers

    utterances = [_Utt("p225", f"a{i}.wav") for i in range(5)]
    assert len(sample_across_speakers(utterances, 100)) == 5


def test_sampling_handles_speakers_with_few_files():
    """A speaker with two files must not block the round-robin from filling the budget."""
    from src.evaluate import sample_across_speakers

    utterances = ([_Utt("p225", f"a{i}.wav") for i in range(2)]
                  + [_Utt("p226", f"b{i}.wav") for i in range(50)])
    sample = sample_across_speakers(utterances, 20)
    assert len(sample) == 20
    assert {u.speaker for u in sample} == {"p225", "p226"}
