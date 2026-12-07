"""Unit tests for src/metrics.py.

Every expected value below is computed by hand in the comment next to it, so the test
file doubles as documentation of what each metric means.
"""

import math

import numpy as np
import pytest

from src.metrics import (
    compute_eer,
    evaluate,
    frame_iou,
    frame_prf,
    labels_to_segments,
    match_segments,
    segment_iou,
    segment_metrics,
)


# ---------------------------------------------------------------------------
# labels_to_segments
# ---------------------------------------------------------------------------

def test_labels_to_segments_basic():
    # frames:        0  1  2  3  4
    # labels:        0  1  1  0  1
    # runs of 1s: [1,3) and [4,5)
    assert labels_to_segments([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]


def test_labels_to_segments_all_zero_and_all_one():
    assert labels_to_segments([0, 0, 0]) == []
    assert labels_to_segments([1, 1, 1]) == [(0, 3)]


def test_labels_to_segments_empty():
    assert labels_to_segments([]) == []


def test_labels_to_segments_edges():
    # A run touching the first and the last frame must still be detected.
    assert labels_to_segments([1, 0, 1]) == [(0, 1), (2, 3)]


def test_labels_rejects_other_values():
    with pytest.raises(ValueError):
        labels_to_segments([0, 1, 2])


# ---------------------------------------------------------------------------
# frame_prf / frame_iou
# ---------------------------------------------------------------------------

def test_frame_prf_perfect():
    res = frame_prf([1, 1, 0, 0], [1, 1, 0, 0])
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0
    assert res["f1"] == 1.0


def test_frame_prf_known_values():
    # y_true: 1 1 0 0
    # y_pred: 1 0 0 1
    # tp = 1 (frame 0), fp = 1 (frame 3), fn = 1 (frame 1)
    # precision = 1/(1+1) = 0.5, recall = 1/(1+1) = 0.5, f1 = 0.5
    res = frame_prf([1, 1, 0, 0], [1, 0, 0, 1])
    assert res["tp"] == 1 and res["fp"] == 1 and res["fn"] == 1
    assert res["precision"] == pytest.approx(0.5)
    assert res["recall"] == pytest.approx(0.5)
    assert res["f1"] == pytest.approx(0.5)


def test_frame_prf_nothing_to_find_and_nothing_predicted_is_perfect():
    res = frame_prf([0, 0, 0], [0, 0, 0])
    assert res["f1"] == 1.0


def test_frame_prf_nothing_to_find_but_something_predicted_is_zero():
    res = frame_prf([0, 0, 0], [0, 1, 0])
    assert res["precision"] == 0.0
    assert res["f1"] == 0.0


def test_frame_iou_known_value():
    # y_true: 1 1 0 0 ; y_pred: 1 0 0 1
    # intersection = {0} -> 1 frame ; union = {0,1,3} -> 3 frames ; IoU = 1/3
    assert frame_iou([1, 1, 0, 0], [1, 0, 0, 1]) == pytest.approx(1 / 3)


def test_frame_iou_empty_both_sides():
    assert frame_iou([0, 0], [0, 0]) == 1.0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        frame_prf([1, 0], [1, 0, 0])
    with pytest.raises(ValueError):
        compute_eer([0.1, 0.2], [1, 0, 0])


# ---------------------------------------------------------------------------
# EER
# ---------------------------------------------------------------------------

def test_eer_perfect_separation_is_zero():
    # every manipulated frame scores higher than every genuine frame
    eer, _ = compute_eer([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert eer == pytest.approx(0.0)


def test_eer_fully_inverted_is_one():
    # the model is systematically wrong: EER = 1
    eer, _ = compute_eer([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])
    assert eer == pytest.approx(1.0)


def test_eer_constant_scores_is_one_half():
    # A detector that outputs the same score everywhere carries no information.
    # Its miss/false-alarm curves only reach (0, 1) and (1, 0), so the EER is 0.5.
    eer, _ = compute_eer([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0])
    assert eer == pytest.approx(0.5)


def test_eer_known_quarter():
    # manipulated scores: 0.2 0.6 0.7 0.8     genuine scores: 0.1 0.3 0.4 0.55
    # at threshold 0.55:
    #   miss        = #{manipulated < 0.55} / 4 = 1/4 = 0.25
    #   false alarm = #{genuine >= 0.55}    / 4 = 1/4 = 0.25
    # the two rates are equal, so EER = 0.25 at threshold 0.55
    scores = [0.2, 0.6, 0.7, 0.8, 0.1, 0.3, 0.4, 0.55]
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    eer, threshold = compute_eer(scores, labels)
    assert eer == pytest.approx(0.25)
    assert threshold == pytest.approx(0.55)


def test_eer_undefined_with_a_single_class():
    eer, threshold = compute_eer([0.1, 0.9], [0, 0])
    assert math.isnan(eer) and math.isnan(threshold)
    eer, threshold = compute_eer([0.1, 0.9], [1, 1])
    assert math.isnan(eer) and math.isnan(threshold)


def test_eer_is_invariant_to_monotone_rescaling():
    # EER only depends on the ranking of the scores, not on their scale.
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=500)
    scores = rng.normal(size=500) + labels  # informative but imperfect
    eer_a, _ = compute_eer(scores, labels)
    eer_b, _ = compute_eer(3.0 * scores + 7.0, labels)
    assert eer_a == pytest.approx(eer_b)


# ---------------------------------------------------------------------------
# segments
# ---------------------------------------------------------------------------

def test_segment_iou_pair():
    # [2,6) and [3,7): intersection [3,6) = 3 frames, union = 4 + 4 - 3 = 5
    assert segment_iou((2, 6), (3, 7)) == pytest.approx(3 / 5)
    assert segment_iou((0, 2), (5, 7)) == 0.0  # disjoint


def test_match_segments_picks_best_overlap():
    true_segments = [(0, 10), (20, 30)]
    pred_segments = [(21, 29), (1, 9)]
    matches = match_segments(true_segments, pred_segments)
    # true 0 must pair with pred 1, and true 1 with pred 0
    pairs = {(i, j) for i, j, _ in matches}
    assert pairs == {(0, 1), (1, 0)}


def test_match_segments_respects_threshold():
    # IoU of [0,10) and [9,19) = 1 / 19, below a 0.5 threshold -> no match
    assert match_segments([(0, 10)], [(9, 19)], iou_threshold=0.5) == []
    assert len(match_segments([(0, 10)], [(9, 19)], iou_threshold=0.0)) == 1


def test_segment_metrics_known_shift():
    # true segment  = frames [2, 6)
    # pred segment  = frames [3, 7)  -> shifted one frame (20 ms) later
    y_true = [0, 0, 1, 1, 1, 1, 0, 0]
    y_pred = [0, 0, 0, 1, 1, 1, 1, 0]
    res = segment_metrics(y_true, y_pred, frame_ms=20.0)
    assert res["n_true"] == 1 and res["n_pred"] == 1 and res["n_matched"] == 1
    assert res["n_missed"] == 0 and res["n_false_alarm"] == 0
    assert res["segment_iou_mean"] == pytest.approx(3 / 5)
    assert res["start_error_ms"] == pytest.approx(20.0)
    assert res["end_error_ms"] == pytest.approx(20.0)
    assert res["boundary_error_ms"] == pytest.approx(20.0)
    # signed bias: the prediction is late on both boundaries
    assert res["start_bias_ms"] == pytest.approx(20.0)
    assert res["end_bias_ms"] == pytest.approx(20.0)


def test_segment_metrics_signed_bias_detects_direction():
    # pred segment starts one frame early and ends one frame early
    y_true = [0, 0, 1, 1, 0]
    y_pred = [0, 1, 1, 0, 0]
    res = segment_metrics(y_true, y_pred, frame_ms=20.0)
    assert res["start_bias_ms"] == pytest.approx(-20.0)
    assert res["end_bias_ms"] == pytest.approx(-20.0)
    # the absolute error hides the direction, the bias does not
    assert res["boundary_error_ms"] == pytest.approx(20.0)


def test_segment_metrics_missed_segment():
    res = segment_metrics([0, 1, 1, 0], [0, 0, 0, 0])
    assert res["n_true"] == 1 and res["n_pred"] == 0
    assert res["n_missed"] == 1 and res["n_matched"] == 0
    # boundary error is undefined when nothing matched: it must not be reported as 0
    assert math.isnan(res["boundary_error_ms"])
    assert math.isnan(res["segment_iou_mean"])


def test_segment_metrics_false_alarm_segment():
    res = segment_metrics([0, 0, 0, 0], [0, 1, 1, 0])
    assert res["n_false_alarm"] == 1 and res["n_matched"] == 0


def test_segment_metrics_counts_split_prediction():
    # One true segment predicted as two pieces: one match, one false alarm.
    y_true = [1, 1, 1, 1, 1]
    y_pred = [1, 1, 0, 1, 1]
    res = segment_metrics(y_true, y_pred)
    assert res["n_true"] == 1 and res["n_pred"] == 2
    assert res["n_matched"] == 1 and res["n_false_alarm"] == 1


# ---------------------------------------------------------------------------
# evaluate wrapper
# ---------------------------------------------------------------------------

def test_evaluate_returns_all_keys_and_is_consistent():
    y_true = [0, 0, 1, 1, 1, 0, 0, 0]
    scores = [0.1, 0.2, 0.9, 0.8, 0.7, 0.3, 0.1, 0.05]
    res = evaluate(y_true, scores, threshold=0.5)
    for key in [
        "eer",
        "eer_threshold",
        "frame_precision",
        "frame_recall",
        "frame_f1",
        "frame_iou",
        "segment_iou_mean",
        "boundary_error_ms",
        "start_bias_ms",
        "n_true",
        "n_pred",
        "threshold",
    ]:
        assert key in res, f"missing key {key}"
    # this toy model separates the classes perfectly
    assert res["eer"] == pytest.approx(0.0)
    assert res["frame_f1"] == pytest.approx(1.0)
    assert res["frame_iou"] == pytest.approx(1.0)
    assert res["boundary_error_ms"] == pytest.approx(0.0)


def test_evaluate_threshold_changes_decisions_but_not_eer():
    y_true = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.6, 0.9]
    low = evaluate(y_true, scores, threshold=0.2)
    high = evaluate(y_true, scores, threshold=0.5)
    # EER is threshold-free, so it is identical
    assert low["eer"] == pytest.approx(high["eer"])
    # but the hard decisions differ: at 0.2 the frame scoring 0.4 becomes a false alarm
    assert low["frame_fp"] == 1
    assert high["frame_fp"] == 0
