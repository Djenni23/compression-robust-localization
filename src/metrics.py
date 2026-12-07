"""Frame-level and segment-level metrics for localization of edited speech.

Conventions used everywhere in this project
-------------------------------------------
* Time is discretised in frames of ``FRAME_MS`` milliseconds (20 ms, which is the
  label resolution of PartialEdit and PartialSpoof).
* The **positive class is "manipulated"** (edited / spoofed).
  ``labels[i] == 1``  -> frame i is manipulated.
  ``labels[i] == 0``  -> frame i is genuine (bona fide).
* A **score** is a real number where *higher means more likely manipulated*.
  A model that outputs a probability of being manipulated satisfies this.
* A **segment** is a maximal run of consecutive manipulated frames, written as a
  half-open interval ``[start, end)`` in frame indices.

Metrics implemented
-------------------
``compute_eer``        Equal Error Rate over frames, plus the threshold where it occurs.
``frame_prf``          Precision / recall / F1 for the manipulated class.
``frame_iou``          Intersection over union computed over all manipulated frames.
``segment_metrics``    Greedy matching of predicted to true segments, then mean matched
                       IoU, boundary errors in ms, and detection counts.
``evaluate``           Convenience wrapper returning every metric in one flat dict.

Everything is plain numpy so the metrics can be unit tested without a GPU and
without scikit-learn, and so each line can be explained.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

FRAME_MS = 20.0
"""Duration of one label frame in milliseconds."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _as_label_array(labels: Sequence[int] | np.ndarray) -> np.ndarray:
    """Return labels as a 1-D int array containing only 0 and 1."""
    arr = np.asarray(labels).ravel()
    if arr.size == 0:
        return arr.astype(np.int64)
    arr = arr.astype(np.int64)
    bad = np.setdiff1d(np.unique(arr), np.array([0, 1]))
    if bad.size:
        raise ValueError(f"labels must contain only 0 and 1, found {bad.tolist()}")
    return arr


def _as_score_array(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64).ravel()
    if arr.size and not np.all(np.isfinite(arr)):
        raise ValueError("scores contain NaN or inf")
    return arr


# ---------------------------------------------------------------------------
# frame-level detection metrics
# ---------------------------------------------------------------------------

def compute_eer(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
) -> Tuple[float, float]:
    """Equal Error Rate over frames.

    We sweep every *distinct* score value as a candidate threshold ``t`` and use the
    decision rule ``predict manipulated if score >= t``. For each threshold:

    * miss rate      = fraction of manipulated frames with ``score <  t``
    * false alarm    = fraction of genuine frames     with ``score >= t``

    The miss rate increases with ``t`` and the false alarm rate decreases with ``t``,
    so the two curves cross exactly once. The EER is the value at the crossing; we
    return the average of the two rates at the closest sampled threshold.

    Sweeping distinct values (rather than every sample) matters in practice: frame
    scores often contain many exact ties, and sweeping per-sample would place several
    thresholds inside one tie group and report an operating point the model cannot
    actually reach.

    Returns
    -------
    (eer, threshold)
        ``eer`` in [0, 1]. Both are ``nan`` if one of the two classes is absent,
        because an EER is undefined in that case.
    """
    scores = _as_score_array(scores)
    labels = _as_label_array(labels)
    if scores.shape != labels.shape:
        raise ValueError(f"scores {scores.shape} and labels {labels.shape} must match")

    pos = np.sort(scores[labels == 1])
    neg = np.sort(scores[labels == 0])
    if pos.size == 0 or neg.size == 0:
        return float("nan"), float("nan")

    # Candidate thresholds: every distinct score, plus +inf to close the curve
    # (at t = +inf nothing is predicted manipulated: miss = 1, false alarm = 0).
    thresholds = np.unique(scores)
    thresholds = np.append(thresholds, np.inf)

    # searchsorted(..., side="left") counts how many values are strictly < t.
    miss = np.searchsorted(pos, thresholds, side="left") / pos.size
    false_alarm = (neg.size - np.searchsorted(neg, thresholds, side="left")) / neg.size

    idx = int(np.argmin(np.abs(miss - false_alarm)))
    eer = float((miss[idx] + false_alarm[idx]) / 2.0)
    return eer, float(thresholds[idx])


def frame_prf(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
) -> Dict[str, float]:
    """Precision, recall and F1 for the manipulated class, counted per frame.

    Degenerate cases are reported as 0.0 rather than ``nan`` so that averaging over
    files stays defined, except when the file contains no manipulated frame *and* the
    model predicted none, which is a correct answer and returns F1 = 1.0.
    """
    y_true = _as_label_array(y_true)
    y_pred = _as_label_array(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true {y_true.shape} and y_pred {y_pred.shape} must match")

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    if tp == 0 and fp == 0 and fn == 0:
        # No manipulated frame to find and none predicted: perfect on this file.
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def frame_iou(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
) -> float:
    """Intersection over union of the manipulated frames of a file.

    This is the segment-agnostic version of IoU: it ignores how the manipulated frames
    are grouped into segments. Returns 1.0 when both sides are empty (nothing to find,
    nothing predicted) and 0.0 when exactly one side is empty.
    """
    y_true = _as_label_array(y_true)
    y_pred = _as_label_array(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true {y_true.shape} and y_pred {y_pred.shape} must match")

    inter = int(np.sum((y_true == 1) & (y_pred == 1)))
    union = int(np.sum((y_true == 1) | (y_pred == 1)))
    if union == 0:
        return 1.0
    return float(inter / union)


# ---------------------------------------------------------------------------
# segments
# ---------------------------------------------------------------------------

def labels_to_segments(labels: Sequence[int] | np.ndarray) -> List[Tuple[int, int]]:
    """Convert a 0/1 frame label vector into maximal runs of 1s.

    Returns a list of half-open intervals ``[start, end)`` in frame indices.

    Example
    -------
    >>> labels_to_segments([0, 1, 1, 0, 1])
    [(1, 3), (4, 5)]
    """
    labels = _as_label_array(labels)
    if labels.size == 0:
        return []
    # Pad with a 0 on both sides so that every run has a rising and a falling edge.
    padded = np.concatenate(([0], labels, [0]))
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def segment_iou(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """IoU of two half-open frame intervals."""
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    if union <= 0:
        return 0.0
    return inter / union


def match_segments(
    true_segments: Sequence[Tuple[int, int]],
    pred_segments: Sequence[Tuple[int, int]],
    iou_threshold: float = 0.0,
) -> List[Tuple[int, int, float]]:
    """Greedily match predicted segments to true segments by decreasing IoU.

    Each true segment is matched to at most one predicted segment and vice versa.
    We repeatedly take the remaining pair with the highest IoU, which is the standard
    greedy assignment used in detection benchmarks. It is not guaranteed to be the
    globally optimal assignment, but it is deterministic, easy to explain, and
    differences only appear in heavily overlapping cases that do not occur here
    (true segments are disjoint by construction, and so are predicted ones).

    Parameters
    ----------
    iou_threshold
        Pairs with IoU <= this value are never matched. ``0.0`` means "any overlap
        counts"; ``0.5`` is the usual stricter choice.

    Returns
    -------
    list of ``(true_index, pred_index, iou)`` sorted by decreasing IoU.
    """
    if not true_segments or not pred_segments:
        return []

    iou = np.zeros((len(true_segments), len(pred_segments)), dtype=np.float64)
    for i, t in enumerate(true_segments):
        for j, p in enumerate(pred_segments):
            iou[i, j] = segment_iou(t, p)

    matches: List[Tuple[int, int, float]] = []
    used_true: set[int] = set()
    used_pred: set[int] = set()
    # Sort all pairs once by decreasing IoU, then take greedily.
    order = np.argsort(iou.ravel())[::-1]
    for flat in order:
        i, j = divmod(int(flat), iou.shape[1])
        value = float(iou[i, j])
        if value <= iou_threshold:
            break
        if i in used_true or j in used_pred:
            continue
        matches.append((i, j, value))
        used_true.add(i)
        used_pred.add(j)
    return matches


def segment_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    frame_ms: float = FRAME_MS,
    iou_threshold: float = 0.0,
) -> Dict[str, float]:
    """Segment-level IoU, boundary errors in ms, and detection counts for one file.

    Boundary errors are only defined for *matched* pairs. We also return how many true
    segments were never matched (``n_missed``) and how many predicted segments matched
    nothing (``n_false_alarm``). Reporting those counts next to the boundary error is
    not optional: a model that predicts almost nothing would otherwise show an
    excellent boundary error computed on one lucky segment.

    Returned keys
    -------------
    n_true, n_pred, n_matched, n_missed, n_false_alarm
    segment_iou_mean
        Mean IoU over matched pairs. ``nan`` if nothing matched.
    start_error_ms, end_error_ms, boundary_error_ms
        Mean absolute error on segment starts, on segment ends, and on both pooled.
        ``nan`` if nothing matched.
    start_bias_ms, end_bias_ms
        Mean *signed* error (predicted minus true). Positive means the prediction is
        late. These tell us whether a codec shifts the predictions systematically,
        which a mean absolute error would hide.
    """
    true_segments = labels_to_segments(y_true)
    pred_segments = labels_to_segments(y_pred)
    matches = match_segments(true_segments, pred_segments, iou_threshold=iou_threshold)

    out: Dict[str, float] = {
        "n_true": len(true_segments),
        "n_pred": len(pred_segments),
        "n_matched": len(matches),
        "n_missed": len(true_segments) - len(matches),
        "n_false_alarm": len(pred_segments) - len(matches),
    }

    if not matches:
        out.update(
            segment_iou_mean=float("nan"),
            start_error_ms=float("nan"),
            end_error_ms=float("nan"),
            boundary_error_ms=float("nan"),
            start_bias_ms=float("nan"),
            end_bias_ms=float("nan"),
        )
        return out

    ious = [m[2] for m in matches]
    start_err = [
        (pred_segments[j][0] - true_segments[i][0]) * frame_ms for i, j, _ in matches
    ]
    end_err = [
        (pred_segments[j][1] - true_segments[i][1]) * frame_ms for i, j, _ in matches
    ]

    out.update(
        segment_iou_mean=float(np.mean(ious)),
        start_error_ms=float(np.mean(np.abs(start_err))),
        end_error_ms=float(np.mean(np.abs(end_err))),
        boundary_error_ms=float(np.mean(np.abs(start_err + end_err))),
        start_bias_ms=float(np.mean(start_err)),
        end_bias_ms=float(np.mean(end_err)),
    )
    return out


# ---------------------------------------------------------------------------
# one-call wrapper
# ---------------------------------------------------------------------------

def evaluate(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
    frame_ms: float = FRAME_MS,
    iou_threshold: float = 0.0,
) -> Dict[str, float]:
    """Compute every metric for one file, given true labels and frame scores.

    ``threshold`` turns scores into hard decisions (``score >= threshold`` means
    manipulated). It must be chosen on the development set and then kept fixed for all
    test conditions; choosing it per condition would make the compression comparison
    meaningless.
    """
    y_true = _as_label_array(y_true)
    scores = _as_score_array(scores)
    y_pred = (scores >= threshold).astype(np.int64)

    eer, eer_threshold = compute_eer(scores, y_true)
    out: Dict[str, float] = {"eer": eer, "eer_threshold": eer_threshold}
    out.update({f"frame_{k}": v for k, v in frame_prf(y_true, y_pred).items()})
    out["frame_iou"] = frame_iou(y_true, y_pred)
    out.update(segment_metrics(y_true, y_pred, frame_ms, iou_threshold))
    out["threshold"] = float(threshold)
    return out
