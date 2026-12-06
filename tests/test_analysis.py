import numpy as np

from mdat.analysis import (
    Evaluator, ImageGT, compute_ap, compute_object_flags, hard_matches, match_image, overlap_fraction,
)


def _gt(boxes, cls=None, **flags):
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    cls = np.zeros(len(boxes), int) if cls is None else np.asarray(cls)
    return ImageGT(boxes, cls, {k: np.asarray(v, bool) for k, v in flags.items()})


def _pred(rows):
    return np.asarray(rows, float).reshape(-1, 6)


def test_perfect_detector_scores_one():
    gt = _gt([[0, 0, 10, 10], [20, 20, 40, 40]])
    ev = Evaluator(1, ("all",))
    ev.add_image(_pred([[0, 0, 10, 10, 0.9, 0], [20, 20, 40, 40, 0.8, 0]]), gt)
    assert ev.map50("all") == 1.0 and ev.recall_at("all", 0.25) == 1.0


def test_no_predictions_scores_zero():
    ev = Evaluator(1, ("all",))
    ev.add_image(_pred([]), _gt([[0, 0, 10, 10]]))
    assert ev.map50("all") == 0.0 and ev.recall_at("all") == 0.0


def test_slice_ignores_matches_outside_slice():
    # GT A is small, GT B is large. Detector finds only B.
    gt = _gt([[0, 0, 5, 5], [50, 50, 100, 100]], small=[True, False])
    ev = Evaluator(1, ("all", "small"))
    ev.add_image(_pred([[50, 50, 100, 100, 0.9, 0]]), gt)
    assert abs(ev.map50("all") - 0.5) < 0.02          # found half the objects, no false positives
    assert ev.map50("small") == 0.0                   # none of the small ones found
    assert ev.n_gt("small") == 1
    assert ev.recall_at("small") == 0.0


def test_false_positive_hurts_precision():
    gt = _gt([[0, 0, 10, 10]])
    ev = Evaluator(1, ("all",))
    ev.add_image(_pred([[100, 100, 120, 120, 0.95, 0], [0, 0, 10, 10, 0.5, 0]]), gt)
    assert abs(ev.map50("all") - 0.5) < 1e-9          # precision 0.5 at recall 1


def test_wrong_class_does_not_match():
    gt = _gt([[0, 0, 10, 10]], cls=[1])
    ev = Evaluator(2, ("all",))
    ev.add_image(_pred([[0, 0, 10, 10, 0.9, 0]]), gt)
    assert ev.map50("all") == 0.0


def test_duplicate_detection_counts_as_false_positive():
    gt = _gt([[0, 0, 10, 10]])
    m = match_image(np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float), np.array([0.9, 0.8]), np.array([0, 0]),
                    gt.boxes, gt.cls)
    assert list(m) == [0, -1]


def test_compute_ap_handles_empty_cases():
    import math
    assert math.isnan(compute_ap(np.zeros(0), np.zeros(0), 0))
    assert compute_ap(np.zeros(0), np.zeros(0), 3) == 0.0


def test_object_flags_small_overlap_truncated():
    boxes = np.array([[0, 0, 20, 20], [10, 10, 30, 30], [200, 200, 400, 400]], float)
    f = compute_object_flags(boxes, truncated=[0, 0, 1], occluded_flag=[0, 0, 0], img_w=640, img_h=640,
                             small_px=32, overlap_thr=0.2)
    assert list(f["small"]) == [True, True, False]
    assert list(f["occluded"]) == [True, True, False]       # first two overlap 25% of their area
    assert list(f["truncated"]) == [False, False, True]
    assert overlap_fraction(boxes[:1]).tolist() == [0.0]


def test_small_threshold_scales_with_image_size():
    boxes = np.array([[0, 0, 50, 50]], float)                # 50px in a 1280px image -> 25px at 640
    f = compute_object_flags(boxes, [0], [0], img_w=1280, img_h=720, small_px=32)
    assert f["small"].tolist() == [True]


def test_hard_matches_counts_only_slice_objects():
    gt = _gt([[0, 0, 5, 5], [50, 50, 100, 100]], small=[True, False])
    p = _pred([[0, 0, 5, 5, 0.9, 0], [50, 50, 100, 100, 0.9, 0]])
    assert hard_matches(p, gt, "small") == 1
    assert hard_matches(p[:, :], gt, "small", conf_thr=0.95) == 0
