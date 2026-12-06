"""Detection metrics with per-slice breakdowns (numpy only).

Slices (subsets of ground-truth objects) let us ask "how well do we find small or
occluded objects?" without retraining anything:

* ``all``        every ground-truth object
* ``small``      sqrt(box area) below ``small_px`` pixels when the image is scaled to 640 px
* ``occluded``   VOC ``occluded`` flag set, OR another GT box covers >= ``overlap_thr`` of it
* ``truncated``  VOC ``truncated`` flag set (cut by the image border)

AP follows the COCO convention (101 recall points, precision is 0 beyond the final recall)
at a single IoU threshold (default 0.5), i.e. mAP@0.5. Predictions that match a GT object
*outside* the current slice are ignored (neither TP nor FP), exactly like COCO's ignore
regions, so slice scores are not polluted by objects the slice does not contain.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SLICES = ("all", "small", "occluded", "truncated")


# ----------------------------------------------------------------------------- geometry
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N,4) and (M,4) xyxy boxes -> (N,M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def overlap_fraction(boxes: np.ndarray) -> np.ndarray:
    """For each box, the largest fraction of its area covered by any *other* box."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    n = len(boxes)
    if n < 2:
        return np.zeros(n)
    ix1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    iy1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    ix2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
    iy2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-9)
    frac = inter / area[:, None]
    np.fill_diagonal(frac, 0.0)
    return frac.max(axis=1)


# ----------------------------------------------------------------------------- ground truth
@dataclass
class ImageGT:
    boxes: np.ndarray                      # (M, 4) xyxy, pixels of the saved image
    cls: np.ndarray                        # (M,) int
    flags: dict[str, np.ndarray] = field(default_factory=dict)  # slice name -> (M,) bool

    def in_slice(self, name: str) -> np.ndarray:
        if name == "all":
            return np.ones(len(self.cls), dtype=bool)
        return self.flags.get(name, np.zeros(len(self.cls), dtype=bool))


def compute_object_flags(
    boxes: np.ndarray,
    truncated: np.ndarray,
    occluded_flag: np.ndarray,
    img_w: int,
    img_h: int,
    small_px: float = 32.0,
    overlap_thr: float = 0.3,
    ref_size: float = 640.0,
) -> dict[str, np.ndarray]:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scale = ref_size / float(max(img_w, img_h))
    side = np.sqrt(np.clip((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 0, None)) * scale
    return {
        "small": side < small_px,
        "occluded": np.asarray(occluded_flag, dtype=bool) | (overlap_fraction(boxes) >= overlap_thr),
        "truncated": np.asarray(truncated, dtype=bool),
    }


# ----------------------------------------------------------------------------- matching
def match_image(
    pred_boxes: np.ndarray,
    pred_conf: np.ndarray,
    pred_cls: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    iou_thr: float = 0.5,
) -> np.ndarray:
    """Greedy COCO-style matching. Returns, for every prediction, the matched GT index or -1."""
    n, m = len(pred_conf), len(gt_cls)
    matched = np.full(n, -1, dtype=np.int64)
    if n == 0 or m == 0:
        return matched
    ious = box_iou(pred_boxes, gt_boxes)
    used = np.zeros(m, dtype=bool)
    for p in np.argsort(-np.asarray(pred_conf), kind="stable"):
        cand = np.where((gt_cls == pred_cls[p]) & ~used)[0]
        if cand.size == 0:
            continue
        j = cand[np.argmax(ious[p, cand])]
        if ious[p, j] >= iou_thr:
            matched[p] = j
            used[j] = True
    return matched


def compute_ap(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> float:
    """COCO-style 101-point AP for one class. ``tp`` is 1/0 per (non-ignored) prediction."""
    if n_gt == 0:
        return float("nan")
    if len(conf) == 0:
        return 0.0
    order = np.argsort(-conf, kind="stable")
    tp = np.asarray(tp, dtype=np.float64)[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1.0 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]  # monotone envelope
    grid = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(recall, grid, side="left")
    q = np.zeros_like(grid)
    ok = idx < len(precision)
    q[ok] = precision[idx[ok]]
    return float(q.mean())


# ----------------------------------------------------------------------------- evaluator
class Evaluator:
    """Accumulate per-image predictions, then score any slice."""

    def __init__(self, num_classes: int, slices: tuple[str, ...] = SLICES, iou_thr: float = 0.5):
        self.nc, self.slices, self.iou_thr = num_classes, tuple(slices), iou_thr
        # per slice -> per class -> lists
        self._conf = {s: [[] for _ in range(num_classes)] for s in self.slices}
        self._tp = {s: [[] for _ in range(num_classes)] for s in self.slices}
        self._n_gt = {s: np.zeros(num_classes, dtype=np.int64) for s in self.slices}

    def add_image(self, preds: np.ndarray, gt: ImageGT) -> None:
        """``preds``: (N, 6) rows of [x1, y1, x2, y2, conf, cls]."""
        preds = np.asarray(preds, dtype=np.float64).reshape(-1, 6)
        matched = match_image(preds[:, :4], preds[:, 4], preds[:, 5].astype(int), gt.boxes, gt.cls, self.iou_thr)
        for s in self.slices:
            in_s = gt.in_slice(s)
            for c in range(self.nc):
                self._n_gt[s][c] += int(np.sum(in_s & (gt.cls == c)))
            hit = matched >= 0
            ignore = np.zeros(len(preds), dtype=bool)
            tp = np.zeros(len(preds), dtype=bool)
            if hit.any():
                ignore[hit] = ~in_s[matched[hit]]
                tp[hit] = in_s[matched[hit]]
            keep = ~ignore
            for c in range(self.nc):
                sel = keep & (preds[:, 5].astype(int) == c)
                if sel.any():
                    self._conf[s][c].append(preds[sel, 4])
                    self._tp[s][c].append(tp[sel].astype(np.float64))

    def _arrays(self, s: str, c: int) -> tuple[np.ndarray, np.ndarray]:
        conf = np.concatenate(self._conf[s][c]) if self._conf[s][c] else np.zeros(0)
        tp = np.concatenate(self._tp[s][c]) if self._tp[s][c] else np.zeros(0)
        return conf, tp

    def map50(self, s: str = "all") -> float:
        aps = [compute_ap(*self._ap_args(s, c)) for c in range(self.nc)]
        aps = [a for a in aps if not np.isnan(a)]
        return float(np.mean(aps)) if aps else float("nan")

    def _ap_args(self, s: str, c: int):
        conf, tp = self._arrays(s, c)
        return tp, conf, int(self._n_gt[s][c])

    def recall_at(self, s: str = "all", conf_thr: float = 0.25) -> float:
        """Fraction of slice GT objects found by predictions with conf >= conf_thr."""
        total = int(self._n_gt[s].sum())
        if total == 0:
            return float("nan")
        found = 0
        for c in range(self.nc):
            conf, tp = self._arrays(s, c)
            found += int(tp[conf >= conf_thr].sum())
        return found / total

    def n_gt(self, s: str = "all") -> int:
        return int(self._n_gt[s].sum())


def hard_matches(preds: np.ndarray, gt: ImageGT, slice_name: str, conf_thr: float = 0.25, iou_thr: float = 0.5) -> int:
    """How many GT objects of a slice are found in one image (used to pick qualitative examples)."""
    preds = np.asarray(preds, dtype=np.float64).reshape(-1, 6)
    preds = preds[preds[:, 4] >= conf_thr]
    matched = match_image(preds[:, :4], preds[:, 4], preds[:, 5].astype(int), gt.boxes, gt.cls, iou_thr)
    in_s = gt.in_slice(slice_name)
    hit = matched[matched >= 0]
    return int(in_s[hit].sum()) if hit.size else 0
