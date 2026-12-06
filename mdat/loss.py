"""Optional Inner-IoU box loss (the paper's "Inner-EIoU with centre distance", approximated).

The paper (Eq. 9-10) adds a centre-distance penalty and an aspect-ratio penalty to an Inner-IoU
term but gives neither the inner-box ratio nor the weights alpha/beta. Ultralytics' default box
loss is CIoU, which already has a centre-distance and an aspect-ratio penalty. This switch keeps
those penalties and replaces only the IoU term by the Inner-IoU computed on boxes shrunk (ratio < 1)
or enlarged (ratio > 1) around their centres:  L = 1 - IoU_inner + rho^2/c^2 + alpha*v.
"""
from __future__ import annotations


def enable_inner_iou(ratio: float = 0.75) -> None:
    import torch
    from ultralytics.utils import loss as L

    orig = getattr(L, "_mdat_orig_bbox_iou", None) or L.bbox_iou
    L._mdat_orig_bbox_iou = orig

    def scaled(b, xywh):
        if xywh:
            x, y, w, h = b.chunk(4, -1)
            return torch.cat((x, y, w * ratio, h * ratio), -1)
        x1, y1, x2, y2 = b.chunk(4, -1)
        cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2 * ratio, (y2 - y1) / 2 * ratio
        return torch.cat((cx - hw, cy - hh, cx + hw, cy + hh), -1)

    def inner_bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7):
        full = orig(box1, box2, xywh=xywh, GIoU=GIoU, DIoU=DIoU, CIoU=CIoU, eps=eps)
        if not CIoU:
            return full
        plain = orig(box1, box2, xywh=xywh, eps=eps)
        inner = orig(scaled(box1, xywh), scaled(box2, xywh), xywh=xywh, eps=eps)
        return full - plain + inner

    L.bbox_iou = inner_bbox_iou
