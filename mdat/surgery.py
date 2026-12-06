"""Turn an Ultralytics YOLOv5u detection model into a baseline / ablation / MDAT variant.

Instead of editing a model YAML (the YAML parser cannot know about custom layers), the
modules are swapped in *after* the standard model is built. Layer indices below are those of
the Ultralytics YOLOv5u graph (0 stem, 1 conv, 2 C3, 3 conv, 4 C3, 5 conv, 6 C3, 7 conv, 8 C3,
9 SPPF | neck: 10 conv, 14 conv, 18 conv, 21 conv, 13/17/20/23 C3).

layout="paper" (default) follows Fig. 3 of Biswas et al. (Sci Rep 16, 12624, 2026):

    stem Conv (0)                     unchanged
    ODConv++  layer 1                 the first down-sampling 3x3 conv of the backbone ("OD_Conv")
    DWConv_O  layers 3 and 5          the next two backbone down-sampling convs
              layers 10, 14, 18, 21   every conv in the neck ("all traditional conv layers")
    Conv (7)                          unchanged (the figure keeps a plain Conv before the last C3)
    C3TR      layer 8 (backbone's last C3) and layer 23 (neck's last C3)

layout="legacy" is my first interpretation (ODConv++ inside bottlenecks, DWConv_O on every
3x3 conv after the stem); kept so earlier results stay reproducible.

Details the paper leaves open (kernel count, heads, controller width) are ASSUMPTIONS.
"""
from __future__ import annotations

from .variants import Variant


def _inherit(new, old):
    """Copy the bookkeeping attributes Ultralytics' forward pass expects on each layer."""
    new.i, new.f = old.i, old.f
    new.type = f"{type(new).__module__}.{type(new).__name__}"
    new.np = sum(p.numel() for p in new.parameters())
    return new


def _count(model) -> int:
    return sum(p.numel() for p in model.parameters())


def apply_variant(
    model,
    variant: Variant,
    *,
    od_kernels: int = 4,
    od_plus: bool = True,
    od_last_only: bool = True,
    layout: str = "paper",
    dw_attention: str = "eca",
    tr_heads: int = 4,
    tr_stable: bool = False,
    od_layers: list[int] | None = None,
    tr_layers: list[int] | None = None,
    dw_layers: list[int] | None = None,
) -> dict:
    """Modify ``model`` (an Ultralytics DetectionModel) in place; return a small report."""
    from .modules import C3TR, DWConv_O, ODConvBlock

    seq = model.model
    names = [type(m).__name__ for m in seq]
    if "C3" not in names:
        raise RuntimeError(
            "No C3 blocks found - this surgery targets YOLOv5u-style models "
            "(use yolov5su.yaml / yolov5nu.yaml, not YOLOv8/YOLO11)."
        )
    sppf = names.index("SPPF") if "SPPF" in names else len(seq) // 2
    c3 = [i for i, n in enumerate(names) if n == "C3"]
    backbone_c3 = [i for i in c3 if i < sppf]
    neck_c3 = [i for i in c3 if i > sppf]

    tr_layers = [backbone_c3[-1], neck_c3[-1]] if tr_layers is None else tr_layers
    convs = [i for i, n in enumerate(names) if n == "Conv"]
    backbone_convs = [i for i in convs if i < sppf]          # 0 stem, 1, 3, 5, 7
    neck_convs = [i for i in convs if i > sppf]              # 10, 14, 18, 21
    if layout == "paper":
        if len(backbone_convs) != 5 or len(neck_convs) != 4:
            raise RuntimeError(f"unexpected YOLOv5u graph: backbone convs {backbone_convs}, neck convs {neck_convs}")
        od_conv_layers = [backbone_convs[1]] if od_layers is None else od_layers
        od_layers = []
        dw_layers = backbone_convs[2:4] + neck_convs if dw_layers is None else dw_layers
    elif layout == "legacy":
        od_conv_layers = []
        od_layers = backbone_c3[1:-1] if od_layers is None else od_layers
        if dw_layers is None:
            dw_layers = [i for i, m in enumerate(seq) if names[i] == "Conv" and i >= 1 and tuple(m.conv.kernel_size) == (3, 3)]
    else:
        raise ValueError(f"unknown layout {layout!r}; use 'paper' or 'legacy'")

    before = _count(model)
    report = {"variant": variant.key, "c3tr": [], "odconv": [], "dwconv": [], "params_before": before}

    if variant.tr:
        for i in tr_layers:
            old = seq[i]
            if type(old).__name__ != "C3":
                continue
            c1, c2 = old.cv1.conv.in_channels, old.cv3.conv.out_channels
            e = old.cv1.conv.out_channels / c2
            seq[i] = _inherit(C3TR(c1, c2, n=len(old.m), e=e, heads=tr_heads, stable=tr_stable), old)
            report["c3tr"].append(i)

    if variant.od:
        for i in od_conv_layers:
            old = seq[i]
            if type(old).__name__ != "Conv":
                continue
            cv = old.conv
            blk = ODConvBlock(cv.in_channels, cv.out_channels, k=cv.kernel_size[0], s=cv.stride[0],
                              kernel_num=od_kernels, plus=od_plus)
            seq[i] = _inherit(blk, old)
            report["odconv"].append(i)
        for i in od_layers:
            blk = seq[i]
            if type(blk).__name__ != "C3":      # already swapped to C3TR (or not a C3)
                continue
            bottlenecks = list(blk.m)
            for b in (bottlenecks[-1:] if od_last_only else bottlenecks):
                conv = b.cv2.conv
                b.cv2 = ODConvBlock(conv.in_channels, conv.out_channels, k=conv.kernel_size[0], s=conv.stride[0],
                                    g=conv.groups, kernel_num=od_kernels, plus=od_plus)
            report["odconv"].append(i)

    if variant.dw:
        for i in dw_layers:
            old = seq[i]
            if type(old).__name__ != "Conv":
                continue
            cv = old.conv
            seq[i] = _inherit(DWConv_O(cv.in_channels, cv.out_channels, k=cv.kernel_size[0], s=cv.stride[0],
                                       attention=dw_attention), old)
            report["dwconv"].append(i)

    report["params_after"] = _count(model)
    return report


def make_trainer(variant: Variant, **surgery_kwargs):
    """Return a DetectionTrainer subclass that builds the model, applies the variant, then
    transfers every pretrained weight whose name and shape still match."""
    from ultralytics.models.yolo.detect import DetectionTrainer

    class MDATTrainer(DetectionTrainer):
        _variant = variant
        _kwargs = {k: v for k, v in surgery_kwargs.items() if k != "inner_iou"}
        _inner_iou = surgery_kwargs.get("inner_iou")

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=None, verbose=verbose)
            if self._inner_iou:
                from .loss import enable_inner_iou
                enable_inner_iou(float(self._inner_iou))
                print(f"[mdat] Inner-IoU box loss enabled (ratio {self._inner_iou})")
            report = apply_variant(model, self._variant, **self._kwargs)
            print(f"[mdat] {self._variant.label}: {report}")
            if weights is not None:
                model.load(weights)  # partial transfer: unchanged layers keep pretrained weights
            return model

    return MDATTrainer
