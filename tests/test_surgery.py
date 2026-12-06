"""Needs torch + ultralytics (skipped otherwise): builds the real YOLOv5u graph and applies every variant."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from ultralytics.nn.tasks import DetectionModel  # noqa: E402

from mdat.surgery import apply_variant  # noqa: E402
from mdat.variants import PAPER_ABLATION, parse_variant  # noqa: E402


def _model():
    return DetectionModel("yolov5nu.yaml", nc=5, verbose=False)


@pytest.mark.parametrize("name", PAPER_ABLATION)
def test_variant_builds_and_runs(name):
    v = parse_variant(name)
    model = _model()
    rep = apply_variant(model, v)
    assert bool(rep["odconv"]) == v.od and bool(rep["dwconv"]) == v.dw and bool(rep["c3tr"]) == v.tr
    model.train()
    out = model(torch.randn(2, 3, 64, 64))                 # training mode, batch of 2
    assert isinstance(out, (list, tuple, dict))
    model.eval()
    with torch.no_grad():
        model(torch.randn(1, 3, 64, 64))                   # inference mode, batch of 1
    model.to(memory_format=torch.channels_last)            # Ultralytics does this when training


def test_full_variant_follows_fig3_of_the_paper():
    model = _model()
    rep = apply_variant(model, parse_variant("full"))
    assert rep["odconv"] == [1]                             # the first down-sampling conv of the backbone
    assert rep["dwconv"] == [3, 5, 10, 14, 18, 21]          # two backbone convs + every neck conv
    assert rep["c3tr"] == [8, 23]                           # last backbone C3 and last neck C3
    assert type(model.model[7]).__name__ == "Conv"          # the conv before the last C3 stays a plain Conv


def test_stable_c3tr_variant_runs():
    model = _model()
    apply_variant(model, parse_variant("tr"), tr_stable=True)
    model.train()
    model(torch.randn(2, 3, 64, 64))
