"""PyTorch-dependent tests. Skipped automatically when torch is not installed."""
import pytest

torch = pytest.importorskip("torch")

from mdat.modules import C3TR, DWConv_O, ECA, ODConv2d, ODConvBlock, SE  # noqa: E402


@pytest.mark.parametrize("attention", ["eca", "se", "none"])
@pytest.mark.parametrize("s", [1, 2])
def test_dwconv_o_shapes_and_params(attention, s):
    m = DWConv_O(64, 128, k=3, s=s, attention=attention)
    y = m(torch.randn(2, 64, 32, 32))
    assert y.shape == (2, 128, 32 // s, 32 // s)
    dense = 64 * 128 * 9
    assert sum(p.numel() for p in m.parameters()) < dense / 4   # far fewer parameters than a dense 3x3


def test_channel_attention_preserves_shape():
    x = torch.randn(2, 48, 8, 8)
    assert ECA(48)(x).shape == x.shape and SE(48)(x).shape == x.shape


@pytest.mark.parametrize("plus", [True, False])
@pytest.mark.parametrize("kernel_num", [1, 4])
@pytest.mark.parametrize("b", [1, 3])
def test_odconv_shapes(plus, kernel_num, b):
    m = ODConv2d(32, 48, k=3, s=1, kernel_num=kernel_num, plus=plus)
    assert m(torch.randn(b, 32, 16, 16)).shape == (b, 48, 16, 16)
    m1 = ODConv2d(32, 48, k=1, kernel_num=1, plus=plus)          # fast path: no spatial/kernel attention
    assert m1(torch.randn(b, 32, 8, 8)).shape == (b, 48, 8, 8)


def test_odconv_stride_and_gradients():
    blk = ODConvBlock(16, 32, k=3, s=2, kernel_num=2)
    blk.train()
    x = torch.randn(1, 16, 20, 20, requires_grad=True)          # batch of 1 must work in train mode
    out = blk(x)
    assert out.shape == (1, 32, 10, 10)
    out.mean().backward()
    assert x.grad is not None and blk.od.weight.grad is not None
    assert all(p.grad is not None for p in blk.od.attention.parameters() if p.requires_grad)


def test_odconv_is_input_dependent():
    m = ODConv2d(8, 8, 3, kernel_num=4).eval()
    x = torch.randn(2, 8, 10, 10)
    batched = m(x)
    single = torch.cat([m(x[:1]), m(x[1:])])
    assert torch.allclose(batched, single, atol=1e-5)            # per-sample kernels are consistent


def test_c3tr_shapes():
    m = C3TR(128, 128, n=2, e=0.5, heads=4)
    assert m(torch.randn(2, 128, 10, 10)).shape == (2, 128, 10, 10)
    with pytest.raises(ValueError):
        C3TR(64, 66, e=0.5, heads=4)                             # hidden width 33 not divisible by 4


def test_no_5d_parameters_and_channels_last_ok():
    # Regression: Ultralytics calls model.to(memory_format=torch.channels_last); 5-D parameters make that raise.
    net = torch.nn.Sequential(ODConvBlock(16, 16, kernel_num=4), DWConv_O(16, 16), C3TR(16, 16, e=0.5, heads=4))
    assert all(p.dim() != 5 for p in net.parameters())
    net.to(memory_format=torch.channels_last)
    x = torch.randn(2, 16, 12, 12).contiguous(memory_format=torch.channels_last)
    assert net(x).shape == (2, 16, 12, 12)


def test_c3tr_stable_starts_as_identity_branch_and_trains():
    m = C3TR(32, 32, e=0.5, heads=4, stable=True)
    x = torch.randn(2, 32, 6, 6)
    y = m(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    tr = m.m.tr[0]                                   # zero-init output projections -> residual branches are 0
    assert float(tr.fc2.weight.abs().sum()) == 0.0 and float(tr.ma.out_proj.weight.abs().sum()) == 0.0
    m(x).mean().backward()
    assert tr.fc2.weight.grad is not None and tr.n1.weight.grad is not None
