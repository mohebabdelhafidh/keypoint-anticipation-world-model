import torch
from kawm.models.anticipation import AnticipationModel


def test_shapes_and_causality():
    torch.manual_seed(0)
    for arch in ("gru", "transformer"):
        m = AnticipationModel(arch=arch, d=64, layers=2, heads=4, dropout=0.0).eval()
        torch.nn.init.normal_(m.head[-1].weight, std=0.1)  # head starts at zero; randomize for the test
        feats, p = torch.randn(3, 17, 384), torch.randn(3, 6, 8, 2)
        out = m(feats, p)
        assert out.shape == p.shape
        p2 = p.clone()
        p2[:, 4:] += 1.0  # change the future...
        out2 = m(feats, p2)
        assert torch.allclose(out[:, :4], out2[:, :4], atol=1e-5), arch  # ...earlier outputs must not change
