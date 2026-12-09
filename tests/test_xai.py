import numpy as np
import torch

from quakecd.dip.features import CHANNELS
from quakecd.eval.xai import _rho, gradcam
from quakecd.models.siamese_unet import SiameseUNet
from quakecd.predict import LoadedRun


def _run(dip: bool) -> LoadedRun:
    torch.manual_seed(0)
    net = SiameseUNet("resnet18", weights=None, dip_channels=len(CHANNELS) if dip else 0).eval()
    return LoadedRun(net, {"postprocess": {}}, 0.5, "cpu")


def test_gradcam_shapes_range_and_dip_attribution():
    x = torch.randn(1, 3, 64, 64)
    for dip in (False, True):
        d = torch.randn(1, len(CHANNELS), 64, 64) if dip else None
        r = gradcam(_run(dip), x, x + 0.1, d)
        assert r["cam"].shape == (64, 64) and 0 <= r["cam"].min() and r["cam"].max() <= 1 + 1e-6
        assert r["target"].any()                      # falls back to the top 1 % when nothing is predicted
        assert ("dip_attr" in r) == dip
        if dip:
            assert r["dip_attr"].shape == (len(CHANNELS),) and (r["dip_attr"] >= 0).all()


def test_rank_correlation_helper():
    a = np.arange(100, dtype=float).reshape(10, 10)
    assert abs(_rho(a, a ** 3) - 1) < 1e-9 and abs(_rho(a, -a) + 1) < 1e-9
    assert np.isnan(_rho(a, np.ones_like(a)))
