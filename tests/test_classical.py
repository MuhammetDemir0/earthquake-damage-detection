import numpy as np

from quakecd.dip.classical import otsu_change_map, postprocess, remove_small
from quakecd.dip.features import CHANNELS
from quakecd.models import rf_superpixel as rf


def test_remove_small_keeps_only_large_components():
    m = np.zeros((64, 64), np.uint8)
    m[2:4, 2:4] = 1          # 4 px
    m[20:40, 20:40] = 1      # 400 px
    out = remove_small(m, 64)
    assert out[2:4, 2:4].sum() == 0 and out[20:40, 20:40].all()


def test_postprocess_fills_holes_and_drops_specks():
    m = np.zeros((100, 100), np.uint8)
    m[30:70, 30:70] = 1
    m[48:51, 48:51] = 0      # hole
    m[5, 5] = 1              # speck
    out = postprocess(m, open_r=1, close_r=3, min_area=20)
    assert out[49, 49] == 1 and out[5, 5] == 0


def test_otsu_map_detects_strong_change_block():
    feat = np.zeros((len(CHANNELS), 128, 128), np.float32)
    rng = np.random.default_rng(0)
    for c in ("cva_lab", "ssim_dissim", "lbp_chi2"):
        feat[CHANNELS.index(c)] = rng.random((128, 128)) * 0.05
        feat[CHANNELS.index(c), 40:90, 40:90] += 1.0
    pred = otsu_change_map(feat, use_shadow=True, open_r=1, close_r=2, min_area=16)
    assert pred[50:80, 50:80].mean() > 0.95 and pred[:30, :30].mean() < 0.05


def test_superpixel_table_and_labels():
    seg = np.zeros((32, 32), np.int32)
    seg[:, 16:] = 1
    feat = np.zeros((len(CHANNELS), 32, 32), np.float32)
    feat[0, :, 16:] = 2.0
    color = np.zeros((2, 6), np.float32)
    x = rf.superpixel_table(feat, seg, color)
    assert x.shape == (2, len(rf.feature_names()))
    assert x[1, 0] == 2.0 and x[0, 0] == 0.0          # absdiff_mean per superpixel
    mask = np.zeros((32, 32), np.uint8)
    mask[:20, 16:] = 1                                # 62.5 % of segment 1
    assert rf.superpixel_labels(mask, seg).tolist() == [0, 1]
    assert rf.paint(np.array([0.1, 0.9]), seg)[0, 31] == 0.9
