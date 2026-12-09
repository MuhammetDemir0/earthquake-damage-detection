import cv2
import numpy as np
import pytest
from skimage.feature import graycomatrix, graycoprops

from quakecd.dip import align, features, shadow
from quakecd.dip.pipeline import run

RNG = np.random.default_rng(0)


def _scene(h=128, w=128):
    """Textured ground with a bright rectangular 'building'."""
    img = RNG.integers(60, 120, (h, w, 3), dtype=np.uint8)
    img[40:90, 40:90] = (200, 190, 180)
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_histogram_match_shape_and_shift_removal():
    pre = _scene()
    post = np.clip(pre.astype(int) + 40, 0, 255).astype(np.uint8)  # global brightening
    out = align.histogram_match(post, pre)
    assert out.shape == pre.shape and out.dtype == np.uint8
    assert abs(out.mean() - pre.mean()) < 2.0 < abs(post.mean() - pre.mean())


def test_clahe_keeps_shape_and_dtype():
    out = align.clahe_lab(_scene())
    assert out.shape == (128, 128, 3) and out.dtype == np.uint8


def test_phase_correlation_recovers_translation():
    pre = _scene(256, 256)
    m = np.float32([[1, 0, 5], [0, 1, -3]])
    post = cv2.warpAffine(pre, m, (256, 256), borderMode=cv2.BORDER_REFLECT)
    dx, dy, _ = align.phase_correlation_shift(pre, post)
    assert dx == pytest.approx(5, abs=0.5) and dy == pytest.approx(-3, abs=0.5)


def test_identical_pair_has_no_change():
    img = _scene()
    f = features.change_features(img, img)
    assert f.shape == (len(features.CHANNELS), 128, 128)
    change = [c for c in features.CHANNELS if c != "shadow"]
    for i, name in enumerate(features.CHANNELS):
        if name in change:
            assert np.abs(f[i]).max() < 1e-4, name


def test_collapsed_building_raises_change_inside():
    pre = _scene()
    post = pre.copy()
    post[40:90, 40:90] = RNG.integers(60, 120, (50, 50, 3), dtype=np.uint8)  # roof -> rubble
    f = features.change_features(pre, post)
    for name in ("absdiff", "cva_lab", "ssim_dissim", "lbp_chi2"):
        ch = f[features.CHANNELS.index(name)]
        assert ch[50:80, 50:80].mean() > 3 * ch[:25, :25].mean() + 1e-3, name


def test_dense_glcm_contrast_matches_skimage():
    gray = RNG.integers(0, 256, (64, 64), dtype=np.uint8)
    win, levels = 15, 8
    dense = features.dense_glcm(gray, levels, win)
    y = x = 30
    r = win // 2
    patch = ((gray.astype(int) * levels) // 256).astype(np.uint8)[y - r:y + r + 1, x - r:x + r + 1]
    # our pairs start at each window pixel and may reach one pixel past the window edge,
    # so compare against a GLCM on the window grown by one row/column
    big = ((gray.astype(int) * levels) // 256).astype(np.uint8)[y - r:y + r + 2, x - r:x + r + 2]
    ref = []
    for dy, dx in ((0, 1), (1, 0)):
        d = big[dy:dy + win, dx:dx + win].astype(int) - patch.astype(int)
        ref.append((d ** 2).mean())
    assert dense["contrast"][y, x] == pytest.approx(np.mean(ref), rel=1e-4)
    # sanity: same order of magnitude as skimage's normalised GLCM on the window
    g = graycomatrix(patch, [1], [0, np.pi / 2], levels=levels, symmetric=True, normed=True)
    assert dense["contrast"][y, x] == pytest.approx(graycoprops(g, "contrast").mean(), rel=0.25)


def test_shadow_mask_finds_dark_bluish_region():
    img = np.full((100, 100, 3), 170, np.uint8)
    img[20:60, 20:60] = (30, 35, 60)
    m = shadow.shadow_mask(img)
    assert m[25:55, 25:55].mean() > 0.95 and m[70:, 70:].mean() < 0.05


def test_pipeline_runs_end_to_end():
    a, b, f = run(_scene(), _scene())
    assert a.shape == b.shape == (128, 128, 3)
    assert np.isfinite(f).all()
