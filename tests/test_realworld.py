import numpy as np

from quakecd.predict import WIN, blend_weight, phase_shift, shift_image, windows


def test_windows_cover_whole_scene():
    h, w = 1300, 900
    cover = np.zeros((h, w), bool)
    for y, x in windows(h, w):
        assert y + WIN <= h and x + WIN <= w
        cover[y:y + WIN, x:x + WIN] = True
    assert cover.all()


def test_blend_weight_positive_and_peaks_in_centre():
    wt = blend_weight()
    assert wt.min() > 0 and wt[WIN // 2, WIN // 2] == wt.max()


def test_phase_shift_recovers_and_shift_image_undoes_it():
    rng = np.random.default_rng(0)
    a = (rng.random((WIN, WIN, 3)) * 255).astype(np.uint8)
    a = np.ascontiguousarray(np.repeat(np.repeat(a[::4, ::4], 4, 0), 4, 1))   # blocky texture
    b = shift_image(a, -3.0, 2.0)                                           # b is a moved by (+3, -2)
    dx, dy, resp = phase_shift(a, b)
    assert resp > 0.08 and abs(dx - 3) < 0.5 and abs(dy + 2) < 0.5
