import numpy as np
import pytest

from quakecd.eval.metrics import Evaluator, bootstrap_ci, object_detection, scores_from_confusion, tile_labels


def test_scores_known_values():
    s = scores_from_confusion(tp=8, fp=2, fn=2, tn=88)
    assert s["precision"] == pytest.approx(0.8)
    assert s["recall"] == pytest.approx(0.8)
    assert s["f1"] == pytest.approx(0.8)
    assert s["iou"] == pytest.approx(8 / 12)
    assert s["oa"] == pytest.approx(0.96)
    # kappa: pe = (10*10 + 90*90) / 100^2 = 0.82 -> (0.96 - 0.82) / 0.18
    assert s["kappa"] == pytest.approx(0.14 / 0.18)


def test_empty_prediction_is_zero_not_nan():
    s = scores_from_confusion(0, 0, 5, 95)
    assert s["f1"] == 0.0 and s["precision"] == 0.0


def test_tile_labels_threshold():
    m = np.zeros((256, 256), np.uint8)
    m[0:10, 0:10] = 1                      # 100 px in tile (0,0) = 0.6 %
    assert tile_labels(m, 128, 0.0).tolist() == [True, False, False, False]
    assert tile_labels(m, 128, 0.01).tolist() == [False] * 4


def test_object_detection_iou():
    gt = np.zeros((64, 64), np.uint8)
    gt[10:30, 10:30] = 1
    gt[40:60, 40:60] = 1
    pred = np.zeros_like(gt)
    pred[12:30, 10:30] = 1                 # IoU 0.9 with first region, second missed
    assert object_detection(pred, gt) == (1, 2)


def test_evaluator_perfect_prediction():
    rng = np.random.default_rng(0)
    ev = Evaluator()
    for i in range(3):
        gt = (rng.random((256, 256)) > 0.9).astype(np.uint8)
        ev.update(gt, gt, key=str(i))
    r = ev.report()
    assert r["pixel"]["f1"] == 1.0 and r["tile"]["accuracy"] == 1.0 and r["area"]["mae_m2"] == 0.0
    lo, hi = bootstrap_ci(ev.per_image)
    assert lo == hi == 1.0
