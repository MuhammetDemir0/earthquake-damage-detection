import numpy as np
import pytest

from quakecd.paths import RUNS
from quakecd.predict import load_run, predict

RUN = RUNS / "deep" / "seed0"


@pytest.mark.skipif(not (RUN / "best.pth").exists(), reason="needs a trained run")
def test_predict_any_size_returns_probabilities_of_input_shape():
    rng = np.random.default_rng(0)
    pre = (rng.random((200, 700, 3)) * 255).astype(np.uint8)   # narrower than a window on one axis
    run = load_run(RUN, device="cpu")
    prob = predict(run, pre, pre.copy(), tta=False)
    assert prob.shape == (200, 700) and prob.dtype == np.float32
    assert 0 <= prob.min() and prob.max() <= 1
    assert run.binarise(prob).shape == prob.shape
