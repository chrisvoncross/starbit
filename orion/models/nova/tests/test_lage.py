"""Step 2. The coder does not emit the distances, and a far window closes the gate."""

from __future__ import annotations

import numpy as np
import torch

from orion.models.nova.fit.coder import Coder
from orion.models.nova.fit.gate import Gate
from orion.models.nova.fit.loss import Place, contrast


def test_the_short_coder_writes_a_vector_and_freezes():
    features = np.zeros((6, 4, 2), dtype=np.float32)
    features[:, :, 0] = np.linspace(0.0, 1.0, 6)[:, None]
    scale = np.ones(6, dtype=np.float32)
    target = np.ones((6, 2), dtype=np.float32)
    place = Place(length=4, channels=2, steps=3, lr=1e-2, seed=0, kind="short")
    place.fit(features, scale, target)
    assert place.coder.dim == 8
    assert place.coder(torch.from_numpy(features)).shape == (6, 8)
    with torch.no_grad():
        before = place.weights()
    pred = place.predict(features, scale, np.zeros(6, dtype=np.int64), {0: np.ones(2)})
    assert pred.shape == (6, 2)
    for left, right in zip(before, place.weights()):
        assert torch.equal(left, right)
    try:
        place.fit(features, scale, target)
    except RuntimeError:
        return
    raise AssertionError("a frozen stand fit again")


def test_a_far_vector_closes_the_gate():
    gate = Gate()
    gate.fit(np.zeros((4, 3)))
    assert gate.open(np.zeros((2, 3))).all()
    assert not gate.open(np.full((1, 3), 10.0)).any()


def test_two_views_of_one_window_score_below_a_shuffle():
    left = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    same = contrast(left, left)
    shuffled = contrast(left, left.flip(0))
    assert float(same) < float(shuffled)


def test_the_state_cell_trains_a_step_or_leaves():
    if not torch.cuda.is_available():
        return
    from orion.models.nova.fit.coder import StateCoder

    features = torch.randn(4, 16, 2, device="cuda")
    coder = StateCoder(16, 2, 8)
    vector = coder(features)
    vector.sum().backward()
    assert vector.shape == (4, 8)
    assert torch.isfinite(vector).all()
