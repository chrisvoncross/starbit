"""Step 3. The next spec comes from the stores. The later hour stays out of the fit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from orion.models.nova.exam.report import report
from orion.models.nova.fit.coder import Coder
from orion.models.nova.fit.loss import Place
from orion.models.nova.fit.project import Project
from orion.models.nova.hours import Cut
from orion.models.nova.proto.assign import assign
from orion.models.nova.read.window import Close
from orion.models.nova.run import Held, follow
from orion.models.nova.store import Neighborhood, Round
from orion.models.nova.write.spec import Spec, derive, free

ROOT = Path(__file__).resolve().parents[1]


def test_an_empty_store_returns_the_free_spec():
    spec = derive((), ())
    assert spec == free()
    assert spec.window == 32
    assert spec.coder == "short"


def test_a_worse_neighborhood_names_the_long_window_and_ignores_the_vector():
    low = _round(1.0, 1.0, np.zeros(3))
    high = _round(2.0, 1.0, np.arange(6.0))
    other = _round(2.0, 1.0, np.ones(6))
    left = derive((), (low, high))
    right = derive((other,), ())
    assert left.window == 128 and left.coder == "state"
    assert left.columns == ("vwap",) and left.span == 7
    assert right == left


def test_a_tie_with_the_median_stays_on_the_short_window():
    spec = derive((), (_round(1.0, 1.0, np.zeros(1)),))
    assert spec.window == 32 and spec.coder == "short" and spec.span == 7


def test_the_writer_does_not_import_torch_or_sklearn():
    writer = (ROOT / "write" / "spec.py").read_text(encoding="utf-8")
    report_text = (ROOT / "exam" / "report.py").read_text(encoding="utf-8")
    store = (ROOT / "store.py").read_text(encoding="utf-8")
    assign_text = (ROOT / "proto" / "assign.py").read_text(encoding="utf-8")
    run = (ROOT / "run.py").read_text(encoding="utf-8")
    assert "torch" not in writer and "next_high" not in writer
    assert "torch" not in report_text and "torch" not in store
    assert "sklearn" in assign_text
    for text in (writer, report_text, store, run, (ROOT / "fit" / "project.py").read_text(encoding="utf-8")):
        assert "sklearn" not in text


def test_prototypes_return_an_id_per_window():
    left = np.zeros((12, 2))
    right = np.ones((12, 2))
    body = assign(np.vstack((left, right)), k=2, seed=0)
    assert body.ids.shape == (24,)
    assert set(body.ids.tolist()) == {0, 1}
    assert body.predict(np.vstack((left, right))).shape == (24,)


def test_the_projector_learns_the_id_and_leaves_the_coder():
    coder = Coder(4, 2, 2)
    before = [param.detach().clone() for param in coder.parameters()]
    rng = np.random.default_rng(0)
    left = rng.normal(-3.0, 0.1, size=(40, 2))
    right = rng.normal(3.0, 0.1, size=(40, 2))
    vectors = np.vstack((left, right))
    ids = np.array([0] * 40 + [1] * 40, dtype=np.int64)
    project = Project(2, 2, seed=0)
    project.fit(vectors, ids)
    assert np.mean(project.ids(vectors) == ids) == 1.0
    for old, param in zip(before, coder.parameters()):
        assert torch.equal(old, param)
    try:
        project.fit(vectors, ids)
    except RuntimeError:
        return
    raise AssertionError("a frozen projector fit again")


def test_the_report_groups_the_steer_rows_and_does_not_keep():
    ids = np.array([0, 0, 1])
    target = np.array([[0.0, 0.0], [2.0, 2.0], [10.0, 10.0]])
    pred = np.zeros((3, 2))
    message = report(ids, target, pred, np.array([True, False, True]))
    assert [hood.ident for hood in message.neighborhoods] == [0, 1]
    assert message.neighborhoods[1].rows == 1
    assert message.neighborhoods[1].error == 5.0
    assert message.opened.shape == (3,)
    assert not hasattr(message, "keep")


def test_the_second_fit_sees_the_learn_rows_only():
    seen = {}
    real = Place.fit

    def wrap(self, features, scale, target, weight=None, tol=None, patience=20):
        seen["rows"] = int(features.shape[0])
        return real(self, features, scale, target, weight, tol, patience)

    Place.fit = wrap
    try:
        learn = [_close(0, 1), _close(0, 2), _close(0, 1), _close(0, 2)]
        later = [_close(2, 1), _close(2, 2), _close(2, 1), _close(2, 2)]
        held = Held(
            learn,
            later,
            Cut((0,), (1,), (2,)),
            (0,),
            ("a", "b", "c"),
            ("a", "b", "c"),
            2,
            None,
            None,
            [_close(1, 1), _close(1, 2)],
        )
        spec = Spec(("x", "y"), ("ratio", "price"), 4, 2, "short")
        result = follow(spec, held, ("ratio", "price"), 2, 2, 1e-2, 0)
    finally:
        Place.fit = real
    assert seen["rows"] == 4
    assert result.learn_hours == (0,)
    assert result.later_hours == (2,)
    assert 2 not in result.learn_hours


def _round(error: float, base: float, projected: np.ndarray) -> Round:
    spec = Spec(("vwap",), ("price",), 32, 7, "short")
    hood = Neighborhood(3, error, 4)
    return Round(spec, 1.0, 1.0, False, base, (hood,), (), projected, np.ones(2, dtype=bool))


def _close(hour: int, symbol: int) -> Close:
    features = np.zeros((4, 2), dtype=np.float64)
    features[:, 1] = 10.0 + symbol
    return Close(symbol, hour, features, np.ones(4, dtype=bool), 10.0, 0.1, 10.2, 9.8)
