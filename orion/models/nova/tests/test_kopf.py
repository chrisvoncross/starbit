"""Step 1. The number exists, and a later hour never enters the fit."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from orion.models.nova.exam.score import keeps, pinball, vote
from orion.models.nova.fit.head import order
from orion.models.nova.fit.scale import scale_window
from orion.models.nova.fit.stand import Stand
from orion.models.nova.hours import cut_hours
from orion.models.nova.read.label import distances
from orion.ingress.feed.batch import Row
from orion.models.nova.read.window import Close, from_row, prepare
from orion.models.nova.run import run, walk

ROOT = Path(__file__).resolve().parents[1]


def test_the_clock_is_one_increasing_cut():
    cut = cut_hours([10, 11, 12, 13, 14], learn=2, steer=1)
    assert cut.learn == (10, 11)
    assert cut.steer == (12,)
    assert cut.later == (13, 14)
    assert cut.role(13) == "later"
    with pytest.raises(ValueError):
        cut_hours([10, 12, 11], learn=1, steer=1)
    with pytest.raises(ValueError):
        cut_hours([10, 11, 12], learn=2, steer=1)


def test_the_label_is_two_tick_distances_and_does_not_read_features():
    got = distances(close=100.0, next_high=101.5, next_low=99.0, tick=0.5)
    assert got.tolist() == [3.0, 2.0]
    assert "features" not in inspect.signature(distances).parameters
    with pytest.raises(ValueError):
        distances(100.0, 99.0, 101.0, 0.5)


def test_a_ring_row_keeps_its_hour_beside_the_window():
    features = np.array([[10.0, 1.0], [12.0, 2.0]])
    row = Row(
        hour=4,
        symbol=7,
        open_time_ms=0,
        features=features,
        valid=np.array([True, True]),
        open=11.0,
        high=13.0,
        low=10.0,
        close=12.0,
        ref=12.0,
        label=None,
    )
    close = from_row(row, tick=0.5)
    assert close.hour == 4
    assert close.symbol == 7
    assert close.close == 12.0
    assert close.next_high == 13.0
    assert close.next_low == 10.0
    assert close.features.shape == features.shape
    assert 4 not in close.features


def test_prepare_keeps_the_hour_out_of_the_array():
    features = np.array([[1.0, 2.0], [3.0, 4.0]])
    valid = np.array([True, False])
    values, mask = prepare(features, valid)
    assert values.shape == features.shape
    assert mask.tolist() == [True, False]
    assert values[1].tolist() == [3.0, 4.0]


def test_a_gap_adds_no_tick_change_and_another_window_does_not_move_the_scale():
    kinds = ("price", "count", "ratio")
    features = np.array(
        [
            [101.0, 9.0, 0.2],
            [106.0, 0.0, 0.2],
            [999.0, 0.0, 9.0],
            [201.0, 0.0, 0.2],
            [101.0, 0.0, 0.2],
        ]
    )
    valid = np.array([True, True, False, True, True])
    scaled, unit = scale_window(features, valid, close=101.0, tick=1.0, kinds=kinds, span=4)
    assert unit == pytest.approx(52.5)
    assert scaled[1, 0] == pytest.approx(5.0 / 52.5)
    assert scaled[2].tolist() == [0.0, 0.0, 0.0]
    assert scaled[0, 1] == pytest.approx(np.log1p(9.0))
    assert scaled[0, 2] == pytest.approx(0.2)

    other = features.copy()
    other[:, 0] += 1000.0
    again, again_unit = scale_window(features, valid, close=101.0, tick=1.0, kinds=kinds, span=4)
    assert again_unit == unit
    assert np.array_equal(again, scaled)
    moved, moved_unit = scale_window(other, valid, close=1101.0, tick=1.0, kinds=kinds, span=4)
    assert moved_unit == pytest.approx(unit)
    assert np.allclose(moved, scaled)


def test_the_head_keeps_high_above_low_after_the_scale_comes_back():
    raw = torch.tensor([[-3.0, -1.0], [1.0, 2.0]])
    got = order(raw)
    assert torch.all(got[:, 0] + got[:, 1] >= 0.0)
    assert got[1].tolist() == [1.0, 2.0]


def test_a_symbol_weight_moves_the_fit_onto_that_symbol():
    features = np.zeros((6, 2, 1), dtype=np.float32)
    scale = np.ones(6, dtype=np.float32)
    target = np.zeros((6, 2), dtype=np.float32)
    target[3:] = 10.0
    heavy = Stand(length=2, channels=1, steps=80, lr=0.5, seed=0)
    heavy.fit(features, scale, target, weight=np.array([0, 0, 0, 1, 1, 1], dtype=np.float64), tol=1e-4, patience=15)
    light = Stand(length=2, channels=1, steps=80, lr=0.5, seed=0)
    light.fit(features, scale, target, weight=np.array([1, 1, 1, 0, 0, 0], dtype=np.float64), tol=1e-4, patience=15)
    assert heavy.predict(features[:1], scale[:1])[0, 0] > 8.0
    assert light.predict(features[:1], scale[:1])[0, 0] < 2.0


def test_one_symbol_has_one_vote_and_a_tie_does_not_keep():
    symbols = np.array([1, 1, 2])
    target = np.array([[0.0, 0.0], [2.0, 2.0], [10.0, 0.0]])
    wide = np.array([[4.0, 4.0], [4.0, 4.0], [0.0, 0.0]])
    exact = target.copy()
    assert vote(symbols, target, wide) == pytest.approx((pinball(target[:2], wide[:2]) + pinball(target[2:], wide[2:])) / 2)
    assert keeps(0.0, 1.0)
    assert not keeps(1.0, 1.0)
    assert vote(symbols, target, exact) == 0.0


def test_later_hours_do_not_enter_the_fit_and_the_exam_returns_a_number():
    kinds = ("price", "count")
    closes = _market()
    first = run(closes, hours=[0, 1, 2, 3], learn=2, steer=1, kinds=kinds, span=4, steps=5, seed=3)
    assert first.learn_hours == (0, 1)
    assert first.steer_hours == (2,)
    assert first.later_hours == (3,)
    assert np.isfinite(first.model)
    assert np.isfinite(first.baseline)
    assert first.keep in (True, False)

    scrambled = []
    for close in closes:
        features = close.features.copy()
        if close.hour == 3:
            features += 50.0
        scrambled.append(_replace(close, features))
    second = run(scrambled, hours=[0, 1, 2, 3], learn=2, steer=1, kinds=kinds, span=4, steps=5, seed=3)
    for left, right in zip(first.weights, second.weights):
        assert np.array_equal(left, right)
    assert first.model != pytest.approx(second.model)

    stand = Stand(length=2, channels=1, steps=2, lr=1e-2, seed=1)
    rows = np.zeros((4, 2, 1), dtype=np.float32)
    unit = np.ones(4, dtype=np.float32)
    target = np.ones((4, 2), dtype=np.float32)
    stand.fit(rows, unit, target)
    with pytest.raises(RuntimeError):
        stand.fit(rows, unit, target)
    before = stand.weights()
    stand.predict(rows, unit)
    for left, right in zip(before, stand.weights()):
        assert torch.equal(left, right)

    stand_source = (ROOT / "fit" / "stand.py").read_text()
    assert "next_high" not in stand_source
    assert _imports(ROOT / "read" / "window.py").isdisjoint({"orion.models.nova.fit", "orion.models.nova.exam"})
    assert _imports(ROOT / "fit" / "stand.py").isdisjoint({"orion.models.nova.exam", "orion.models.nova.read"})
    assert _imports(ROOT / "exam" / "score.py").isdisjoint({"orion.models.nova.fit", "torch"})


def _market() -> list[Close]:
    closes = []
    for hour in range(4):
        for symbol, level in ((7, 100.0), (8, 200.0)):
            length = 4
            price = level + np.arange(length) + hour
            count = np.array([1.0, 2.0, 4.0, 8.0])
            features = np.column_stack([price, count])
            valid = np.array([True, True, False, True])
            close = float(price[-1])
            closes.append(
                Close(
                    symbol=symbol,
                    hour=hour,
                    features=features,
                    valid=valid,
                    close=close,
                    tick=1.0,
                    next_high=close + 2.0 + symbol / 10.0,
                    next_low=close - 1.0,
                )
            )
    return closes


def test_three_sealed_hours_release_and_the_later_hour_never_reaches_the_fit():
    from orion.ingress.tests.tables import STEP, moving, reader, table

    tokens = ("h0", "h1", "h2")
    per = 4
    tables = {}
    for hour, token in enumerate(tokens):
        rows = []
        for symbol in (7, 8):
            start = hour * per * STEP
            for step in range(per):
                rows.append(moving(symbol, start + step * STEP, hour * per + step))
        tables[token] = table(rows, lane0="time")
    seen: list[str] = []
    passage = walk(
        tokens,
        reader(tables, seen),
        symbols=(7, 8),
        columns=(0,),
        kinds=("ratio",),
        span=4,
        tick=1.0,
        lookback=4,
        learn=1,
        steer=1,
        steps=5,
    )
    assert passage.fit_hours == (0,)
    assert 2 not in passage.fit_hours
    assert passage.steer_rows > 0
    assert passage.opened == tokens
    assert passage.released == tokens
    assert passage.seam_ms == 4 * STEP
    assert 0.0 in passage.seam.tolist()
    assert float(passage.seam.max()) < 4 * STEP
    assert np.isfinite(passage.result.model)
    assert np.isfinite(passage.result.baseline)
    assert np.isfinite(passage.result.learn_model)


def _replace(close: Close, features: np.ndarray) -> Close:
    return Close(
        close.symbol,
        close.hour,
        features,
        close.valid,
        close.close,
        close.tick,
        close.next_high,
        close.next_low,
    )


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found
