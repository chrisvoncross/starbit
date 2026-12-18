"""Step 13: three ways to feed one gaze value into the first layer. Cache only.

``net.see`` builds ``embed(id) * look(v)`` with ``look.bias`` 0. Rebuilt here on a
fresh ``Net`` with seed 0, nothing in ``net.py`` changes:

- mul0: ``embed * (v*w)``, bias 0, what ``see`` does now
- mul1: ``embed * (v*w + 1)``, bias the vector of ones
- add:  ``embed + v*w``, bias 0

For each case: L2 distance of the first-layer pre-norm rows and of the first-layer
keys ``k(norm1(hidden))``. Float32 is the net as it runs. Float64 is a double copy
of the same weights, used to feed a float64 gaze.

Table: the cut ending minute 195, one row per series, installed ``parameters``.
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import re
import sys
from pathlib import Path

import numpy as np
import torch

from orion.models.cosmo.hound.encode import token_id
from orion.models.cosmo.hound.net import Net
from orion.models.cosmo.hound.scale import (
    MOVING,
    _better,
    _body,
    _brittle,
    _fitted,
    _flat,
    _kind,
    _mad,
    _peak,
    _pick,
    _project,
    _span,
    _unique,
    apply,
    parameters,
)
from orion.models.cosmo.scripts.scale.runs.scale import angriff8 as A8

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt13.txt"
SAMPLE = 20_000
INJECTIONS = ("mul0", "mul1", "add")
APART = 1e-4


def _token(key: str) -> int:
    try:
        return token_id(key)
    except ValueError:
        return token_id(re.sub(r"(_\d+)+$", "", key))


def _whole(fit: np.ndarray, past: np.ndarray | None) -> np.ndarray:
    block = fit if past is None or past.size == 0 else np.concatenate([past, fit])
    return _unique(block)


def _form(fit: np.ndarray, past: np.ndarray | None) -> tuple[str, tuple]:
    """Name of the path ``parameters`` takes, and its result. Checked against the installed call."""

    params = parameters(fit, past)
    kind = _kind(fit)
    if kind == "flat":
        name = f"flat_{_flat(fit)[0]}"
    else:
        form, _peak_value, _body_gap = _pick(fit, kind, past)
        if form == "none":
            name = "least_" + _least_name(fit, kind, past)
        else:
            name = form
            if form != "span" and _fitted(fit, form, kind) is None:
                name = f"flat_{_flat(fit)[0]}"
    return name, params


def _least_name(raw: np.ndarray, unit: str, past: np.ndarray | None) -> str:
    whole = _whole(raw, past)
    best = None
    for order, name in enumerate((*MOVING, "span")):
        if name != "span" and _brittle(raw, name, unit):
            continue
        if name == "span":
            params = _span(raw)
            if params is None:
                continue
            gaze = _project(raw, *params)
        else:
            got = _fitted(raw, name, unit)
            if got is None:
                continue
            params = got[1], got[2], got[3], got[4]
            gaze = got[0]
        merged = int(np.sum(np.diff(_project(whole, *params).astype(np.float32)) == 0))
        row = {"form": name, "merged": merged, "peak": _peak(gaze), "body": _body(raw, gaze), "order": order}
        if best is None or row["merged"] < best["merged"] or (row["merged"] == best["merged"] and _better(row, best)):
            best = row
    return "none" if best is None else best["form"]


# ---------------------------------------------------------------- injections


def _net() -> tuple[Net, Net]:
    torch.manual_seed(0)
    net = Net()
    net.fit_vocab()
    net.eval()
    return net, copy.deepcopy(net).double()


def _forward(net: Net, token: int, values: np.ndarray, how: str) -> tuple[np.ndarray, np.ndarray]:
    dtype = net.look.weight.dtype
    ids = torch.full((1, len(values)), token, dtype=torch.long)
    v = torch.tensor(np.asarray(values, dtype=np.float64), dtype=dtype).view(1, -1, 1)
    embed = net.embed(ids)
    weight = net.look.weight
    if how == "mul0":
        hidden = embed * net.look(v)
    elif how == "mul1":
        hidden = embed * torch.nn.functional.linear(v, weight, torch.ones_like(net.look.bias))
    elif how == "add":
        hidden = embed + torch.nn.functional.linear(v, weight, torch.zeros_like(net.look.bias))
    else:
        raise ValueError(how)
    layer = net.decoder.layers[0]
    key = layer.k(layer.norm1(hidden))
    return hidden[0].detach().numpy(), key[0].detach().numpy()


def _pair(net: Net, how: str, left: tuple[int, float], right: tuple[int, float]) -> dict:
    with torch.no_grad():
        pre_a, key_a = _forward(net, left[0], np.array([left[1]]), how)
        pre_b, key_b = _forward(net, right[0], np.array([right[1]]), how)
    key_gap = float(np.linalg.norm(key_a - key_b))
    scale = 0.5 * float(np.linalg.norm(key_a) + np.linalg.norm(key_b))
    return {
        "pre": float(np.linalg.norm(pre_a - pre_b)),
        "key": key_gap,
        "rel": key_gap / scale if scale else 0.0,
        "max": float(np.max(np.abs(key_a - key_b))),
        "exact": bool(np.any(key_a != key_b)),
        "dec6": bool(np.any(np.round(key_a, 6) != np.round(key_b, 6))),
    }


def _check_see(net: Net) -> str:
    token = _token("depth_version")
    values = np.array([-3.0, -0.1, 0.0, 1e-5, 0.5, 10.0, 20.0, 389.0])
    with torch.no_grad():
        grown = net.see([token] * len(values), [float(x) for x in values], [False] * len(values), list(range(len(values))))
        _pre, mine = _forward(net, token, values, "mul0")
    theirs = grown[0][0][0].permute(1, 0, 2).reshape(len(values), -1).numpy()
    same = bool(np.array_equal(mine, theirs))
    if not same:
        raise SystemExit(f"rebuild of see differs, max {float(np.max(np.abs(mine - theirs)))}")
    return f"mul0 rebuild equals net.see first-layer keys exactly on {len(values)} values: {same}"


def _distinct_keys(net: Net, token: int, gaze32: np.ndarray) -> tuple[int, dict]:
    stored = np.unique(gaze32.astype(np.float32))
    if stored.size > SAMPLE:
        stored = stored[np.linspace(0, stored.size - 1, SAMPLE).astype(int)]
    counts = {}
    with torch.no_grad():
        for how in INJECTIONS:
            _pre, key = _forward(net, token, stored.astype(np.float64), how)
            counts[how] = int(np.unique(np.round(key, 6), axis=0).shape[0])
    return int(stored.size), counts


# ---------------------------------------------------------------- reproduce


def _reproduce(fit195: dict, past195: dict) -> tuple[list[str], dict]:
    out = ["== known numbers, reproduced"]
    fit = fit195["depth_ts_ns"]
    past = past195["depth_ts_ns"]
    params = parameters(fit, past)
    whole = _whole(fit, past)
    gaze = _project(whole, *params)
    same32 = np.flatnonzero(np.diff(gaze.astype(np.float32)) == 0)
    same64 = int(np.sum(np.diff(gaze) == 0))
    first = int(same32[0])
    a, b = float(whole[first]), float(whole[first + 1])
    gap = b - a
    strain = max(abs(a - params[1]), abs(b - params[1])) / gap
    out.append(f"depth_ts_ns cut 190..194 params {params}")
    out.append(f"  scale {params[2]:.6g} distinct {whole.size} float32 merges {same32.size} float64 merges {same64}")
    out.append(f"  first float32 pair raw {a:.0f} {b:.0f} gap {gap:.0f} ns strain {strain:.6g} bound {2**23}")
    out.append(f"  gaze float64 {gaze[first]!r} {gaze[first + 1]!r}  float32 {np.float32(gaze[first])!r} {np.float32(gaze[first + 1])!r}")
    ten = apply(10.0, parameters(np.array([10.0])))
    twenty = apply(20.0, parameters(np.array([20.0])))
    out.append(f"single raw 10 -> gaze {ten:.6g}, raw 20 -> gaze {twenty:.6g}, different {ten != twenty}")
    pair = {"a": a, "b": b, "ga": float(gaze[first]), "gb": float(gaze[first + 1]), "ten": ten, "twenty": twenty}
    return out, pair


def _window(end: int) -> tuple[float, int, str, str]:
    fit = A8._join(end - 5, end - 1)
    past = A8._join(0, end - 5)
    loud = (0.0, end, "", "")
    for key, raw in fit.items():
        if _kind(raw) == "flat":
            continue
        earlier = past.get(key)
        name, params = _form(raw, earlier)
        peak = _peak(_project(_whole(raw, earlier), *params))
        if peak > loud[0]:
            loud = (peak, end, key, name)
    return loud


def _loudest() -> str:
    ends = list(range(5, A8._minutes() + 1, 5))
    with mp.get_context("fork").Pool(min(20, len(ends))) as pool:
        found = pool.map(_window, ends)
    peak, end, key, name = max(found)
    return f"loudest old print on the step-10 windows ({len(ends)}): {peak:.6g} at t={end} {key} form {name}"


# ---------------------------------------------------------------- table

_FIT: dict = {}
_PAST: dict = {}


def _row(key: str) -> dict:
    fit = _FIT[key]
    past = _PAST.get(key)
    name, params = _form(fit, past)
    whole = _whole(fit, past)
    gaze = _project(whole, *params)
    fit_gaze = _project(fit, *params)
    order = np.argsort(fit, kind="mergesort")
    keep = np.concatenate([[True], np.diff(fit[order]) > 1e-8])
    distinct_fit = fit_gaze[order][keep]
    return {
        "key": key,
        "form": name,
        "params": params,
        "fit_n": int(fit.size),
        "distinct": int(whole.size),
        "m32": int(np.sum(np.diff(gaze.astype(np.float32)) == 0)),
        "m64": int(np.sum(np.diff(gaze) == 0)),
        "fit_peak": _peak(fit_gaze),
        "prefix_peak": _peak(gaze),
        "body_gap": _body(fit, fit_gaze),
        "body_mad": _mad(distinct_fit) if distinct_fit.size else 0.0,
        "gaze": gaze,
    }


def _table(net: Net) -> tuple[list[str], list[dict]]:
    keys = sorted(_FIT)
    with mp.get_context("fork").Pool(min(26, len(keys))) as pool:
        rows = pool.map(_row, keys)
    for row in rows:
        sampled, counts = _distinct_keys(net, _token(row["key"]), row["gaze"])
        row["sampled"] = sampled
        row["keys"] = counts
    head = (
        f"{'series':<40} {'form':<20} {'distinct':>9} {'f32m':>7} {'f64m':>5} {'fit_pk':>9} {'pre_pk':>10} "
        f"{'body_gap':>10} {'body_mad':>10} {'sampled':>7} {'k_mul0':>6} {'k_mul1':>6} {'k_add':>6}"
    )
    out = [head]
    for row in rows:
        out.append(
            f"{row['key']:<40} {row['form']:<20} {row['distinct']:>9} {row['m32']:>7} {row['m64']:>5} "
            f"{row['fit_peak']:>9.4g} {row['prefix_peak']:>10.4g} {row['body_gap']:>10.3g} {row['body_mad']:>10.3g} "
            f"{row['sampled']:>7} {row['keys']['mul0']:>6} {row['keys']['mul1']:>6} {row['keys']['add']:>6}"
        )
    return out, rows


# ---------------------------------------------------------------- main


def _cases(pair: dict) -> list[tuple[str, tuple[int, float], tuple[int, float], bool]]:
    dv = _token("depth_version")
    fit = A8._join(194, 199, {"depth_version"})["depth_version"]
    past = A8._join(0, 194, {"depth_version"})["depth_version"]
    params = parameters(fit, past)
    gaze = _project(_whole(fit, past), *params)
    lo, hi = float(gaze.min()), float(gaze.max())
    rate_key, rate_end = "ticker_funding_rate", 15
    small_raw = A8._join(rate_end - 5, rate_end, {rate_key})[rate_key]
    small = apply(float(small_raw[0]), parameters(small_raw))
    settle_key = "funding_next_settle_ms"
    large_raw = A8._join(190, 195, {settle_key})[settle_key]
    large = apply(float(large_raw[0]), parameters(large_raw))
    ts = _token("depth_ts_ns")
    fr, fs = _token(rate_key), _token(settle_key)
    return [
        ("gaze 10 vs 20, token depth_version", (dv, 10.0), (dv, 20.0), False),
        (f"raw 10 vs 20 as flat gaze {pair['ten']:.6g} vs {pair['twenty']:.6g}, token depth_version", (dv, pair["ten"]), (dv, pair["twenty"]), False),
        (f"depth_version cut 194..198 {params[0]} scale {params[2]:.6g}: min gaze {lo:.6g} vs max {hi:.6g}", (dv, lo), (dv, hi), False),
        (f"flat {rate_key} t={rate_end} asinh {small:.6g} vs flat {settle_key} t=195 asinh {large:.6g}, own tokens", (fr, small), (fs, large), False),
        (f"same two flats, both token {rate_key}", (fr, small), (fr, large), False),
        (f"sign-matched |{small:.3g}| vs {large:.6g}, both token {rate_key}", (fr, abs(small)), (fr, large), False),
        (f"depth_ts_ns first float32 pair as float32 gaze {np.float32(pair['ga'])!r} vs {np.float32(pair['gb'])!r}", (ts, float(np.float32(pair["ga"]))), (ts, float(np.float32(pair["gb"]))), False),
        (f"depth_ts_ns first float32 pair as float64 gaze {pair['ga']!r} vs {pair['gb']!r}", (ts, pair["ga"]), (ts, pair["gb"]), True),
    ]


def main() -> None:
    lines = ["step 13: three injections, fresh Net seed 0, cache /tmp/starbit-skala-2"]
    fit195 = A8._join(190, 195)
    past195 = A8._join(0, 190)
    _FIT.update(fit195)
    _PAST.update(past195)
    notes, pair = _reproduce(fit195, past195)
    lines.extend(notes)
    print("\n".join(notes), flush=True)
    loud = _loudest()
    lines.append(loud)
    print(loud, flush=True)

    net, net64 = _net()
    lines.append("")
    lines.append("== injections")
    lines.append(
        f"width {net.width}, embed {tuple(net.embed.weight.shape)}, look.weight N(0,1) absmax {float(net.look.weight.abs().max()):.4g}, "
        f"look.bias absmax {float(net.look.bias.abs().max()):.3g}"
    )
    lines.append("mul0 = embed * (v*w), bias 0 | mul1 = embed * (v*w + b), b = ones(32) | add = embed + v*w, bias 0")
    lines.append("pre = L2 of first-layer pre-norm rows; key = L2 of k(norm1(.)) all heads; rel = key / mean key norm; dec6 = differs at 6 decimals")
    lines.append(_check_see(net))
    verdict: dict[str, dict[str, dict]] = {}
    for label, left, right, wide in _cases(pair):
        lines.append(f"-- {label}")
        for name, model in (("float32", net), ("float64", net64)):
            if name == "float64" and not wide and not label.startswith("gaze 10"):
                continue
            for how in INJECTIONS:
                got = _pair(model, how, left, right)
                verdict.setdefault(label, {})[f"{how}/{name}"] = got
                lines.append(
                    f"   {name} {how:<4}  pre {got['pre']:.6g}  key {got['key']:.6g}  rel {got['rel']:.3g}  "
                    f"max {got['max']:.3g}  exact_diff {got['exact']}  dec6 {got['dec6']}"
                )
    print("\n".join(lines), flush=True)

    lines.append("")
    lines.append("== table, cut ending minute 195 (fit minutes 190..194, past minutes 0..189), installed parameters()")
    lines.append("f32m / f64m: adjacent merges of the sorted distinct band values (past+fit, distinct > 1e-8) after the gaze")
    lines.append("fit_pk: max |gaze| on the fit. pre_pk: max |gaze| on the whole band up to the line")
    lines.append("body_gap: median |neighbor gap| of the distinct fit gaze (installed _body). body_mad: MAD of the distinct fit gaze")
    lines.append(f"k_*: distinct first-layer keys at 6 decimals, own token, over up to {SAMPLE} evenly picked distinct float32 band gaze values ('sampled')")
    table, rows = _table(net)
    lines.extend(table)
    flats = [r for r in rows if r["form"].startswith("flat")]
    if flats:
        levels = [float(np.max(np.abs(r["gaze"]))) for r in flats]
        lines.append(f"flat rows {len(flats)}: |gaze| from {min(levels):.3g} to {max(levels):.4g}")
    worst = sorted(rows, key=lambda r: (r["m32"], r["prefix_peak"]), reverse=True)[:5]
    lines.append("worst five by float32 merges, then band peak: " + ", ".join(f"{r['key']} {r['form']} {r['m32']}/{r['distinct']} pre_pk {r['prefix_peak']:.4g}" for r in worst))

    lines.append("")
    lines.append("== decision")
    lines.append(f"distinct means rel key distance >= {APART:g}; 6-decimal rounding splits float32 noise of a few 1e-7")
    ten = verdict["gaze 10 vs 20, token depth_version"]
    dv = next(v for k, v in verdict.items() if k.startswith("depth_version cut"))
    collapse = ten["mul0/float32"]["rel"] < APART and ten["mul0/float64"]["rel"] < APART
    lines.append(
        f"mul0 collapses 10 vs 20: {collapse} (key float32 {ten['mul0/float32']['key']:.3g}, "
        f"float64 {ten['mul0/float64']['key']:.3g}, dec6 float64 {ten['mul0/float64']['dec6']})"
    )
    lines.append(f"mul0 depth_version min vs max: key {dv['mul0/float32']['key']:.4g} (min < 0 < max, the sign alone splits them)")
    for how in ("mul1", "add"):
        keep_ten = ten[f"{how}/float32"]["rel"] >= APART
        keep_dv = dv[f"{how}/float32"]["rel"] >= APART
        lines.append(
            f"{how}: 10 vs 20 distinct {keep_ten} (key {ten[f'{how}/float32']['key']:.4g}), "
            f"depth_version min vs max distinct {keep_dv} (key {dv[f'{how}/float32']['key']:.4g}) -> "
            f"{'candidate' if collapse and keep_ten and keep_dv else 'not a candidate'}"
        )
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()
