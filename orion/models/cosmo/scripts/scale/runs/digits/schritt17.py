"""Step 17: a clock as two numbers, fine and coarse, into one token. Cache only.

For a series whose strain is over ``2^22``: center is the median of the distinct fit
values, ``W = 2^SHIFT * smallest distinct fit gap`` (at least 1). Fine is ``x - center``
folded into ``[-W/2, W/2)``, divided by ``W/4``. Coarse is the integer window index from
the center, divided by its span (max - min) on the band.

Injection ``before``: ``hidden = embed * linear(fine, w, 1) + embed * linear(coarse, w, 1)``,
then ``k(norm1(hidden))``. Injection ``after``: ``k(norm1(embed * linear(fine, w, 1)) +
norm1(embed * linear(coarse, w, 1)))``. Fresh ``Net`` seed 0 from ``schritt13``, nothing
in ``net.py`` changes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from orion.models.cosmo.scripts.scale.runs.keys import schritt13 as S13

HERE = Path(__file__).resolve().parent
SERIES = ("depth_ts_ns", "depth_cts_ns", "deal_ts_ns")
BAR = ("depth_ts_ns", "depth_cts_ns")
STRAIN = 2.0**22
SUB = 2e6
APART = 1e-3
CHUNK = 50_000

RUNS = {
    1: {"shift": 22, "inject": "before", "out": "schritt17.txt"},
    2: {"shift": 8, "inject": "before", "out": "schritt17-zweiter.txt"},
}
FEW = 8


# ---------------------------------------------------------------- encoding


def _encoding(fit: np.ndarray, whole: np.ndarray, shift: int) -> dict:
    distinct = np.unique(fit)
    center = float(np.median(distinct))
    gaps = np.diff(distinct)
    least = float(gaps[gaps > 0].min()) if np.any(gaps > 0) else 1.0
    width = max(2.0**shift * least, 1.0)
    band_gaps = np.diff(whole)
    band_least = float(band_gaps[band_gaps > 0].min()) if band_gaps.size else least
    reach = float(np.max(np.abs(whole - center)))
    return {
        "center": center,
        "W": width,
        "fit_gap": least,
        "band_gap": band_least,
        "strain_band": reach / band_least,
        "strain_fit": reach / least,
    }


def _fold(raw: np.ndarray, center: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    offset = raw - center
    index = np.floor((offset + width / 2) / width)
    folded = offset - index * width
    high = folded >= width / 2
    index[high] += 1
    folded[high] -= width
    low = folded < -width / 2
    index[low] -= 1
    folded[low] += width
    return index.astype(np.int64), folded


def _channels(raw: np.ndarray, enc: dict, span: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    index, folded = _fold(raw, enc["center"], enc["W"])
    fine = folded / (enc["W"] / 4)
    coarse = index / span
    return index, fine, coarse


def _rebuild(fine: np.ndarray, coarse: np.ndarray, enc: dict, span: int) -> np.ndarray:
    index = np.rint(np.asarray(coarse, dtype=np.float64) * span)
    return enc["center"] + index * enc["W"] + np.asarray(fine, dtype=np.float64) * (enc["W"] / 4)


def _legal(raw: np.ndarray, back: np.ndarray) -> np.ndarray:
    err = np.abs(back - raw)
    return (err < 1e-4) | ((np.abs(raw) > 1) & (err / np.maximum(np.abs(raw), 1e-300) < 1e-9))


# ---------------------------------------------------------------- net


def _look(net, embed: torch.Tensor, values: np.ndarray) -> torch.Tensor:
    dtype = net.look.weight.dtype
    v = torch.tensor(np.asarray(values, dtype=np.float64), dtype=dtype).view(1, -1, 1)
    return embed * torch.nn.functional.linear(v, net.look.weight, torch.ones_like(net.look.bias))


def _keys(net, token: int, fine: np.ndarray, coarse: np.ndarray, inject: str) -> np.ndarray:
    """First-layer keys, float32 net, one row per value."""

    layer = net.decoder.layers[0]
    out = []
    with torch.no_grad():
        for lo in range(0, len(fine), CHUNK):
            f = np.asarray(fine[lo : lo + CHUNK], dtype=np.float32)
            c = np.asarray(coarse[lo : lo + CHUNK], dtype=np.float32)
            ids = torch.full((1, len(f)), token, dtype=torch.long)
            embed = net.embed(ids)
            a, b = _look(net, embed, f), _look(net, embed, c)
            if inject == "before":
                key = layer.k(layer.norm1(a + b))
            elif inject == "after":
                key = layer.k(layer.norm1(a) + layer.norm1(b))
            else:
                raise ValueError(inject)
            out.append(key[0].numpy())
    return np.concatenate(out) if out else np.zeros((0, net.width), dtype=np.float32)


def _rel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    gap = np.linalg.norm(a.astype(np.float64) - b.astype(np.float64), axis=-1)
    scale = 0.5 * (np.linalg.norm(a.astype(np.float64), axis=-1) + np.linalg.norm(b.astype(np.float64), axis=-1))
    return np.divide(gap, scale, out=np.zeros_like(gap), where=scale > 0)


def _check_one_channel(net) -> str:
    token = S13._token("depth_version")
    values = np.array([-3.0, -0.1, 0.0, 1e-5, 0.5, 10.0, 20.0, 389.0])
    layer = net.decoder.layers[0]
    with torch.no_grad():
        ids = torch.full((1, len(values)), token, dtype=torch.long)
        mine = layer.k(layer.norm1(_look(net, net.embed(ids), values.astype(np.float32))))[0].numpy()
        _pre, theirs = S13._forward(net, token, values, "mul1")
    if not np.array_equal(mine, theirs):
        raise SystemExit("one-channel look differs from schritt13 mul1")
    return f"one-channel look equals schritt13 _forward mul1 exactly on {len(values)} values"


# ---------------------------------------------------------------- measure


def _stats(rel: np.ndarray) -> str:
    if rel.size == 0:
        return "n 0"
    return f"n {rel.size} min {rel.min():.4g} median {np.median(rel):.4g} max {rel.max():.4g} >=1e-3 {int(np.sum(rel >= APART))}"


def _series(net, key: str, fit: np.ndarray, past: np.ndarray | None, run: dict) -> tuple[list[str], dict]:
    whole = S13._whole(fit, past)
    enc = _encoding(fit, whole, run["shift"])
    index_all, _folded = _fold(whole, enc["center"], enc["W"])
    span = max(int(index_all.max() - index_all.min()), 1)
    index, fine, coarse = _channels(whole, enc, span)
    f32, c32 = fine.astype(np.float32), coarse.astype(np.float32)
    token = S13._token(key)
    two = bool(enc["strain_band"] > STRAIN)
    out = [f"-- {key}  fit {fit.size}  band distinct {whole.size}"]
    out.append(
        f"   center {enc['center']!r}  smallest fit gap {enc['fit_gap']:.0f}  W {enc['W']:.6g} ns ({enc['W'] / 6e10:.4g} min)"
    )
    out.append(
        f"   strain max|x-center|/gap: band gap {enc['strain_band']:.4g} ({enc['strain_band'] / STRAIN:.3g} x 2^22), "
        f"fit gap {enc['strain_fit']:.4g} ({enc['strain_fit'] / STRAIN:.3g} x 2^22) -> two channels {two}"
    )
    counts = np.unique(index_all, return_counts=True)
    if counts[0].size <= FEW:
        per = "per index " + ", ".join(f"{int(i)}:{int(n)}" for i, n in zip(*counts))
    else:
        per = f"{counts[0].size} windows used, stamps per window min {counts[1].min()} median {np.median(counts[1]):.0f} max {counts[1].max()}"
    out.append(f"   window index on band {int(index_all.min())}..{int(index_all.max())} span {span}; {per}")
    out.append(
        f"   fine float64 range [{fine.min():.6g}, {fine.max():.6g}]  fit fine |max| {np.abs(_channels(np.unique(fit), enc, span)[1]).max():.6g}  "
        f"coarse range [{coarse.min():.4g}, {coarse.max():.4g}]"
    )
    folded_ok = bool(np.all((fine >= -2) & (fine < 2)))
    out.append(f"   fold in [-W/2, W/2): {folded_ok}")

    back64 = _rebuild(fine, coarse, enc, span)
    back32 = _rebuild(f32, c32, enc, span)
    for name, back in (("float64", back64), ("float32", back32)):
        legal = _legal(whole, back)
        err = np.abs(back - whole)
        order = np.argsort(back, kind="mergesort")
        kept = int(np.sum(np.diff(back[order]) > 0))
        out.append(
            f"   rebuild from {name} channels: legal {int(legal.sum())}/{whole.size}  max abs err {err.max():.4g} ns  "
            f"max rel err {np.max(err / np.abs(whole)):.3g}  adjacent rebuilt distinct {kept}/{whole.size - 1}"
        )

    keys = _keys(net, token, fine, coarse, run["inject"])
    gaps = np.diff(whole)
    sub = np.flatnonzero(gaps < SUB)
    fine_kept = int(np.sum(f32[sub] != f32[sub + 1]))
    pair_kept = int(np.sum((f32[sub] != f32[sub + 1]) | (c32[sub] != c32[sub + 1])))
    key_same = int(np.sum(np.all(keys[sub] == keys[sub + 1], axis=1)))
    rel_sub = _rel(keys[sub], keys[sub + 1])
    straddle = int(np.sum(index[sub] != index[sub + 1]))
    out.append(
        f"   sub-2ms adjacent pairs {sub.size} (cross a window edge {straddle}): fine float32 distinct {fine_kept}, "
        f"(fine, coarse) float32 distinct {pair_kept}, float32 keys identical {key_same}"
    )
    out.append(f"   sub-2ms rel key gap: {_stats(rel_sub)}")
    units = gaps[sub] * 4 / enc["W"]
    out.append(f"   sub-2ms rel key gap per fine unit: {_stats(rel_sub / units)}")
    step = 4 * enc["band_gap"] / enc["W"]
    out.append(f"   one smallest band gap in fine units {step:.4g}; float32 ulp of fine at 1 {float(np.spacing(np.float32(1))):.3g}, at 2 {float(np.spacing(np.float32(1.99))):.3g}")

    params = S13.parameters(fit, past)
    gaze = S13._project(whole, *params)
    merged = np.flatnonzero(np.diff(gaze.astype(np.float32)) == 0)
    one = S13._forward(net, token, gaze[sub].astype(np.float32).astype(np.float64), "mul1")[1]
    one_next = S13._forward(net, token, gaze[sub + 1].astype(np.float32).astype(np.float64), "mul1")[1]
    out.append(f"   installed one-number gaze {params[0]}, same sub-2ms pairs, mul1 rel key gap: {_stats(_rel(one, one_next))}")
    m_in = int(np.sum((f32[merged] != f32[merged + 1]) | (c32[merged] != c32[merged + 1])))
    m_key = int(np.sum(np.any(keys[merged] != keys[merged + 1], axis=1)))
    rel_m = _rel(keys[merged], keys[merged + 1])
    out.append(
        f"   installed float32 merges {merged.size}: two-channel input distinct {m_in}, float32 keys distinct {m_key}, rel {_stats(rel_m)}"
    )

    rows, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    lo = np.full(rows.shape[0], np.inf)
    hi = np.full(rows.shape[0], -np.inf)
    np.minimum.at(lo, inverse, whole)
    np.maximum.at(hi, inverse, whole)
    wide = hi - lo
    shared = np.bincount(inverse) > 1
    out.append(
        f"   float32 key rows over the band: {rows.shape[0]} distinct of {whole.size} stamps; "
        f"groups sharing a key {int(shared.sum())}, widest group {wide.max():.4g} ns, groups wider than 1 s {int(np.sum(wide > 1e9))}"
    )

    grid = np.linspace(-2, 2, 41, endpoint=False).astype(np.float32)
    present = np.unique(index_all)
    if present.size <= FEW:
        pairs = [(a, b) for i, a in enumerate(present) for b in present[i + 1 :]]
        which = "all window pairs"
    else:
        pairs = list(zip(present[:-1], present[1:])) + [(present[0], present[-1])]
        which = "neighbor windows and first vs last"
    pairs = np.array(pairs, dtype=np.float64).reshape(-1, 2)
    fine_rep = np.tile(grid, len(pairs))
    left = np.repeat(pairs[:, 0], grid.size) / span
    right = np.repeat(pairs[:, 1], grid.size) / span
    same_fine = _rel(
        _keys(net, token, fine_rep, left, run["inject"]),
        _keys(net, token, fine_rep, right, run["inject"]),
    ) if len(pairs) else np.zeros(0)
    out.append(f"   same token, same fine value, different window ({present.size} windows, {len(pairs)} {which}, 41 fine values): rel {_stats(same_fine)}")

    both = np.concatenate([pairs, pairs[:, ::-1]]) if len(pairs) else pairs
    fine_rep = np.tile(grid.astype(np.float64), len(both))
    shifted = fine_rep + np.repeat(both[:, 0] - both[:, 1], grid.size) / span
    inside = (shifted >= -2) & (shifted < 2)
    left = np.repeat(both[:, 0], grid.size)[inside] / span
    right = np.repeat(both[:, 1], grid.size)[inside] / span
    alias = _rel(
        _keys(net, token, fine_rep[inside], left, run["inject"]),
        _keys(net, token, shifted[inside], right, run["inject"]),
    ) if np.any(inside) else np.zeros(0)
    out.append(f"   same token, fine + coarse equal, different window ({which}): rel {_stats(alias)}")
    return out, {
        "two": two,
        "sub": sub.size,
        "fine_kept": fine_kept,
        "rel_sub": rel_sub,
        "same_fine": same_fine,
        "merged": merged.size,
        "m_in": m_in,
        "m_key": m_key,
        "legal32": int(_legal(whole, back32).sum()),
        "legal64": int(_legal(whole, back64).sum()),
        "n": whole.size,
        "enc": enc,
        "span": span,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=int, default=1, choices=sorted(RUNS))
    run = RUNS[parser.parse_args().run]
    net, _wide = S13._net()
    lines = [
        f"step 17 two channels, fresh Net seed 0, cache /tmp/starbit-skala-2, cut ending minute 195 (fit 190..194, past 0..189)",
        f"W = 2^{run['shift']} * smallest distinct fit gap; injection {run['inject']}; look weight shared, bias ones for both channels",
        f"rel = L2(key a - key b) / mean key norm, first-layer k(norm1(.)) all heads, float32 net",
        _check_one_channel(net),
    ]
    print("\n".join(lines), flush=True)
    fit = S13.A8._join(190, 195, set(SERIES))
    past = S13.A8._join(0, 190, set(SERIES))
    found = {}
    for key in SERIES:
        if key not in fit:
            lines.append(f"-- {key} not in the cache for this cut")
            continue
        got, found[key] = _series(net, key, fit[key], past.get(key), run)
        lines.extend(got)
        print("\n".join(got), flush=True)

    a, b = found["depth_ts_ns"], found["depth_cts_ns"]
    ka = _keys(net, S13._token("depth_ts_ns"), np.linspace(-2, 2, 41, endpoint=False), np.zeros(41), run["inject"])
    kb = _keys(net, S13._token("depth_cts_ns"), np.linspace(-2, 2, 41, endpoint=False), np.zeros(41), run["inject"])
    lines.append(f"-- depth_ts_ns vs depth_cts_ns token, same (fine, coarse 0), 41 fine values: rel {_stats(_rel(ka, kb))}")
    dv = S13._token("depth_version")
    ten_one = S13._pair(net, "mul1", (dv, 10.0), (dv, 20.0))["rel"]
    k10 = _keys(net, dv, np.array([10.0]), np.array([0.0]), run["inject"])
    k20 = _keys(net, dv, np.array([20.0]), np.array([0.0]), run["inject"])
    ten_two = float(_rel(k10, k20)[0])
    lines.append(f"-- gaze 10 vs 20, token depth_version: one number mul1 rel {ten_one:.4g}; two-look sum with coarse 0 rel {ten_two:.4g}")

    lines.append("")
    lines.append("== bar (depth_ts_ns and depth_cts_ns)")
    passed = ten_one >= APART and ten_two >= APART
    for key, got in (("depth_ts_ns", a), ("depth_cts_ns", b)):
        checks = {
            "strain over 2^22": got["two"],
            "sub-2ms fine float32 distinct": got["fine_kept"] == got["sub"],
            "sub-2ms rel key >= 1e-3": bool(got["rel_sub"].size and got["rel_sub"].min() >= APART),
            "same fine, other window rel >= 1e-3": bool(got["same_fine"].size and got["same_fine"].min() >= APART),
            "installed float32 merges no longer one value": got["m_in"] == got["merged"] and got["m_key"] == got["merged"],
            "rebuild legal float32 and float64": got["legal32"] == got["n"] and got["legal64"] == got["n"],
        }
        for name, ok in checks.items():
            lines.append(f"   {key} {name}: {ok}")
        passed = passed and all(checks.values())
    lines.append(f"   10 vs 20 rel >= 1e-3 (one number and two-look): {ten_one >= APART and ten_two >= APART}")
    lines.append("pass" if passed else "fail")
    text = "\n".join(lines) + "\n"
    (HERE / run["out"]).write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()
