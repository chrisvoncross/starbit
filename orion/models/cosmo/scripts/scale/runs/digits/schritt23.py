"""Does one book tick move the first-layer key? Cache, fit minutes 190..194."""

from __future__ import annotations

import sys

import numpy as np
import torch

from orion.models.cosmo.hound.scale import _fitted, _kind, _project, _unique
from orion.models.cosmo.scripts.scale.runs.keys.schritt13 import _net, _token
from orion.models.cosmo.scripts.scale.runs.digits.schritt17 import _rel

BOOKS = ("depth_bid", "depth_ask", "depth_bid_size", "depth_ask_size")
HERE_OUT = __import__("pathlib").Path(__file__).resolve().parent / "schritt23.txt"


def main() -> None:
    from orion.models.cosmo.scripts.scale.runs.scale.angriff8 import _join

    fit = _join(190, 195)
    net, _wide = _net()
    lines = ["series\tform\tn\tmin_rel\tmedian_rel\tok"]
    passed = True
    for key in BOOKS:
        raw = fit[key]
        unit = _kind(raw)
        got = _fitted(raw, "asinh2_median", unit)
        span_peak = float(np.max(np.abs(_unique(raw) - np.median(_unique(raw)))))
        center = float(np.median(_unique(raw)))
        forms = [("asinh2_median", (got[1], got[2], got[3], got[4]))]
        forms.append(("span", ("affine", center, span_peak / 2.0, 1.0)))
        for name, params in forms:
            gaze = np.sort(np.unique(_project(_unique(raw), *params).astype(np.float32)))
            mid = max(0, gaze.size // 2 - 1000)
            sample = gaze[mid : mid + 2000]
            rel = _gaps(net, _token(key), sample)
            ok = name == "span" or float(np.min(rel)) >= 1e-3
            if name != "span":
                passed = passed and ok
            lines.append(f"{key}\t{name}\t{sample.size}\t{float(np.min(rel)):.4g}\t{float(np.median(rel)):.4g}\t{int(ok)}")
    lines.append("pass" if passed else "fail")
    text = "\n".join(lines) + "\n"
    HERE_OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _gaps(net, token: int, values: np.ndarray) -> np.ndarray:
    layer = net.decoder.layers[0]
    weight = net.look.weight.detach()
    ones = torch.ones(net.width)
    with torch.no_grad():
        part = torch.tensor(values, dtype=torch.float32).view(1, -1, 1)
        ids = torch.full((1, values.size), token, dtype=torch.long)
        hidden = net.embed(ids) * torch.nn.functional.linear(part, weight, ones)
        keys = layer.k(layer.norm1(hidden))[0].numpy()
    return _rel(keys[:-1], keys[1:])


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()
