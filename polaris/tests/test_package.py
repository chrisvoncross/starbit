"""The package list in pyproject.toml is the chain on disk."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import polaris

ROOT = Path(polaris.__file__).resolve().parent
LAB = "polaris.starlabs"


def test_every_package_of_the_chain_is_listed_and_the_lab_is_not():
    listed = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["packages"]
    found = {"polaris"}
    for entry in ROOT.rglob("__init__.py"):
        parts = entry.parent.relative_to(ROOT).parts
        if parts and not any(part.startswith(".") for part in parts):
            found.add(".".join(("polaris", *parts)))
    assert len(listed) == len(set(listed))
    assert set(listed) == found - {LAB}


def test_the_readme_names_every_package_of_the_chain():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ("ingress", "order", "span", "early", "prefix", "family", "group", "select", "read", "log"):
        assert f"| `{name}` |" in text


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="counts threads through /proc")
def test_the_pass_loads_numpy_with_one_blas_thread():
    """Seven processes with a BLAS pool each would fight over seven cores."""

    code = (
        "import runpy, sys, re\n"
        "sys.argv = ['polaris.order', '--help']\n"
        "try:\n"
        "    runpy.run_module('polaris.order', run_name='__main__')\n"
        "except SystemExit:\n"
        "    pass\n"
        "import numpy as np\n"
        "np.ones((400, 400)) @ np.ones((400, 400))\n"
        "print('threads', re.search(r'Threads:\\s+(\\d+)', open('/proc/self/status').read()).group(1))\n"
    )
    env = {key: value for key, value in os.environ.items() if not key.endswith("_NUM_THREADS")}
    env["PYTHONPATH"] = str(ROOT.parent)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert int(out.split("threads")[-1]) <= 2
