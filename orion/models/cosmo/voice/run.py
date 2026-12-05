"""Der Körper. Ein frischer Prozess, ohne Import und ohne Datei."""

from __future__ import annotations

import ast
import json
import subprocess
import sys

_CHILD = """
import json, sys
payload = json.loads(sys.stdin.read())
allowed = {"abs": abs, "min": min, "max": max, "float": float, "int": int, "len": len, "range": range, "sum": sum}
ns = {"__builtins__": allowed}
exec(payload["source"], ns, ns)
fn = ns.get("body")
if not callable(fn):
    sys.exit(2)
out = fn(payload["series"])
if out is None:
    sys.exit(0)
sys.stdout.write(repr(float(out)))
"""


def run(source: str, series: tuple[tuple[int, float], ...] | list, limit: float) -> float | None:
    """A number, or nothing when the body throws, returns the wrong kind, or hangs."""
    accept(source)
    if limit <= 0:
        return None
    payload = json.dumps({"source": source, "series": [[int(at), float(value)] for at, value in series]})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _CHILD],
            input=payload,
            text=True,
            capture_output=True,
            timeout=limit,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return None


def accept(source: str) -> None:
    tree = ast.parse(source)
    bodies = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(bodies) != 1 or bodies[0].name != "body" or [arg.arg for arg in bodies[0].args.args] != ["series"]:
        raise ValueError("a body is a function")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Attribute, ast.Global, ast.Nonlocal)):
            raise ValueError("a body has no import and no file")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"open", "exec", "eval", "__import__", "compile"}:
            raise ValueError("a body has no import and no file")
