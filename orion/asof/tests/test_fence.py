"""What this folder does not import and does not hold. Source text only."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = {"__init__.py", "source.py", "order.py", "build.py"}
TESTS = {"__init__.py", "test_order.py", "test_build.py", "test_fence.py"}
STORES = ("pyiceberg", "boto3", "botocore", "s3fs", "fsspec", "obstore", "pyarrow.fs")
WORDS = ("nebula", "models", "book", "label", "last", "scale")


def imports(path: Path) -> list[str]:
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
            names += [f"{node.module}.{alias.name}" for alias in node.names]
    return names


def test_the_folder_holds_three_modules_and_three_tests():
    assert {path.name for path in ROOT.glob("*.py")} == MODULES
    assert {path.name for path in (ROOT / "tests").glob("*.py")} == TESTS
    assert [path for path in ROOT.iterdir() if path.is_dir() and path.name not in ("tests", "__pycache__")] == []


def test_nothing_here_imports_pyiceberg_s3_nebula_or_a_model():
    for path in sorted(ROOT.rglob("*.py")):
        for name in imports(path):
            assert not name.startswith(STORES), f"{path.name} imports {name}"
            assert not name.startswith(("orion.ingress.nebula", "orion.models")), f"{path.name} imports {name}"
            assert not set(name.split(".")) & set(WORDS), f"{path.name} imports {name}"
            if name.startswith("orion"):
                assert name.startswith(("orion.asof", "orion.ingress.helios")), f"{path.name} imports {name}"


def test_no_module_opens_the_bucket():
    for path in ROOT.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for word in ("s3://", "S3FileSystem", "endpoint", "ACCESS_KEY", "environ"):
            assert word not in text, f"{path.name} names {word}"


def test_helios_is_imported_in_source_only():
    for path in sorted(ROOT.rglob("*.py")):
        helios = [name for name in imports(path) if name.startswith("orion.ingress")]
        if path.name == "source.py":
            assert sorted(helios) == [
                "orion.ingress.helios.pin",
                "orion.ingress.helios.pin.pin",
                "orion.ingress.helios.scan",
                "orion.ingress.helios.scan.scan",
            ]
        else:
            assert helios == [], f"{path.name} imports {helios}"


def test_no_book_no_label_and_no_shell_entry_is_built_here():
    for path in ROOT.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "__main__" not in text
        assert not {"argparse", "click", "sys"} & {name.split(".")[0] for name in imports(path)}
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                assert not any(word in node.name.lower() for word in ("book", "label", "touch")), f"{path.name} defines {node.name}"
    assert not (ROOT / "__main__.py").exists()


def test_the_rank_is_not_a_column():
    text = (ROOT / "build.py").read_text(encoding="utf-8")
    assert "append_column" not in text and "add_column" not in text
    assert "append_column" not in (ROOT / "order.py").read_text(encoding="utf-8")
