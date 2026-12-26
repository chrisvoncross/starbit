"""What this folder does not import and does not hold. Source text only."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = {"__init__.py", "catalog.py", "chunk.py"}
TESTS = {"__init__.py", "test_catalog.py", "test_chunk.py", "test_fence.py"}
BANNED = ("orion.ingress.nebula", "orion.asof", "orion.models", "pyiceberg")
WORDS = ("nebula", "asof", "models", "book", "label")


def imports(path: Path) -> list[str]:
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    return names


def sources() -> list[Path]:
    return sorted(path for path in ROOT.rglob("*.py"))


def test_the_folder_holds_two_modules_and_three_tests():
    assert {path.name for path in ROOT.glob("*.py")} == MODULES
    assert {path.name for path in (ROOT / "tests").glob("*.py")} == TESTS
    assert [path for path in ROOT.iterdir() if path.is_dir() and path.name not in ("tests", "__pycache__")] == []


def test_nothing_here_imports_nebula_asof_iceberg_or_a_model():
    for path in sources():
        for name in imports(path):
            assert not name.startswith(BANNED), f"{path.name} imports {name}"
            if name.startswith("orion"):
                assert name.startswith("orion.ingress.helios"), f"{path.name} imports {name}"
            assert not set(name.split(".")) & set(WORDS), f"{path.name} imports {name}"


def test_no_book_and_no_label_is_built_here():
    for path in ROOT.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                assert not any(word in node.name.lower() for word in ("book", "label")), f"{path.name} defines {node.name}"


def test_the_chunk_reads_parquet_itself_and_does_not_list_table_folders():
    for path in ROOT.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        heads = {name.split(".")[0] for name in imports(path)}
        assert "pandas" not in heads
        assert "pyiceberg" not in heads
        for call in ("to_arrow", "to_pandas", "to_arrow_batch_reader"):
            assert f".{call}(" not in text, f"{path.name} calls {call}"
        assert "data/" not in text
    chunk = (ROOT / "chunk.py").read_text(encoding="utf-8")
    assert ".iter_batches(" in chunk
    catalog = (ROOT / "catalog.py").read_text(encoding="utf-8")
    assert "snapshots" in catalog
    assert [name for name in _calls(ROOT / "chunk.py") if "sort" in name] == []


def test_there_is_no_shell_entry():
    for path in ROOT.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "__main__" not in text
        assert not {"argparse", "click", "sys"} & {name.split(".")[0] for name in imports(path)}
    assert not (ROOT / "__main__.py").exists()


def _calls(path: Path) -> list[str]:
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call):
            target = node.func
            names.append(target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", ""))
    return names
