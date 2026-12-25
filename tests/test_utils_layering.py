"""Keep shared utilities independent of business modules."""

import ast
from importlib.util import resolve_name
from pathlib import Path


def test_shared_utils_and_sibling_modules_do_not_import_business_modules():
    src = Path(__file__).resolve().parents[1] / "src"
    violations = []
    for layer in ("utils", "modules"):
        for path in (src / "fivccliche" / layer).rglob("*.py"):
            relative = path.relative_to(src)
            package = ".".join(relative.parent.parts)
            owner = relative.parts[2] if layer == "modules" and len(relative.parts) > 3 else None
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    base = resolve_name("." * node.level + (node.module or ""), package)
                    names = [f"{base}.{alias.name}" for alias in node.names]
                else:
                    continue
                for name in names:
                    parts = name.split(".")
                    if parts[:2] != ["fivccliche", "modules"]:
                        continue
                    if owner is None or len(parts) < 3 or parts[2] != owner:
                        violations.append(f"{relative}:{node.lineno}: {name}")
    assert not violations, "\n".join(violations)
