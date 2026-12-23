"""What the released routes import: the table commands, the SHELXL route and the drop-in.

The modules reachable from their entry modules by static imports (function-level and
``TYPE_CHECKING`` imports included, and the ``__init__`` of every package on the way, which
Python runs first) hold no module of ``formfactory.refine``.
"""

import ast
from pathlib import Path

import formfactory

PACKAGE = Path(formfactory.__file__).parent
ENTRIES = (
    "formfactory._cli.tsc",
    "formfactory._cli.fab",
    "formfactory._cli.dropin",
    "formfactory._cli.configure",
    "formfactory.model",
)


def _modules():
    modules = {}
    for path in PACKAGE.rglob("*.py"):
        parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
        modules[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return modules


def _with_packages(name, modules):
    parts = name.split(".")
    return {".".join(parts[:i]) for i in range(1, len(parts) + 1)} & modules.keys()


def _imports(name, modules):
    path = modules[name]
    package = name.split(".") if path.name == "__init__.py" else name.split(".")[:-1]
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = ".".join(package[: len(package) - node.level + 1] + [base] * bool(base))
            found |= {base} | {f"{base}.{alias.name}" for alias in node.names}
    return set().union(*(_with_packages(f, modules) for f in found if f in modules))


def reachable():
    """The modules the entry modules import, directly or through others, with their packages."""
    modules = _modules()
    seen, todo = set(), set().union(*(_with_packages(e, modules) for e in ENTRIES))
    while todo:
        name = todo.pop()
        seen.add(name)
        todo |= _imports(name, modules) - seen
    return {name: modules[name] for name in seen}


def test_the_released_routes_import_no_refine_module():
    assert not [name for name in reachable() if name.startswith("formfactory.refine")]


def test_no_module_imports_a_private_name_from_another_subpackage():
    found = set()
    for path in PACKAGE.rglob("*.py"):
        module = path.relative_to(PACKAGE)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("formfactory."):
                other = node.module.split(".")[1]
                found |= {
                    (str(module), alias.name)
                    for alias in node.names
                    if alias.name.startswith("_") and other != module.parts[0]
                }
    assert not found
