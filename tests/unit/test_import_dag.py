"""AST-enforced module architecture and strict acyclic import DAG verification."""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
WEAVE_ROOT = SRC_ROOT / "weave"

SUBPACKAGES: frozenset[str] = frozenset(
    {
        "types",
        "paths",
        "sandbox",
        "connectors",
        "tasks",
        "agents",
        "lab",
        "cli",
        "web",
    }
)


def _module_identity(py_file: Path, src_root: Path = SRC_ROOT) -> tuple[str, bool]:
    """Return `(dotted_module_name, is_package_init)` for a `.py` file under `src_root`."""
    rel = py_file.relative_to(src_root).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        return ".".join(parts[:-1]), True
    return ".".join(parts), False


def _extract_internal_imports(
    source: str,
    *,
    module_name: str,
    is_package_init: bool,
    filename: str = "<string>",
) -> set[str]:
    """Extract every `weave` / `weave.*` import target (including relative & function-local)."""
    tree = ast.parse(source, filename=filename)
    pkg_parts = module_name.split(".") if is_package_init else module_name.split(".")[:-1]
    targets: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == "weave" or name.startswith("weave."):
                    targets.add(name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                mod = node.module or ""
                if mod == "weave" or mod.startswith("weave."):
                    targets.add(mod)
                    for alias in node.names:
                        if alias.name != "*":
                            targets.add(f"{mod}.{alias.name}")
            else:
                up_steps = node.level - 1
                if up_steps > len(pkg_parts):
                    continue
                base_parts = pkg_parts[: len(pkg_parts) - up_steps]
                mod_parts = node.module.split(".") if node.module else []
                resolved_parts = [*base_parts, *mod_parts]
                if not resolved_parts:
                    continue
                resolved = ".".join(resolved_parts)
                if resolved == "weave" or resolved.startswith("weave."):
                    targets.add(resolved)
                    for alias in node.names:
                        if alias.name != "*":
                            targets.add(f"{resolved}.{alias.name}")
    return targets


def _scan_weave_imports() -> dict[str, set[str]]:
    """AST-scan every `.py` file under `src/weave/` into `{module_name: {imported_targets}}`."""
    mapping: dict[str, set[str]] = {}
    for py_file in sorted(WEAVE_ROOT.rglob("*.py")):
        mod_name, is_pkg = _module_identity(py_file)
        source = py_file.read_text(encoding="utf-8")
        mapping[mod_name] = _extract_internal_imports(
            source,
            module_name=mod_name,
            is_package_init=is_pkg,
            filename=str(py_file),
        )
    return mapping


def _subpackage_of(target: str) -> str | None:
    if target == "weave":
        return None
    if not target.startswith("weave."):
        return None
    sub = target.split(".", 2)[1]
    return sub if sub in SUBPACKAGES else None


def _matches_prefix(target: str, prefix: str) -> bool:
    return target == prefix or target.startswith(prefix + ".")


def _find_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """Detect all directed cycles in `graph` via deterministic 3-color DFS."""
    white, gray, black = 0, 1, 2
    color: dict[str, int] = {node: white for node in graph}
    stack: list[str] = []
    cycles: list[list[str]] = []

    def _dfs(node: str) -> None:
        color[node] = gray
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt not in color:
                continue
            state = color[nxt]
            if state == gray:
                start_idx = stack.index(nxt)
                cycles.append([*stack[start_idx:], nxt])
            elif state == white:
                _dfs(nxt)
        stack.pop()
        color[node] = black

    for node in sorted(graph):
        if color[node] == white:
            _dfs(node)
    return cycles


def test_ast_scanner_detects_relative_and_function_local_imports() -> None:
    """Self-verify the AST import scanner catches relative, aliased, and function-local imports."""
    sample = """
from ..connectors import colab
from ..tasks.seq2function import TASK

def hidden() -> None:
    import weave.agents.freehand_api as fa
    from . import ledger
    _ = (colab, TASK, fa, ledger)
"""
    found = _extract_internal_imports(
        sample,
        module_name="weave.lab.engine",
        is_package_init=False,
    )
    assert "weave.connectors.colab" in found
    assert "weave.tasks.seq2function" in found
    assert "weave.agents.freehand_api" in found
    assert "weave.lab.ledger" in found


def test_weave_types_and_paths_have_zero_internal_imports() -> None:
    """`weave.types` and `weave.paths` are pure leaf modules with zero `weave.*` imports."""
    imports = _scan_weave_imports()
    assert "weave.types" in imports
    assert "weave.paths" in imports

    assert imports["weave.types"] == set(), (
        "weave.types must import ZERO internal weave modules, found: "
        f"{sorted(imports['weave.types'])}"
    )
    assert imports["weave.paths"] == set(), (
        "weave.paths must import ZERO internal weave modules, found: "
        f"{sorted(imports['weave.paths'])}"
    )


def test_weave_lab_imports_zero_concrete_tasks_connectors_or_agents() -> None:
    """`weave.lab` core must stay domain/connector/harness-agnostic via protocols & registries."""
    imports = _scan_weave_imports()
    forbidden_prefixes = (
        "weave.tasks.seq2function",
        "weave.tasks.seq2initiation",
        "weave.connectors.colab",
        "weave.connectors.ssh",
        "weave.connectors.local",
        "weave.connectors.local_gpu",
        "weave.connectors.slurm",
        "weave.agents.freehand_api",
        "weave.agents.cli_harnesses",
        "weave.agents.providers",
        "weave.cli",
        "weave.web",
    )
    # Bare package roots re-export concrete implementations; `weave.lab` must import `.base`,
    # `.registry`, `.stats`, or `.sync` explicitly rather than importing package roots.
    forbidden_exact_roots = frozenset({"weave.tasks", "weave.connectors", "weave.agents"})

    violations: list[str] = []
    for mod_name, targets in sorted(imports.items()):
        if not _matches_prefix(mod_name, "weave.lab"):
            continue
        for target in sorted(targets):
            if target in forbidden_exact_roots:
                violations.append(f"{mod_name} imports concrete-reexporting root {target}")
            for bad in forbidden_prefixes:
                if _matches_prefix(target, bad):
                    violations.append(
                        f"{mod_name} imports forbidden concrete/upper module {target}"
                    )

    assert not violations, "weave.lab architectural boundary violations:\n" + "\n".join(violations)


def test_lower_layers_never_import_upper_layers() -> None:
    """Lower subpackages (`sandbox`, `tasks`, `connectors`, `agents`, `web`) cannot reach upward."""
    imports = _scan_weave_imports()

    forbidden_by_pkg: dict[str, tuple[str, ...]] = {
        "sandbox": (
            "weave.tasks",
            "weave.connectors",
            "weave.agents",
            "weave.lab",
            "weave.web",
            "weave.cli",
        ),
        "tasks": ("weave.connectors", "weave.agents", "weave.lab", "weave.web", "weave.cli"),
        "connectors": ("weave.tasks", "weave.agents", "weave.lab", "weave.web", "weave.cli"),
        "agents": ("weave.tasks", "weave.connectors", "weave.lab", "weave.web", "weave.cli"),
        "web": (
            "weave.cli",
            "weave.lab.engine",
            "weave.tasks.seq2function",
            "weave.tasks.seq2initiation",
        ),
    }

    violations: list[str] = []
    for mod_name, targets in sorted(imports.items()):
        src_pkg = _subpackage_of(mod_name)
        if src_pkg not in forbidden_by_pkg:
            continue
        for target in sorted(targets):
            for bad in forbidden_by_pkg[src_pkg]:
                if _matches_prefix(target, bad):
                    violations.append(f"{mod_name} ({src_pkg}) -> forbidden import {target}")

    assert not violations, "Layer direction violations:\n" + "\n".join(violations)


def test_subpackage_and_module_import_graph_is_strict_dag() -> None:
    """All `weave` subpackages and Python modules must form a strict cycle-free DAG."""
    imports = _scan_weave_imports()

    # 1. Subpackage-level graph across the 9 architectural subpackages.
    pkg_graph: dict[str, set[str]] = {pkg: set() for pkg in SUBPACKAGES}
    for mod_name, targets in imports.items():
        src_pkg = _subpackage_of(mod_name)
        if src_pkg is None:
            continue
        for target in targets:
            dst_pkg = _subpackage_of(target)
            if dst_pkg is not None and dst_pkg != src_pkg:
                pkg_graph[src_pkg].add(dst_pkg)

    pkg_cycles = _find_cycles(pkg_graph)
    assert not pkg_cycles, f"Subpackage import cycles detected: {pkg_cycles}"

    # 2. Module-level graph across every `.py` module under `src/weave/`.
    known_modules = set(imports)
    mod_graph: dict[str, set[str]] = {mod: set() for mod in known_modules}
    for mod_name, targets in imports.items():
        for target in targets:
            # Resolve imported symbols (`weave.foo.Bar`) to their defining module (`weave.foo`).
            resolved: str | None = None
            cur = target
            while cur:
                if cur in known_modules:
                    resolved = cur
                    break
                if "." not in cur:
                    break
                cur = cur.rsplit(".", 1)[0]
            if resolved is not None and resolved != mod_name:
                mod_graph[mod_name].add(resolved)

    mod_cycles = _find_cycles(mod_graph)
    assert not mod_cycles, f"Module-level import cycles detected: {mod_cycles}"
