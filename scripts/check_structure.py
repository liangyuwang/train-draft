#!/usr/bin/env python3
"""Check repository structure from source text, without importing its packages.

Only the Python standard library is used. Compilation produces code objects in
memory; no inspected module, task, example, test, or training action is executed.
"""
from __future__ import annotations

import argparse
import ast
import builtins
from dataclasses import dataclass, field
from importlib.util import resolve_name
import os
from pathlib import Path
import sys
import symtable
import tokenize
from typing import Iterable


PACKAGE = "tierweave"
# Import roots of optional native integrations. Extend alongside the migration map.
CUDA_LIBRARIES = frozenset({
    "cuda", "cupy", "deep_ep", "deep_gemm", "fla", "flash_attn", "flash_comm",
    "flashinfer", "liger_kernel", "scattermoe", "sonicmoe", "transformer_engine", "triton",
})
COALESCING_HOOKS = frozenset({"_coalescing_manager", "_CoalescingManager"})
LAYERS = {
    "core": frozenset({"core"}),
    "resharding": frozenset({"core", "resharding"}),
    "communication": frozenset({"core", "communication"}),
    "runtime": frozenset({"core", "communication", "runtime"}),
    "orchestration": frozenset({"core", "communication", "resharding", "runtime", "orchestration"}),
    "compiler": frozenset({"core", "compiler"}),
    "benchmarking": frozenset({"core", "benchmarking"}),
    "modeling": frozenset({"core", "communication", "modeling"}),
    "inference": frozenset({"core", "resharding", "communication", "runtime", "orchestration", "compiler", "modeling", "inference", "configuration"}),
    "training": frozenset({"core", "resharding", "communication", "runtime", "orchestration", "compiler", "modeling", "training", "configuration"}),
    "configuration": frozenset({"core", "configuration"}),
}
# Cross-feature imports only; a declared feature may always import itself.
# Contracts and resolution share feature ownership, so this is not a package
# DAG (e.g. state uses policy contracts; policy resolves state metadata).
# Concrete module cycles are still rejected independently below.
TRAINING_DEPENDENCIES = {
    "checkpointing": frozenset({"state", "optimizers"}),
    "optimizers": frozenset(),
    "adapters": frozenset({"optimizers", "policy"}),
    "state": frozenset({"optimizers", "policy"}),
    "pipeline": frozenset({"state"}),
    "planning": frozenset({"optimizers", "pipeline", "state"}),
    "policy": frozenset({"adapters", "optimizers", "state"}),
    "compilation": frozenset({"adapters", "optimizers", "pipeline", "policy", "state"}),
    "engine": frozenset({"adapters", "compilation", "optimizers", "pipeline", "policy", "state"}),
    "inspection": frozenset({"adapters", "compilation", "engine", "optimizers", "pipeline", "policy", "state"}),
}
TRAINING_FACADES = frozenset({"tierweave.training", "tierweave.training.contracts"})
IGNORED_DIRECTORIES = frozenset({
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "node_modules", "build", "dist",
})
TEXT_SUFFIXES = frozenset({".py", ".md", ".rst", ".toml", ".yaml", ".yml", ".json", ".txt"})
IMPLICIT_GLOBALS = frozenset({
    "__name__", "__file__", "__package__", "__doc__", "__builtins__",
    "__loader__", "__spec__", "__cached__", "__annotations__", "__path__",
})


@dataclass(frozen=True, order=True)
class Diagnostic:
    path: str
    line: int
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.code}: {self.message}"


@dataclass
class Report:
    diagnostics: list[Diagnostic] = field(default_factory=list)
    python_files: int = 0
    text_files: int = 0
    project_modules: int = 0
    project_imports: int = 0
    dependency_edges: int = 0
    checked_global_scopes: int = 0

    @property
    def ok(self) -> bool:
        return not self.diagnostics


@dataclass
class Source:
    path: Path
    relative_path: str
    text: str
    tree: ast.Module
    module: str | None
    is_package: bool
    bindings: set[str]
    declared_exports: tuple[str, ...] | None
    star_imports: list[str] = field(default_factory=list)


def _top_level_nodes(tree: ast.AST) -> Iterable[ast.AST]:
    """Include module control blocks, but do not enter functions or classes."""
    for child in ast.iter_child_nodes(tree):
        yield child
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            yield from _top_level_nodes(child)


def _assignment_names(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        return set().union(*(_assignment_names(item) for item in node.elts))
    if isinstance(node, ast.Starred):
        return _assignment_names(node.value)
    return set()


def _bindings(tree: ast.Module) -> set[str]:
    names = set()
    for node in _top_level_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.update(alias.asname or alias.name for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names


def _static_exports(tree: ast.Module) -> tuple[str, ...] | None:
    """Resolve ordinary literal __all__ declarations without evaluating code.

    An absent or dynamically computed declaration is unknown, not an assertion
    that the module exports nothing. Explicit named imports do not require a
    name to appear in __all__; Python reserves that list for star imports.
    """
    values: dict[str, tuple[str, ...] | None] = {}

    def strings(node: ast.AST | None) -> tuple[str, ...] | None:
        if isinstance(node, (ast.Tuple, ast.List)):
            if all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.elts):
                return tuple(item.value for item in node.elts)
        if isinstance(node, ast.Name):
            return values.get(node.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = strings(node.left), strings(node.right)
            if left is not None and right is not None:
                return left + right
        return None

    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            for target in targets:
                for name in _assignment_names(target):
                    values[name] = strings(node.value)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            prior, extra = values.get(node.target.id), strings(node.value)
            values[node.target.id] = prior + extra if isinstance(node.op, ast.Add) and prior is not None and extra is not None else None
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            function = node.value.func
            if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name):
                # Mutation is not interpreted by this static checker.
                values[function.value.id] = None
    return values.get("__all__")


def _import_base(source: Source, node: ast.ImportFrom) -> str | None:
    if not node.level:
        return node.module
    if source.module is None:
        return None
    package = source.module if source.is_package else source.module.rpartition(".")[0]
    parts = package.split(".")
    if node.level > len(parts):
        raise ValueError("relative import escapes the project package")
    parent = ".".join(parts[:len(parts) - node.level + 1])
    return f"{parent}.{node.module}" if node.module else parent


def _layer(module: str) -> str:
    # The top-level initializer is restricted to core exports.
    return module.split(".")[1] if "." in module else "core"


def _parents(module: str) -> tuple[str, ...]:
    parts = module.split(".")
    return tuple(".".join(parts[:index]) for index in range(1, len(parts)))


def _cycles(edges: dict[str, set[str]]) -> list[tuple[str, ...]]:
    """Return one concrete import cycle per strongly connected component."""
    serial = 0
    indices: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    active: set[str] = set()
    components: list[set[str]] = []

    def visit(node: str) -> None:
        nonlocal serial
        indices[node] = low[node] = serial
        serial += 1
        stack.append(node)
        active.add(node)
        for target in sorted(edges[node]):
            if target not in indices:
                visit(target)
                low[node] = min(low[node], low[target])
            elif target in active:
                low[node] = min(low[node], indices[target])
        if low[node] == indices[node]:
            component = set()
            while True:
                member = stack.pop()
                active.remove(member)
                component.add(member)
                if member == node:
                    break
            if len(component) > 1 or node in edges[node]:
                components.append(component)

    for node in sorted(edges):
        if node not in indices:
            visit(node)
    result = []
    for component in components:
        start = min(component)

        def find(node: str, path: tuple[str, ...]) -> tuple[str, ...] | None:
            for target in sorted(edges[node] & component):
                if target == start:
                    return (*path, start)
                if target not in path:
                    found = find(target, (*path, target))
                    if found is not None:
                        return found
            return None

        cycle = find(start, (start,))
        if cycle is not None:
            result.append(cycle)
    return result


def _source_paths(root: Path) -> Iterable[Path]:
    for directory, children, names in os.walk(root):
        children[:] = sorted(name for name in children if name not in IGNORED_DIRECTORIES)
        for name in sorted(names):
            yield Path(directory) / name


def _undefined_globals(source: Source) -> tuple[list[tuple[int, str]], int]:
    """Use Python's scope analysis, without resolving or importing any values.

    A local class binding and a closure's free variable are not global lookups.
    Conversely, an unqualified name in a method does not resolve through class
    attributes, so symtable correctly treats that as a global lookup. Future
    annotation evaluation is not simulated by this check.
    """
    root = symtable.symtable(source.text, source.relative_path, "exec")
    tables = []

    def collect(table: symtable.SymbolTable) -> None:
        tables.append(table)
        for child in table.get_children():
            collect(child)

    collect(root)
    known = set(source.bindings) | set(dir(builtins)) | IMPLICIT_GLOBALS
    for table in tables:
        for symbol in table.get_symbols():
            # Include match/capture bindings and explicit global assignments
            # performed by initializer functions. Their execution order cannot
            # be proved by this source-level name check.
            if (table is root or symbol.is_global()) and (symbol.is_assigned() or symbol.is_imported()):
                known.add(symbol.get_name())
    scopes = {
        (node.lineno, node.name): node for node in ast.walk(source.tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    findings = []
    for table in tables:
        for symbol in table.get_symbols():
            if not symbol.is_referenced() or not symbol.is_global() or symbol.get_name() in known:
                continue
            name = symbol.get_name()
            scope = scopes.get((table.get_lineno(), table.get_name()), source.tree)
            references = [node.lineno for node in ast.walk(scope)
                          if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load)]
            line = min(references, default=max(table.get_lineno(), 1))
            label = "module" if table is root else f"{table.get_type()} {table.get_name()!r}"
            findings.append((line, f"{label} references undefined global {name!r}; add its import or definition"))
    return findings, len(tables)


def check_repository(root: Path) -> Report:
    root = root.resolve()
    package_root = root / PACKAGE
    report = Report()

    def error(path: str, line: int, code: str, message: str) -> None:
        report.diagnostics.append(Diagnostic(path, line, code, message))

    if not (package_root / "__init__.py").is_file():
        error(f"{PACKAGE}/__init__.py", 1, "layout", "project package initializer is missing")
    if package_root.is_dir():
        for path in sorted(package_root.iterdir()):
            if path.name in IGNORED_DIRECTORIES:
                continue
            if path.is_dir():
                if path.name not in LAYERS:
                    error(path.relative_to(root).as_posix(), 1, "layout", f"undeclared layer {path.name!r}; add only implemented architecture layers")
                elif not (path / "__init__.py").is_file():
                    error(path.relative_to(root).as_posix(), 1, "layout", "layer package needs an explicit __init__.py")
            elif path.suffix == ".py" and path.name != "__init__.py":
                error(path.relative_to(root).as_posix(), 1, "layout", "implementation modules must live inside a declared layer package")

    sources = []
    modules: dict[str, Source] = {}
    for path in _source_paths(root):
        relative = path.relative_to(root)
        if not path.is_file():
            continue
        # Both workload code and experiment data live outside production modules.
        if relative.parts[0] == PACKAGE and relative.parts[:2] != (PACKAGE, "benchmarking"):
            if any("benchmark" in part.lower() for part in relative.parts):
                error(relative.as_posix(), 1, "layout",
                      "keep benchmark workloads and experiment files in examples/benchmarking/")
        if path.suffix not in TEXT_SUFFIXES and path.name != ".gitignore":
            continue
        name = relative.as_posix()
        try:
            if path.suffix == ".py":
                with tokenize.open(path) as stream:
                    text = stream.read()
            else:
                text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError, SyntaxError) as exc:
            error(name, 1, "read", str(exc))
            continue
        report.text_files += 1
        for number, line in enumerate(text.splitlines(), 1):
            if line.rstrip(" \t") != line:
                error(name, number, "whitespace", "trailing spaces or tabs")
        if text and not text.endswith("\n"):
            error(name, len(text.splitlines()), "whitespace", "missing final newline")
        if path.suffix != ".py":
            continue
        report.python_files += 1
        try:
            tree = ast.parse(text, filename=name)
            compile(tree, name, "exec", dont_inherit=True)
        except (SyntaxError, ValueError) as exc:
            error(name, getattr(exc, "lineno", None) or 1, "syntax", str(exc))
            continue
        module = None
        is_package = path.name == "__init__.py"
        if relative.parts[0] == PACKAGE:
            parts = list(relative.with_suffix("").parts)
            if is_package:
                parts.pop()
            module = ".".join(parts)
        source = Source(path, name, text, tree, module, is_package, _bindings(tree), _static_exports(tree))
        sources.append(source)
        if module is not None:
            if module in modules:
                error(name, 1, "module", f"duplicate module identity {module!r}")
            modules[module] = source
    report.project_modules = len(modules)
    edges: dict[str, set[str]] = {module: set() for module in modules}
    edge_locations: dict[tuple[str, str], tuple[str, int]] = {}
    checked_layers: set[tuple[str, str, int]] = set()
    pending_names: list[tuple[Source, ast.ImportFrom, str, str]] = []

    def check_import_root(source: Source, target: str | None, line: int) -> bool:
        # Repository tools are external callers. They have no nodes in the
        # package dependency graph, so check this boundary before filtering.
        root_name, _, child = (target or "").partition(".")
        if source.module is not None and root_name in {"benchmarks", "examples", "scripts"}:
            error(source.relative_path, line, "layer",
                  f"{source.module} cannot depend on repository tools: {target}")
        if source.module is not None and (root_name == "torch" or root_name in CUDA_LIBRARIES):
            layer = _layer(source.module)
            owner = f"{PACKAGE}/{layer}/backends/"
            namespace = child.partition(".")[0]
            if not source.relative_path.startswith(owner):
                if root_name == "torch" and layer == "benchmarking" and namespace in {"cuda", "distributed"}:
                    error(source.relative_path, line, "benchmark-backend", f"Keep native {target} access in {owner}")
                elif root_name in CUDA_LIBRARIES or namespace == "cuda" or child.rpartition(".")[2] in COALESCING_HOOKS:
                    error(source.relative_path, line, "cuda-backend", f"Keep native {target} access in {owner}")
        return root_name == PACKAGE

    def dependency(source: Source, target: str, line: int) -> None:
        if source.module is None or target not in modules:
            return
        if (source.module.startswith("tierweave.inference.")
                and not source.module.startswith("tierweave.inference.adapters.")
                and source.module != "tierweave.inference.adapters"
                and not (source.module == "tierweave.inference.backends.computation" and (
                    target.startswith("tierweave.modeling.backends.")
                    or target == "tierweave.modeling.gpt.components.utils"))
                and (target == "tierweave.modeling" or target.startswith("tierweave.modeling."))):
            error(source.relative_path, line, "inference-layer",
                  "model discovery and component admission belong in inference.adapters")
        # Check the explicitly imported module, not its implicit initializers:
        # every leaf import loads training's public facade as a Python ancestor.
        # Facades may aggregate implementations, but feature code must import
        # the owner directly. Feature __init__.py files are not exempt.
        if (source.module.startswith("tierweave.training.")
                and source.module not in TRAINING_FACADES
                and (target == "tierweave.training" or target.startswith("tierweave.training."))):
            owner = source.module.split(".")[2]
            if target in TRAINING_FACADES:
                error(source.relative_path, line, "training-layer",
                      f"training.{owner} cannot depend on aggregate facade {target}; import the owning module")
            else:
                destination_owner = target.split(".")[2]
                allowed = TRAINING_DEPENDENCIES.get(owner)
                if allowed is None or (destination_owner != owner and destination_owner not in allowed):
                    error(source.relative_path, line, "training-layer",
                          f"training.{owner} cannot depend on training.{destination_owner}: {target}; "
                          "cross-feature dependencies must be declared in TRAINING_DEPENDENCIES")
        # Importing an external package child first executes its initializers.
        # Ancestor initializers of the importing module are already active;
        # adding them unconditionally creates false cycles for normal reexports.
        active_packages = set(_parents(source.module))
        if source.is_package:
            active_packages.add(source.module)
        targets = (target, *(parent for parent in _parents(target) if parent not in active_packages))
        for destination in targets:
            if destination not in modules:
                continue
            edges[source.module].add(destination)
            edge_locations.setdefault((source.module, destination), (source.relative_path, line))
            source_layer, target_layer = _layer(source.module), _layer(destination)
            identity = (source.module, target_layer, line)
            if (source_layer in LAYERS and target_layer not in LAYERS[source_layer]
                    and identity not in checked_layers):
                checked_layers.add(identity)
                error(source.relative_path, line, "layer", f"{source_layer} cannot depend on {target_layer}: {destination}")

    for source in sources:
        loader_names = {"__import__": "__import__"}
        importlib_names = {"importlib"}
        builtin_names = {"builtins"}
        torch_names = {"torch", "torch_module"}
        production = source.module is not None and _layer(source.module) != "benchmarking"
        for node in ast.walk(source.tree):
            if production:
                # Leave backend settings such as torch.backends.cudnn.benchmark alone.
                if ((isinstance(node, ast.Name) and node.id == "benchmark_mode")
                        or (isinstance(node, ast.Attribute) and node.attr == "benchmark_mode")
                        or (isinstance(node, (ast.arg, ast.keyword)) and node.arg == "benchmark_mode")
                        or (isinstance(node, ast.Constant) and node.value in ("benchmark_mode", "benchmark.json"))):
                    error(source.relative_path, node.lineno, "benchmark",
                          "Production code cannot select a benchmark mode or consume the suite manifest")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "importlib":
                        importlib_names.add(alias.asname or alias.name)
                    elif alias.name == "builtins":
                        builtin_names.add(alias.asname or alias.name)
                    elif alias.name == "torch":
                        torch_names.add(alias.asname or alias.name)
                    if check_import_root(source, alias.name, node.lineno):
                        report.project_imports += 1
                        if alias.name not in modules:
                            error(source.relative_path, node.lineno, "import", f"module {alias.name!r} does not exist")
                        else:
                            dependency(source, alias.name, node.lineno)
            elif isinstance(node, ast.ImportFrom):
                if node.module in {"importlib", "builtins"} and not node.level:
                    for alias in node.names:
                        if alias.name == "__import__" or (node.module == "importlib" and alias.name == "import_module"):
                            loader_names[alias.asname or alias.name] = alias.name
                try:
                    base = _import_base(source, node)
                except ValueError as exc:
                    error(source.relative_path, node.lineno, "import", str(exc))
                    continue
                if base in {"torch", "torch.distributed.distributed_c10d"}:
                    for alias in node.names:
                        if base == "torch" or alias.name in COALESCING_HOOKS:
                            check_import_root(source, f"{base}.{alias.name}", node.lineno)
                if not check_import_root(source, base, node.lineno):
                    continue
                report.project_imports += 1
                if base not in modules:
                    error(source.relative_path, node.lineno, "import", f"module {base!r} does not exist")
                    continue
                for alias in node.names:
                    child = f"{base}.{alias.name}"
                    if alias.name != "*" and child in modules and modules[base].is_package:
                        dependency(source, child, node.lineno)
                    else:
                        dependency(source, base, node.lineno)
                        if alias.name == "*":
                            source.star_imports.append(base)
                        else:
                            pending_names.append((source, node, base, alias.name))

        def loader_kind(function: ast.AST) -> str | None:
            if isinstance(function, ast.Name):
                return loader_names.get(function.id)
            if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name):
                owner = function.value.id
                if owner in importlib_names and function.attr in {"__import__", "import_module"}:
                    return function.attr
                if owner in builtin_names and function.attr == "__import__":
                    return function.attr
            return None

        def call_argument(node: ast.Call, position: int, name: str) -> ast.AST | None:
            if len(node.args) > position:
                return node.args[position]
            return next((keyword.value for keyword in node.keywords if keyword.arg == name), None)

        def resolved_import(node: ast.Call, loader: str) -> tuple[str | None, str | None]:
            argument = call_argument(node, 0, "name")
            if not isinstance(argument, ast.Constant) or not isinstance(argument.value, str):
                return None, "dynamic module targets must be literal"
            value = argument.value
            if loader == "__import__":
                level = call_argument(node, 4, "level")
                if level is not None and (not isinstance(level, ast.Constant) or level.value != 0):
                    return None, "relative __import__ targets require a statically resolved import_module declaration"
            if not value.startswith("."):
                return value, None
            package_node = call_argument(node, 1, "package")
            package = None
            if isinstance(package_node, ast.Constant) and isinstance(package_node.value, str):
                package = package_node.value
            elif (isinstance(package_node, ast.Name) and package_node.id == "__package__"
                  and source.module is not None and "__package__" not in source.bindings):
                package = source.module if source.is_package else source.module.rpartition(".")[0]
            if not package:
                return None, "relative dynamic imports require a literal package or the source module's unmodified __package__"
            try:
                return resolve_name(value, package), None
            except (ImportError, ValueError) as failure:
                return None, f"invalid relative dynamic import: {failure}"

        # Check direct namespace access after collecting aliases. Only the
        # immediate owner matters: torch.version.cuda is ordinary metadata.
        for node in ast.walk(source.tree):
            owner = attribute = None
            if isinstance(node, ast.Attribute):
                owner, attribute = node.value, node.attr
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id == "getattr" and len(node.args) >= 2
                  and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
                owner, attribute = node.args[0], node.args[1].value
            if attribute in {"cuda", "distributed"} and isinstance(owner, ast.Name) and owner.id in torch_names:
                check_import_root(source, f"torch.{attribute}", node.lineno)
            elif attribute in COALESCING_HOOKS:
                check_import_root(source, f"torch.distributed.distributed_c10d.{attribute}", node.lineno)
            # Dynamic imports obey the same layer rules as ordinary imports.
            if not isinstance(node, ast.Call) or not (loader := loader_kind(node.func)):
                continue
            target, resolution_error = resolved_import(node, loader)
            if source.module is not None and resolution_error is not None:
                error(source.relative_path, node.lineno, "dynamic-import", resolution_error)
            if target == "torch" and loader == "__import__":
                names = call_argument(node, 3, "fromlist")
                if isinstance(names, (ast.List, ast.Tuple)):
                    for item in names.elts:
                        if isinstance(item, ast.Constant):
                            check_import_root(source, f"torch.{item.value}", node.lineno)
            if not check_import_root(source, target, node.lineno):
                continue
            if target not in modules:
                error(source.relative_path, node.lineno, "import", f"module {target!r} does not exist")
                continue
            dependency(source, target, node.lineno)
            # __import__("tierweave", fromlist=["benchmarking"]) can load
            # a child without naming it in the first argument.
            if loader != "__import__" or source.module is None or not modules[target].is_package:
                continue
            names = call_argument(node, 3, "fromlist")
            if names is None or (isinstance(names, ast.Constant) and names.value is None):
                continue
            if not isinstance(names, (ast.List, ast.Tuple)) or not all(
                    isinstance(item, ast.Constant) and isinstance(item.value, str) for item in names.elts):
                error(source.relative_path, node.lineno, "dynamic-import",
                      "project __import__ fromlist must be a literal list or tuple of names")
                continue
            for item in names.elts:
                dependency(source, f"{target}.{item.value}", node.lineno)

    # Resolve star-import bindings to a fixed point. Ordinary explicit reexports
    # are already bindings, and their own import statements are checked above.
    changed = True
    while changed:
        changed = False
        for source in sources:
            for base in source.star_imports:
                imported = modules[base]
                exported = set(imported.declared_exports) if imported.declared_exports is not None else {
                    name for name in imported.bindings if not name.startswith("_")
                }
                additional = exported - source.bindings
                if additional:
                    source.bindings.update(additional)
                    changed = True
    for source, node, base, name in pending_names:
        if name not in modules[base].bindings and name not in IMPLICIT_GLOBALS:
            error(source.relative_path, node.lineno, "import-name", f"{base!r} does not define or explicitly reexport {name!r}")
    for source in modules.values():
        undefined, scope_count = _undefined_globals(source)
        report.checked_global_scopes += scope_count
        for line, message in undefined:
            error(source.relative_path, line, "undefined-global", message)
        if source.declared_exports is not None:
            for name in source.declared_exports:
                if name not in source.bindings and f"{source.module}.{name}" not in modules:
                    error(source.relative_path, 1, "export", f"__all__ names undefined export {name!r}")
        top_nodes = tuple(_top_level_nodes(source.tree))
        import_module_names = {"__import__"}
        importlib_names = {"importlib"}
        for node in top_nodes:
            if isinstance(node, ast.ImportFrom) and node.module == "importlib":
                import_module_names.update(alias.asname or alias.name for alias in node.names if alias.name == "import_module")
            elif isinstance(node, ast.Import):
                importlib_names.update(alias.asname or alias.name for alias in node.names if alias.name == "importlib")
        for node in top_nodes:
            roots = ()
            if isinstance(node, ast.Import):
                roots = tuple(alias.name.partition(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                roots = (node.module.partition(".")[0],)
            elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                argument = node.args[0].value
                function = node.func
                loader = (isinstance(function, ast.Name) and function.id in import_module_names) or (
                    isinstance(function, ast.Attribute) and function.attr == "import_module"
                    and isinstance(function.value, ast.Name) and function.value.id in importlib_names)
                if loader and isinstance(argument, str):
                    roots = (argument.partition(".")[0],)
            if "torch" in roots:
                error(source.relative_path, node.lineno, "eager-torch", "defer PyTorch imports into runtime functions")
            if not CUDA_LIBRARIES.isdisjoint(roots):
                error(source.relative_path, node.lineno, "eager-kernel", "defer optional kernels until selection")
    report.dependency_edges = sum(len(targets) for targets in edges.values())
    for cycle in _cycles(edges):
        path, line = edge_locations[cycle[0], cycle[1]]
        error(path, line, "import-cycle", " -> ".join(cycle) + " (including package initializer dependencies)")
    report.diagnostics = sorted(set(report.diagnostics))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="repository root (defaults to the script's parent repository)")
    arguments = parser.parse_args(argv)
    report = check_repository(arguments.root)
    for diagnostic in report.diagnostics:
        print(diagnostic)
    state = "PASS" if report.ok else "FAIL"
    print(f"{state}: {report.python_files} Python files checked by in-memory AST/compile; "
          f"{report.project_modules} project modules; {report.project_imports} project imports; "
          f"{report.dependency_edges} dependency edges; {report.checked_global_scopes} global scopes; "
          f"{report.text_files} text files; "
          f"{len(report.diagnostics)} errors. No project code executed.")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
