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
LAYERS = {
    "core": frozenset({"core"}),
    "runtime": frozenset({"core", "runtime"}),
    "compiler": frozenset({"core", "compiler"}),
    "planning": frozenset({"core", "planning"}),
    "modeling": frozenset({"core", "modeling"}),
    "training": frozenset({"core", "runtime", "compiler", "modeling", "training", "configuration"}),
    "profiling": frozenset({"core", "profiling"}),
    "configuration": frozenset({"core", "configuration"}),
}
# These are migration facades, not permission for lower layers to depend on
# training. Their literal tables are validated, and internal users of a legacy
# name are rejected even when the facade's own layer would be allowed.
COMPATIBILITY_TARGETS = {
    "tierweave.core": frozenset({
        "tierweave.training.block_contracts", "tierweave.training.parameter_contracts",
        "tierweave.training.optimizer_contracts", "tierweave.training.schedule_contracts",
        "tierweave.training.precision_contracts", "tierweave.training.layout",
    }),
    "tierweave.core.blocks": frozenset({"tierweave.training.block_contracts", "tierweave.core.weights"}),
    "tierweave.core.parameters": frozenset({"tierweave.training.parameter_contracts"}),
    "tierweave.core.optimizer": frozenset({"tierweave.training.optimizer_contracts"}),
    "tierweave.core.schedules": frozenset({"tierweave.training.schedule_contracts"}),
    "tierweave.core.pipeline_layout": frozenset({"tierweave.training.schedule_contracts"}),
    "tierweave.core.precision": frozenset({"tierweave.training.precision_contracts"}),
    "tierweave.core.layout": frozenset({
        "tierweave.training.layout", "tierweave.core.storage", "tierweave.core.collectives",
    }),
    "tierweave.modeling": frozenset({"tierweave.training.adapters.functional"}),
    "tierweave.modeling.functional": frozenset({"tierweave.training.adapters.functional"}),
    "tierweave.planning": frozenset({
        "tierweave.training.planning", "tierweave.training.planning.profiles",
        "tierweave.training.planning.placement", "tierweave.training.planning.buckets",
        "tierweave.training.planning.virtual_pipeline", "tierweave.training.planning.cost_model",
    }),
    **{f"tierweave.planning.{name}": frozenset({f"tierweave.training.planning.{name}"})
       for name in ("profiles", "placement", "buckets", "virtual_pipeline", "cost_model")},
}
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
    compat_exports: dict[str, tuple[str, str]] = field(default_factory=dict)
    compat_line: int = 1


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


def _compatibility_declaration(source: Source) -> list[tuple[int, str]]:
    """Read the one allowed lazy-export spelling; never evaluate project code."""
    definitions = []
    for node in source.tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            if any("__compat_exports__" in _assignment_names(target) for target in targets):
                definitions.append(node)
    if not definitions:
        return []
    source.compat_line = definitions[0].lineno
    errors = []
    if source.module not in COMPATIBILITY_TARGETS:
        errors.append((source.compat_line, "compatibility exports are restricted to declared migration facades"))
    if len(definitions) != 1:
        errors.append((source.compat_line, "compatibility exports need one literal dictionary declaration"))
        return errors
    declaration = definitions[0]
    if not isinstance(declaration.value, ast.Dict):
        return [*errors, (declaration.lineno, "compatibility exports must be a literal dictionary")]
    names = []
    for key_node, value_node in zip(declaration.value.keys, declaration.value.values):
        try:
            name, target = ast.literal_eval(key_node), ast.literal_eval(value_node)
        except (ValueError, TypeError, SyntaxError):
            errors.append((declaration.lineno, "compatibility entries must be literal names and module/name pairs"))
            continue
        if (not isinstance(name, str) or not name.isidentifier()
                or not isinstance(target, tuple) or len(target) != 2
                or any(not isinstance(value, str) or not value for value in target)
                or not target[1].isidentifier()):
            errors.append((declaration.lineno, "compatibility entries require name: (absolute_module, attribute)"))
            continue
        if name in names:
            errors.append((declaration.lineno, f"duplicate compatibility export {name!r}"))
        names.append(name)
        if target[0] not in COMPATIBILITY_TARGETS.get(source.module, ()):
            errors.append((declaration.lineno, f"undeclared compatibility target {target[0]!r}"))
        if name in source.bindings:
            errors.append((declaration.lineno, f"compatibility export {name!r} shadows an ordinary binding"))
        source.compat_exports[name] = target
    resolver_names = set()
    for node in ast.walk(source.tree):
        if isinstance(node, ast.ImportFrom):
            try:
                base = _import_base(source, node)
            except ValueError:
                continue
            if base == "tierweave.core._compat":
                resolver_names.update(alias.asname or alias.name for alias in node.names if alias.name == "resolve")
    getters = [node for node in source.tree.body if isinstance(node, ast.FunctionDef) and node.name == "__getattr__"]
    valid_getter = False
    allowed_call = None
    if len(getters) == 1:
        getter = getters[0]
        body = list(getter.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            body.pop(0)
        if len(body) == 1 and isinstance(body[0], ast.Return):
            call = body[0].value
            if (len(getter.args.args) == 1 and isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name) and call.func.id in resolver_names
                    and len(call.args) == 2 and not call.keywords
                    and isinstance(call.args[0], ast.Name) and call.args[0].id == getter.args.args[0].arg
                    and isinstance(call.args[1], ast.Name) and call.args[1].id == "__compat_exports__"):
                valid_getter, allowed_call = True, call
    if not valid_getter:
        errors.append((declaration.lineno, "compatibility facade requires __getattr__(name) returning resolve(name, __compat_exports__)"))
    for node in ast.walk(source.tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in resolver_names and node is not allowed_call):
            errors.append((node.lineno, "compatibility resolution is allowed only in the facade's __getattr__"))
        if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in resolver_names
                and (allowed_call is None or node is not allowed_call.func)):
            errors.append((node.lineno, "compatibility resolver may not be used or aliased outside __getattr__"))
        if isinstance(node, ast.Name) and node.id == "__compat_exports__" and isinstance(node.ctx, (ast.Store, ast.Del)):
            if node.lineno != declaration.lineno:
                errors.append((node.lineno, "compatibility declarations may not be reassigned or deleted"))
        if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if isinstance(node.value, ast.Name) and node.value.id == "__compat_exports__":
                errors.append((node.lineno, "compatibility declarations may not be mutated"))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "__compat_exports__"):
            if node.func.attr not in {"keys", "values", "items", "get"}:
                errors.append((node.lineno, "compatibility declarations may not be mutated"))
    return errors


def _is_project(module: str | None) -> bool:
    return module == PACKAGE or bool(module and module.startswith(PACKAGE + "."))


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
        for line, message in _compatibility_declaration(source):
            error(name, line, "compatibility", message)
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

    for source in modules.values():
        for name, (target, attribute) in source.compat_exports.items():
            if target not in modules:
                error(source.relative_path, source.compat_line, "compatibility", f"target module {target!r} does not exist")
            elif attribute in modules[target].compat_exports:
                error(source.relative_path, source.compat_line, "compatibility", f"{name!r} must target its canonical definition, not another compatibility export")
            elif attribute not in modules[target].bindings:
                error(source.relative_path, source.compat_line, "compatibility", f"{target!r} does not define or explicitly reexport {attribute!r}")

    def dependency(source: Source, target: str, line: int) -> None:
        if source.module is None or target not in modules:
            return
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

    def compatibility_use(source: Source, module: str, name: str, line: int) -> None:
        target = modules[module].compat_exports.get(name) if module in modules else None
        if target is not None and source.module is not None:
            error(source.relative_path, line, "legacy-import",
                  f"implementation must import {target[1]!r} from {target[0]!r}, not legacy {module}.{name}")
            dependency(source, target[0], line)

    for source in sources:
        module_bindings: dict[str, str] = {}
        loader_names = {"__import__"}
        importlib_names = {"importlib"}
        for node in ast.walk(source.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "importlib":
                        importlib_names.add(alias.asname or alias.name)
                    if _is_project(alias.name):
                        module_bindings[alias.asname or alias.name.split(".")[0]] = (
                            alias.name if alias.asname else alias.name.split(".")[0])
                    if _is_project(alias.name):
                        report.project_imports += 1
                        if alias.name not in modules:
                            error(source.relative_path, node.lineno, "import", f"module {alias.name!r} does not exist")
                        else:
                            dependency(source, alias.name, node.lineno)
            elif isinstance(node, ast.ImportFrom):
                if node.module == "importlib" and not node.level:
                    loader_names.update(alias.asname or alias.name for alias in node.names if alias.name == "import_module")
                try:
                    base = _import_base(source, node)
                except ValueError as exc:
                    error(source.relative_path, node.lineno, "import", str(exc))
                    continue
                if not _is_project(base):
                    continue
                report.project_imports += 1
                if base not in modules:
                    error(source.relative_path, node.lineno, "import", f"module {base!r} does not exist")
                    continue
                for alias in node.names:
                    child = f"{base}.{alias.name}"
                    if alias.name != "*" and child in modules and modules[base].is_package:
                        module_bindings[alias.asname or alias.name] = child
                        dependency(source, child, node.lineno)
                    else:
                        dependency(source, base, node.lineno)
                        if alias.name == "*":
                            source.star_imports.append(base)
                            for name in modules[base].declared_exports or modules[base].compat_exports:
                                compatibility_use(source, base, name, node.lineno)
                        else:
                            pending_names.append((source, node, base, alias.name))
                            compatibility_use(source, base, alias.name, node.lineno)

        def is_loader_call(node: ast.AST) -> bool:
            if not isinstance(node, ast.Call):
                return False
            function = node.func
            return (isinstance(function, ast.Name) and function.id in loader_names) or (
                isinstance(function, ast.Attribute) and function.attr == "import_module"
                and isinstance(function.value, ast.Name) and function.value.id in importlib_names)

        def call_argument(node: ast.Call, position: int, name: str) -> ast.AST | None:
            if len(node.args) > position:
                return node.args[position]
            return next((keyword.value for keyword in node.keywords if keyword.arg == name), None)

        def resolved_import(node: ast.AST) -> tuple[str | None, str | None]:
            if not is_loader_call(node):
                return None, None
            argument = call_argument(node, 0, "name")
            if not isinstance(argument, ast.Constant) or not isinstance(argument.value, str):
                return None, "dynamic module targets must be literal; migration exports use the checked compatibility resolver"
            value = argument.value
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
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

        def literal_import(node: ast.AST) -> str | None:
            value, _ = resolved_import(node)
            return value if _is_project(value) else None

        def module_expression(node: ast.AST) -> str | None:
            if isinstance(node, ast.Name):
                return module_bindings.get(node.id)
            if isinstance(node, ast.Attribute):
                parent = module_expression(node.value)
                return f"{parent}.{node.attr}" if parent is not None else None
            return literal_import(node)

        # Explicit dynamic imports obey the same layer rules as ordinary
        # imports. The single compatibility resolver takes its target from the
        # checked declaration instead; it is never a blanket import exemption.
        for node in ast.walk(source.tree):
            target = literal_import(node)
            _, resolution_error = resolved_import(node)
            if (source.module is not None and source.module != "tierweave.core._compat"
                    and resolution_error is not None):
                error(source.relative_path, node.lineno, "dynamic-import", resolution_error)
            if target is not None:
                if target not in modules:
                    error(source.relative_path, node.lineno, "import", f"module {target!r} does not exist")
                else:
                    dependency(source, target, node.lineno)
                if source.module is not None and target == "tierweave.core._compat":
                    error(source.relative_path, node.lineno, "compatibility", "compatibility facades must import the resolver explicitly")
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                target = literal_import(node.value)
                if target is not None:
                    targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
                    for destination in targets:
                        if isinstance(destination, ast.Name):
                            module_bindings[destination.id] = target
        for node in ast.walk(source.tree):
            if isinstance(node, ast.Attribute):
                base = module_expression(node.value)
                if base is not None:
                    compatibility_use(source, base, node.attr, node.lineno)
                    if source.module is not None and base == "tierweave.core._compat":
                        error(source.relative_path, node.lineno, "compatibility", "compatibility resolver must be used through a checked facade declaration")
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
                  and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                  and isinstance(node.args[1].value, str)):
                base = module_expression(node.args[0])
                if base is not None:
                    compatibility_use(source, base, node.args[1].value, node.lineno)
                    if source.module is not None and base == "tierweave.core._compat":
                        error(source.relative_path, node.lineno, "compatibility", "compatibility resolver must be used through a checked facade declaration")
        if source.module is not None and source.module != "tierweave.core._compat":
            for node in ast.walk(source.tree):
                if isinstance(node, ast.ImportFrom):
                    try:
                        base = _import_base(source, node)
                    except ValueError:
                        continue
                    if base == "tierweave.core._compat" and not source.compat_exports:
                        error(source.relative_path, node.lineno, "compatibility", "only declared compatibility facades may import the resolver")
                    elif base == "tierweave.core" and any(alias.name == "_compat" for alias in node.names):
                        error(source.relative_path, node.lineno, "compatibility", "compatibility facades must import the resolver explicitly")
                elif isinstance(node, ast.Import) and any(alias.name == "tierweave.core._compat" for alias in node.names):
                    error(source.relative_path, node.lineno, "compatibility", "compatibility facades must import the resolver explicitly")

    # Resolve star-import bindings to a fixed point. Ordinary explicit reexports
    # are already bindings, and their own import statements are checked above.
    changed = True
    while changed:
        changed = False
        for source in sources:
            for base in source.star_imports:
                imported = modules[base]
                exported = set(imported.declared_exports) if imported.declared_exports is not None else {
                    name for name in imported.bindings | imported.compat_exports.keys() if not name.startswith("_")
                }
                additional = exported - source.bindings
                if additional:
                    source.bindings.update(additional)
                    changed = True
    for source, node, base, name in pending_names:
        if name not in modules[base].bindings and name not in modules[base].compat_exports and name not in IMPLICIT_GLOBALS:
            error(source.relative_path, node.lineno, "import-name", f"{base!r} does not define or explicitly reexport {name!r}")
    for source in modules.values():
        undefined, scope_count = _undefined_globals(source)
        report.checked_global_scopes += scope_count
        for line, message in undefined:
            error(source.relative_path, line, "undefined-global", message)
        if source.declared_exports is not None:
            for name in source.declared_exports:
                if name not in source.bindings and name not in source.compat_exports and f"{source.module}.{name}" not in modules:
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
            eager = False
            if isinstance(node, ast.Import):
                eager = any(alias.name == "torch" or alias.name.startswith("torch.") for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                eager = bool(not node.level and node.module and (node.module == "torch" or node.module.startswith("torch.")))
            elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                argument = node.args[0].value
                function = node.func
                loader = (isinstance(function, ast.Name) and function.id in import_module_names) or (
                    isinstance(function, ast.Attribute) and function.attr == "import_module"
                    and isinstance(function.value, ast.Name) and function.value.id in importlib_names)
                eager = bool(loader and isinstance(argument, str) and (argument == "torch" or argument.startswith("torch.")))
            if eager:
                error(source.relative_path, node.lineno, "eager-torch", "defer PyTorch imports into runtime functions")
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
