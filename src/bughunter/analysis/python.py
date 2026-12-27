"""Read Python as syntax trees without importing the target project."""

import ast
import hashlib
import os
import tokenize
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

Definition = ast.FunctionDef | ast.AsyncFunctionDef


class Function(BaseModel):
    function_id: str
    path: str
    qualified_name: str
    line: int
    signature: str
    type_hints: dict[str, str]
    docstring: str | None
    source: str
    imports: list[str]
    callers: list[str] = Field(default_factory=list)
    callees: list[str] = Field(default_factory=list)
    tests: list[str] = Field(default_factory=list)


@dataclass
class Project:
    files: dict[str, str]
    functions: list[Function]

    def digest(self) -> str:
        digest = hashlib.sha256()
        for path, source in sorted(self.files.items()):
            digest.update(f"{path}\0{source}\0".encode())
        return digest.hexdigest()


def _sources(root: Path) -> dict[str, str]:
    if not root.is_dir():
        raise ValueError("Choose an existing project directory.")
    files = {}
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(
            d
            for d in dirs
            if not d.startswith(".")
            and d not in {"__pycache__", "venv", "build", "dist", "node_modules", "site-packages"}
            and not (Path(folder) / d).is_symlink()
        )
        for name in sorted(names):
            path = Path(folder) / name
            if name.endswith(".py") and not path.is_symlink() and path.is_file():
                with tokenize.open(path) as stream:
                    files[path.relative_to(root).as_posix()] = stream.read()
    return files


def definitions(tree: ast.AST, prefix: str = "") -> Iterator[tuple[str, Definition]]:
    for child in ast.iter_child_nodes(tree):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = prefix + child.name
            if not isinstance(child, ast.ClassDef):
                yield name, child
            yield from definitions(child, name + ".")
        else:
            yield from definitions(child, prefix)


def body_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Keep nested scopes out of their parent's calls and mutation sites."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return
    yield node
    for child in ast.iter_child_nodes(node):
        yield from body_nodes(child)


def _module(path: str) -> str:
    return path.removeprefix("src/")[:-3].replace("/", ".").removesuffix(".__init__")


def _aliases(tree: ast.Module, path: str) -> dict[str, str]:
    aliases = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for item in node.names:
                first = item.name.split(".")[0]
                aliases[item.asname or first] = item.name if item.asname else first
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                package = path.removeprefix("src/").split("/")[: -node.level]
                module = ".".join([*package, module]).strip(".")
            for item in node.names:
                aliases[item.asname or item.name] = f"{module}.{item.name}".strip(".")
    return aliases


def _describe(path: str, name: str, node: Definition, source: str, imports: list[str]) -> Function:
    args = node.args
    params = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    hints = {p.arg: ast.unparse(p.annotation) for p in params if p and p.annotation}
    signature = f"{node.name}({ast.unparse(args)})"
    if node.returns:
        hints["return"] = ast.unparse(node.returns)
        signature += " -> " + hints["return"]
    if isinstance(node, ast.AsyncFunctionDef):
        signature = "async " + signature
    return Function(
        function_id=f"{path}::{name}",
        path=path,
        qualified_name=f"{_module(path)}.{name}",
        line=node.lineno,
        signature=signature,
        type_hints=hints,
        docstring=ast.get_docstring(node),
        source=ast.get_source_segment(source, node) or ast.unparse(node),
        imports=imports,
    )


def analyze(root: Path) -> Project:
    """Resolve direct local calls, imported aliases and self/cls methods."""
    return analyze_files(_sources(root))


def analyze_files(files: dict[str, str]) -> Project:
    """Rebuild function sources and test references from a case's visible files."""
    functions: dict[str, Function] = {}
    pending = []
    for path, source in files.items():
        tree = ast.parse(source, filename=path)
        aliases = _aliases(tree, path)
        imports = [ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        filename = Path(path).name
        test_file = filename.startswith("test_") or filename.endswith("_test.py")
        if filename == "conftest.py":
            continue
        for name, node in definitions(tree):
            if test_file and not node.name.startswith("test"):
                continue
            info = _describe(path, name, node, source, imports)
            if not test_file:
                functions[info.qualified_name] = info
            pending.append((info, node, aliases, test_file))

    for info, node, aliases, test_file in pending:
        for statement in node.body:
            for call in body_nodes(statement):
                if not isinstance(call, ast.Call):
                    continue
                target = ast.unparse(call.func)
                head, _, tail = target.partition(".")
                if head in aliases:
                    names = [aliases[head] + target[len(head) :]]
                elif head in {"self", "cls"}:
                    names = [info.qualified_name.rpartition(".")[0] + "." + tail]
                else:
                    names = [f"{info.qualified_name}.{target}", f"{_module(info.path)}.{target}"]
                callee = next((functions[n] for n in names if n in functions), None)
                if callee is None:
                    continue
                if test_file:
                    if info.function_id not in callee.tests:
                        callee.tests.append(info.function_id)
                elif info.function_id not in callee.callers:
                    callee.callers.append(info.function_id)
                    info.callees.append(callee.function_id)
    return Project(files, list(functions.values()))
