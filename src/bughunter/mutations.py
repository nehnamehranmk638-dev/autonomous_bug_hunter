"""Generate one edit at a time and keep only changes caught by existing tests."""

import ast
import random
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

from pydantic import BaseModel, Field

from bughunter.analysis.python import Project, body_nodes, definitions
from bughunter.mutation_runner import SuiteError


class Mutation(BaseModel):
    operator: str
    line: int
    column: int
    end_line: int
    end_column: int
    replacement: str

    def apply(self, source: str) -> str:
        # AST columns are UTF-8 byte offsets, even for non-ASCII input.
        lines = source.encode().splitlines(keepends=True)
        before = b"".join(lines[: self.line - 1]) + lines[self.line - 1][: self.column]
        after = lines[self.end_line - 1][self.end_column :] + b"".join(lines[self.end_line :])
        return before.decode() + "(" + self.replacement + ")" + after.decode()


class Case(BaseModel):
    function_id: str
    mutation: Mutation | None
    killing_tests: list[str] = Field(default_factory=list)


class Manifest(BaseModel):
    repo: str
    commit: str | None
    source_sha256: str
    seed: int
    attempted: int = 0
    cases: list[Case] = Field(default_factory=list)


def _changes(node: ast.AST) -> Iterator[tuple[str, str]]:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        yield "increment", str(node.value + 1)
        yield "decrement", str(node.value - 1)
    elif isinstance(node, ast.BoolOp):
        opposite = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        yield "swap_and_or", ast.unparse(ast.BoolOp(op=opposite, values=node.values))
        for i in range(len(node.values)):
            remaining = node.values[:i] + node.values[i + 1 :]
            expr = remaining[0] if len(remaining) == 1 else ast.BoolOp(op=node.op, values=remaining)
            yield "drop_condition", ast.unparse(expr)
    elif isinstance(node, ast.Compare) and len(node.ops) == 1:
        op = node.ops[0]
        if isinstance(op, (ast.Lt, ast.LtE)):
            flipped = ast.LtE() if isinstance(op, ast.Lt) else ast.Lt()
            yield (
                "flip_boundary",
                ast.unparse(
                    ast.Compare(left=node.left, ops=[flipped], comparators=node.comparators)
                ),
            )
        elif isinstance(op, (ast.Is, ast.IsNot)) and any(
            isinstance(x, ast.Constant) and x.value is None for x in [node.left, *node.comparators]
        ):
            yield "remove_none_check", str(isinstance(op, ast.IsNot))


def candidates(project: Project) -> Iterator[Case]:
    targets = {f.function_id for f in project.functions}
    for path, source in sorted(project.files.items()):
        for name, function in definitions(ast.parse(source)):
            key = f"{path}::{name}"
            if key not in targets:
                continue
            for statement in function.body:
                for node in body_nodes(statement):
                    if not isinstance(node, ast.expr):
                        continue
                    for operator, replacement in _changes(node):
                        assert node.end_lineno is not None and node.end_col_offset is not None
                        yield Case(
                            function_id=key,
                            mutation=Mutation(
                                operator=operator,
                                line=node.lineno,
                                column=node.col_offset,
                                end_line=node.end_lineno,
                                end_column=node.end_col_offset,
                                replacement=replacement,
                            ),
                        )


def case_files(project: Project, case: Case) -> dict[str, str]:
    """Expose just the case source and tests that did not give away the answer."""
    hidden = {test.split("::", 1)[0] for test in case.killing_tests}
    files = {p: source for p, source in project.files.items() if p not in hidden}
    if case.mutation:
        path = case.function_id.split("::", 1)[0]
        files[path] = case.mutation.apply(files[path])
    return files


def _write(folder: Path, path: str, source: str) -> None:
    target = folder / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8", newline="\n")
    target.chmod(0o644)


def run_mutations(
    project: Project,
    repo: str,
    commit: str | None,
    seed: int,
    suite: Callable[[Path], dict[str, str]],
    *,
    limit: int | None = None,
    controls: int = 1,
) -> Manifest:
    manifest = Manifest(repo=repo, commit=commit, seed=seed, source_sha256=project.digest())
    rng = random.Random(seed)
    options = list(candidates(project))
    rng.shuffle(options)
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        folder.chmod(0o755)
        for path, source in project.files.items():
            _write(folder, path, source)
        baseline = suite(folder)
        if "passed" not in baseline.values() or "failed" in baseline.values():
            raise SuiteError("The original suite must have a passing test and no failures.")
        for case in options[:limit]:
            path = case.function_id.split("::", 1)[0]
            assert case.mutation
            _write(folder, path, case.mutation.apply(project.files[path]))
            try:
                result = suite(folder)
            finally:
                _write(folder, path, project.files[path])
            manifest.attempted += 1
            if result.keys() != baseline.keys():
                continue
            case.killing_tests = sorted(
                test
                for test, state in baseline.items()
                if state == "passed" and result[test] == "failed"
            )
            if case.killing_tests:
                manifest.cases.append(case)

    # Pair controls with the original versions of functions whose changes were caught.
    tested = sorted({case.function_id for case in manifest.cases})
    for key in rng.sample(tested, min(controls, len(tested))):
        manifest.cases.append(Case(function_id=key, mutation=None))
    return manifest
