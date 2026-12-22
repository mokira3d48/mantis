"""Check that the code follows the rules of the project.

    rule 3: a function has at most 16 instructions
    rule 4: the variables are declared at the top of a function
    rule 5: every function, class and method has a docstring
    messages: the code in "src" never uses "print", because loguru writes them

An "instruction" is one Python statement, including the statements inside
loops and conditions. The docstring is not counted. A variable is "declared"
when it is assigned in the first block of assignments of its function. The
variables of a "for", of a "with" and of an unpacking loop declare themselves.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted([*(ROOT / "src").glob("*.py"), *(ROOT / "tests").glob("*.py")])
SOURCES = [path for path in FILES if path.parent.name == "src"]
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def body_of(node: ast.AST) -> list:
    """Give the statements of a function, without its docstring."""
    body: list = node.body

    return body[1:] if ast.get_docstring(node) is not None else body


def functions_of(path: Path) -> list:
    """Give all the functions and methods written in a file."""
    tree: ast.AST = ast.parse(path.read_text(encoding="utf-8"))

    return [node for node in ast.walk(tree) if isinstance(node, FUNCTIONS)]


def count_statements(node: ast.AST) -> int:
    """Count the statements of a function, however deep they are."""
    statements: list = [
        child for statement in body_of(node) for child in ast.walk(statement)
        if isinstance(child, ast.stmt)
    ]

    return len(statements)


def assigned_names(statement: ast.stmt) -> set:
    """Give the names that an assignment writes."""
    targets: list = []

    if isinstance(statement, ast.Assign):
        targets = statement.targets
    elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
        targets = [statement.target]
    return {
        child.id for target in targets for child in ast.walk(target)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
    }


def declared_names(node: ast.AST) -> set:
    """Give the parameters and the names of the first block of assignments."""
    arguments: ast.arguments = node.args
    names: set = {item.arg for item in
                  [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]}
    statement: ast.stmt

    for statement in body_of(node):
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            break
        names |= assigned_names(statement)
    return names


def late_names(node: ast.AST) -> set:
    """Give the names which are assigned without being declared at the top."""
    written: set = {
        name for child in ast.walk(node) if isinstance(child, ast.stmt)
        for name in assigned_names(child)
    }

    return written - declared_names(node)


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.name)
def test_functions_are_short(path: Path) -> None:
    """No function has more than 16 instructions."""
    long_ones: dict = {
        node.name: count_statements(node) for node in functions_of(path)
        if count_statements(node) > 16
    }

    assert not long_ones


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.name)
def test_variables_are_declared_at_the_top(path: Path) -> None:
    """Every variable appears in the first block of its function."""
    late: dict = {node.name: late_names(node) for node in functions_of(path) if late_names(node)}

    assert not late


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.name)
def test_everything_has_a_docstring(path: Path) -> None:
    """Every module, function, class and method explains what it does."""
    tree: ast.AST = ast.parse(path.read_text(encoding="utf-8"))
    missing: list = [
        getattr(node, "name", path.name) for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, *FUNCTIONS))
        and ast.get_docstring(node) is None
    ]

    assert not missing


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.name)
def test_messages_do_not_use_print(path: Path) -> None:
    """The screen is written by loguru and by the progress bars only."""
    tree: ast.AST = ast.parse(path.read_text(encoding="utf-8"))
    calls: list = [
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "print"
    ]

    assert not calls
