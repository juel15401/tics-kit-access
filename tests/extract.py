"""Load functions out of the analysis scripts without running them.

The analysis scripts read sys.argv at module level, so they cannot be imported.
To test the code that actually ships -- rather than a copy of it that could drift --
this module parses a script with `ast`, keeps only its imports, module-level
constants and function definitions, and executes that subset in a fresh namespace.

Anything with a side effect (file reads, writes, prints) is left behind.
"""
from __future__ import annotations

import ast
import builtins
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent

# Module-level names that are plain data and safe to evaluate (no I/O).
_SAFE_CALLS = {"range", "list", "dict", "set", "tuple", "len", "radians", "sorted", "float", "int", "str",
               "abs", "min", "max", "sum", "zip", "enumerate",
               # pure string methods used to build constant keys
               "replace", "format", "join", "lower", "upper", "strip", "split"}


def _is_safe(node: ast.AST) -> bool:
    """True if evaluating this statement cannot touch the filesystem or argv."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            f = sub.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if name not in _SAFE_CALLS and not _is_numpy_attr(f):
                return False
        if isinstance(sub, ast.Name) and sub.id in {"sys", "open", "subprocess"}:
            return False
        if isinstance(sub, ast.Attribute) and sub.attr in {"argv", "read_csv", "read_excel", "read_file"}:
            return False
    return True


def _is_numpy_attr(f: ast.AST) -> bool:
    """Allow numpy constructors. pandas is excluded: pd.concat/pd.read_* consume I/O results."""
    return isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "np"


def _plain_targets(node: ast.stmt) -> list[str]:
    """Names assigned by a statement, but only when every target is a bare name.

    `sites["kits"] = ...` mutates an object built by I/O, so a subscript target
    disqualifies the statement.
    """
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    if isinstance(node, ast.AugAssign) and not isinstance(node.target, ast.Name):
        return []
    if not all(isinstance(t, ast.Name) for t in targets):
        return []
    return [t.id for t in targets]


def _free_names(node: ast.AST) -> set[str]:
    """Names a statement reads, ignoring attribute suffixes and comprehension vars."""
    bound = {g.target.id for sub in ast.walk(node) if isinstance(sub, ast.comprehension)
             for g in [sub] if isinstance(sub.target, ast.Name)}
    bound |= {a.arg for sub in ast.walk(node) if isinstance(sub, ast.Lambda) for a in sub.args.args}
    return {s.id for s in ast.walk(node) if isinstance(s, ast.Name)
            and isinstance(s.ctx, ast.Load) and s.id not in bound}


def load(script: str) -> dict:
    """Return a namespace holding the script's importable functions and constants.

    `script` is a path relative to the repository root, e.g. "kit_access/kit_volume_prep.py".
    Keeps imports, function definitions, and those module-level assignments that are
    pure data and whose inputs are already bound -- so nothing that reads a file runs.
    """
    src = (REPO / script).read_text()
    tree = ast.parse(src)
    keep: list[ast.stmt] = []
    bound: set[str] = set(dir(builtins)) | {"np", "pd", "sys", "json", "subprocess", "stats"}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            keep.append(node)
            for a in node.names:
                bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            keep.append(node)
            bound.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            names = _plain_targets(node)
            if names and _is_safe(node) and _free_names(node) <= bound:
                keep.append(node)
                bound |= set(names)
    mod = ast.Module(body=keep, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict = {"__name__": f"extracted::{script}"}
    exec(compile(mod, f"<extracted {script}>", "exec"), ns)  # noqa: S102 - our own repo's code
    return ns


if __name__ == "__main__":
    for s in ("kit_access/kit_volume_prep.py", "kit_access/kit_volume_models.py"):
        ns = load(s)
        fns = sorted(k for k, v in ns.items() if callable(v) and not k.startswith("_"))
        print(f"{s}: {fns}")
