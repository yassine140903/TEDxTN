"""Helpers for the two report notebooks: show the project's real code, and start its long steps behind a flag.

`show_code` reads the source file as text (it never imports it), so the notebooks can show the training code on a
machine without torch, and what they show is always the code that really runs.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _named_node(tree: ast.Module, name: str, path: str) -> ast.stmt:
    """The top-level function, class or assignment called `name`."""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return node
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node
    raise KeyError(f"{path}: no top-level definition called {name!r}")


def _docstring_lines(node: ast.stmt) -> set[int]:
    """Line numbers of every docstring inside `node` (its own and those of its methods)."""
    lines: set[int] = set()
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n) is not None and len(n.body) > 1:
            lines |= set(range(n.body[0].lineno, n.body[0].end_lineno + 1))
    return lines


def code_of(path: str, name: str, start: str | None = None, stop: str | None = None) -> tuple[str, int, int]:
    """(source, first line, last line) of the top-level definition `name` in the repo file `path`.

    Docstrings are left out: the notebooks explain the code in French next to it. With `start` / `stop`, only the
    lines from the first one containing `start` up to (not including) the next one containing `stop`, unindented.
    """
    text = (REPO_ROOT / path).read_text(encoding="utf-8")
    lines = text.splitlines()
    node = _named_node(ast.parse(text), name, path)
    first, last = node.lineno, node.end_lineno
    if start is not None:
        hits = [i for i in range(first, last + 1) if start in lines[i - 1]]
        if not hits:
            raise KeyError(f"{path}: {start!r} is not in {name}")
        first = hits[0]
    if stop is not None:
        hits = [i for i in range(first + 1, last + 1) if stop in lines[i - 1]]
        if not hits:
            raise KeyError(f"{path}: {stop!r} is not in {name} after line {first}")
        last = hits[0] - 1
    skip = _docstring_lines(node)
    kept = [lines[i - 1] for i in range(first, last + 1) if i not in skip]
    while kept and not kept[-1].strip():
        kept.pop()
        last -= 1
    margin = len(kept[0]) - len(kept[0].lstrip())
    return "\n".join(line[margin:] if not line[:margin].strip() else line for line in kept), first, last


def show_code(path: str, *names: str, start: str | None = None, stop: str | None = None) -> None:
    """Display definitions of a repo file in the notebook, as highlighted code with file name and line numbers."""
    from IPython.display import HTML, display
    from pygments import highlight   # installed with IPython
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import PythonLexer

    for name in names:
        code, first, last = code_of(path, name, start, stop)
        # inline styles, so that it looks the same in Jupyter, VS Code and an HTML export, in a light or dark theme
        body = highlight(code, PythonLexer(), HtmlFormatter(noclasses=True, nowrap=True))
        display(HTML(f"<p><code>{path}</code>, <code>{name}</code> (lignes {first} à {last})</p>"
                     "<pre style='background:#f6f8fa;color:#24292f;padding:8px 12px;line-height:1.4;overflow-x:auto;"
                     f"font-family:monospace;font-size:12px;border-left:3px solid #8fb0dc'>{body}</pre>"))


class Launcher:
    """`lancer = Launcher(RUN_TRAINING)`, then `lancer("scripts/x.py", "--flag", "value")`.

    The command is always printed. It is run (from the repo root, with this Python) only if the flag is True; a command
    that fails stops the notebook.
    """

    def __init__(self, enabled: bool):
        self.enabled = enabled

    def __call__(self, *args: str) -> None:
        args = tuple(str(a) for a in args)
        print(("exécution : " if self.enabled else "non exécuté : ") + "python " + " ".join(args), flush=True)
        if not self.enabled:
            return
        with subprocess.Popen([sys.executable, *args], cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:   # a child's output does not reach the notebook by itself on every platform
                print(line, end="")
        if proc.returncode != 0:
            raise RuntimeError(f"la commande a échoué (code {proc.returncode}) : python {' '.join(args)}")
