"""The rules of this code base that reading the code can check (the others are
in AGENTS.md): who may start a process, call the model, match an agent's regex,
touch the workspace by path or insert HTML. A new place that breaks one fails
here, with the reason; a place that's right to is added to the rule's list.

Standalone: `python -m tests.test_code_rules`.
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent / "taskgenie"


@dataclass
class Rule:
    """Only the places in `only` (a file, or "file:function") may make a call
    that `what` matches (`subprocess.run`; `.write_text` for any object's), of
    the files `where` it applies."""

    name: str
    what: str
    why: str
    only: set[str] = field(default_factory=set)
    where: str = ""


RULES = [
    Rule(
        "starting a process",
        r"subprocess\.(run|call|Popen|check_\w+|getoutput|getstatusoutput)"
        r"|asyncio\.create_subprocess_\w+|os\.(system|popen|fork|exec\w+|spawn\w+)"
        r"|(\w+\.)?stdio_client",
        "What an agent wrote or chose runs only in the runner: start it with "
        "tools/work.py's `_run_argv`, or `runner_argv` for something kept running.",
        {
            "execd.py",  # the runner, and its client
            "tools/work.py:_run_confined",
            "tools/jobs.py:_start_job",
            "mcp_client.py:_hold",
            "tools/matcher.py:start",  # no agent's code: a regex, held to a limit
            "versions.py:_run",  # git, as only this file runs it
        },
    ),
    Rule(
        "asking the model",
        r"LLM\.chat|.*\.completions\.create",
        "Every call goes through the queue, and an agent's through `Agent._in_line`, "
        "or a pause waits for its turn in line.",
        {
            "agent.py:ask",
            "archivist.py:_summarize",
            "narrator.py:_ask",  # (in the background lane; it holds by itself)
        },
    ),
    Rule(
        "a file by its path",
        r".*\.(read|write)_(text|bytes)|.*\.(rglob|glob|touch|unlink|rename|iterdir)"
        r"|open|os\.(walk|open|replace|rename|remove|unlink|mkdir|makedirs|rmdir)"
        r"|shutil\.(?!which$)\w+|tempfile\.\w+",
        "The workspace and scratch change under you (agents' code can swap any folder "
        "for a link): go through tools/work.py's `_safe_open`, `replace_safe`, "
        "`_make_dirs`, `_remove_safe`, `walk_files`.",
        {
            # What those are made of.
            "tools/work.py:_open_dir",
            "tools/work.py:_safe_open",
            "tools/work.py:_replace_with",
            "tools/work.py:_remove_safe",
            "tools/matcher.py:_serve",  # /proc/self
        },
        where=r"tools/|(agent|context|archivist|images|check|prompts)\.py",
    ),
    Rule(
        "a file written in two steps",
        r"tempfile\.(NamedTemporaryFile|mkstemp)|os\.replace",
        "TaskGenie's own files are written whole or not at all: "
        "`session._atomic_write_text`.",
        {
            "session.py:_atomic_write_bytes",
            "tools/work.py:_replace_with",
            "runner.py:export_project",  # a zip, made as it's written
        },
    ),
    Rule(
        "a run's result made by hand",
        r"RunResult",
        "`Agent._result` adds the compactions its manager is told about.",
        {"agent.py:_result"},
    ),
]


@dataclass
class Call:
    file: str
    function: str
    line: int
    name: str
    node: ast.Call

    def __str__(self) -> str:
        return f"{self.file}:{self.line} ({self.function}): {self.name}"


def _files() -> Iterator[tuple[str, ast.Module]]:
    for path in sorted(CODE.rglob("*.py")):
        name = path.relative_to(CODE).as_posix()
        yield name, ast.parse(path.read_text(encoding="utf-8"))


def _calls(name: str, tree: ast.AST, function: str = "") -> Iterator[Call]:
    """Every call in `tree`, with the innermost function it's in."""
    for node in ast.iter_child_nodes(tree):
        inside = function
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            inside = node.name
        if isinstance(node, ast.Call):
            called = " ".join(ast.unparse(node.func).split())
            yield Call(name, inside, node.lineno, called, node)
        yield from _calls(name, node, inside)


def _broken(rule: Rule, calls: list[Call]) -> list[str]:
    return [
        str(c)
        for c in calls
        if re.match(rule.where, c.file)
        and re.fullmatch(rule.what, c.name, re.DOTALL)
        and not {c.file, f"{c.file}:{c.function}"} & rule.only
    ]


def test_only_the_right_places_do_what_needs_care() -> None:
    calls = [c for name, tree in _files() for c in _calls(name, tree)]
    for rule in RULES:
        bad = _broken(rule, calls)
        assert not bad, f"{rule.name}:\n  " + "\n  ".join(bad) + f"\n{rule.why}"
        # A place on the list that no longer does it would let a new one by.
        used = {
            place
            for c in calls
            if re.fullmatch(rule.what, c.name, re.DOTALL)
            for place in (c.file, f"{c.file}:{c.function}")
        }
        assert rule.only <= used, f"{rule.name}: not there: {rule.only - used}"
    print("[only_the_right_places_do_what_needs_care] OK")


def test_an_agents_regex_is_never_matched_here() -> None:
    """A pattern that isn't written in the code is an agent's, or could be: a
    match can't be interrupted, and stops every session while it runs."""
    bad = []
    for name, tree in _files():
        for c in _calls(name, tree):
            if not re.fullmatch(r"re\.(?!escape$)\w+", c.name) or not c.node.args:
                continue
            pattern = c.node.args[0]
            fixed = isinstance(pattern, ast.Constant | ast.JoinedStr | ast.BinOp)
            if fixed or "re.escape(" in ast.unparse(pattern):
                continue
            if f"{name}:{c.function}" != "tools/matcher.py:_serve":
                bad.append(f"{c}({ast.unparse(pattern)})")
    assert not bad, "a regex from elsewhere:\n  " + "\n  ".join(bad)
    print("[an_agents_regex_is_never_matched_here] OK")


def test_an_agents_status_changes_with_its_event() -> None:
    """Set any other way, the page never hears of it."""
    tree = dict(_files())["agent.py"]
    setters = {
        f.name
        for f in ast.walk(tree)
        if isinstance(f, ast.FunctionDef | ast.AsyncFunctionDef)
        for node in ast.walk(f)
        if isinstance(node, ast.Assign | ast.AugAssign | ast.AnnAssign)
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Attribute) and target.attr == "status"
    }
    assert setters <= {"_set_status", "_rehydrate_one", "__init__"}, setters
    print("[an_agents_status_changes_with_its_event] OK")


def test_the_page_shows_text_as_text() -> None:
    """HTML goes into the page in two places, both a report that
    `artifacts.render_markdown` made (no raw HTML). Anything else an agent
    wrote is text."""
    found = []
    for path in sorted((CODE / "web" / "static" / "js").glob("*.js")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for what in re.findall(
                r"dangerouslySetInnerHTML=\$\{\{ __html: ([\w.]+) \}\}"
                r"|((?:inner|outer)HTML|insertAdjacentHTML|document\.write|srcdoc)",
                line,
            ):
                found.append((path.name, what[0] or f"{what[1]} (line {n})"))
    assert found == [("app.js", "e.html"), ("app.js", "htmlBody")], found
    print("[the_page_shows_text_as_text] OK")


def test_the_rules_notice() -> None:
    """The scan itself: each kind of call is seen, wherever it hides."""
    code = """
import subprocess
def f(p):
    def g():
        return [subprocess.run(x) for x in p]
    p.parent.write_text("x")
    open(p)
    session.LLM.chat
    return lambda: LLM.chat(p)
class C:
    async def h(self):
        await (await self.client()).chat.completions.create(a=1)
        return RunResult(kind="done")
"""
    calls = list(_calls("tools/new.py", ast.parse(code)))
    broken = {rule.name: _broken(rule, calls) for rule in RULES}
    assert [len(broken[r.name]) for r in RULES] == [1, 2, 2, 0, 1], broken
    assert "(g)" in broken["starting a process"][0], broken
    print("[the_rules_notice] OK")


def main() -> int:
    test_only_the_right_places_do_what_needs_care()
    test_an_agents_regex_is_never_matched_here()
    test_an_agents_status_changes_with_its_event()
    test_the_page_shows_text_as_text()
    test_the_rules_notice()
    print("All code-rule tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
