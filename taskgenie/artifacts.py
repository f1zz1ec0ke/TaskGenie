"""Final-answer artifact writer.

On task completion, save the CEO's report to three on-disk forms inside the
session directory:
- final.md   -- the report verbatim (already markdown)
- final.html -- markdown rendered to a self-contained HTML page
- final.json -- structured record (task, report, stats, agent tree, history)

Plus an optional --output PATH copy in a user-chosen location, with the
format inferred from the file extension.
"""

from __future__ import annotations

import datetime as _dt
import html as _htmllib
import json
import shutil
from pathlib import Path
from typing import Any

from taskgenie.agent import Agent
from taskgenie.session import Session, _atomic_write_text

_HTML_CSS = """\
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       max-width: 760px; margin: 2.5em auto; padding: 0 1em;
       line-height: 1.55; color: #1d1d1f; }
h1, h2, h3 { line-height: 1.25; margin-top: 1.6em; }
h1 { border-bottom: 1px solid #ddd; padding-bottom: 0.3em; }
code { background: #f4f4f5; padding: 0.15em 0.4em; border-radius: 3px;
       font-size: 0.92em; }
pre  { background: #f4f4f5; padding: 1em; border-radius: 6px;
       overflow-x: auto; font-size: 0.9em; }
pre code { background: none; padding: 0; }
blockquote { border-left: 3px solid #ddd; margin: 1em 0;
             padding-left: 1em; color: #555; }
table { border-collapse: collapse; }
th, td { border: 1px solid #ddd; padding: 0.4em 0.7em; }
hr  { border: none; border-top: 1px solid #ddd; margin: 2em 0; }
.taskgenie-meta { color: #888; font-size: 0.85em; margin-bottom: 2em;
                  border-bottom: 1px dashed #ddd; padding-bottom: 1em; }
"""


def render_markdown(text: str) -> str:
    """Markdown -> HTML. Raw HTML in the source is escaped (`html: False`) and
    markdown-it's link validation drops javascript:/vbscript:/data: URLs, so
    the output is safe to show agent-written text in the web UI.

    Images aren't rendered (their alt text is): an `<img>` loads as soon as
    the report is shown, so `![](/api/export)` in an agent's report would
    make your browser call the UI's own API, with your cookie. Links open in
    a new tab, so following one never navigates the UI away."""
    try:
        from markdown_it import MarkdownIt

        md = MarkdownIt("commonmark", {"breaks": True, "html": False}).enable(
            ["table", "strikethrough"]
        )

        def image(
            _renderer: Any, tokens: Any, idx: int, _options: Any, _env: Any
        ) -> str:
            token = tokens[idx]
            alt = "".join(child.content for child in token.children or []) or "image"
            return f'<span class="md-image">[{_htmllib.escape(alt)}]</span>'

        def link_open(
            renderer: Any, tokens: Any, idx: int, options: Any, env: Any
        ) -> str:
            token = tokens[idx]
            token.attrSet("target", "_blank")
            token.attrSet("rel", "noopener noreferrer")
            return str(renderer.renderToken(tokens, idx, options, env))

        md.add_render_rule("image", image)
        md.add_render_rule("link_open", link_open)
        return str(md.render(text))
    except Exception:  # noqa: BLE001 -- fall back to <pre>; never lose the report
        # Fall back to escaped <pre> so we never lose the report.
        return f"<pre>{_htmllib.escape(str(text))}</pre>"


def _wrap_html(title: str, body_html: str, meta: dict[str, str]) -> str:
    meta_html = " &middot; ".join(
        f"<span><b>{_htmllib.escape(k)}:</b> {_htmllib.escape(v)}</span>"
        for k, v in meta.items()
    )
    return (
        "<!doctype html>\n"
        "<html lang='en'><head><meta charset='utf-8'>"
        # Agent-written content: nothing loads from anywhere (a remote image
        # in a prompt-injected report would leak data on open).
        "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; "
        "style-src 'unsafe-inline'; img-src data:\">"
        f"<title>{_htmllib.escape(title)}</title>"
        f"<style>{_HTML_CSS}</style></head><body>"
        f"<div class='taskgenie-meta'>{meta_html}</div>"
        f"{body_html}"
        "</body></html>"
    )


def _safe_jsonable(obj: Any) -> Any:
    """Recursively coerce obj into a JSON-serialisable form.

    The strict `json` module rejects:
      - dict keys that aren't str/int/float/bool/None (e.g. tuple)
      - values like bytes, datetime, set, dataclass instances

    Real runs have surfaced "keys must be str, ... not tuple" failures
    when something deep in the stats/agent tree has a non-string key.
    Rather than crash the whole final.json write and lose the bundle,
    sanitise: stringify problematic keys, recurse through containers,
    fall back to `repr()` for anything else exotic. The lossy
    conversion is preferable to losing the artifact.
    """
    # Primitives JSON natively supports.
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            # Stringify EVERY non-str key explicitly so we don't rely on
            # json's silent coercion. Without this, `{True: 'a', 'true': 'b'}`
            # and `{1: 'a', '1': 'b'}` collide on the JSON side (both keys
            # serialize to the same string) and one value is silently
            # dropped. Better to make the coercion visible.
            if isinstance(k, str):
                safe_k = k
            elif k is None:
                safe_k = "null"
            elif isinstance(k, bool):
                safe_k = "true" if k else "false"
            elif isinstance(k, (int, float)):
                safe_k = str(k)
            else:
                safe_k = repr(k)
            out[safe_k] = _safe_jsonable(v)
        return out
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_safe_jsonable(x) for x in obj]
    # Last resort: stringify so json.dumps doesn't blow up.
    try:
        return str(obj)
    except Exception:  # noqa: BLE001 -- an arbitrary __str__ can raise anything
        return repr(obj)


def _last_report(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") != "assistant" or not isinstance(m.get("tool_calls"), list):
            continue
        for tc in m["tool_calls"]:
            fn = tc.get("function", {})
            if fn.get("name") != "complete":
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            report = args.get("report") if isinstance(args, dict) else None
            return str(report or m.get("content") or "")
    return ""


def _agent_tree(ceo: Agent) -> list[dict[str, Any]]:
    """Snapshot every agent: id, name, role, status, parent, follow_ups, report."""
    nodes: list[dict[str, Any]] = []
    for a in ceo.org.agents.values():
        # The agent's report: from its last `complete` -- the last one, even
        # if its report was the message's text (then no `report` argument:
        # the scan went on to an older assignment's report).
        report = _last_report(a.messages)
        nodes.append(
            {
                "id": a.id,
                "name": a.name,
                "role_type": a.role_type,
                "status": a.status,
                "depth": a.depth,
                "parent_id": a.parent.id if a.parent else None,
                "child_ids": [c.id for c in a.children],
                "follow_ups": list(a.follow_ups),
                "blocker_reason": a.blocker_reason,
                "blocker_needs": a.blocker_needs,
                "report": report,
            }
        )
    return nodes


# Reports' HTML made by render_report (the event says so: a log written
# before the runner had its own container -- agents' code could write it --
# gets rendered again, not trusted).
REPORT_HTML_VERSION = 2


def report_excerpt(text: str) -> str:
    """The report as the chat shows it: cut at a line (a table or list
    isn't cut mid-row) after 1500 characters."""
    return text if len(text) <= 1500 else text[:1500].rsplit("\n", 1)[0]


def render_report(text: str) -> tuple[str, str]:
    """The report's HTML and its excerpt's (raw HTML off). Slow for a long
    report (a second or more for a megabyte): in a thread, once."""
    return render_markdown(text or "_(no answer)_"), render_markdown(
        report_excerpt(text)
    )


def final_snapshot(ceo: Agent) -> dict[str, Any]:
    """What write_final needs of the live agents, read where they live (the
    session's loop): write_final runs in a thread while agents may still
    change."""
    return {"agents": _agent_tree(ceo), "ceo_follow_ups": list(ceo.follow_ups)}


def write_final(
    session: Session,
    ceo: Agent | dict[str, Any],
    report: str,
    stats: dict[str, Any] | None,
    extra_output: Path | None = None,
) -> dict[str, Path]:
    """Write final.{md,html,json} into the session dir.

    If extra_output is given, also writes a copy there with format inferred
    from its extension (.md, .html, or .json; anything else gets .md
    appended).

    Returns {format: path} for every artifact written, so the caller can
    print the paths.
    """
    # The live CEO (from the loop), or what final_snapshot read of it.
    snap = ceo if isinstance(ceo, dict) else final_snapshot(ceo)
    session_dir = session.root_dir
    session_dir.mkdir(parents=True, exist_ok=True)

    md_path = session_dir / "final.md"
    html_path = session_dir / "final.html"
    json_path = session_dir / "final.json"

    _atomic_write_text(md_path, report or "(no answer)\n")

    meta = {
        "task": session.data.task[:120],
        "session": session.session_id,
        "completed": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    html_body = render_markdown(report or "_(no answer)_")
    html_doc = _wrap_html(
        title=f"TaskGenie — {session.data.task[:60]}",
        body_html=html_body,
        meta=meta,
    )
    _atomic_write_text(html_path, html_doc)

    bundle: dict[str, Any] = {
        "task": session.data.task,
        "session_id": session.session_id,
        "started_at": session.data.started_at,
        "completed_at": meta["completed"],
        "report": report,
        "stats": stats or {},
        "ceo_follow_ups": snap["ceo_follow_ups"],
        "agents": snap["agents"],
        "history": list(session.data.history),
    }
    _atomic_write_text(
        json_path, json.dumps(_safe_jsonable(bundle), indent=2, default=str)
    )

    paths: dict[str, Path] = {"md": md_path, "html": html_path, "json": json_path}

    if extra_output is not None:
        dest = Path(extra_output).expanduser()
        suffix = dest.suffix.lower()
        if suffix == ".html":
            dest.write_text(html_doc, encoding="utf-8")
        elif suffix == ".json":
            dest.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            if not suffix:
                dest = dest.with_suffix(".md")
            shutil.copyfile(md_path, dest)
        paths["extra"] = dest

    return paths
