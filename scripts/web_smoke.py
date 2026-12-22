"""Browser smoke test of the web UI against the scripted model.

Starts scripts/demo_llm.py and `taskgenie --serve` on free ports (temp data
and project dirs), then drives a headless Chromium through a whole session:
sign in, start a task, answer the CEO's question, wait for the report, look
at the org chart (desktop and phone), Stats, Files and the Report, end the
session -- and fails on any console error.

    pip install playwright && python -m playwright install chromium
    python scripts/web_smoke.py [--artifacts DIR] [--headed]

Exit code 0 on success. On failure it saves a screenshot and the server
logs to the artifacts dir. No real model is used.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKEN = "smoke-test-token-0123456789abcdef"
_AGENT_COUNT_JS = "() => window.__tgGraph?.shown || 0"
# Lay out companies of 1,600 for a wide and a tall view, and hire a few more:
# everything inside its team's card, nothing on top of anything else, the shape
# of the view, and quick.
_BIG_CHART_JS = """async () => {
  const { buildTree, layout } = await import("/static/js/layout.js");
  const company = (leadEvery) => {
    const agents = new Map();
    const add = (parent) => {
      const id = `a${agents.size}`;
      agents.set(id, { id, parent_id: parent?.id || null, status: "working", children: [] });
      parent?.children.push(id);
      return agents.get(id);
    };
    const leads = [add(null)];
    let r = 7;
    while (agents.size < 1600) {
      r = (r * 1103515245 + 12345) % 2147483648;
      const a = add(leads[Math.floor((r / 2147483648) ** 1.5 * leads.length)]);
      if (agents.size % leadEvery === 0) leads.push(a);
    }
    return { agents, add, leads };
  };
  const problems = [];
  const check = (what, tree, plan) => {
    const inside = (b, c) => b.x >= c.x - 0.1 && b.y >= c.y + c.band - 0.1 && b.x + b.w <= c.x + c.w + 0.1 && b.y + b.h <= c.y + c.h + 0.1;
    const apart = (a, b) => a.x >= b.x + b.w - 0.1 || b.x >= a.x + a.w - 0.1 || a.y >= b.y + b.h - 0.1 || b.y >= a.y + a.h - 0.1;
    if (plan.boxes.size !== tree.order.length) problems.push(`${what}: ${plan.boxes.size} of ${tree.order.length} placed`);
    for (const [lead, kids] of tree.children) {
      const boxes = kids.map((k) => plan.boxes.get(k));
      if (!boxes.every((b) => inside(b, plan.boxes.get(lead)))) problems.push(`${what}: someone's outside ${lead}'s card`);
      if (!boxes.every((b, i) => boxes.slice(i + 1).every((c) => apart(b, c)))) problems.push(`${what}: agents overlap in ${lead}'s card`);
    }
  };
  for (const [name, w, h] of [["wide", 1200, 600], ["tall", 370, 600]]) {
    for (const leadEvery of [8, 40]) {
      const { agents, add, leads } = company(leadEvery);
      const opts = { rootId: "a0", showFired: true, collapsed: new Set() };
      const what = `${name}, a lead every ${leadEvery}`;
      const start = performance.now();
      let tree = buildTree(agents, opts);
      let plan = layout(tree, { w, h });
      const ms = performance.now() - start;
      check(what, tree, plan);
      if (ms > 1000) problems.push(`${what}: took ${Math.round(ms)} ms`);
      const used = Math.min((plan.w * plan.zoom) / w, (plan.h * plan.zoom) / h);
      if (used < 0.6) problems.push(`${what}: ${Math.round(plan.w)} x ${Math.round(plan.h)} isn't the view's shape`);
      for (let i = 0; i < 5; i++) add(leads[(i * 7) % leads.length]);
      tree = buildTree(agents, opts);
      plan = layout(tree, { w, h }, plan);
      check(`${what}, after hiring`, tree, plan);
      opts.collapsed = new Set(leads.slice(1).map((a) => a.id));
      tree = buildTree(agents, opts);
      check(`${what}, collapsed`, tree, layout(tree, { w, h }, plan));
    }
  }
  return problems;
}"""


def _png(width: int, height: int) -> bytes:
    """A plain one-colour PNG (a screenshot an agent took, for the Files tab)."""
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    rows = b"".join(b"\x00" + b"\x7c\x5c\xff" * width for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http(url: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)  # noqa: S310 -- localhost only
            return
        except urllib.error.HTTPError:
            return  # it answers (401 without a token is fine)
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"nothing listening at {url}")


class Smoke:
    def __init__(self, artifacts: Path, headed: bool) -> None:
        self.artifacts = artifacts
        self.headed = headed
        self.tmp = Path(tempfile.mkdtemp(prefix="tg-smoke-"))
        self.procs: list[subprocess.Popen[bytes]] = []
        self.logs: list[Path] = []
        self.console_errors: list[str] = []

    def spawn(self, name: str, args: list[str], env: dict[str, str]) -> None:
        log = self.tmp / f"{name}.log"
        self.logs.append(log)
        self.procs.append(
            subprocess.Popen(  # noqa: S603 -- our own scripts
                args,
                cwd=self.tmp,
                # None of the environment's TaskGenie settings (in a container,
                # compose puts .env there): only this run's.
                env={
                    **{
                        k: v
                        for k, v in os.environ.items()
                        if not k.startswith("TASKGENIE_")
                    },
                    **env,
                },
                stdout=log.open("wb"),
                stderr=subprocess.STDOUT,
            )
        )

    def start(self) -> str:
        model_port, web_port = _free_port(), _free_port()
        self.spawn(
            "model",
            [
                sys.executable,
                str(ROOT / "scripts" / "demo_llm.py"),
                "--port",
                str(model_port),
                "--speed",
                "6",
                "--ask",
                "--slots",
                "4",
            ],
            {},
        )
        _wait_http(f"http://127.0.0.1:{model_port}/v1/models")
        # A runner of its own (agents' code runs only there).
        runner = self.tmp / "runner" / "exec.sock"
        self.spawn(
            "runner",
            [
                sys.executable,
                str(ROOT / "taskgenie" / "execd.py"),
                "serve",
                "--socket",
                str(runner),
            ],
            {},
        )
        for _ in range(200):
            if runner.exists():
                break
            time.sleep(0.05)
        (self.tmp / "none.json").write_text("{}", encoding="utf-8")
        self.spawn(
            "server",
            [
                sys.executable,
                "-m",
                "taskgenie",
                "--serve",
                "--no-browser",
                "--port",
                str(web_port),
            ],
            {
                "PYTHONPATH": str(ROOT),
                "PYTHONIOENCODING": "utf-8",
                "TASKGENIE_BASE_URL": f"http://127.0.0.1:{model_port}/v1",
                "TASKGENIE_ENV_FILE": "",  # not the checkout's .env
                "TASKGENIE_API_KEY": "x",
                "TASKGENIE_MODEL": "demo",
                "TASKGENIE_MCP_CONFIG": str(self.tmp / "none.json"),
                "TASKGENIE_DATA_DIR": str(self.tmp / "data"),
                "TASKGENIE_WORK_DIR": str(self.tmp / "work"),
                "TASKGENIE_EXEC_SOCKET": str(runner),
                "TASKGENIE_WEB_HOST": "127.0.0.1",
                "TASKGENIE_WEB_OPEN_BROWSER": "false",
                "TASKGENIE_PROJECTS_DIR": str(self.tmp / "projects"),
                "TASKGENIE_WEB_TOKEN": TOKEN,
                "TASKGENIE_MAX_CONCURRENT_LLM": "4",
                "TASKGENIE_NARRATOR": "true",
                "TASKGENIE_MAX_SESSIONS": "1",
            },
        )
        base = f"http://127.0.0.1:{web_port}"
        _wait_http(f"{base}/api/server")
        return base

    def stop(self) -> None:
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()

    def run(self) -> None:
        from playwright.sync_api import expect, sync_playwright

        base = self.start()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=not self.headed)
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            self.page = page
            page.on(
                "console",
                lambda m: m.type == "error" and self.console_errors.append(m.text),
            )
            page.on("pageerror", lambda e: self.console_errors.append(str(e)))

            step = self.step
            step("sign in")
            page.goto(f"{base}/?token={TOKEN}")
            page.wait_for_url(f"{base}/")
            expect(page.locator(".brand-name")).to_have_text("TaskGenie")

            step("start a session from the chat")
            expect(page.locator("button.tab.on")).to_have_text("Chat")
            box = page.locator(".chat-input textarea")
            box.fill("Build a platformer with ball pits")
            box.press("Enter")
            expect(page.locator(".user-bubble").first).to_contain_text("ball pits")

            step("answer the CEO's question in the chat")
            options = page.locator(".question-bubble .options button")
            expect(options.first).to_be_visible(timeout=30_000)
            options.first.click()

            step("talk to the CEO while the team works")
            box.fill("How's it going?")
            box.press("Enter")
            box.press_sequentially("typed while it's sent")
            expect(page.locator(".user-bubble").last).to_contain_text("How's it going")
            expect(box).to_have_value("typed while it's sent")
            box.fill("")
            # Mid-run it's a message the CEO answers between steps; if the
            # team already finished, it's a follow-up the CEO answers and
            # stands by. Either way the CEO replies in the chat.
            expect(
                page.locator(".ceo-bubble:not(.question-bubble)").first
            ).to_be_visible(timeout=60_000)

            step("wait for the report")
            expect(page.locator(".report-bubble .markdown")).to_be_visible(
                timeout=120_000
            )
            expect(page.locator(".chat-status.you")).to_be_visible(timeout=120_000)

            step("name the session")
            name = page.locator(".topbar .task")
            expect(name).to_have_text("Platformer with ball pits")  # the CEO's
            page.locator(".topbar .rename").click()
            page.keyboard.type("Not this")
            page.keyboard.press("Escape")
            expect(name).to_have_text("Platformer with ball pits")
            page.locator(".topbar .rename").click()
            page.keyboard.type("Ball pit deluxe")
            page.keyboard.press("Enter")
            expect(name).to_have_text("Ball pit deluxe")
            page.locator("button.tab", has_text="Sessions").click()
            row = page.locator(".session-list .session").first
            expect(row).to_contain_text("Ball pit deluxe")
            expect(row).to_contain_text("Build a platformer with ball pits")

            step("switch the narrator off and on")
            page.locator("button.tab", has_text="Story").click()
            switch = page.get_by_role("switch", name="Narrator")
            expect(switch).to_be_checked()
            for on in (False, True):
                switch.click()
                expect(page.locator(".story-bar")).to_contain_text(
                    "Dry, sarcastic" if on else "no calls to the model"
                )
                expect(switch).to_be_checked(checked=on)
            page.locator("button.tab", has_text="Chat").click()

            step("pause and resume the session")
            status = page.locator(".chat-status")
            status.get_by_role("button", name="Pause").click()
            expect(status).to_contain_text("Paused", timeout=15_000)
            status.get_by_role("button", name="Resume").click()
            expect(status).to_contain_text("Waiting for you", timeout=15_000)
            page.locator("button.tab", has_text="Org chart").click()
            agents = self.agent_count()
            assert agents >= 9, f"expected the whole company in the chart, got {agents}"

            step("find, watch and collapse on the org chart")
            page.locator("#org-search").fill("engine")
            expect(page.locator(".find-n")).to_have_text("2")
            page.locator("#org-search").press("Enter")
            expect(page.locator(".insp-title")).to_contain_text("EngineManager")
            page.locator("#org-search").fill("")
            self.on_chart("PhysicsWorker", clicks=1)
            expect(page.locator(".insp-title")).to_contain_text("PhysicsWorker")
            # The next one on the chart, not the next one hired.
            after = page.evaluate(
                """() => { const g = window.__tgGraph, ids = g.order;
                const at = ids.findIndex((id) => g.agents.get(id).name === "PhysicsWorker");
                return g.agents.get(ids[at + 1]).name; }"""
            )
            page.keyboard.press("j")
            expect(page.locator(".insp-title")).to_contain_text(after)
            self.on_chart("EngineManager", clicks=2)
            assert self.agent_count(at_least=agents - 4) == agents - 4, "not collapsed"
            page.locator(".graph-tools button", has_text="Expand").click()
            assert self.agent_count(at_least=agents) == agents, "not expanded again"
            page.keyboard.press("Escape")
            problems = page.evaluate(_BIG_CHART_JS)
            assert not problems, "1,600 agents:\n" + "\n".join(problems)

            step("follow the deliverables above the org chart")
            page.keyboard.press("2")
            items = page.locator(".items")
            expect(items.locator(".items-head")).to_contain_text("2 of 2")
            engine = items.locator(".item", has_text="The game engine")
            expect(engine).to_contain_text("EngineManager")
            expect(engine).to_contain_text("3 of 3")
            expect(items.locator(".item")).to_have_count(2)
            engine.locator(".item-fold").click()
            expect(items.locator(".item")).to_have_count(5)
            expect(items.locator(".item", has_text="Controls")).to_contain_text("Done")
            engine.locator(".item-name").click()  # its team: a manager and four
            expect(page.locator(".find-n")).to_have_text("5")
            engine.locator(".item-name").click()
            expect(page.locator(".find-n")).to_have_count(0)

            step("write to an idle agent: it answers in the conversation")
            page.locator("#org-search").fill("EngineManager")
            page.locator("#org-search").press("Enter")
            page.locator("#composer").fill("Is the engine done?")
            page.locator("#composer").press("Enter")
            page.locator("button.tab", has_text="Chat").click()
            # (Its own bubble: the CEO has quoted it in one of its.)
            answer = page.locator(
                ".ceo-bubble", has=page.locator(".chat-who", has_text="EngineManager")
            )
            expect(answer).to_have_count(1, timeout=20_000)
            expect(answer).to_contain_text("nothing pending")
            page.screenshot(path=str(self.artifacts / "idle-agent-answers.png"))
            page.locator("button.tab", has_text="Org").click()
            page.keyboard.press("Escape")
            page.locator("#org-search").fill("")

            step("stats, files, report")
            page.locator("button.tab", has_text="Stats").click()
            expect(page.locator(".stats table tbody tr")).to_have_count(
                agents, timeout=15_000
            )
            page.locator("button.tab", has_text="Files").click()
            expect(page.locator(".files").get_by_text("physics.py")).to_be_visible(
                timeout=15_000
            )
            # No release/ folder: the zip button says it's the whole project.
            expect(page.locator(".files-head a.btn")).to_have_text(
                "Download all", timeout=5_000
            )
            # A screenshot in the workspace is shown, not "download it to open".
            root = page.locator(".files-head span").first.get_attribute("title")
            assert root, "the Files tab doesn't say where the workspace is"
            Path(root, "shot.png").write_bytes(_png(64, 48))
            page.locator("button.tab", has_text="Stats").click()
            page.locator("button.tab", has_text="Files").click()
            page.locator(".files button.file", has_text="shot.png").click()
            expect(page.locator(".preview .file-image img")).to_be_visible(
                timeout=15_000
            )
            page.wait_for_function(
                "() => document.querySelector('.preview .file-image img')"
                "?.naturalWidth === 64"
            )
            page.locator(".preview .file-image").click()
            expect(page.locator(".preview .file-image.full")).to_be_visible()
            # Downloads arrive under their own names, as what they are.
            with page.expect_download() as got:
                page.locator(".preview a.btn", has_text="Download").click()
            one = got.value
            assert one.suggested_filename == "shot.png", one.suggested_filename
            assert Path(one.path()).read_bytes() == _png(64, 48), "the file differs"
            with page.expect_download() as got:
                page.locator(".files-head a.btn").click()
            whole = got.value
            assert whole.suggested_filename.endswith(".zip"), whole.suggested_filename
            assert Path(whole.path()).read_bytes()[:2] == b"PK", "not a zip"
            # A bare `download` in htm is download="true": Chromium takes the
            # server's name, Firefox and Safari save the file as "true".
            named = page.locator("a[download]").evaluate_all(
                "links => links.map(a => a.getAttribute('download'))"
            )
            assert named and all(n == "" for n in named), named
            # One that can't be had says why, instead of saving the error.
            downloads: list[object] = []

            def saw(d: object) -> None:
                downloads.append(d)

            page.on("download", saw)
            errors_before = len(self.console_errors)
            Path(root, "shot.png").unlink()
            page.locator(".preview a.btn", has_text="Download").click()
            expect(page.locator(".toast", has_text="Can't download")).to_be_visible(
                timeout=5_000
            )
            assert not downloads, "an error was saved as a file"
            page.remove_listener("download", saw)
            # (The browser logs the check's 404, and the preview's: expected.)
            self.console_errors[errors_before:] = [
                m for m in self.console_errors[errors_before:] if "404" not in m
            ]
            page.locator("button.tab", has_text="Report").click()
            expect(page.locator(".report table")).to_be_visible()

            step("phone layout")
            page.set_viewport_size({"width": 390, "height": 844})
            page.reload()
            page.locator(".mobilenav button", has_text="Org").click()
            self.agent_count()
            # (Only their count: the list would take the chart's room.)
            expect(page.locator(".items-head")).to_contain_text("2 of 2")
            expect(page.locator(".items-list")).to_have_count(0)
            zoom = page.evaluate(
                "() => { const g = window.__tgGraph; g.fit(false); return g.zoom; }"
            )
            assert zoom >= 0.5, f"phone chart too small to read (zoom {zoom:.2f})"
            page.set_viewport_size({"width": 1280, "height": 720})

            step("end the session")
            page.locator("button.tab", has_text="Chat").click()
            page.locator(".chat-actions button", has_text="End session").click()
            page.locator(".dialog button", has_text="End session").click()
            ended = page.locator(".topbar .chip", has_text="Ended")
            expect(ended).to_be_visible(timeout=20_000)

            step("resume it from its replay")
            page.locator("button.tab", has_text="Sessions").click()
            row = page.locator(".session-list .session", has_text="Ball pit deluxe")
            row.get_by_role("button", name="Replay").click()
            page.locator(".replaybar").get_by_role(
                "button", name="Resume session"
            ).click()
            expect(status).to_contain_text("Waiting for you", timeout=20_000)
            expect(page.locator(".replaybar")).to_have_count(0)
            page.locator(".chat-actions button", has_text="End session").click()
            page.locator(".dialog button", has_text="End session").click()
            expect(ended).to_be_visible(timeout=20_000)

            step("at the limit, Resume says so")
            page.locator("button.tab", has_text="Sessions").click()
            page.locator(".newtask textarea").fill("Build another one")
            page.locator(".newtask").get_by_role("button", name="Start").click()
            expect(options.first).to_be_visible(timeout=30_000)
            page.locator("button.tab", has_text="Sessions").click()
            expect(page.locator(".newtask")).to_contain_text("That's the limit (1)")
            other = page.locator(".session-list .session.active .chip")
            expect(other).to_have_text("Waiting for you")
            row.get_by_role("button", name="Resume").click()
            expect(page.locator(".toast").last).to_contain_text("stop one first")

            step("raise the limit in Settings, and resume it")
            page.locator(".newtask").get_by_role("button", name="Change").click()
            limit = page.get_by_label("Sessions", exact=True)
            expect(limit).to_have_value("1")
            limit.fill("0")
            limit.press("Enter")  # (the browser's own check stops it)
            limit.fill("2")
            slots = page.get_by_label("Of those, only for leads")
            slots.fill("9")
            page.get_by_role("button", name="Save").click()
            expect(page.locator(".settings-bar .error")).to_contain_text("between 0")
            slots.fill("-1")
            expect(page.locator(".settings-bar")).to_contain_text("1 change")
            page.get_by_role("button", name="Save").click()
            expect(page.locator(".settings-bar")).to_have_count(0)
            expect(
                page.locator(".setting", has=limit).get_by_text("The environment says")
            ).to_be_visible()
            page.locator("button.tab", has_text="Sessions").click()
            row.get_by_role("button", name="Resume").click()
            expect(status).to_contain_text("Waiting for you", timeout=20_000)
            page.locator("button.tab", has_text="Sessions").click()
            expect(page.locator(".session-list .session.active")).to_have_count(2)

            browser.close()
        if self.console_errors:
            raise AssertionError("console errors:\n" + "\n".join(self.console_errors))

    def agent_count(self, at_least: int = 9, timeout: float = 20.0) -> int:
        # Polled with evaluate: the UI's CSP forbids eval, which
        # wait_for_function's polling relies on.
        deadline = time.monotonic() + timeout
        count = 0
        while time.monotonic() < deadline:
            count = int(self.page.evaluate(_AGENT_COUNT_JS))
            if count >= at_least:
                return count
            time.sleep(0.2)
        return count

    def on_chart(self, name: str, clicks: int) -> None:
        """Click (or double-click) an agent's name on the org chart."""
        # (Once the view stopped moving: a click's target is measured first.)
        self.page.wait_for_timeout(700)
        at = self.page.evaluate(
            """(name) => { const g = window.__tgGraph;
            const id = [...g.agents.values()].find((a) => a.name === name).id;
            const r = g.canvas.getBoundingClientRect(), b = g.where(id);
            return [r.x + b.x + 30, r.y + b.y + 14]; }""",
            name,
        )
        self.page.mouse.click(*at, click_count=clicks)
        self.page.wait_for_timeout(700)

    def step(self, name: str) -> None:
        print(f"[smoke] {name}", flush=True)

    def fail(self, exc: BaseException) -> None:
        self.artifacts.mkdir(parents=True, exist_ok=True)
        page = getattr(self, "page", None)
        if page is not None:
            try:
                page.screenshot(path=str(self.artifacts / "failure.png"))
            except Exception as e:  # noqa: BLE001 -- best effort
                print(f"[smoke] no screenshot: {e}")
        for log in self.logs:
            if log.exists():
                (self.artifacts / log.name).write_bytes(log.read_bytes())
        print(f"[smoke] FAILED: {exc}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--artifacts", type=Path, default=Path("smoke-artifacts"))
    parser.add_argument("--headed", action="store_true")
    args = parser.parse_args()
    smoke = Smoke(args.artifacts, args.headed)
    started = time.monotonic()
    try:
        smoke.run()
    except BaseException as e:
        smoke.fail(e)
        return 1
    finally:
        smoke.stop()
    print(f"[smoke] OK in {time.monotonic() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
