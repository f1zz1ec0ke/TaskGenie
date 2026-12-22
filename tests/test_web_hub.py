"""The hub and the server: what a tab is sent and when, commands from a tab
and their replies, and who may connect.

Standalone: `python -m tests.test_web_hub`. No model is used.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from taskgenie.events import Event
from taskgenie.interaction import PromptBroker
from taskgenie.runner import SessionManager
from taskgenie.session import Session, make_session_id
from taskgenie.web.hub import OUT_QUEUE_MAX, CommandError, Connection, WebHub
from taskgenie.web.security import cookie_name, parse_networks, valid_session_id
from taskgenie.web.server import WebApp
from tests.fakes import TOKEN, FakeManager, origin, sign_in, web_client
from tests.helpers import isolated, quiet_console, restore_config, set_config

# -- what a tab is sent -------------------------------------------------------------


async def _messages_for(ws, seconds: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    deadline = time.monotonic() + seconds
    while (left := deadline - time.monotonic()) > 0:
        try:
            out.append(await ws.receive_json(timeout=left))
        except TimeoutError:
            break
    return out


async def test_a_new_browser_does_not_swallow_updates_for_the_others(
    tmp_path: Path,
) -> None:
    """Finding 2: connecting threw away every change queued since the last
    flush, so browsers already connected never saw them."""
    with isolated(tmp_path):
        manager = FakeManager()
        manager.add_running("s1")
        async with web_client(manager) as (client, hub, _broker):
            vm = hub.open_view("s1", {"session_id": "s1", "task": "t"})
            await sign_in(client)
            headers = {"Origin": origin(client)}
            first = await client.ws_connect("/ws", headers=headers)
            assert (await first.receive_json(timeout=5))["t"] == "snapshot"
            vm.apply(Event("spawn", "w", "W", data={"role_type": "worker", "depth": 1}))
            second = await client.ws_connect("/ws", headers=headers)
            snap = await second.receive_json(timeout=5)
            assert "w" in snap["session"]["agents"]
            seen = await _messages_for(first, 0.5)
            assert any(
                m["t"] == "patch" and any(a["id"] == "w" for a in m["agents"])
                for m in seen
            ), seen
            await first.close()
            await second.close()
    print("[a_new_browser_does_not_swallow_updates_for_the_others] OK")


async def test_a_page_behind_an_https_proxy_connects(tmp_path: Path) -> None:
    """Its page loaded and its WebSocket was refused: nothing ever came."""
    with isolated(tmp_path, public_url="https://tg.example, http://10.0.0.2:8765"):
        async with web_client(FakeManager()) as (client, _hub, _broker):
            await sign_in(client)
            here = origin(client)
            for page in (
                here,
                here.replace("http://", "https://"),
                "https://tg.example",
            ):
                ws = await client.ws_connect("/ws", headers={"Origin": page})
                assert (await ws.receive_json(timeout=5))["t"] == "snapshot", page
                await ws.close()
            for page in ("https://evil.example", "http://tg.example", "null"):
                refused = await client.get("/ws", headers={"Origin": page})
                assert refused.status == 403, page
    print("[a_page_behind_an_https_proxy_connects] OK")


async def test_watching_an_agent_does_not_duplicate_its_activity(
    tmp_path: Path,
) -> None:
    """Finding 7: the detail sent on `watch` already held unflushed
    activity, and the next patch repeated it."""
    with isolated(tmp_path):
        manager = FakeManager()
        manager.add_running("s1")
        async with web_client(manager) as (client, hub, _broker):
            vm = hub.open_view("s1", {"session_id": "s1", "task": "t"})
            vm.apply(Event("spawn", "w", "W", data={"role_type": "worker", "depth": 1}))
            await sign_in(client)
            ws = await client.ws_connect("/ws", headers={"Origin": origin(client)})
            await ws.receive_json(timeout=5)
            await _messages_for(ws, 0.3)
            vm.apply(
                Event(
                    "tool_call",
                    "w",
                    "W",
                    data={"tool": "read_workspace", "args": {"path": "a"}},
                )
            )
            await ws.send_json({"t": "watch", "agent_id": "w"})
            seen = await _messages_for(ws, 0.5)
            entries = [
                e
                for m in seen
                for e in (
                    m["agent"]["activity"]
                    if m["t"] == "agent_detail"
                    else m.get("activity", [])
                    if m["t"] == "patch"
                    else []
                )
                if e.get("tool") == "read_workspace" or "read_workspace" in str(e)
            ]
            assert len(entries) == 1, entries
            await ws.close()
    print("[watching_an_agent_does_not_duplicate_its_activity] OK")


def test_live_pieces_after_the_snapshot() -> None:
    from taskgenie.web.hub import after_snapshot, coalesce_deltas

    pieces = [
        {"type": "content", "text": c, "seq": i} for i, c in enumerate("abcdef", 1)
    ]
    fresh, floor = after_snapshot(pieces[2:], 3)  # the snapshot held "abc"
    merged = coalesce_deltas(fresh)
    assert merged == [{"type": "content", "text": "def", "seq": 6}], merged
    begin = [{"type": "begin"}, {"type": "content", "text": "x", "seq": 1}]
    fresh, floor = after_snapshot(begin, 6)
    assert len(fresh) == 2 and floor == 0, "a new generation starts again"
    print("[live_pieces_after_the_snapshot] OK")


def test_browsers_get_a_compact_queue(tmp_path: Path) -> None:
    with isolated(tmp_path):
        hub = WebHub(FakeManager(), PromptBroker(), mode="serve", server_info={})
        sched = hub._sched_for_browsers()
        assert "running_agents" not in sched and isinstance(sched["queue"], list)
        assert "outage" in sched
    print("[browsers_get_a_compact_queue] OK")


# -- commands -----------------------------------------------------------------------


def test_command_replies_survive_a_resync() -> None:
    conn = Connection(None)  # type: ignore[arg-type]
    conn.send({"t": "ack", "id": 1, "ok": True})
    for i in range(OUT_QUEUE_MAX + 5):
        conn.send({"t": "patch", "n": i})
    assert conn.needs_resync
    conn.send({"t": "ack", "id": 2, "ok": True})
    conn.send({"t": "patch", "n": -1})
    queued = []
    while not conn.out.empty():
        queued.append(json.loads(conn.out.get_nowait()))
    assert [m["id"] for m in queued if m["t"] == "ack"] == [1, 2], queued
    assert all(m["t"] == "ack" for m in queued), (
        "updates the snapshot replaces are dropped"
    )
    print("[command_replies_survive_a_resync] OK")


async def test_a_message_for_another_session_is_refused(tmp_path: Path) -> None:
    with isolated(tmp_path):
        manager = FakeManager()
        hub = WebHub(manager, PromptBroker(), mode="serve", server_info={})
        conn = Connection(None)  # type: ignore[arg-type]
        conn.session_id = "s-other"  # the tab just followed a new session
        try:
            await hub._chat_send(conn, {"text": "for the old one", "session_id": None})
            raise AssertionError("sent to the wrong session")
        except CommandError as e:
            assert "switched" in str(e)
        try:
            await hub.handle(
                conn, {"t": "command", "name": "reset", "session_id": "s-old"}
            )
            raise AssertionError("ran in the wrong session")
        except CommandError as e:
            assert "switched" in str(e)
        snap = hub._snapshot_for(conn, {"t": "snapshot"})
        assert snap["pinned"] is False and snap["watching"] is None
    print("[a_message_for_another_session_is_refused] OK")


async def test_a_malformed_command_doesnt_end_the_connection(tmp_path: Path) -> None:
    with isolated(tmp_path):
        async with web_client(FakeManager()) as (client, _hub, _broker):
            await sign_in(client)
            ws = await client.ws_connect("/ws", headers={"Origin": origin(client)})
            await ws.receive_json(timeout=5)

            async def request(msg: dict[str, Any]) -> dict[str, Any]:
                await ws.send_json(msg)
                while True:
                    reply_ = await ws.receive_json(timeout=5)
                    if reply_.get("t") == "ack" and reply_.get("id") == msg["id"]:
                        return reply_

            bad = await request(
                {"t": "start_session", "task": "x", "project": 5, "id": 1}
            )
            assert bad["ok"] is False, bad
            long_reply = await request(
                {"t": "reply", "prompt_id": "p", "text": "x" * 20_001, "id": 2}
            )
            assert long_reply["ok"] is False and "limited" in long_reply["error"], (
                long_reply
            )
            assert not ws.closed, "the connection stays"
            await ws.close()
    print("[a_malformed_command_doesnt_end_the_connection] OK")


async def test_a_slow_command_doesnt_hold_the_tab(tmp_path: Path) -> None:
    from taskgenie.web import hub as hub_module

    with isolated(tmp_path):
        async with web_client(FakeManager()) as (client, hub, _broker):
            real = hub.handle

            async def handle(conn: Any, msg: dict[str, Any]) -> Any:
                if msg.get("t") == "stop_session":
                    await asyncio.sleep(3)  # a big session's saves
                    return {}
                return await real(conn, msg)

            hub.handle = handle  # type: ignore[method-assign]
            await sign_in(client)
            ws = await client.ws_connect("/ws", headers={"Origin": origin(client)})
            await ws.receive_json(timeout=5)
            await ws.send_json({"t": "stop_session", "session_id": "a", "id": 1})
            started = time.monotonic()
            await ws.send_json({"t": "start_session", "task": "x" * 20_001, "id": 2})
            while True:
                reply = await ws.receive_json(timeout=10)
                if reply.get("t") == "ack":
                    break
            assert reply["id"] == 2 and time.monotonic() - started < 2, reply
            assert "limited" in reply["error"], reply
            await ws.close()
            assert hub_module._IN_ORDER
    print("[a_slow_command_doesnt_hold_the_tab] OK")


async def test_a_tab_reply_names_its_prompt() -> None:
    with isolated(Path(tempfile.mkdtemp())):
        async with web_client(FakeManager()) as (client, _hub, _broker):
            await sign_in(client)
            ws = await client.ws_connect("/ws", headers={"Origin": origin(client)})
            await ws.receive_json(timeout=5)
            await ws.send_json({"t": "reply", "text": "yes", "id": 7})
            while True:
                reply = await ws.receive_json(timeout=5)
                if reply.get("t") == "ack":
                    break
            assert reply["ok"] is False and "prompt_id" in reply["error"], reply
            await ws.close()
    print("[a_tab_reply_names_its_prompt] OK")


async def test_web_start_session_refuses_a_bad_project(tmp_path: Path) -> None:
    with isolated(tmp_path):
        manager = SessionManager(broker=PromptBroker(), console=quiet_console())
        hub = WebHub(manager, PromptBroker(), mode="serve", server_info={})
        try:
            await hub.handle(
                None, {"t": "start_session", "task": "x", "project": "../../x"}
            )  # type: ignore[arg-type]
            raise AssertionError("a project outside TaskGenie/ must be refused")
        except Exception as e:  # noqa: BLE001
            assert "plain folder name" in str(e), e
        assert not manager.busy
    print("[web_start_session_refuses_a_bad_project] OK")


# -- who may connect, and to what ---------------------------------------------------


async def test_pages_only_connect_back_to_their_server(tmp_path: Path) -> None:
    with isolated(tmp_path):
        manager = FakeManager()
        hub = WebHub(manager, PromptBroker(), mode="serve", server_info={})
        app = WebApp(hub, token=TOKEN, networks=parse_networks("private"), tls=False)
        client = TestClient(TestServer(app.app))
        await client.start_server()
        try:
            await sign_in(client)
            r = await client.get("/")
            csp = r.headers["Content-Security-Policy"]
            host = f"{client.host}:{client.port}"
            assert f"connect-src 'self' ws://{host} wss://{host}" in csp, csp
            assert "ws: wss:" not in csp
        finally:
            await client.close()
    print("[pages_only_connect_back_to_their_server] OK")


async def test_a_pairing_link_signs_a_phone_in(tmp_path: Path) -> None:
    """Only a signed-in browser gets the links. Each address the user gave is
    one, and opening it signs in a browser that has no cookie yet."""
    with isolated(tmp_path):
        saved = set_config(public_url="http://100.64.1.2:8765, https://tg.test/")
        try:
            async with web_client(FakeManager()) as (client, _hub, _broker):
                assert (await client.get("/api/pair")).status == 401
                await sign_in(client)
                data = await (await client.get("/api/pair")).json()
                assert data["lan"] and data["urls"] == [
                    f"http://100.64.1.2:8765/?token={TOKEN}",
                    f"https://tg.test/?token={TOKEN}",
                ], data
                client.session.cookie_jar.clear()  # (the phone)
                assert (await client.get("/api/pair")).status == 401
                link = data["urls"][0].removeprefix("http://100.64.1.2:8765")
                assert (await client.get(link)).status == 200
                assert (await client.get("/api/pair")).status == 200
        finally:
            restore_config(saved)
    print("[a_pairing_link_signs_a_phone_in] OK")


async def test_pairing_offers_what_a_phone_can_reach() -> None:
    """Without an address from the user: this machine's on the network, not
    its own loopback. In a container those are the container's: none."""
    from unittest import mock

    here, network = "http://127.0.0.1:8765/", "http://192.168.1.5:8765/"
    hub = WebHub(FakeManager(), PromptBroker(), mode="serve", server_info={})
    app = WebApp(hub, token=TOKEN, networks=parse_networks("private"), tls=False)
    app.urls = [here, network]
    saved = set_config(public_url="")
    try:
        for container, lan, urls in ((False, True, [network]), (True, False, app.urls)):
            with mock.patch(
                "taskgenie.web.server.os.path.exists", return_value=container
            ):
                reply = await app._pair(make_mocked_request("GET", "/api/pair"))
            data = json.loads(reply.text or "")
            assert (data["container"], data["lan"]) == (container, lan), data
            assert data["urls"] == [f"{u}?token={TOKEN}" for u in urls], data
    finally:
        restore_config(saved)
    print("[pairing_offers_what_a_phone_can_reach] OK")


def test_cookie_names_and_project_names(tmp_path: Path) -> None:
    """Finding 5: servers with different tokens share no cookie. Finding 9:
    a project name can't point outside the projects folder."""
    assert cookie_name("a") != cookie_name("b")
    assert cookie_name(TOKEN).startswith(
        "taskgenie_auth_"
    ) and TOKEN not in cookie_name(TOKEN)
    with isolated(tmp_path):
        for bad in (
            "../outside",
            "..",
            "a/b",
            "a\\b",
            "C:evil",
            "C:/evil",
            "/abs",
            " ",
        ):
            try:
                Session.create("t", project=bad)
            except ValueError:
                continue
            raise AssertionError(f"project {bad!r} should be refused")
        session = Session.create("t", project="my-game")
        assert session.project_dir.name == "my-game"
    print("[cookie_names_and_project_names] OK")


async def test_non_ascii_sessions_work_on_the_web(tmp_path: Path) -> None:
    sid = make_session_id("Größe der Datei berechnen")
    assert sid.isascii() and "gr" in sid, sid
    for old in ("2026-12-04-größe-der-ec29314e", "2026-12-04-日本語-ab12cd34"):
        assert valid_session_id(old), old
    for bad in ("../x", "a/b", "a\\b", ".x", "x..y", "x.", "_x", "a b", "a\x00b"):
        assert not valid_session_id(bad), bad
    with isolated(tmp_path):
        session = Session.create("Größe der Datei")
        session.save()
        hub = WebHub(FakeManager(), PromptBroker(), mode="serve", server_info={})
        app = WebApp(hub, token=TOKEN, networks=parse_networks("private"), tls=False)
        client = TestClient(TestServer(app.app))
        await client.start_server()
        try:
            await sign_in(client)
            r = await client.get(f"/api/sessions/{session.session_id}/view")
            assert r.status == 200, (r.status, await r.text())
            r = await client.get(f"/api/stats?session={session.session_id}")
            assert r.status == 200
        finally:
            await client.close()
    print("[non_ascii_sessions_work_on_the_web] OK")


async def _async_tests(root: Path) -> None:
    await test_a_new_browser_does_not_swallow_updates_for_the_others(root / "sync")
    await test_a_page_behind_an_https_proxy_connects(root / "proxy")
    await test_watching_an_agent_does_not_duplicate_its_activity(root / "watch")
    await test_a_message_for_another_session_is_refused(root / "route")
    await test_a_malformed_command_doesnt_end_the_connection(root / "ws")
    await test_a_slow_command_doesnt_hold_the_tab(root / "tab")
    await test_a_tab_reply_names_its_prompt()
    await test_web_start_session_refuses_a_bad_project(root / "proj")
    await test_pages_only_connect_back_to_their_server(root / "csp")
    await test_a_pairing_link_signs_a_phone_in(root / "pair")
    await test_pairing_offers_what_a_phone_can_reach()
    await test_non_ascii_sessions_work_on_the_web(root / "web")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="tg-web-hub-"))
    for name in (
        "sync",
        "watch",
        "queue",
        "route",
        "ws",
        "tab",
        "proj",
        "csp",
        "pair",
        "names",
        "web",
    ):
        (root / name).mkdir()
    asyncio.run(_async_tests(root))
    test_live_pieces_after_the_snapshot()
    test_browsers_get_a_compact_queue(root / "queue")
    test_command_replies_survive_a_resync()
    test_cookie_names_and_project_names(root / "names")
    print("All web-hub tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
