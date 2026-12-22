"""The launchers (start.sh, start.ps1): their pieces, run for real in bash
and in PowerShell where they're on this machine (a case is skipped
otherwise), against fake model servers shaped like llama.cpp (and servers
like it), vLLM, LM Studio and Ollama. Docker is never touched: the few
calls that would reach it are stubbed.
"""

from __future__ import annotations

import functools
import http.server
import json
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]

_MODELS = {"object": "list", "data": [{"id": "m", "object": "model"}]}
# Each shape under its own prefix: http://127.0.0.1:PORT/<shape>/v1.
SHAPES: dict[str, dict[str, object]] = {
    "llama": {
        "/props": {
            "default_generation_settings": {"n_ctx": 262144, "params": {}},
            "total_slots": 8,
            "modalities": {"vision": True},
        },
        "/v1/models": {"data": [{"id": "qwen4", "meta": {"n_ctx": 262144}}]},
    },
    "vllm": {"/v1/models": {"data": [{"id": "m", "max_model_len": 40960}]}},
    "lmstudio": {
        "/v1/models": _MODELS,
        "/api/v0/models": {
            "data": [
                {
                    "id": "big",
                    "type": "vlm",
                    "state": "not-loaded",
                    "max_context_length": 131072,
                },
                {
                    "id": "m",
                    "type": "vlm",
                    "state": "loaded",
                    "max_context_length": 131072,
                    "loaded_context_length": 16384,
                },
            ]
        },
    },
    "lmtext": {
        "/v1/models": _MODELS,
        "/api/v0/models": {
            "data": [
                {
                    "id": "m",
                    "type": "llm",
                    "state": "loaded",
                    "loaded_context_length": 4096,
                }
            ]
        },
    },
    "ollama": {
        "/v1/models": _MODELS,
        "/api/ps": {"models": [{"name": "m", "context_length": 8192}]},
    },
    "quiet": {"/v1/models": _MODELS},
}
# What each says: context window, slots, vision (0 / unknown: it didn't).
EXPECTED = {
    "llama": ("262144", "8", "true"),
    "vllm": ("40960", "0", "unknown"),
    "lmstudio": ("16384", "0", "true"),
    "lmtext": ("4096", "0", "false"),
    "ollama": ("8192", "0", "unknown"),
    "quiet": ("0", "0", "unknown"),
}


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        shape, _, rest = self.path.lstrip("/").partition("/")
        body = SHAPES.get(shape, {}).get("/" + rest)
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


@functools.cache
def _server() -> str:
    """The fake servers' base address (started once, for the whole run)."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


def _closed_port() -> str:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}/v1"


@functools.cache
def _bash() -> str | None:
    """bash, as the launcher runs in: Git's on Windows (System32's is WSL)."""
    if sys.platform == "win32":
        git = shutil.which("git")
        if git:  # ...\Git\cmd\git.exe or ...\Git\mingw64\bin\git.exe
            for folder in Path(git).resolve().parents:
                path = folder / "bin" / "bash.exe"
                if path.exists():
                    return str(path)
        return None
    return shutil.which("bash")


@functools.cache
def _powershell() -> str | None:
    return shutil.which("pwsh") or shutil.which("powershell")


def _run_bash(
    script: str, cwd: Path, stdin: str = ""
) -> subprocess.CompletedProcess[str]:
    bash = _bash()
    assert bash
    prelude = f'source "{(ROOT / "start.sh").as_posix()}"\n'
    # Bytes in: text mode would send "\r\n" on Windows, and bash reads the
    # "\r" as part of the answer (a terminal sends "\n").
    r = subprocess.run(
        [bash, "-c", prelude + script],
        cwd=cwd,
        input=stdin.encode("utf-8"),
        capture_output=True,
        timeout=120,
        check=False,
    )
    return subprocess.CompletedProcess(
        r.args, r.returncode, r.stdout.decode("utf-8"), r.stderr.decode("utf-8")
    )


def _run_ps(
    script: str, cwd: Path, stdin: str = ""
) -> subprocess.CompletedProcess[str]:
    ps = _powershell()
    assert ps
    argv = [ps, "-NoProfile", "-NonInteractive"] if not stdin else [ps, "-NoProfile"]
    if sys.platform == "win32":
        argv += ["-ExecutionPolicy", "Bypass"]
    prelude = f"Set-Location -LiteralPath '{cwd}'; . '{ROOT / 'start.ps1'}'\n"
    return subprocess.run(
        [*argv, "-Command", prelude + script],
        cwd=cwd,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


# TASKGENIE_PROJECTS_HOST_DIR in .env -> the folder the launchers make.
_PROJECTS_DIRS = {
    "": "{here}/TaskGenie-projects",
    "./work": "{here}/work",
    "/srv/my work": "/srv/my work",
    '"/srv/my work"': "/srv/my work",
    "'/srv/my work' ": "/srv/my work",
}


def _scratch() -> Path:
    d = Path(tempfile.mkdtemp())
    shutil.copy(ROOT / ".env.example", d / ".env.example")
    return d


def _env_lines(d: Path) -> dict[str, str]:
    out = {}
    for line in (d / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("TASKGENIE_") and "=" in line:
            key, _, value = line.partition("=")
            out[key] = value
    return out


_URLS = {
    "http://localhost:1234/v1": "http://host.docker.internal:1234/v1",
    "http://127.0.0.1:8080/v1": "http://host.docker.internal:8080/v1",
    "http://localhost": "http://host.docker.internal",
    # Not this machine's loopback name: left alone.
    "http://127.0.0.10:8080/v1": "http://127.0.0.10:8080/v1",
    "http://localhost.lan:1234/v1": "http://localhost.lan:1234/v1",
    "http://192.168.1.5:8080/v1": "http://192.168.1.5:8080/v1",
}


def test_bash_launcher() -> None:
    if not _bash():
        print("[bash_launcher] skipped (no bash)")
        return
    d = _scratch()
    base = _server()

    # The container's address for this machine: the host only.
    script = "".join(f'container_url "{u}"; echo\n' for u in _URLS)
    r = _run_bash(script, d)
    assert r.stdout.splitlines() == list(_URLS.values()), r.stdout + r.stderr

    # Loading it leaves the caller as it was (the tests rely on that).
    r = _run_bash('echo "$PWD"; case $- in *u*) echo "-u leaked";; esac', d)
    assert "-u leaked" not in r.stdout, r.stdout

    # What each server says about itself.
    if (
        subprocess.run(
            [_bash(), "-c", "command -v curl"], capture_output=True, check=False
        ).returncode
        == 0
    ):  # type: ignore[list-item]
        shapes = [*SHAPES, "closed"]
        urls = {s: f"{base}/{s}/v1" for s in SHAPES} | {"closed": _closed_port()}
        script = "".join(
            f'echo "{s} $(server_limits "{urls[s]}" "")"\n' for s in shapes
        )
        r = _run_bash(script, d)
        got = {
            line.split()[0]: tuple(line.split()[1:]) for line in r.stdout.splitlines()
        }
        for shape, expected in EXPECTED.items():
            assert got[shape] == expected, (shape, got.get(shape), r.stderr)
        assert got["closed"] == ("0", "0", "unknown")

        # The whole first run, answers piped in: the server's own numbers
        # are the defaults (Enter, Enter, Enter).
        for shape, (ctx, slots, vision) in (
            ("llama", ("262144", "8", "true")),
            ("lmtext", ("4096", "2", "false")),
        ):
            d2 = _scratch()
            r = _run_bash("setup", d2, stdin=f"{base}/{shape}/v1\n\n\n\n")
            env = _env_lines(d2)
            assert env["TASKGENIE_CTX_WINDOW"] == ctx, (shape, env, r.stdout, r.stderr)
            assert env["TASKGENIE_MAX_CONCURRENT_LLM"] == slots
            assert env["TASKGENIE_VISION"] == vision
            assert (
                env["TASKGENIE_CONTAINER_BASE_URL"]
                == f"http://host.docker.internal{base[len('http://127.0.0.1') :]}/{shape}/v1"
            )
            if sys.platform.startswith("linux"):
                assert "Docker's network" in r.stdout + r.stderr, (
                    "the localhost warning"
                )

    # .env values as compose reads them: a key with $, # or a space quoted
    # (it expanded `$` and stopped at " #"); the browser flag left to the image.
    d3 = _scratch()
    r = _run_bash("write_env \"http://localhost:1234/v1\" 'k$ey#1 x' true 32768 4", d3)
    env = _env_lines(d3)
    assert env["TASKGENIE_API_KEY"] == "'k$ey#1 x'", (env, r.stderr)
    assert env["TASKGENIE_BASE_URL"] == "http://localhost:1234/v1"
    assert "TASKGENIE_EXEC_BROWSER" not in env, "the image's setting isn't overridden"

    # The projects folder: quoted or not, as compose reads it (it made one
    # with the quotes in its name).
    for value, want in _PROJECTS_DIRS.items():
        d4 = _scratch()
        (d4 / ".env").write_text(f"TASKGENIE_PROJECTS_HOST_DIR={value}\n")
        r = _run_bash("projects_dir", d4)
        assert r.stdout.strip() == want.format(here=d4), (value, r.stdout, r.stderr)

    # Numbers: "32" isn't a context window (TaskGenie's minimum is 1000).
    r = _run_bash('read_number "Context" 4096 1000', d, stdin="32\n32k\n")
    assert r.stdout.strip() == "32768" and "At least 1000" in r.stderr, (
        r.stdout,
        r.stderr,
    )
    r = _run_bash('read_number "Context" 500 1000', d, stdin="\n")
    assert r.stdout.strip() == "1000", r.stdout

    # Run again while it's up: open the UI (it crashed on "$1: unbound").
    r = _run_bash(
        "set -uo pipefail\n"
        "start_docker() { :; }; setup() { :; }; toolbox() { :; }; projects_dir() { :; }\n"
        "running() { return 0; }; open_ui() { echo opened; }\n"
        "start_taskgenie",
        d,
    )
    assert (
        r.returncode == 0 and "already running" in r.stdout and "opened" in r.stdout
    ), r.stdout + r.stderr

    # The sign-in link: the server's own line, not a token= an agent wrote.
    r = _run_bash(
        'docker() { case "$1 $2" in\n'
        '  "compose ps") echo c1 ;;\n'
        '  "inspect -f") [ "$4" = c1 ] && echo 2026-01-02T03:04:05Z ;;\n'
        # (Restarted: the last run's line, unless asked for what's since.)
        '  "compose logs") case "$*" in *"--since 2026-01-02T03:04:05Z"*) ;;\n'
        "    *) echo '| Web UI:   http://127.0.0.1:8765/?token=LAST_run |' ;; esac\n"
        "    printf 'agent: see token=fake123\\n| Web UI:   http://127.0.0.1:8765/?token=REAL_tok-1 |\\n' ;;\n"
        '  "compose port") echo 0.0.0.0:9999 ;;\n'
        "esac; }\n"
        "get_link 1",
        d,
    )
    assert r.stdout.strip() == "http://127.0.0.1:9999/?token=REAL_tok-1", (
        r.stdout + r.stderr
    )
    print("[bash_launcher] OK")


def test_powershell_launcher() -> None:
    if not _powershell():
        print("[powershell_launcher] skipped (no PowerShell)")
        return
    d = _scratch()
    base = _server()

    script = "".join(f"ConvertTo-ContainerUrl '{u}'\n" for u in _URLS)
    r = _run_ps(script, d)
    assert r.stdout.splitlines() == list(_URLS.values()), r.stdout + r.stderr

    for value, want in _PROJECTS_DIRS.items():
        d4 = _scratch()
        (d4 / ".env").write_text(f"TASKGENIE_PROJECTS_HOST_DIR={value}\n")
        r = _run_ps("Get-ProjectsDir", d4)
        assert Path(r.stdout.strip()) == Path(want.format(here=d4)).absolute(), (
            value,
            r.stdout + r.stderr,
        )

    # Dot-sourcing leaves the caller in its own folder (it moved it into the
    # repository, where a test's Write-EnvFile would replace the real .env).
    r = _run_ps("(Get-Location).Path", d)
    assert Path(r.stdout.strip()) == d, r.stdout

    shapes = [*SHAPES, "closed"]
    urls = {s: f"{base}/{s}/v1" for s in SHAPES} | {"closed": _closed_port()}
    script = "".join(
        f"$l = Get-ServerLimits '{urls[s]}' ''; "
        f"'{s} ' + $l.Context + ' ' + $l.Slots + ' ' + "
        "$(if ($null -eq $l.Vision) { 'unknown' } else { $l.Vision.ToString().ToLower() })\n"
        for s in shapes
    )
    r = _run_ps(script, d)
    got = {
        line.split()[0]: tuple(line.split()[1:])
        for line in r.stdout.splitlines()
        if line.strip()
    }
    for shape, expected in EXPECTED.items():
        assert got[shape] == expected, (shape, got.get(shape), r.stderr)
    assert got["closed"] == ("0", "0", "unknown")

    for shape, (ctx, slots, vision) in (
        ("llama", ("262144", "8", "true")),
        ("lmtext", ("4096", "2", "false")),
    ):
        d2 = _scratch()
        r = _run_ps("Initialize-Settings", d2, stdin=f"{base}/{shape}/v1\n\n\n\n")
        env = _env_lines(d2)
        assert env["TASKGENIE_CTX_WINDOW"] == ctx, (shape, env, r.stdout, r.stderr)
        assert env["TASKGENIE_MAX_CONCURRENT_LLM"] == slots
        assert env["TASKGENIE_VISION"] == vision

    d3 = _scratch()
    r = _run_ps("Write-EnvFile 'http://localhost:1234/v1' 'k$ey#1 x' $true 32768 4", d3)
    env = _env_lines(d3)
    assert env["TASKGENIE_API_KEY"] == "'k$ey#1 x'", (env, r.stderr)
    assert "TASKGENIE_EXEC_BROWSER" not in env

    r = _run_ps("Read-Number 'Context' 4096 1000", d, stdin="32\n32k\n")
    assert (
        r.stdout.strip().splitlines()[-1] == "32768" and "At least 1000" in r.stdout
    ), r.stdout

    r = _run_ps(
        "function Start-DockerIfNeeded {}; function Initialize-Settings {}; "
        "function Initialize-Toolbox {}; function Get-ProjectsDir { 'x' }; "
        "function Test-Running { $true }; function Open-Ui { 'opened' }; "
        "Start-TaskGenie $false",
        d,
    )
    assert "already running" in r.stdout and "opened" in r.stdout, r.stdout + r.stderr

    r = _run_ps(
        "function docker { if ($args[1] -eq 'ps') { 'c1' } "
        "elseif ($args[0] -eq 'inspect') { '2026-01-02T03:04:05Z' } "
        "elseif ($args[1] -eq 'logs') { "
        "if ($args -notcontains '2026-01-02T03:04:05Z') { "
        "'| Web UI:   http://127.0.0.1:8765/?token=LAST_run |' }; "
        "'agent: see token=fake123'; "
        "'| Web UI:   http://127.0.0.1:8765/?token=REAL_tok-1 |' } "
        "elseif ($args[1] -eq 'port') { '0.0.0.0:9999' } }; Get-Link 1",
        d,
    )
    assert r.stdout.strip() == "http://127.0.0.1:9999/?token=REAL_tok-1", (
        r.stdout + r.stderr
    )
    print("[powershell_launcher] OK")


def main() -> None:
    test_bash_launcher()
    test_powershell_launcher()
    print("All launcher tests passed.")


if __name__ == "__main__":
    main()
