# TaskGenie

Task in, working software (or research, or report) out.

A 100%-local hierarchical multi-agent system. A CEO hires managers, who
hire workers (or sub-managers), who do the actual work. Every agent is the
same `Agent` class -- what differs is the tailored role prompt the parent
writes when hiring them.

You watch and steer the whole company from a **web UI**: the org chart
fans out into a box per team as agents are hired, and clicking any agent
shows what it is generating right now -- token by token -- plus its
activity, full message history and charter. You can message, pause or
fire any agent mid-run, and answer the CEO from your phone.

See [ARCHITECTURE.md](ARCHITECTURE.md) for how everything works under
the hood.

## Highlights

- **Recursive hierarchy** -- CEO, manager, worker are one class with different prompts and tools.
- **Parallel departments** -- CEO fans out independent facets to concurrent managers.
- **Required Reviewer pattern** -- Teams hire a Reviewer; manager iterates until it signs off.
- **Shared workspace** -- Workers write real files via `write_workspace`, modify via `edit_workspace` with conflict detection. Files land in `./TaskGenie/<project>/`.
- **Blockers + user questions** -- Agents can `report_blocker` (propagates up) or `ask_user` (CEO only).
- **Session persistence** -- Ctrl+C saves state; `--resume` picks up where you left off.
- **Web UI** -- Live org chart, per-agent live generation (including model "thinking"), activity, history, files with who-wrote-what, stats, sarcastic Story Mode narrator, replay of past sessions. Works on a phone.
- **Steer any agent** -- Message an agent (delivered at its next turn), pause it, or fire it; its manager is told.
- **MCP tools** -- Drop a `mcp.json` and workers get external tools automatically.
- **Context management** -- Archivist compaction + large output dumping keep long runs from blowing the context window.

## Requirements

- Python 3.11+
- An OpenAI-compatible endpoint (LM Studio, vLLM, llama.cpp, etc.) with a tool-calling model loaded.
- `npx` / `uvx` on PATH for the default MCP servers (optional but recommended).

## Install

```bash
pip install -e .
cp .env.example .env             # edit your endpoint and keys
cp mcp.example.json mcp.json     # edit BRAVE_API_KEY or remove servers
```

## Run

```bash
# New task: runs it and opens the web UI
taskgenie "Build a physics game with slides and ball pits."

# Persistent server: start, resume, watch and replay sessions from the
# browser (one session runs at a time)
taskgenie --serve

# Pin the project directory name
taskgenie "Build a chess engine" --project ChessEngine

# List sessions
taskgenie --list
taskgenie --list --filter "game"

# Resume (latest or by id)
taskgenie --resume
taskgenie --resume 2026-05-25-build-a-physics-game-e9bc

# View stats / the agent hierarchy for a past session
taskgenie --stats <session-id>
taskgenie --tree <session-id>

# Delete a session
taskgenie --delete <session-id>

# Headless mode (CI/scripting): no web UI, no prompts
taskgenie --headless "Summarize this codebase"

# JSON output
taskgenie --json "Compare cloud GPU pricing" -o report.html
```

The terminal prints the web UI link (it carries your access token, so the
first click signs you in) and a compact line per significant event.
Prompts can be answered in the browser **or** typed in the terminal.

### The web UI

- **Org chart** -- every manager's team is a box; boxes nest for sub-teams.
  A glowing ring means the agent is generating right now. Double-click a
  team to collapse it; *Follow* keeps the inspector on whatever just happened.
- **Inspector** (click an agent) -- *Live* (the reply streaming in, its
  "thinking", tool calls as they are written), *Activity*, *History* (the
  full message history), *Charter* (system prompt), *Details* (task,
  report, follow-ups, tokens, memory compactions). Message / Pause / Fire
  from here.
- **Log**, **Files** (every file with the agent that wrote it, preview,
  download, zip export), **Story**, **Stats**, **Report**, **Sessions**
  (start / resume / replay with a timeline scrubber).
- When the CEO asks a question, gets blocked, or finishes a turn, a card
  appears for your answer or follow-up (with Retry / Reset team / Export /
  End session), plus an alert sound and a flashing tab title.

Keyboard: `1`-`7` views, `j`/`k` next/previous agent, `g` follow, `f`
hide fired agents, `.` fit, `m` message the selected agent, `/` search the
log, `?` help, `Esc` close.

### On your phone

The UI listens on `127.0.0.1` by default. To open it from your phone on
the same network (or over a VPN to it), set `TASKGENIE_WEB_HOST=0.0.0.0`
in `.env`, start TaskGenie, then click the phone icon in the web UI on
your computer and scan the QR code. Your phone stays signed in.

Access is protected by a random token (stored in `.taskgenie/web_token`,
so bookmarks survive restarts) and limited to private networks
(`TASKGENIE_WEB_ALLOWED_NETWORKS`). Browsers only allow notifications on
HTTPS pages or localhost; to get them on a phone, point
`TASKGENIE_WEB_CERT` / `TASKGENIE_WEB_KEY` at a certificate your phone
trusts (e.g. from mkcert). Otherwise you get in-page alerts and sound.

### Trying it without a model

`scripts/demo_llm.py` is a scripted OpenAI-compatible server that plays a
small company (with streamed "thinking"), so you can explore the UI
without loading a model:

```bash
python scripts/demo_llm.py --port 9123 --speed 0.5 &
TASKGENIE_BASE_URL=http://127.0.0.1:9123/v1 TASKGENIE_MODEL=demo taskgenie --serve
```

### Follow-ups

When the CEO completes a turn you stay in the session: send a follow-up
from the card in the browser (or type it in the terminal). Commands:
`/done`, `/status`, `/retry`, `/reset`, `/export`.

## Where files land

```
./TaskGenie/build-a-physics-game/      ← open this folder
  game.py, entities.py, ...            ← worker-produced deliverables
  README.md                            ← CEO's report

./.taskgenie/sessions/<auto-id>/       ← session metadata
  state.json                           ← for --resume
  events.jsonl                         ← event log (also drives replay)
  final.md, final.html, final.json     ← artifacts
```

(On Windows and macOS, running from a checkout of this repo would make
`./TaskGenie` the same folder as the `taskgenie` package; deliverables go
to `./TaskGenie-projects/` instead.)

## Configuration

All config is via `.env`. See [`.env.example`](.env.example) for the
full list with comments. Key vars:

| var | default | meaning |
|---|---|---|
| `TASKGENIE_BASE_URL` | `http://localhost:1234/v1` | OpenAI-compatible endpoint |
| `TASKGENIE_API_KEY` | `lm-studio` | Bearer token (falls back to `OPENAI_API_KEY`) |
| `TASKGENIE_MODEL` | (auto-detect) | Model name (empty = first model at endpoint) |
| `TASKGENIE_CEO_MODEL` | (none) | Override model for CEO role |
| `TASKGENIE_MANAGER_MODEL` | (none) | Override model for managers |
| `TASKGENIE_WORKER_MODEL` | (none) | Override model for workers |
| `TASKGENIE_MAX_DEPTH` | `8` | Max hierarchy depth |
| `TASKGENIE_MAX_TURNS` | `1000` | Max LLM turns per agent |
| `TASKGENIE_MAX_CONCURRENT_LLM` | `2` | Concurrent LLM calls cap |
| `TASKGENIE_MAX_CONCURRENT_SYSTEM_LLM` | `1` | Separate cap for Archivist / narrator calls |
| `TASKGENIE_STREAM` | `true` | Stream replies (powers the live view); turn off if your server's streaming is broken |
| `TASKGENIE_NARRATOR` | `true` | Story Mode narration (an extra LLM call about every 45s) |
| `TASKGENIE_WEB_HOST` | `127.0.0.1` | Web UI bind address; `0.0.0.0` for LAN / VPN access |
| `TASKGENIE_WEB_PORT` | `8765` | Web UI port (the next free one is used if taken) |
| `TASKGENIE_WEB_TOKEN` | (generated) | Access token; empty = generate and keep in `.taskgenie/web_token` |
| `TASKGENIE_WEB_OPEN_BROWSER` | `true` | Open the UI in a browser on start (`--no-browser` too) |
| `TASKGENIE_WEB_ALLOWED_NETWORKS` | `private` | Who may connect: `private` and/or CIDRs |
| `TASKGENIE_WEB_CERT` / `_KEY` | (none) | Serve over HTTPS |

## Safety

`exec_code` / `exec_workspace` run real subprocesses with a timeout
and env scrub but are **not a security sandbox**. Run this in a VM.

The web UI can steer agents that run shell commands, so it is locked down:
token sign-in swapped for an HttpOnly SameSite=Strict cookie, private
networks only, same-origin WebSocket checks, a strict Content Security
Policy, and agent-produced files are only ever downloaded (never rendered
on the UI's origin).

## Status

Everything listed above is implemented and tested. See
[ARCHITECTURE.md](ARCHITECTURE.md) for internals.

**Known limitations**: one session runs at a time per process; bus queues
drop oldest on overflow (the web UI resyncs when that happens); MCP uses
stdio transport only; agents interrupted by a restart are not resumed
automatically -- the CEO is told who was interrupted and re-assigns them.
