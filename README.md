# TaskGenie

Task in, working software (or research, or report) out.

"A datacenter full of agents", as a real, 100%-local harness. A CEO hires
managers, who hire sub-managers and workers -- spec writers, builders,
reviewers, whatever the task needs -- who do the actual work. The CEO
delegates everything, and an org of hundreds of agents is the point, not
an accident: TaskGenie queues the model calls, saves the agents and draws
the org chart with that in mind. Every agent is the same `Agent` class --
what differs is the tailored role prompt its manager writes when hiring it.

You run the company by **talking to the CEO**: a chat in the web UI
(or your terminal) where you give it the task, ask how it's going, change
the plan or answer its questions -- also while the team works. The CEO
checks on its team, asks the managers, and tells you. Behind the chat, the
org chart fans out into a box per team as agents are hired, and clicking
any agent shows what it is generating right now -- token by token -- plus
its activity, full message history and charter. You can message, pause or
fire any agent mid-run, from your phone too.

See [ARCHITECTURE.md](ARCHITECTURE.md) for how everything works under
the hood.

## Highlights

- **Talk to the CEO, any time** -- The chat is home. Ask "how's it going?" mid-run: the CEO reads its team's live status (`check_status`), messages the managers involved, and answers you. Change the plan, answer its questions, give follow-ups -- waiting on its team doesn't stop it hearing you.
- **Agents message each other** -- Any agent can `message` anyone below it or its own manager. A message wakes an agent that's waiting on its team; an idle one is woken just to answer.
- **Recursive hierarchy** -- CEO, manager and worker are one class with different prompts and tools. Managers hire sub-managers as deep as the work needs.
- **Parallel teams, real review** -- Independent work runs concurrently; teams hire a Reviewer for their deliverables and iterate until it signs off.
- **Shared workspace** -- Workers write real files via `write_workspace`, modify via `edit_workspace` with conflict detection. Files land in `./TaskGenie/<project>/`.
- **Its own model queue** -- Never sends your server more requests than it has slots, and serves the CEO and managers first: a lead is never stuck behind hundreds of workers.
- **Long-running agents** -- Agents compact themselves near the end of their context window, in their own conversation, so a server that caches conversations reads almost nothing new. A fact sheet from the harness (running tasks, team, files) rides along. Large tool outputs go to files.
- **Built for big orgs** -- Several sessions at once in `--serve`, each on its own thread and event loop, apart from the web UI's: a busy session never freezes the others or your phone. A save appends only what each agent added since the last one, so it stays cheap with hundreds of agents and long histories. Saved while it works (every 30 s, not just between turns), so even a crash mid-run resumes; `--resume` picks up where you left off.
- **Web UI** -- Chat, live org chart, per-agent live generation (including the model's "thinking"), activity, history, files with who-wrote-what, stats, a sarcastic Story Mode narrator, replay of past sessions. Works on a phone.
- **Steer any agent** -- Message an agent, pause it, or fire it (its manager is told).
- **Blockers + questions** -- Agents `report_blocker` up the chain; only the CEO asks you (`ask_user`).
- **MCP tools** -- Drop a `mcp.json` and workers get external tools automatically.

## Requirements

- Python 3.11+
- An OpenAI-compatible endpoint (LM Studio, vLLM, llama.cpp, etc.) with a tool-calling model loaded. Parallel slots and conversation (prefix) caching help a lot -- see [Setting it up for your server](#setting-it-up-for-your-server).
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
# browser (several can run at once: TASKGENIE_MAX_SESSIONS)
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

- **Chat** (the default view) -- your conversation with the CEO: the task,
  what you said, its replies, questions and blockers (answer right there),
  each report as it lands, and its exchanges with the managers. Type at any
  time: mid-run it's a message the CEO answers between steps; when the CEO
  is asking you something it's your answer; after a report it's your
  follow-up (a question gets an answer, new work gets done). Click a name
  to inspect that agent.
- **Org chart** -- every manager's team is a box; boxes nest for sub-teams.
  A glowing ring means the agent is generating right now; a dotted ring
  means it's waiting for a model slot (the header shows `6/8 slots · 37
  queued`, and the inspector its place in line). *Waits* draws who is
  blocked waiting on whom. Double-click a team to collapse it; past 60
  agents, teams below the second level start collapsed. *Follow* keeps the
  inspector on whatever just happened. The layout follows the screen's
  shape, so a phone held upright gets a tall chart.
- **Inspector** (click an agent) -- *Live* (the reply streaming in, its
  "thinking", tool calls as they are written), *Activity*, *History* (the
  full message history), *Charter* (system prompt), *Details* (task,
  report, follow-ups, tokens, memory compactions). Message / Pause / Fire
  from here.
- **Log** (search; problems / you / milestones; one agent or a lead's
  whole team), **Files** (every file with the agent that wrote it, preview,
  download, zip export), **Story**, **Stats** (including time each agent
  spent generating vs. waiting for a slot), **Report**, **Sessions**
  (start / resume / stop / replay with a timeline scrubber).
- With several sessions running, the header switches between them and
  flags any that needs you.
- When the CEO asks a question, gets blocked, or finishes a turn, the
  chat asks for your answer or follow-up (with Retry / Reset team / Export
  / End session), plus an alert sound and a flashing tab title; on the
  other views a card appears for it.

Keyboard: `1`-`8` views, `j`/`k` next/previous agent, `g` follow, `f`
hide fired agents, `w` waits, `.` fit, `m` message the selected agent, `/` search the
log, `?` help, `Esc` close.

### On your phone

The UI listens on `127.0.0.1` by default. To open it from your phone on
the same network (or over a VPN to it), set `TASKGENIE_WEB_HOST=0.0.0.0`
in `.env`, start TaskGenie, then click the phone icon in the web UI on
your computer and scan the QR code. Your phone stays signed in.
Over plain HTTP the sign-in link and the cookie after it travel
unencrypted: fine on your own network or a VPN like Tailscale, but for
anything else use the HTTPS settings below.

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

It doubles as a rehearsal rig: `--company 300` plays a generated company
of about 300 agents, `--chaos 0.05` makes 5% of replies go wrong the way
local models do (broken tool JSON, unknown tools, calls written as text,
empty replies, dropped streams, server errors, context overflows), and
`--slots 8` behaves like a server with 8 parallel slots and counts any
request that had to queue there (it should stay 0). `GET /demo/stats`
reports it all. `tests/test_rehearsal.py` runs a small version in CI, and
`scripts/web_smoke.py` drives a real browser through a whole session.

### Follow-ups

When the CEO completes a turn you stay in the session: send a follow-up
in the chat (or type it in the terminal). New work gets done and a new
report replaces the old one; a question ("did the tests pass?") just gets
an answer, and the report stays. Commands: `/done`, `/status`, `/retry`,
`/reset`, `/export`.

## Setting it up for your server

Four settings matter most once you point TaskGenie at a real model (all
in `.env`):

- **`TASKGENIE_MAX_CONCURRENT_LLM`** -- the number of parallel slots
  your server runs (LM Studio: max concurrent predictions; llama.cpp:
  `--parallel`; vLLM: `max-num-seqs`). TaskGenie never sends more than
  that and queues the rest itself, CEO and managers first, with a quarter
  of the slots kept for them (`TASKGENIE_PRIORITY_SLOTS`). With 8 slots,
  2 are reserved.
- **`TASKGENIE_CTX_WINDOW`** -- the context window your server gives each
  conversation. Agents compact themselves at `TASKGENIE_COMPACT_AT_PCT`
  (80%) of it.
- **Conversation caching** -- every request an agent makes, compaction
  included, extends the one before it, so a server that keeps each
  conversation's cache between turns only reads what's new. Without one,
  each turn re-reads the agent's whole history; with long windows that
  dominates the run time. Each request also names its conversation
  (`session/agent`, in the `user` field: `TASKGENIE_CONVERSATION_FIELD`)
  for engines that cache by id. llama.cpp matches by prompt instead: it
  picks the slot whose cached prompt matches best, and with `--cache-ram`
  keeps other conversations' prompts in RAM and swaps them back in. With
  far more agents than `--parallel` slots, give `--cache-ram` room for
  them.

  What to expect: TaskGenie's queue serves agents in order of role and
  arrival, not by which slot holds whose cache. An engine that keeps
  hundreds of conversations' caches (tiered RAM / disk, or llama.cpp's
  `--cache-ram` sized for them) reads only each turn's new tokens. One
  that caches only what's in its slots (a plain per-slot KV cache) reads
  most turns cold once active agents outnumber the slots. Stats shows
  the share of prompt tokens your server says it served from its cache
  (when it reports it: OpenAI-style `cached_tokens`, or llama.cpp's
  `cache_n`), and those don't count against `TASKGENIE_MAX_SESSION_TOKENS`
  or the cost estimate.
- **`TASKGENIE_RESEND_REASONING`** -- on by default: the model's thinking
  goes back with each turn, which templates that keep earlier turns'
  thinking need (and which keeps requests identical to what the server
  cached). Turn it off only for an API that rejects reasoning in requests.
  If your template has a `preserve_thinking` switch (Qwen 3.6+ and Qwen 4
  do, on by default), leave it on: with it off, every message to an agent
  re-renders its earlier turns and the cache can't serve the request.

## Where files land

```
./TaskGenie/build-a-physics-game/      ← open this folder
  game.py, entities.py, ...            ← worker-produced deliverables
  README.md                            ← CEO's report (TASKGENIE_REPORT.md if
                                         the team wrote a README of its own)

./.taskgenie/sessions/<auto-id>/       ← session metadata
  state.json                           ← for --resume (plus an index of agents)
  agents/                              ← per agent: a head file and a message journal
  events.jsonl                         ← event log (also drives replay)
  view.json                            ← checkpoint of the web view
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
| `TASKGENIE_API_KEY` | `lm-studio` | Bearer token (falls back to `OPENAI_API_KEY` for OpenAI's API or the `OPENAI_BASE_URL` endpoint only) |
| `TASKGENIE_MODEL` | (auto-detect) | Model name (empty = first model at endpoint) |
| `TASKGENIE_CEO_MODEL` | (none) | Override model for CEO role |
| `TASKGENIE_MANAGER_MODEL` | (none) | Override model for managers |
| `TASKGENIE_WORKER_MODEL` | (none) | Override model for workers |
| `TASKGENIE_MAX_DEPTH` | `8` | Max hierarchy depth |
| `TASKGENIE_MAX_TURNS` | `1000` | Max LLM turns per agent run (turns spent waiting on the team don't count) |
| `TASKGENIE_MAX_AGENTS` | `0` | Most agents a session may have, fired ones aside: a stop for a runaway hiring loop (`0` = no limit) |
| `TASKGENIE_MAX_SESSION_TOKENS` | `0` | Stop a session past this many tokens in total (`0` = no limit). Prompt tokens the server read from its cache don't count |
| `TASKGENIE_CTX_WINDOW` | `128000` | Context window per agent (tokens): set it to your server's |
| `TASKGENIE_COMPACT_AT_PCT` | `0.8` | Agents compact themselves at this fraction of the window |
| `TASKGENIE_AUTOSAVE_SECONDS` | `30` | Save this often while a session runs, when something changed -- during turns and while the CEO waits on you (`0` = only between turns) |
| `TASKGENIE_EXEC_TIMEOUT` | `60` | Seconds a worker's `exec_code` / `exec_workspace` may run |
| `TASKGENIE_MAX_CONCURRENT_LLM` | `2` | Requests in flight at the model server: set it to the server's parallel slots. The rest wait in TaskGenie's queue, CEO and managers first |
| `TASKGENIE_PRIORITY_SLOTS` | a quarter of the slots | Slots only the CEO, managers and the Archivist may use (`-1` = auto: 8 slots → 2; under 4 slots → none, and leads only go first in the queue) |
| `TASKGENIE_RESEND_REASONING` | `true` | Send the model's reasoning back with each turn (under the field the server used). Needed by templates that keep earlier turns' thinking; turn off for an API that rejects it |
| `TASKGENIE_CONVERSATION_FIELD` | `user` | Request field naming each agent's conversation (`session/agent`), for engines that cache per conversation by id; empty = don't send one |
| `TASKGENIE_REQUEST_TIMEOUT` | `600` | Seconds to wait for a model reply to start and between streamed pieces (with `TASKGENIE_STREAM=false`, for the whole reply); a 1M-token prompt read cold takes minutes. No retries inside a slot: TaskGenie retries itself (`TASKGENIE_LLM_RETRY_SECONDS`) |
| `TASKGENIE_LLM_RETRY_SECONDS` | `600` | How long a model call keeps retrying while the server is down (restarting, reloading a model, out of memory) before its agent fails. Meanwhile one call at a time probes the server, and the web UI says it's down |
| `TASKGENIE_MAX_CONCURRENT_SYSTEM_LLM` | `1` | Most Archivist compactions at once (the Archivist only runs when an agent's context overflowed; agents normally compact themselves, in their own lane) |
| `TASKGENIE_MAX_SESSIONS` | `3` | Sessions `--serve` runs at once (they share the model queue) |
| `TASKGENIE_STREAM` | `true` | Stream replies (powers the live view); turn off if your server's streaming is broken |
| `TASKGENIE_NARRATOR` | `true` | Story Mode narration (an extra LLM call about every 45s, only when nobody else is waiting for the model) |
| `TASKGENIE_WEB_HOST` | `127.0.0.1` | Web UI bind address; `0.0.0.0` for LAN / VPN access |
| `TASKGENIE_WEB_PORT` | `8765` | Web UI port (the next free one is used if taken) |
| `TASKGENIE_WEB_TOKEN` | (generated) | Access token; empty = generate and keep in `.taskgenie/web_token` |
| `TASKGENIE_WEB_OPEN_BROWSER` | `true` | Open the UI in a browser on start (`--no-browser` too) |
| `TASKGENIE_WEB_ALLOWED_NETWORKS` | `private` | Who may connect: `private` and/or CIDRs |
| `TASKGENIE_WEB_CERT` / `_KEY` | (none) | Serve over HTTPS |

## Safety

`exec_code` / `exec_workspace` run real subprocesses with a timeout
and env scrub but are **not a security sandbox**. Run this in a VM. (On
Windows each snippet runs in a job object, so a timeout ends everything
it started.)

The web UI can steer agents that run shell commands, so it is locked down:
token sign-in swapped for an HttpOnly SameSite=Strict cookie, private
networks only, same-origin WebSocket checks, a strict Content Security
Policy, and agent-produced files are only ever downloaded (never rendered
on the UI's origin).

## Status

Everything listed above is implemented and tested. See
[ARCHITECTURE.md](ARCHITECTURE.md) for internals.

**Known limitations**: agents interrupted by a restart are not resumed
automatically -- the CEO is told who was interrupted and re-assigns them;
bus queues drop oldest on overflow (the web UI resyncs when that
happens); MCP uses stdio transport only.
