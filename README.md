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
- **Agents message each other** -- Any agent can `message` anyone below it or its own manager. A message wakes an agent that's waiting, and an idle one just to answer. So does one from you: write to any agent from its card, and an idle one answers in the conversation.
- **Recursive hierarchy** -- CEO, manager and worker are one class with different prompts and tools. Managers hire sub-managers as deep as the work needs.
- **Parallel teams, real review** -- Independent work runs concurrently; teams hire a Reviewer for their deliverables and iterate until it signs off.
- **Deliverables you can follow** -- The CEO keeps a list of what it has to deliver, and managers with many parts keep their own. Items move by themselves: in progress when someone is assigned, done when their lead *accepts* the result, not when someone says so. The plan can change: items get added, dropped (with why) and reopened.
- **Shared workspace** -- Workers write real files via `write_workspace`, modify via `edit_workspace` with conflict detection. Files land in `./TaskGenie/<project>/`.
- **Its own model queue** -- Never sends your server more requests than it has slots, and serves the CEO and managers first: a lead is never stuck behind hundreds of workers.
- **Long-running agents** -- Agents compact themselves near the end of their context window, in their own conversation, so a server that caches conversations reads almost nothing new. A fact sheet from the harness (running tasks, team, files) rides along. Large tool outputs go to files.
- **Built for big orgs** -- Several sessions at once in `--serve`, each on its own thread and event loop, apart from the web UI's: a busy session never freezes the others or your phone. A save appends only what each agent added since the last one, so it stays cheap with hundreds of agents and long histories. Saved while it works (every 30 s, not just between turns), so even a crash mid-run resumes; `--resume` picks up where you left off.
- **Web UI** -- Chat, live org chart, per-agent live generation (including the model's "thinking"), activity, history, files with who-wrote-what, stats, a Story Mode narrator in ten voices (or two taking turns, as a commentary duo), replay of past sessions. Works on a phone.
- **Leads talk to each other** -- Any manager messages any other lead directly (a `directory` says who owns what): the CEO isn't everyone's relay.
- **Steer any agent** -- Message an agent, pause it, or fire it (its manager is told).
- **Pause a whole session** -- Replies being written are finished; agents in line for the model hold at once and get in line again on Resume, so a pause is quick with hundreds of them queued, and with the server down. Code that's running goes on ("Agents paused, 1 job still running": the model is free from here, and the result is saved with the agent, without a model call; a search is stopped, and made again after). It says "Paused" once all of it is done and saved. Resume goes on from there, and a Stop then loses nothing in progress. Paused, stopped and resumed (say, around an update), the session picks up in place: agents that were working carry on, those waiting on their team wait again, and nobody has to be woken or re-assigned. If the update changed the tools, each agent is told what changed in its own at its next turn.
- **Blockers + questions** -- Agents `report_blocker` up the chain; only the CEO asks you (`ask_user`).
- **MCP tools** -- Drop a `mcp.json` and workers get external tools automatically.

## Quick start

You need [Docker](https://docs.docker.com/get-docker/) (Docker Desktop on
Windows and macOS) and a model server with an OpenAI-compatible API (LM
Studio, llama.cpp, vLLM, Ollama...) running a model that calls tools.

- **Windows:** double-click `start.cmd`
- **Linux / macOS:** `./start.sh`

The first time, it asks where your model server is (and checks it
answers), how many tokens one request can hold and how many requests the
server runs at once -- read from the server when it says (llama.cpp, vLLM,
LM Studio, Ollama), so you just confirm -- whether the model can see
pictures, and whether agents get Node.js and a real browser to test web
pages in. Then it builds TaskGenie's
containers -- TaskGenie itself, and the runner its agents' code runs in
(never on your machine: see [Safety](#safety)) -- starts them and opens the
web UI, signed in. It starts Docker Desktop if it isn't running.

Run it again any time to open the UI. `update` rebuilds TaskGenie with the
latest code, `stop` stops it (`stop.cmd` on Windows; sessions are kept),
`logs` follows the server's output and `link` opens the UI again:
`start.cmd update`, `./start.sh logs`. Deliverables land in
`TaskGenie-projects/`; the answers are in `.env` and
`compose.override.yaml`, yours to edit (see
[Configuration](#configuration)).

TaskGenie runs only in Docker, on any machine that has it: there's no
way to run it, or its agents' code, on your machine directly.

## Requirements

- [Docker](https://docs.docker.com/get-docker/) (Docker Desktop on Windows and macOS).
- An OpenAI-compatible endpoint (LM Studio, vLLM, llama.cpp, etc.) with a tool-calling model loaded. Parallel slots and conversation (prefix) caching help a lot -- see [Setting it up for your server](#setting-it-up-for-your-server).

## Run

The launcher (`start.cmd` / `./start.sh`) runs `taskgenie --serve` in its
container: start, resume, watch and replay sessions from the browser
(several can run at once: `TASKGENIE_MAX_SESSIONS`). The command line works
in the container too:

```bash
alias tg='docker compose exec taskgenie taskgenie'

# New task, headless (CI/scripting): no web UI, no prompts. The result goes
# to stdout. Exit code: 0 done, 1 error, 2 it needs you (a question, a
# blocker: resume it without --headless to answer)
tg --headless "Summarize this codebase"
tg --json "Compare cloud GPU pricing" -o /projects/report.html

# Pin the project directory name
tg --headless "Build a chess engine" --project ChessEngine

# List sessions
tg --list
tg --list --filter "game"

# View stats / the agent hierarchy for a past session
tg --stats <session-id>
tg --tree <session-id>

# Replay a session's harness refusals (a `complete` turned back, a bad
# argument, an unknown tool, an overwrite of an unread file ...) against the
# current code: which are still refused, which would now pass. Read-only, no
# model, safe on a running session. --json for machine output.
tg --check <session-id>

# Delete a session. Its project folder stays, and the history TaskGenie keeps
# of it; if you've deleted the folder, that history goes too
tg --delete <session-id>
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
- **Org chart** -- every lead's team is a card: the lead on top with how far
  the team is, its people below, its own leads' teams as cards inside. The
  whole company fits the screen, 9 agents or 1,600: from afar it's a map of
  who's working, done or stuck under the names of the departments; zoom in
  (scroll, pinch, or tap a team) for names and what each agent is doing.
  Find an agent by name or task, or show only those working, done or in
  need of attention. A glowing ring means the agent is generating right now;
  a dotted ring means it's waiting for a model slot (the header shows
  `6/8 slots · 37 queued`, and the inspector its place in line). *Waits*
  outlines those someone is waiting for. Double-click a team to collapse it.
  *Follow* keeps the inspector on whatever just happened.
- **Deliverables** (above the org chart) -- what the CEO has to deliver, with
  who's on each item, its state and how many of its parts are done. Unfold an
  item for the parts its managers list; click one to see its team on the
  chart. "Awaiting review" means finished, but not yet accepted by its lead.
- **Inspector** (click an agent) -- *Live* (the reply streaming in, its
  "thinking", tool calls as they are written), *Activity*, *History* (the
  full message history), *Charter* (system prompt), *Details* (task,
  report, follow-ups, tokens, memory compactions). Message / Pause / Fire
  from here.
- **Log** (search; problems / you / milestones; one agent or a lead's
  whole team), **Files** (every file with the agent that wrote it, a
  preview of text and of the pictures agents save, download, and a zip button: "Download release" when the project has a
  `release/` folder, else "Download all"),
  **Story** (running commentary; switch the narrator off or on and pick its
  voice there, for the session),
  **Stats** (including time each agent spent generating vs. waiting for a
  slot), **Report**, **Sessions** (start / pause / resume / stop / replay
  with a timeline scrubber). The CEO names a session when it starts; the
  pencil next to the name (also at the top of the page) changes it. Pause
  (also under the chat) lets every agent finish the reply it's writing and
  the code it's running, then holds the session: the safe way to stop one
  (to restart the model server, or TaskGenie, under it:
  Resume puts everyone back where they were).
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

Docker publishes the UI on `127.0.0.1` only. To open it from your phone
on your network (or over a VPN to it), publish it on that address too, in
a `compose.override.yaml`, and tell TaskGenie where that is (in the
container it only sees the container's own addresses):

```yaml
services: {taskgenie: {ports: ["100.64.1.2:8765:8765"]}}
```

```bash
TASKGENIE_PUBLIC_URL=http://100.64.1.2:8765     # in .env
```

Then `start.cmd update` (`./start.sh update`), click the phone icon in
the web UI on your computer and scan the QR code. Your phone stays
signed in. Over plain HTTP the sign-in link and the cookie after it
travel unencrypted: fine on your own network or a VPN like Tailscale, but
for anything else use the HTTPS settings below.

Access is protected by a random token (kept in TaskGenie's data volume,
so bookmarks survive restarts). In Docker every connection comes through
Docker's own network, so `TASKGENIE_WEB_ALLOWED_NETWORKS` can't tell who's
connecting: what you publish the port on (and the token) decides who can
reach it -- publish it only on addresses you trust. Browsers only allow notifications on
HTTPS pages or localhost; to get them on a phone, point
`TASKGENIE_WEB_CERT` / `TASKGENIE_WEB_KEY` at a certificate your phone
trusts (e.g. from mkcert). Otherwise you get in-page alerts and sound.

### Trying it without a model

`scripts/demo_llm.py` is a scripted OpenAI-compatible server that plays a
small company (with streamed "thinking"), so you can explore the UI
without loading a model:

```bash
python scripts/demo_llm.py --host 0.0.0.0 --port 9123 --speed 0.5   # needs aiohttp
# then in .env:
#   TASKGENIE_CONTAINER_BASE_URL=http://host.docker.internal:9123/v1
#   TASKGENIE_MODEL=demo
# and start.cmd update (./start.sh update)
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
  (80%) of it, and before a new task when they carry a long history of
  earlier ones (`TASKGENIE_COMPACT_BETWEEN_TASKS_TOKENS`). What a
  compaction replaces stays in files the agent can read back.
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
./TaskGenie-projects/build-a-physics-game/   ← open this folder (TASKGENIE_PROJECTS_HOST_DIR)
  game.py, entities.py, ...                  ← worker-produced deliverables
  release/                                   ← what the CEO delivers: the finished
                                               product only (no drafts or notes).
                                               The Files zip and the report's
                                               "Download release" take this folder
  README.md                                  ← CEO's report (TASKGENIE_REPORT.md if
                                               the team wrote a README of its own)

taskgenie-data volume: /data/.taskgenie/sessions/<auto-id>/   ← TaskGenie's alone
  state.json                           ← for --resume (plus an index of agents)
  agents/                              ← per agent: a head file and a message journal
  events.jsonl                         ← event log (also drives replay)
  view.json                            ← checkpoint of the web view
  final.md, final.html, final.json     ← artifacts

taskgenie-work volume: /work/<auto-id>/      ← shared with the runner
  scratch/<agent>/                     ← each agent's private files
  home/                                ← the session's home: what its snippets
                                         pip / npm install
```

The CEO is told to have the finished deliverables put into `release/` before
it completes (it asks once if the workspace has files but `release/` has none).
With nothing selected, the Files view downloads `release/` as
`<project>-release.zip`; with no `release/` folder it downloads the whole
project. The terminal's end-of-turn panel names the folder.

## Configuration

In the browser: **Settings**, in the menu. Most settings are there; what you
save holds at once, for running sessions too (requests that wait for the
model go out with the new server and model), or the page says when it does.
What tools' descriptions tell agents (the snippet and job limits, pictures)
takes a restart.

Or via `.env`: see [`.env.example`](.env.example) for the full list with
comments. A setting saved in the browser wins over it, and over the
environment, until you take it back there ("Use that"); TaskGenie says at its
start which ones do. They're in `settings.json` in the data dir. An API key
saved there is never shown again, and only sent to the address it was entered
for; `.env`'s key only to `.env`'s address.

Only via `.env`, on purpose: who can open the page and where (`TASKGENIE_WEB_*`),
what of the environment agents' code sees (`TASKGENIE_EXEC_ENV_PASSTHROUGH`),
and where TaskGenie keeps and finds its files.

In Docker, `compose.yaml` sets some of these for the container itself, and
what `.env` says for them is ignored: `TASKGENIE_BASE_URL` (set
`TASKGENIE_CONTAINER_BASE_URL` instead), `TASKGENIE_PROJECTS_DIR` (set
`TASKGENIE_PROJECTS_HOST_DIR`, the folder on your machine),
`TASKGENIE_MCP_CONFIG` (mount your `mcp.json`), `TASKGENIE_WEB_PORT` and
`TASKGENIE_WEB_HOST` (publish another port or address in
`compose.override.yaml`, e.g.
`services: {taskgenie: {ports: !override ["127.0.0.1:9000:8765"]}}`),
`TASKGENIE_WEB_OPEN_BROWSER`, `TASKGENIE_DATA_DIR`, `TASKGENIE_WORK_DIR`,
`TASKGENIE_EXEC_SOCKET`, `TASKGENIE_MCP_SOCKET` and `TASKGENIE_MCP_HOME`.

Key vars:

| var | default | meaning |
|---|---|---|
| `TASKGENIE_ENV_FILE` | `.env` | The settings file read at start (relative to the current directory; empty = none). Variables already set win over it |
| `TASKGENIE_BASE_URL` | `http://localhost:1234/v1` | OpenAI-compatible endpoint (not in Docker: see the next) |
| `TASKGENIE_CONTAINER_BASE_URL` | `http://host.docker.internal:1234/v1` | The endpoint in Docker, as the container reaches it (`host.docker.internal` is your machine) |
| `TASKGENIE_API_KEY` | `lm-studio` | Bearer token (falls back to `OPENAI_API_KEY` for OpenAI's API or the `OPENAI_BASE_URL` endpoint only) |
| `TASKGENIE_MODEL` | (auto-detect) | Model name (empty = the first the endpoint lists that isn't an embedding model; asked again when the server no longer has it) |
| `TASKGENIE_CEO_MODEL` | (none) | Override model for CEO role |
| `TASKGENIE_MANAGER_MODEL` | (none) | Override model for managers |
| `TASKGENIE_WORKER_MODEL` | (none) | Override model for workers |
| `TASKGENIE_MAX_DEPTH` | `8` | Max hierarchy depth |
| `TASKGENIE_MAX_TURNS` | `1000` | Max LLM turns per agent run (turns spent waiting on the team don't count) |
| `TASKGENIE_MAX_AGENTS` | `0` | Most agents a session may have, fired ones aside: a stop for a runaway hiring loop (`0` = no limit) |
| `TASKGENIE_MAX_SESSION_TOKENS` | `0` | Stop a session past this many tokens in total (`0` = no limit). Prompt tokens the server read from its cache don't count |
| `TASKGENIE_CTX_WINDOW` | `128000` | Context window per agent (tokens): set it to your server's |
| `TASKGENIE_COMPACT_AT_PCT` | `0.8` | Agents compact themselves at this fraction of the window (`0` = never) |
| `TASKGENIE_COMPACT_BETWEEN_TASKS_TOKENS` | `40000` | An agent given a new task on top of this many tokens of history from earlier ones (or a quarter of the window, if that's less) compacts it before it starts, not in the middle of the new task (`0` = off) |
| `TASKGENIE_WORKSPACE_VERSIONS` | `true` | Keep the workspace's history: TaskGenie commits it (git, in its data dir, never the workspace's own `.git`) each time a worker finishes a task, each file under the agent that changed it (its tools' writes, or the code it was running then); agents read it with `workspace_history` / `workspace_diff` and put files back with `restore_workspace`. Not in it: dependency and cache folders, what a `.gitignore` in the project names, and git repositories inside it (an agent's `git clone`) |
| `TASKGENIE_SEARCH_CACHE_MB` | `512` | Memory for the files `search_workspace` has read (compressed, all sessions together), so a search of a big project only reads what changed. `0` = read everything every time |
| `TASKGENIE_AUTOSAVE_SECONDS` | `30` | Save this often while a session runs, when something changed -- during turns and while the CEO waits on you (`0` = only between turns) |
| `TASKGENIE_EXEC_TIMEOUT` | `600` | Seconds a worker's `exec_code` / `exec_workspace` may run (a test harness of 25 minutes: `1800`). Waiting for a free runner (`TASKGENIE_EXEC_CONCURRENCY`) doesn't count; a long run holds one of those the whole time |
| `TASKGENIE_JOB_MAX_SECONDS` | `14400` | Longest a background job (`start_job`: a dev server, a database, a long test run that keeps going between snippets) lives: it is stopped then. Jobs also end when their agent's run does, on a pause, a stop and at shutdown |
| `TASKGENIE_JOBS_PER_AGENT`, `TASKGENIE_JOBS_TOTAL` | `3`, `16` | Most background jobs one agent may have running, and all agents of every session together (`0` = none). Jobs hold no `TASKGENIE_EXEC_CONCURRENCY` slot |
| `TASKGENIE_RUNNER_MEMORY` | `8g` | Memory all agents' code together may use (the runner container's limit; compose.yaml) |
| `TASKGENIE_RUNNER_PIDS` | `2048` | Processes all agents' code together may have (the runner's limit) |
| `TASKGENIE_MEMORY` | `4g` | TaskGenie's own container's memory limit |
| `TASKGENIE_EXEC_ENV_PASSTHROUGH` | (none) | Names of variables (comma-separated) passed on to agents' code, e.g. an API key their deliverable needs. Nothing else of TaskGenie's environment is |
| `TASKGENIE_EXEC_SOCKET`, `TASKGENIE_WORK_DIR` | set by compose.yaml | The runner's socket, and the folder TaskGenie shares with it |
| `TASKGENIE_MCP_SOCKET`, `TASKGENIE_MCP_HOME` | set by compose.yaml | The mcp container's socket, and where MCP servers' homes are in it |
| `TASKGENIE_VISION` | `true` | The model takes pictures: agents get `view_image`, and a screenshot, chart or piece of art comes back as the tool's result for them to look at (the History tab shows it too). Set `false` for a text-only model. (If the server refuses a request with a picture anyway, TaskGenie sends it again without, sends no picture after that, and `view_image` tells agents so.) |
| `TASKGENIE_EXEC_BROWSER` | the image's | Snippets can run a headless browser (Python Playwright + Chromium): workers are told to test web pages in it. The image built with `WITH_BROWSER=true` sets it |
| `TASKGENIE_EXEC_CONCURRENCY` | CPUs, 2..8 | Snippets running at once, across all sessions (more wait their turn) |
| `TASKGENIE_MAX_CONCURRENT_LLM` | `2` | Requests in flight at the model server: set it to the server's parallel slots. The rest wait in TaskGenie's queue, CEO and managers first |
| `TASKGENIE_PRIORITY_SLOTS` | a quarter of the slots | Slots only the CEO, managers and the Archivist may use (`-1` = auto: 8 slots → 2; under 4 slots → none, and leads only go first in the queue) |
| `TASKGENIE_RESEND_REASONING` | `true` | Send the model's reasoning back with each turn (under the field the server used). Needed by templates that keep earlier turns' thinking; turn off for an API that rejects it |
| `TASKGENIE_CONVERSATION_FIELD` | `user` | Request field naming each agent's conversation (`session/agent`), for engines that cache per conversation by id; empty = don't send one |
| `TASKGENIE_MAX_OUTPUT_TOKENS` | `32768` | Most tokens one reply may have, thinking included (`0` = no limit): a model stuck in a reasoning loop stops there instead of filling its context |
| `TASKGENIE_REQUEST_TIMEOUT` | `600` | Seconds to wait for a model reply to start and between streamed pieces (with `TASKGENIE_STREAM=false`, for the whole reply); a 1M-token prompt read cold takes minutes. No retries inside a slot: TaskGenie retries itself (`TASKGENIE_LLM_RETRY_SECONDS`) |
| `TASKGENIE_LLM_RETRY_SECONDS` | `600` | How long a model call keeps retrying while the server is down (restarting, reloading a model, out of memory) before its agent fails. Meanwhile one call at a time probes the server, and the web UI says it's down |
| `TASKGENIE_MAX_CONCURRENT_SYSTEM_LLM` | `1` | Most Archivist compactions at once (the Archivist only runs when an agent's context overflowed; agents normally compact themselves, in their own lane) |
| `TASKGENIE_MAX_SESSIONS` | `3` | Sessions `--serve` runs at once (they share the model queue) |
| `TASKGENIE_STREAM` | `true` | Stream replies (powers the live view); turn off if your server's streaming is broken |
| `TASKGENIE_NARRATOR` | `true` | Story Mode narration (an extra LLM call about every 30s that never takes a worker's place: a free slot nobody is waiting for, or an idle reserved one). The Story tab switches it off or on for one session |
| `TASKGENIE_NARRATOR_STYLE` | `cynic` | Who narrates new sessions: `cynic`, `zoomer`, `nature`, `noir`, `sports`, `linkedin`, `bard`, `mission`, `haiku`, `coach`, `surprise` (one at random), or two joined with `+` for a commentary duo that takes turns, each answering the other (`sports+nature`). The Story tab changes it while a session runs |
| `TASKGENIE_NARRATOR_CONTEXT` | `262144` | Tokens each narrator voice's conversation may use (at most the window). At 80% (or sooner, so the reply still fits) its older turns condense to the lines said in them: it keeps the whole story, only the details go. A server that says it's too long anyway gets it condensed further and asked again |
| `TASKGENIE_NARRATOR_VOICES` | (none) | A JSON file of your own voices: `{"pirate": {"name": "Pirate", "blurb": "Arr", "style": "A pirate captain who..."}}` |
| `TASKGENIE_WEB_HOST` | `127.0.0.1` | Web UI bind address; `0.0.0.0` for LAN / VPN access |
| `TASKGENIE_WEB_PORT` | `8765` | Web UI port (the next free one is used if taken). Not in Docker: see above |
| `TASKGENIE_WEB_TOKEN` | (generated) | Access token; empty = generate and keep in `.taskgenie/web_token` |
| `TASKGENIE_WEB_OPEN_BROWSER` | `true` | Open the UI in a browser on start (`--no-browser` too) |
| `TASKGENIE_WEB_ALLOWED_NETWORKS` | `private` | Who may connect: `private` and/or CIDRs. (In Docker every client arrives through Docker's network: what you publish the port on decides who can reach it) |
| `TASKGENIE_PUBLIC_URL` | (none) | Where your phone reaches TaskGenie (comma-separated), for the pairing QR code: the address you published the port on (README: On your phone). Behind a proxy, the address its pages have |
| `TASKGENIE_WEB_CERT` / `_KEY` | (none) | Serve over HTTPS |
| `TASKGENIE_TEMPERATURE` | `0.1` | Sampling temperature for every model call (dropped for a model that refuses one) |
| `TASKGENIE_COMPACT_KEEP_RECENT` | `3` | How many of an agent's latest messages a compaction keeps word for word (a tool's reply always with the turn that called it) |
| `TASKGENIE_DUMP_OVER_BYTES` | `131072` | A tool's reply bigger than this goes to the agent's scratch, in parts, with a pointer in its history (at least 2048; `0` = no limit of its own). Whatever this says, so does one over a quarter of `TASKGENIE_CTX_WINDOW`, or over what's left of it |
| `TASKGENIE_MCP_CONFIG` | `./mcp.json` | The MCP servers' configuration (compose mounts it at `/config/mcp.json`) |
| `TASKGENIE_MCP_CALL_TIMEOUT` | `60` | Seconds an MCP tool call may take |
| `TASKGENIE_MCP_CONNECT_TIMEOUT` | `120` | Seconds an MCP server may take to start and answer (its first start may download it); TaskGenie then starts without it and says so. All start at once |
| `TASKGENIE_TOKEN_COST_PER_MILLION` | `0` | Price per million tokens, for the cost line in `--stats` (0: not shown) |
| `TASKGENIE_DATA_DIR` | `.taskgenie` | Sessions, logs, the settings saved in the browser and the web token (compose: the `taskgenie-data` volume) |
| `TASKGENIE_LOG_LEVEL` | `WARNING` | Python logging level |
| `TASKGENIE_HEADLESS` | `false` | Run without prompts (also `--headless`): questions and blockers end the run |

## Safety

Workers run code (`exec_code` / `exec_workspace`), and they decide what
code from what they read: the task, files, web pages an MCP tool fetched,
each other's messages. Text that tricks one agent (a prompt injection), or
a model that's simply wrong, gets to run code. Managers and the CEO can't
run code themselves, but they can hire a worker and tell it what to run.

So that code never runs on your machine, and never beside TaskGenie
itself. TaskGenie runs in three containers (compose.yaml), from one image:

- **taskgenie** -- the agents, the web UI and your sessions (the
  `taskgenie-data` volume). It never runs code its agents wrote.
- **runner** -- where agents' code runs (`taskgenie/execd.py`). It shares
  only two folders with TaskGenie: the projects folder (deliverables:
  `./TaskGenie-projects`, or `TASKGENIE_PROJECTS_HOST_DIR`) and the work
  folder (agents' scratch, the sessions' homes, download caches). Not
  TaskGenie's data (sessions, the web token), its settings (your model
  server's key: of `.env` it gets nothing, only names in
  `TASKGENIE_EXEC_ENV_PASSTHROUGH`), its processes or its network.
- **mcp** -- where MCP servers run, the same way but apart from agents'
  code: their keys (`mcp.json`'s `env`), processes, pipes and homes are out
  of its reach.

Everything there runs unprivileged (TaskGenie's uid 1000), with a
read-only system, no capabilities and `no-new-privileges` -- except the
runner's and mcp's own daemons and each run's supervisor: root, with only
the capabilities to switch users and to kill, so agents' code can't signal
or trace them, or replace the socket TaskGenie reaches them through (its
folder is root's). The daemons answer only TaskGenie: agents' code asking
for a run of its own is refused.

What all agents' code together may use is the runner's limit
(`TASKGENIE_RUNNER_MEMORY`, `TASKGENIE_RUNNER_PIDS`): a runaway snippet --
a fork bomb, a swarm of browsers -- hits that, not TaskGenie, and the
kernel's out-of-memory killer takes snippets first (and the agent is told
its snippet was killed for memory). Nothing a snippet starts outlives the
call (a server, a database or a long test run is a background job:
`start_job`, `job_status`, `stop_job` -- also in the runner, also under a
supervisor, and always ended with its agent's run, a pause, a stop,
shutdown or `TASKGENIE_JOB_MAX_SECONDS`): each run has a supervisor that everything it starts stays under --
even what daemonizes, starts a new session or clears its environment --
and when the run ends (or times out, or its agent is stopped) it's all
killed, and the agent told if something was still running.
`TASKGENIE_EXEC_CONCURRENCY` limits how many run at once. If the runner
isn't up, nothing runs -- never anywhere else instead.

TaskGenie still reads and writes the shared folders for its agents (the
file tools, the README it writes, exports), while agents' code may be
changing them: every such file is opened from the folder's root through
no link (a folder swapped for a link to TaskGenie's own data is refused,
even mid-operation), only regular files, never a hardlink.

The image comes with what agents' snippets reach for: git, curl, wget, jq,
sqlite3, ripgrep, zip, file, tree, a C toolchain (gcc, make, cmake), uv, Tk
with a virtual display (`xvfb-run`), and Python's pytest, requests, numpy,
pandas, Pillow, matplotlib, pyyaml, jinja2, beautifulsoup4, lxml and
pygame. `--build-arg WITH_NODE=true` gives agents Node.js (the current
long-term release, with npm and TypeScript), and `WITH_BROWSER=true` a real
headless browser to test web pages in (Playwright + headless Chromium for
Python, with pytest-playwright, and Node's `@playwright/test`; about 1.1 GB
more). `EXTRA_APT`, `EXTRA_PIP` and `EXTRA_NPM` add your own (Debian,
Python and Node packages: ffmpeg, pandoc, Go, Java, Rust...). Set build
args in a `compose.override.yaml` (the launcher asks about Node and the
browser). Workers are told what's installed; what they `pip install` or
`npm install` stays for the session, and downloads are cached for every
session. A commit an agent makes carries its name.

MCP servers run in the mcp container: mount your `mcp.json` at
`/config/mcp.json` in the taskgenie service (see compose.yaml; `npx`
servers need node). Each gets a home and a download cache of its own
there, and its `env`; if the container restarts, TaskGenie connects again
at the next call. They see the projects folder, like agents' code. A
server that fetches or searches the web is still a way for data to leave.
Pin versions rather than letting `npx -y` / `uvx` fetch the latest at
every start.

*What's still exposed:* the projects folder (an agent can wreck or poison
the deliverables: treat them as untrusted code until you've read them),
other sessions (every session's agents' code runs in the one runner as one
user: it sees every project and scratch folder, and other sessions'
running snippets), other agents (through what they read), and the network: the runner reaches the internet, and through it
whatever your machine can (your LAN, your model server). Escaping a
container takes a container or kernel exploit. Keep secrets TaskGenie
doesn't need out of its `.env`.

The model server stays on your machine (`host.docker.internal:1234`; set
`TASKGENIE_CONTAINER_BASE_URL` in `.env` for another). The UI is published
on 127.0.0.1 only: for your phone over a VPN, publish it on your VPN
address too, in a `compose.override.yaml` (merged in automatically; git
ignores it).

The web UI can steer agents that run shell commands, so it is locked down:
token sign-in swapped for an HttpOnly SameSite=Strict cookie, private
networks only, same-origin WebSocket checks, a strict Content Security
Policy, and agent-produced files are only ever downloaded (never rendered
on the UI's origin).

## Development

TaskGenie runs on Linux (in its image), and so do its tests. Each test
module is a script; they start a runner of their own. From a checkout, in
the image (built with the browser, for the web smoke test):

```bash
docker compose build taskgenie
docker run --rm -v "$PWD:/src:ro" -w /src --entrypoint python taskgenie -m tests.test_runner_container
docker run --rm -v "$PWD:/src:ro" -w /src --entrypoint python taskgenie scripts/web_smoke.py
# The runner as compose runs it (root, with only its capabilities; the
# tests drop to uid 1000 after starting it):
docker run --rm --user 0 --cap-drop ALL --cap-add SETUID --cap-add SETGID \
  --cap-add KILL -v "$PWD:/src:ro" -w /src --entrypoint python taskgenie \
  -m tests.test_runner_container
```

CI runs them on Linux (`.github/workflows/ci.yml`), with ruff, mypy and
pylint.

The image's Python packages are pinned (`docker/constraints.txt`, used while
building only: agents' own installs aren't held to it). To upgrade them, build
without it (`--build-arg PIP_CONSTRAINT=`), run the tests, then write the
tested versions back:

```bash
docker run --rm --entrypoint pip taskgenie freeze --all \
  | grep -viE '^(pip|setuptools|wheel|playwright|uv|taskgenie)==' | grep '=='
```

(An `EXTRA_PIP` package that needs another version of a pinned one fails the
build: pick a version that fits, or upgrade as above.)

## Status

Everything listed above is implemented and tested. See
[ARCHITECTURE.md](ARCHITECTURE.md) for internals.

**Known limitations**: agents interrupted by a restart are not resumed
automatically -- the CEO is told who was interrupted and re-assigns them
(those of a paused session go on where they were);
bus queues drop oldest on overflow (the web UI resyncs when that
happens); MCP uses stdio transport only.
