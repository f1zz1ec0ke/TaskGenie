# AGENTS.md

Guidance for AI coding assistants (or humans new to the codebase) working
on TaskGenie. The user-facing intro lives in `README.md`; this file is
about navigating, modifying, and reviewing the source.

## What this project IS

A recursive multi-agent system: one `Agent` class, three role flavours
(CEO / manager / worker) differentiated by their tool set and system
prompt. Managers hire managers and/or workers; workers do the actual
work via concrete tools (read/write/edit/exec on the shared workspace,
plus MCP-provided tools).

Two storage zones per session:

- `.taskgenie/sessions/<id>/` — internal: `state.json`, `events.jsonl`,
  per-agent scratch dirs. Implementation detail; the user doesn't
  usually open these.
- `./TaskGenie/<project>/` — user-facing deliverables. Workers write
  here via `write_workspace`. A `README.md` copy of the CEO's report
  lands alongside.

## Layout

| File | What it owns |
|---|---|
| `taskgenie/agent.py` | `Agent` class. Run loop, tool dispatch, compaction integration, pipeline guard, mail (inbox, `message`, waking `await_results`, reply runs), `check_status`. Most "agent behavior" lives here. |
| `taskgenie/llm.py` | `LMStudioClient`. Retry-with-backoff, streaming; every call goes through `LLM.scheduler`. |
| `taskgenie/scheduler.py` | `SlotScheduler`: TaskGenie's own model queue. Never more requests in flight than the server's slots; lanes (CEO, managers + system, workers, background), reserved priority slots, a system cap. Thread-safe: one queue for every session's loop. |
| `taskgenie/org.py` | `Org`: one session's agents (by id) and its scratch / workspace roots; `current_org()`. |
| `taskgenie/events.py` | In-process `EventBus`. Subscribers get `asyncio.Queue`s on their own loop; publishing from another thread hands events over with `call_soon_threadsafe`. |
| `taskgenie/result.py` | `RunResult` dataclass + `to_tool_payload()` (the JSON shape parents see via `await_results`). |
| `taskgenie/prompts.py` | System prompts for CEO / manager / worker, plus the archivist's prompt. Load-bearing for behaviour. |
| `taskgenie/context.py` | Token counting + tool-output dumping (large tool replies spill to scratch with an in-message pointer). |
| `taskgenie/archivist.py` | History compaction: the agent summarises itself in its own conversation (default), the Archivist only after an overflow; splices summary + fact sheet + pinned instruction; the replaced messages go to files in the agent's scratch (`_save_history`). At a share of the window, or before a new task on top of a long history (`Agent._long_history_before`). Pure async function (no bus emits) raising `CompactionSkipped` / `CompactionTransientFailure` so the agent caller distinguishes outcomes. |
| `taskgenie/session.py` | Save / load / list. Per agent under `agents/`: a head file and an append-only message journal (`.jsonl`); a save appends what's new. `state.json` is the commit point (agent index with each journal's committed size). Atomic writes; `save_async` writes in a thread. `session.lock` keeps a session to one process. |
| `taskgenie/replay.py` | Rebuilding a session's `ViewModel` from `events.jsonl` without reading it all: `EventIndex` (row offsets), `view.json` checkpoints, `build_view`, `update_checkpoint`. |
| `taskgenie/check.py` | `--check <session-id>`: finds the harness's own replies (refusals, bad-argument errors, unknown tool ...) in a saved session's agents' histories, sorts them by kind, and re-runs the current check on the deterministic kinds (`complete` validators, schema fit, tool set). Read-only, no lock, no model. |
| `taskgenie/event_logger.py` | Background JSONL writer; bounded per-field truncation; `Queue.join()`-based drain. |
| `taskgenie/stats.py` | Deterministic post-run aggregation over `events.jsonl`. Skips replay events (`data["replay"] is True`). |
| `taskgenie/mcp_client.py` | MCP server subprocess management; per-call `wait_for` timeout. |
| `taskgenie/artifacts.py` | `final.{md,html,json}` writer; project-dir `README.md` copy. |
| `taskgenie/__main__.py` | CLI entry: argument parsing, `--list/--stats/--tree/--delete`, and `_main` wiring the session manager, prompt broker, web server and terminal together. |
| `taskgenie/runner.py` | `SessionRunner` (one session's turn loop: CEO turn -> prompt -> artifacts -> snapshot), `SessionManager` (one session in run mode, up to `TASKGENIE_MAX_SESSIONS` in `--serve`, each on its own thread and loop: `ActiveSession.call` / `wait` / `cancel`; `resume_async` reads a session's files in a thread; `pause` / `unpause`: `Org.holding`, every agent holds at its next turn boundary (`Agent._checkpoint`), or at once if its model call only waits (`Agent.leave_line`), saved once all are `settled()`; while paused every save records where each running agent is, `paused_runs`, and a resume after a restart puts them back: `reattach_paused_runs`, `Agent.resume_paused`), resume planning, `/reset`. |
| `taskgenie/interaction.py` | `PromptBroker` (the single open question/blocker/follow-up prompt, answered by browser or terminal) and `TerminalInput` (stdin reader thread). |
| `taskgenie/terminal.py` | Terminal output: event lines, prompt panels, end-of-turn panels. Agent text is printed as plain `Text`, never Rich markup. |
| `taskgenie/live.py` | `LIVE`: each agent's in-progress streamed reply (tokens never go on the bus). |
| `taskgenie/viewmodel.py` | `ViewModel`: server-side projection of a session from bus events (tree, activity, counters, log, file attribution, phase, prompt, report, story); also replays `events.jsonl`. |
| `taskgenie/web/server.py` | aiohttp app: auth middleware, REST endpoints, static frontend, WebSocket endpoint, port fallback, LAN addresses. |
| `taskgenie/web/hub.py` | `WebHub`: applies bus events to the ViewModel, pushes batched patches / live tokens to browsers, executes browser commands. |
| `taskgenie/web/security.py` | Token, network allowlist, origin check, session-id validation, security headers. |
| `taskgenie/web/static/` | No-build frontend: `index.html`, `style.css`, `js/{app,store,graph,layout,util}.js`, `vendor/` (Preact+htm, qrcode-generator, with licenses). `layout.js` decides where every agent goes on the org chart (plain data in and out), `graph.js` draws it on a canvas and takes the pointer. |
| `scripts/demo_llm.py` | Scripted OpenAI-compatible server (streams, reasoning, a small company) for demos and end-to-end tests without a model. `--company N` / `--chaos P` / `--slots K` make it a scale and fault rehearsal; `GET /demo/stats`. |
| `scripts/web_smoke.py` | Headless-browser smoke test of the web UI (Playwright) against the demo model; a CI job. |
| `taskgenie/tools/work.py` | Worker tool schemas + dispatchers (read/write/edit/exec on scratch + workspace). File safety: `_safe_path`, `_safe_open` / `_open_dir` (every folder from a trusted root, through no link), `replace_safe`. Snippets: `_run_argv` (the process-wide cap, the scrubbed environment), `_run_confined` (the runner's client: output cap, timeout). |
| `taskgenie/execd.py` | The runner: the daemon in the runner container (agents' code) and in the mcp container (MCP servers): a Unix socket, one run per connection, its stdio passed as file descriptors. Root in the container, with only SETUID / SETGID / KILL: it refuses connections from its own descendants (runs asking for runs), and runs each run under a `supervise` process (root: a run can't signal it) -- a subreaper, so everything the run starts stays its descendant and is killed when it ends or the client goes -- whose `start` step drops to uid 1000, prepares the home and becomes the run. And the client TaskGenie starts for each (`python -I execd.py run`). Standard library only. |
| `taskgenie/tools/jobs.py` | Background jobs: `start_job` / `job_status` / `stop_job`. A job is the runner's client (`runner_argv`, like a snippet) kept running in its own process group, its output in a log in scratch, no exec slot. Registry + reaper thread (lifetime, log size); `stop_agent` / `stop_all` are called when an agent's run ends (`Agent.run`), at a pause (`Agent._checkpoint`) and at shutdown. Killing the client ends the run in the runner. |
| `taskgenie/tools/wsindex.py` | What `search_workspace` and `list_workspace` share: a parallel scan of the workspace (one at a time per folder; calls that arrive meanwhile share the next, so each sees what was written before it) and the text files' contents, compressed, until their stat changes (`TASKGENIE_SEARCH_CACHE_MB`). Every wait checks the caller's `stopped()`. |
| `taskgenie/tools/matcher.py` | The lines a pattern matches: plain text in-process (`find`), a regex in a child process (`Apart`: `python -I` on this file, empty environment, in `/`) that can be killed and has a limit of processor time and memory. Standard library only. |
| `Dockerfile`, `compose.yaml` | All of TaskGenie in a container. |
| `taskgenie/tools/management.py` | Manager + CEO tool schemas (hire/assign/await/review/rehire/fire/ask_user/complete/...). Dispatched directly by `Agent._execute_tool`. |
| `taskgenie/versions.py` | The workspace's history: `WorkspaceVersions` (git whose git dir is in TaskGenie's data dir, the workspace only its work tree), a background committer per project fed when a worker's run ends (`Agent.run`), and what `workspace_history` / `workspace_diff` / `restore_workspace` read. Each changed file is committed under the agent that changed it, whoever's run ended: tool writes are noted with their time (`note_write`, from `work._record_written`), agents' code as time spans (`code_started`: snippets in `_run_argv`, once they have a slot, jobs while they run); a file's time in one agent's span is that agent's, overlapping spans go to the code that names the file, else to a TaskGenie commit naming them all. The folder's clock is measured against TaskGenie's each commit. Commits are made with the repository's writer lock (`_writer`, a flock): with it held, a `*.lock` of git's is a killed git's, and is removed; any git that writes passes `writing=True`, under it. Failing commits are told to the user (`on_trouble`) and in `workspace_history`; what can't be committed (`left_out`: repositories of the agents' own, `.gitignore`d, unreadable) is named in what the tools answer, and stops nothing else. |
| `taskgenie/tools/registry.py` | Tool registration, signature hashing for resume-time diff. |

## Conventions you MUST keep

- **`assistant.tool_calls` ↔ `tool` reply invariant.** Every
  `tool_call_id` in an `assistant` message MUST have a following
  `{"role": "tool", "tool_call_id": ...}` reply before the next
  `assistant` turn, or the API 400s. `_seal_tool_batch` in `agent.py`
  exists to maintain this when the loop returns early on
  `complete`/`report_blocker`/`ask_user`. If you add a new early-return
  path inside the for-loop, seal first.

- **Workspace paths go through `_safe_path` + `_safe_open`.** Never
  `Path.read_text` / `Path.write_text` directly on an
  LLM-supplied path. `_safe_path` validates containment and rejects
  NUL/control chars; `_safe_open` adds `O_NOFOLLOW` + hardlink refusal
  (st_nlink > 1) + parent-component symlink re-verification via
  `/proc/self/fd`. The threat model: an LLM tricked or jailbroken into
  emitting an attacker-controlled path shouldn't be able to escape the
  workspace or scribble on `/etc/passwd` via a hardlink.

- **Atomic JSON writes.** `Session.save` (`_atomic_write_text`) uses
  `NamedTemporaryFile` + `os.replace` + `os.fsync` on the directory. The same pattern in
  `artifacts.py` writes `final.{md,html,json}`. Capture `tmp.name`
  IMMEDIATELY after opening — if you defer until after `json.dump`,
  cleanup on serialization failure won't fire.

- **Never swallow your own cancellation.** `await some_task` raises
  `CancelledError` both when *that task* was cancelled and when the
  *awaiting* task is being cancelled (Ctrl+C, a parent firing you).
  If you catch it to report a cancelled child, re-raise when
  `asyncio.current_task().cancelling()` is nonzero -- otherwise the
  agent keeps running after it was told to stop (see
  `_tool_await_results`). If a cancellation can land while tool calls
  are unanswered, seal the batch before re-raising.

- **Bus events tagged `replay=True` are for live consumers only.**
  `bulk_load` re-emits spawn/state/blocked on resume so live views can
  rebuild the tree, but `stats.compute` ignores them so counters don't
  double on every resume. If you add a new event type that gets
  replayed, tag it.

- **Events belong to a session.** `Event.session_id` is filled from the
  `events.SESSION_ID` context variable, which a session's task sets.
  Code that emits on a session's behalf from *another* task (e.g. a web
  command handler) must set `SESSION_ID` around the call (see
  `WebHub._agent_command`), or its events are untagged -- and an
  untagged event belongs to no session: the session logs, the narrator
  and the web hub all drop it.

- **Agents belong to an org.** A session's agents live in its
  `org.Org` (`agent.org.agents`), never in a process-wide registry:
  several sessions run in one process. Look agents up through the
  agent's org (or `ActiveSession.org` from the web side); a new agent
  joins its parent's org. Only tests and CLI helpers outside a session
  use `current_org()`'s process default.

- **Every model call goes through the queue.** Call `LLM.chat` with the
  caller's `lane` ("ceo" / "manager" / "worker" via
  `scheduler.lane_for_role`, "system" for harness work an agent waits
  on, "background" for anything cosmetic) and `agent_id` / `label` so
  the UI can show who's waiting. Never call the endpoint around it:
  the queue only works if it sees everything.

- **An agent's model call goes through `Agent._in_line`.** A pause takes a
  call that's still waiting out of the line and makes it again after; one
  made around it keeps the session "pausing" until its turn comes (or a
  server that's down is back). In `llm.py`, whatever makes a call wait says
  so first (`on_wait(True)`), and `on_wait(False)` comes right before its
  request goes out: a call that's out is never cancelled by a pause.

- **Saving inside a running session is async.** Use
  `SessionRunner._save` (`Session.save_async`), not the blocking
  `snapshot`. Heads are only ever written under new names and journals
  only grow past what's committed; `state.json` is the commit point.
  Don't write into `agents/` any other way.

- **An agent's history is append-only between saves**, except where a
  new list replaces it (compaction) or `seal_unanswered_tool_calls`
  inserts on load -- the journal spots both. Never edit a message that's
  already in `self.messages` in place: the journal has it already, and a
  save wouldn't notice the change.

- **Each session runs on its own thread and event loop.** An agent's
  objects, tasks and futures belong to its session's loop. Code on
  another thread (the web hub, the terminal, a test) reaches them with
  `await active.call(lambda: ...)` -- never calls an agent method or
  sets an asyncio primitive of a session directly -- and waits for a
  session with `active.wait()`, not its task. `active.running` is over once
  the session is `closing` (`call` refuses, its slot is free); its files and
  their lock are its own until it has `finished`. Things shared between
  sessions must be thread-safe (the bus, the model queue, `LIVE`, the
  prompt broker are); a callback a session fires into the UI (live
  tokens, prompt and session listeners) runs on the session's thread and
  must hand off to its own loop. Blocking file work inside a session goes
  to `asyncio.to_thread`, and must not change agent state off the loop
  (see `_read_workspace`: the read in a thread, the record on the loop).

- **An agent's requests share one prefix.** Every request an agent
  makes -- turns and its compaction call -- sends the same system prompt,
  tools, model and (append-only) history, so a server's conversation
  cache can serve it. Don't rewrite earlier messages between turns,
  don't vary the tool list or `tool_choice` per call, and don't strip
  the stored reasoning. Only compaction replaces history.
  `tests/test_self_compaction.py` checks the compaction request is the
  history plus one message.

- **What the harness adds to a history is a message of its own.** Never
  change the text of a task or follow-up on its way into the history: a
  resume finds the turn by that exact text (`runner._has_turn`). And give the
  message an opening that `archivist._is_instruction` knows (the date note,
  the note after a pause), or a compaction keeps it as the agent's task.

- **Waits wake for mail.** Anything an agent waits on for a long time
  (`await_results`, `wait_for_messages`) must also return when
  `_mail_waiter()` is set, or the user and its manager can't reach it
  until the wait ends. A wait that returns early must leave its unfinished
  work resumable (`await_results` doesn't mark `still_running` handles
  delivered). Mail is read only at the turn boundary (`_deliver_mail`).

- **A pause doesn't wait for a slow read.** A tool that only reads but can
  take long on a big workspace runs through `work._unless_paused`, whose
  `stopped()` it checks as it goes: paused, it gives up with a `[paused]`
  reply that says to make the same call again. Never for a tool that
  changes anything.

- **One run per agent, claimed when it's scheduled.** Start an
  agent's run only through a task registered with `_own_run`, and check
  `_busy()` (not `status`) before starting another: a task created this
  turn hasn't set `status` yet. Two runs of one agent interleave their
  messages and leave tool calls unanswered.

- **Reply runs only go downhill, and leave the agent as it was.** An idle
  agent woken to answer a message runs in `side_tasks` with
  `run(..., answering=True)`: status and task are restored afterwards and
  its team isn't drained. A reply never wakes anyone, and an agent in a
  reply run may only wake its own team. Keep both rules, or two agents can
  wake each other forever. Anything that cancels an agent's tasks (fire,
  shutdown) must cancel `side_tasks` too.

- **Never put tokens on the bus.** Streaming pieces go through
  `live.LIVE`; the bus is bounded and every bus event is written to
  `events.jsonl`.

- **Agent-produced text is data, never markup.** In the browser it is
  rendered as text (never `innerHTML`); reports go through
  `artifacts.render_markdown` (raw HTML off) first. In the terminal it
  is printed as `rich.text.Text`. Workspace files are only ever served
  as downloads (attachment + sandbox CSP), never rendered on the UI's
  origin -- an agent-written HTML file must not run script with the
  UI's cookie.

- **Agent text reaches the terminal through `terminal.clean`.** Rich's
  `Text` stops markup but not control characters: an agent could write the
  clipboard or redraw the prompt being answered. Anything an agent wrote
  (names, reports, file names) printed to the terminal is `clean()`ed.

- **Agents' code runs only in the runner.** Anything that runs code an
  agent wrote, a command it chose or an MCP server starts through
  `runner_argv` (tools/work.py) -- snippets through `_run_argv`, which
  adds the concurrency cap and the scrubbed environment; MCP servers with
  `socket=CONFIG.mcp_socket` (their own container: agents' code must not
  reach their keys or pipes). Never in
  TaskGenie's container, and if the runner isn't there, not at all. Never
  pass TaskGenie's own environment. The client is started as `python -I`
  on execd.py: it must never import from a folder agents' code can write.

- **The workspace and scratch change under you.** Agents' code (in the
  runner) can swap any file or folder there for a link at any moment --
  to TaskGenie's own data, from TaskGenie's side. Open, create, replace
  and delete there only through `_safe_open`, `replace_safe`,
  `_make_parents` / `_make_dirs`, `_remove_safe` (every folder from a
  trusted root, through no link), never by path (`Path.write_text`,
  `open`, `os.replace`, `mkdir(parents=True)`, `shutil`). Walk with
  `walk_files` (os.fwalk) / `is_link`, never `rglob` or bare `os.walk`.

- **Git on the workspace runs only as `versions.py` runs it.** The
  workspace is agent-writable, so a `.git` in it (or a config, a hook) is
  never used: the git dir is in TaskGenie's data dir, and git runs with no
  system/user config, `core.hooksPath=/dev/null`, no fsmonitor, no pager.
  A commit id an agent names goes through `versions._ref` (never an option).
  A repository inside the workspace never reaches `git add`, and every
  `status` / `diff` that looks at the files passes `--ignore-submodules=all`:
  git runs in one it has recorded, with that one's config (a filter there is
  a command).

- **An agent's regex runs in `matcher.py`'s process.** Never `re` an agent's
  pattern against anything in TaskGenie's own: a match can't be interrupted
  and stops every session while it runs.

- **Overwrites only of a version seen.** `write_workspace` /
  `copy_to_workspace` replace an existing file whole only if this agent's
  `workspace_stamps` has its current (mtime, size) -- it read it
  (`read_workspace`, `file_info`, `copy_from_workspace`) or wrote it. A read result starts with a
  line naming the version (bytes, lines, sha256, mtime).

- **Workspace writes hold the file's lock.** A tool that reads, changes
  and replaces a workspace file runs under `_under_file_lock` (see
  `_edit_workspace`), or two agents editing one file lose an edit.

- **Big JSON goes line by line.** A view state or anything else tens of MB
  is encoded and decoded in pieces (`replay.view_lines`): one json call
  holds the GIL, and so every session's loop and the UI's, for hundreds
  of ms.

- **An agent doesn't end its turn under someone answering it.**
  `stand_by` / `complete` refuse (once) while an agent it messaged is
  still working on the answer (`Agent._unanswered_refusal`): ending the
  turn cancels them, and the answer would be lost. A reply run always
  answers its sender, even if cancelled before its first step. Same for
  work it assigned that's still running (`_running_work_refusal`) and mail
  it hasn't read; a turn that ends in prose instead of `complete` goes
  through the same checks.

- **Leads talk to leads; workers stay in their chain.** `_resolve_recipient`:
  anyone may message their own team and their own manager; a lead (CEO or
  manager) may also message any manager (`directory` lists them). The CEO
  is reached only through one's own chain.

- **Harness messages on the user's behalf are notices.** Post them with
  `post_user_message(..., notice=True)`: an untagged one is taken for
  something the user typed (their next follow-up, an answer).

- **Tool descriptions are agent-facing prose.** They show up in the
  LLM's prompt. Be specific about failure modes and the recovery
  action for each. See `_EDIT_WORKSPACE_SCHEMA` for the template:
  numbered failure modes with their corresponding remedy.

## Conventions that aren't enforced but matter

- **`_set_status` always, never `agent.status = ...`.** Direct mutation
  skips the `state` event and the web UI never sees the transition.
  Round-three R11 fixed three sites; new code should follow.

- **Prefer `_result()` over `RunResult(...)` in `Agent.run()`.** It
  attaches the live compaction telemetry snapshot so the parent sees
  it via `await_results`.

- **Don't add a fallback / "for backward compat" branch unless you
  have a real failing version to support.** The codebase actively
  removes these — see the rehydrate paths' `.get("...", default)`
  pattern, which IS a real backward-compat need (old snapshots
  pre-date some fields), vs. invented "what if".

## How to add a new agent tool

1. Schema in `taskgenie/tools/work.py` (worker tool) or
   `tools/management.py` (manager/CEO tool). Be specific about
   failure modes.
2. Dispatcher async function: `(agent: Any, args: dict) -> str`.
3. Register in the appropriate `register_*` function with a `kind`:
   `"work"` (workers only), `"management"` (managers + CEO),
   `"both"` (everyone), or `"ceo"` (CEO only).
4. If it touches the filesystem, use `_safe_path` + `_safe_open`.
5. If the result can be large, the framework will dump it to scratch
   automatically via `dump_large_tool_result` -- no special handling
   needed in the dispatcher.

## How to add a new event kind

1. Add the string literal to `taskgenie/events.py:EventKind`.
2. Emit via `self._emit("kind_name", **data)` from the Agent.
3. Add an `_on_<kind>` handler in `taskgenie/viewmodel.py:ViewModel`
   if it should surface in the web UI (and `terminal.format_event` if
   it deserves a terminal line). A saved view (`view.json`) made before
   skips such a change: bump `replay.VIEW_STATE_VERSION`, and add the event
   to `tests/test_view_state_version.py`, which notices when it's forgotten.
4. Handle in `taskgenie/stats.py:compute` if it should affect the
   post-run summary.
5. The event will be persisted to `events.jsonl` automatically and
   replayed on resume; tag with `data["replay"] = True` in the
   re-emit path if it shouldn't double-count counters.

## How to add a config knob

1. New `_env_*` line in `taskgenie/config.py:Config`.
2. Document in the README config table (`README.md`).
3. Document in `.env.example`.
4. The value is read once at import time; mutating `CONFIG` mid-test
   requires `object.__setattr__` because the dataclass is frozen.

## Testing conventions

- Tests run on Linux, like TaskGenie: in its image (README:
  Development) or CI. `tests/__init__.py` drops any `TASKGENIE_*`
  variable from the environment and starts a runner of the tests' own
  (`tests.RUNNER_SOCKET`), so agents' code in tests runs as it does for
  real.
- Every test file is a standalone `python -m tests.test_X` script
  with its own `main()` (CI runs the same functions under pytest).
  Tests print `[name] OK` per case and a summary at the end.
  `tests/` is a package so `tests.helpers` resolves even when another
  `tests` package is installed in site-packages.
- New behaviour gets a test in either:
  - The matching `tests/test_review_*.py` if it's part of a review
    cluster, or
  - A new `tests/test_<topic>.py` for distinct features.
- Mock LLM `.chat()` methods MUST accept `**_kwargs` (the real call
  passes `lane`, `agent_id`, `label`, `on_delta`, `conversation`, ...),
  and so must stand-ins for `compact_messages` (it gets `agent_id`).
- A session started through `SessionManager` runs on another thread: a
  mock model that a test releases waits on `tests.helpers.ThreadEvent`,
  not an `asyncio.Event`; reach its agents with `active.call(...)` and
  wait for it with `active.wait()`. To replace the LLM client's HTTP
  client, override `_make_client`.
- Agents made in a test join `current_org()` (the process default):
  use `current_org().agents` / `.scratch_root` / `.workspace_root`.
  A session started through `SessionManager` has its own org:
  `manager.latest.org`.
- Scale and failure modes: `tests/test_rehearsal.py` runs the demo
  model's generated company with injected faults against the real LLM
  client and queue; `tests/test_multi_session.py` runs five of those
  sessions at once (one paused mid-run, one stopped) and checks they share
  only the model's slots; `python scripts/web_smoke.py` drives a browser.
- Use `tempfile.mkdtemp()` not `with TemporaryDirectory() as d:` for
  scratch roots that need to outlive the immediate scope -- the
  context-manager form deletes the dir before the test runs (round 2
  tripped on this).
- Mutating `CONFIG.data_dir` in a test: wrap in try/finally to
  restore. Otherwise within-process test pollution.
- Tests don't read `.env` (`tests/__init__.py` sets `TASKGENIE_ENV_FILE`
  empty; a subprocess a test starts inherits it): a developer's own
  settings must not change what's tested.
- After changing a harness check (a validator, a refusal's wording), replay
  a live session's refusals with `taskgenie --check <session-id>`: it counts
  each kind of refusal in the session's histories and says which the current
  code still refuses. A new refusal text needs a kind in `check.classify`
  (and a re-run in `check._rerun` if its verdict depends only on the call).
- Tests never talk to a real model. Mock `agent_module.LLM`, and turn
  the narrator off (`CONFIG.narrator`) in anything that starts a
  session through `SessionManager` -- it calls the configured endpoint.
  `tests/helpers.py` has `auto_answer` (scripted replies for the
  `PromptBroker`), `BusRecorder` (events -> `ViewModel`) and
  `quiet_console`. `tests/test_web_ui.py` shows how to drive the aiohttp
  app and WebSocket with `aiohttp.test_utils`.

## How NOT to break the review chain

- Don't make destructive changes outside what was asked. The user
  reviews PRs; surprises in the diff cost their trust budget.
- Use `_set_status` for status changes. Use `_result()` for `RunResult`
  construction in `Agent.run()`. Use `_safe_open` for I/O on paths
  that originated outside the codebase.
- New event kinds get added to `EventKind`. New JSON-emitting writers
  get `default=str`. New tempfiles get a `try/finally` that captures
  the path immediately after open.
- Tests that mutate module globals (`agent_module.compact_messages =
  ...`) MUST restore in `finally`.

## Where to look first when something seems off

- **API 400 on follow-up turn:** dangling `tool_call_id`. Grep for
  the offending id in the message history; trace back to the
  assistant turn that declared it but didn't get a matching tool
  reply. `_seal_tool_batch` is your friend.
- **"Task was destroyed but pending":** an `asyncio.Task` was
  cancelled but never awaited. `_drain_pending_assignments` covers
  the child-task case; `SessionRunner._run_ceo` and `cancel_tree_tasks`
  cover the session's own tasks. Anything else is new territory.
- **Web UI not updating:** check the event's `session_id` (an untagged
  or other-session event is dropped by the hub's ViewModel), and
  `BUS.dropped_count` for the hub's queue (a drop forces a resync).
- **Stats panel showing wrong totals after resume:** check the
  `replay=True` skip in `stats.compute`. If a new event kind gets
  re-emitted by `bulk_load`, it needs the tag.
- **Agent compacting every turn:** check `_compaction_floor`. After a
  no-shrink compaction the floor should advance so the next 4 turns
  skip the archivist. Transient failures should NOT advance the
  floor.
- **A snippet or MCP server doesn't run:** is the runner up
  (`docker compose ps`, `docker compose logs runner`)? TaskGenie says at
  start whether it answers (`execd.ping`).
