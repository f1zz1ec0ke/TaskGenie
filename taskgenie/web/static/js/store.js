// Client state, the WebSocket link to the server, REST helpers, notifications.
//
// The server pushes a full `snapshot` on connect and then batched `patch`
// messages; this module folds them into `store`. Components re-render on
// `store.version` changes (batched per animation frame).

import { mergeLists, readLists } from "./deliverables.js";
import { clip, enc, storageGet, storageSet } from "./util.js";

const LOG_CAP = 2000;
const CHAT_CAP = 500;
const ACTIVITY_CAP = 200;

export const store = {
  conn: "connecting", // connecting | open | reconnecting | locked
  server: null,
  session: null, // live session (without agents/log)
  agents: new Map(), // live agents by id
  log: [],
  // Bumped on every change to `log`: at its cap the array keeps the same
  // identity and length, so views memoising on it need this.
  logSeq: 0,
  chat: [], // the conversation with the CEO (live session)
  deliverables: new Map(), // each lead's list: agent id -> Map of its items
  listRev: 0, // bumped when `deliverables` changes
  pinned: null, // the session this tab stays on (see onSnapshot)
  live: new Set(), // agent ids currently asking the model (queued or generating)
  sched: null, // the model queue: {slots, reserved, running, waiting, queue: [...]}
  selected: null,
  follow: true, // selection follows the most recently active agent
  graphRev: 0, // bumped when agents or who's generating change (the org chart redraws)
  detail: null, // view-model detail of the selected agent (activity...)
  gen: null, // live generation of the selected agent
  // The conversation is the default view (the key changed when it became so).
  view: storageGet("tg.view2", "chat"),
  replay: null, // {sid, total, until, marks, snapshot, agents: Map, files, ...}
  showFired: storageGet("tg.showFired", true),
  showWaits: storageGet("tg.showWaits", false),
  collapsed: new Set(), // teams you collapsed
  toasts: [],
  sessions: null,
  prefs: storageGet("tg.prefs", { sound: true, desktop: false }),
  theme: storageGet("tg.theme", "auto"),
  dialog: null, // "pair" | "help" | null
  inspectorOpen: false,
  version: 0,
};

const listeners = new Set();
let scheduled = false;

export function update(mutate) {
  if (mutate) mutate(store);
  store.version++;
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    for (const fn of listeners) fn(store.version);
  });
}

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

// -- what the UI is showing: the live session, or a replayed one -----------

export function view() {
  if (store.replay) {
    const snap = store.replay.snapshot || {};
    return {
      replay: true,
      session: snap,
      agents: store.replay.agents,
      log: snap.log || [],
      logSeq: 0,
      chat: snap.chat || [],
      deliverables: store.replay.deliverables,
      live: new Set(),
    };
  }
  return {
    replay: false,
    session: store.session,
    agents: store.agents,
    log: store.log,
    logSeq: store.logSeq,
    chat: store.chat,
    deliverables: store.deliverables,
    live: store.live,
  };
}

/** Sessions the server is running right now: [{session_id, task, phase, needs_you, ...}]. */
export function runningSessions() {
  return store.server?.running || [];
}

export function isRunning(sid) {
  return !!sid && runningSessions().some((r) => r.session_id === sid);
}

/** Whether the page shows a session this server is running (not a replay). */
export function sessionRunning() {
  return !store.replay && isRunning(store.session?.session_id);
}

/** `session=<id>` for REST calls: the replayed session, or the one shown. */
export function sessionQuery() {
  const sid = store.replay?.sid || store.session?.session_id;
  return sid ? `session=${enc(sid)}` : "";
}

// The agent whose details and live tokens this tab receives: only one the
// inspector is actually showing (see App), so Follow mode on a view
// without the inspector doesn't stream an agent nobody looks at.
let watched = null;
export function setWatched(id) {
  if (id === watched) return;
  watched = id;
  socket.send({ t: "watch", agent_id: id });
}

/** Show another running session in this tab (null: follow the newest). */
export function watchSession(sid) {
  if (store.replay) closeReplay();
  socket.send({ t: "watch_session", session_id: sid });
}

// -- REST ---------------------------------------------------------------------

export async function api(path) {
  const res = await fetch(path, { credentials: "same-origin" });
  if (res.status === 401) {
    update((s) => (s.conn = "locked"));
    throw new Error("Not signed in");
  }
  if (!res.ok) throw new Error((await res.text()) || `${res.status} ${res.statusText}`);
  return res.json();
}

// -- WebSocket ---------------------------------------------------------------

// A connection that's gone quiet this long is taken for dead (a phone that
// slept can keep a socket that looks open but will never deliver again).
const HEARTBEAT_MS = 20_000;
const SILENT_MS = 45_000;

class Socket {
  constructor() {
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
    this.backoff = 500;
    this.timer = null;
    this.heard = 0;
    this.heartbeat = null;
    document.addEventListener("visibilitychange", () => {
      // Back from the background: check the line at once.
      if (!document.hidden && this.ws) this.ping();
    });
  }

  ping() {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    if (Date.now() - this.heard > SILENT_MS) return this.lost(this.ws);
    this.request({ t: "hello" }, 10_000).catch(() => {});
  }

  lost(ws) {
    if (this.ws !== ws) return;
    this.ws = null;
    clearInterval(this.heartbeat);
    try {
      ws.close();
    } catch {
      /* already gone */
    }
    for (const p of this.pending.values()) p.reject(new Error("Connection lost; try again."));
    this.pending.clear();
    update((s) => (s.conn = s.conn === "locked" ? "locked" : "reconnecting"));
    this.retry();
  }

  connect() {
    clearTimeout(this.timer);
    const proto = location.protocol === "https:" ? "wss" : "ws";
    // A tab pinned to a session reconnects straight to it (not via the
    // newest session, which would reset the tab and replay its alerts).
    const pin = store.pinned ? `?session=${enc(store.pinned)}` : "";
    const ws = new WebSocket(`${proto}://${location.host}/ws${pin}`);
    this.ws = ws;
    ws.onopen = () => {
      this.backoff = 500;
      this.heard = Date.now();
      clearInterval(this.heartbeat);
      this.heartbeat = setInterval(() => this.ping(), HEARTBEAT_MS);
      update((s) => (s.conn = "open"));
      if (watched) this.send({ t: "watch", agent_id: watched });
    };
    ws.onmessage = (ev) => {
      this.heard = Date.now();
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      handle(msg);
    };
    ws.onclose = () => this.lost(ws);
  }

  async retry() {
    // Distinguish "signed out" (stop) from "server down" (keep trying).
    try {
      // Bounded: on a flaky VPN a request can hang rather than fail.
      const res = await fetch("/api/server", {
        credentials: "same-origin",
        signal: AbortSignal.timeout(5000),
      });
      if (res.status === 401) {
        update((s) => (s.conn = "locked"));
        return;
      }
    } catch {
      /* server unreachable: retry below */
    }
    this.timer = setTimeout(() => this.connect(), this.backoff);
    this.backoff = Math.min(this.backoff * 2, 10_000);
  }

  send(msg) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(msg));
  }

  /** Send `msg` and wait for its ack. `timeoutMs`: how long before giving
   * up waiting (the request may still be carried out -- a resume reading a
   * big session's files takes a while). */
  request(msg, timeoutMs = 20_000) {
    return new Promise((resolve, reject) => {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
        reject(new Error("Not connected to TaskGenie."));
        return;
      }
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject });
      setTimeout(() => {
        if (this.pending.delete(id)) {
          reject(new Error("No answer from the server yet; it may still be working on it."));
        }
      }, timeoutMs);
      this.ws.send(JSON.stringify({ ...msg, id }));
    });
  }

  ack(msg) {
    const p = this.pending.get(msg.id);
    if (!p) return;
    this.pending.delete(msg.id);
    if (msg.ok) p.resolve(msg);
    else p.reject(new Error(msg.error || "Request failed."));
  }
}

export const socket = new Socket();

function handle(msg) {
  switch (msg.t) {
    case "snapshot":
      return onSnapshot(msg);
    case "patch":
      return onPatch(msg);
    case "live_state":
      return update((s) => {
        for (const [id, on] of Object.entries(msg.states)) on ? s.live.add(id) : s.live.delete(id);
        s.graphRev += 1;
      });
    case "live":
      return update((s) => {
        if (s.replay) return; // a replay has no live generation
        if (s.gen && s.gen.agent_id === msg.agent_id) for (const d of msg.deltas) applyDelta(s, d);
        else if (s.selected === msg.agent_id) {
          s.gen = emptyGen(msg.agent_id);
          for (const d of msg.deltas) applyDelta(s, d);
        }
      });
    case "live_snapshot":
      return update((s) => {
        if (s.replay || s.selected !== msg.agent_id) return;
        s.gen = msg.gen
          ? { ...msg.gen, active: true }
          : s.gen && s.gen.agent_id === msg.agent_id
            ? s.gen
            : null;
      });
    case "agent_detail":
      return update((s) => {
        if (msg.agent && msg.agent.id === s.selected && !s.replay) s.detail = msg.agent;
      });
    case "agent_detail_fields":
      // The watched agent changed: its full task / report / follow-ups.
      return update((s) => {
        if (s.detail && s.detail.id === msg.agent_id && !s.replay) {
          Object.assign(s.detail, {
            task: msg.task, narration: msg.narration, report: msg.report, follow_ups: msg.follow_ups,
          });
        }
      });
    case "sched":
      return update((s) => (s.sched = msg.sched));
    case "sessions_changed": {
      const before = new Map(runningSessions().map((r) => [r.session_id, r]));
      update((s) => (s.server = msg.server));
      if (store.view === "sessions") loadSessions();
      // Another session started asking for you: this tab only gets its own
      // session's prompt, so say so here.
      for (const r of runningSessions()) {
        if (r.session_id !== store.session?.session_id && r.needs_you && !before.get(r.session_id)?.needs_you) {
          const which = r.name || r.session_id;
          notify("Another session needs you", which);
          toast(`Another session needs you: ${which}`, "warn");
        }
      }
      return;
    }
    case "ack":
      return socket.ack(msg);
  }
}

function onSnapshot(msg) {
  const prevPrompt = store.session?.prompt?.id;
  update((s) => {
    s.server = msg.server;
    const sess = msg.session;
    const newSession = (sess?.session_id || null) !== (s.session?.session_id || null);
    if (sess) {
      const { agents, log, chat, deliverables, ...rest } = sess;
      s.session = rest;
      s.agents = new Map(Object.entries(agents || {}));
      s.log = (log || []).slice(-LOG_CAP);
      s.logSeq += 1;
      s.chat = (chat || []).slice(-CHAT_CAP);
      s.deliverables = readLists(deliverables);
    } else {
      s.session = null;
      s.agents = new Map();
      s.log = [];
      s.logSeq += 1;
      s.chat = [];
      s.deliverables = new Map();
    }
    s.listRev += 1;
    s.live = new Set(msg.live || []);
    s.graphRev += 1;
    s.sched = msg.sched || null;
    // The session this tab is pinned to (picked, started or resumed here),
    // or null when it follows the newest one.
    s.pinned = msg.pinned ? s.session?.session_id || null : null;
    // The server stops streaming an agent when the session is switched or
    // resumed: ask again for the one the inspector shows.
    if (watched && msg.watching !== watched && s.agents.has(watched)) {
      queueMicrotask(() => socket.send({ t: "watch", agent_id: watched }));
    }
    // While a replay is open the selection is one of the replay's agents:
    // live snapshots leave it alone.
    if (s.replay) {
      // nothing to reset
    } else if (newSession) {
      s.selected = null;
      s.detail = null;
      s.gen = null;
      s.follow = true;
      s.collapsed = new Set();
      // (On a phone the open sheet was about an agent of the last session.)
      s.inspectorOpen = false;
    } else if (s.selected && !s.agents.has(s.selected)) {
      s.selected = null;
      s.detail = null;
      s.gen = null;
    }
  });
  maybeNotifyPrompt(prevPrompt);
}

function onPatch(msg) {
  const prevPrompt = store.session?.prompt?.id;
  const prevReport = store.session?.report?.ts;
  update((s) => {
    for (const a of msg.agents || []) s.agents.set(a.id, a);
    if (msg.agents?.length) s.graphRev += 1;
    if (Object.keys(msg.deliverables || {}).length) {
      mergeLists(s.deliverables, msg.deliverables);
      s.listRev += 1;
    }
    if (msg.chat?.length) {
      s.chat.push(...msg.chat);
      if (s.chat.length > CHAT_CAP) s.chat.splice(0, s.chat.length - CHAT_CAP);
    }
    if (msg.log?.length) {
      s.log.push(...msg.log);
      if (s.log.length > LOG_CAP) s.log.splice(0, s.log.length - LOG_CAP);
      s.logSeq += 1;
      for (const e of msg.log) if (e.kind === "notice") toast(e.text, e.level === "warn" ? "warn" : "info", s);
    }
    // In a replay the inspector shows the replayed agent, not live activity.
    if (msg.activity?.length && s.detail && !s.replay) {
      for (const e of msg.activity) if (e.agent_id === s.detail.id) s.detail.activity.push(e);
      if (s.detail.activity.length > ACTIVITY_CAP) s.detail.activity.splice(0, s.detail.activity.length - ACTIVITY_CAP);
    }
    // Merged: a patch leaves out the report and story unless they changed.
    if (msg.session) s.session = { ...s.session, ...msg.session };
    if (s.follow && !s.replay) followActivity(s, msg.agents || []);
  });
  maybeNotifyPrompt(prevPrompt);
  const report = store.session?.report;
  if (report && report.ts !== prevReport) notify("TaskGenie: done", "The CEO finished this turn.");
}

// Follow mode: keep the inspector on whatever agent just did something.
function followActivity(s, changed) {
  let best = null;
  for (const a of changed) {
    if (a.status === "fired") continue;
    if (!best || (a.last_activity || 0) > (best.last_activity || 0)) best = a;
  }
  if (best && best.id !== s.selected && (best.last_activity || 0) > (s._followTs || 0) + 1.5) {
    s._followTs = best.last_activity;
    selectAgent(best.id, { keepFollow: true, inPlace: s });
  }
}

function emptyGen(agentId) {
  return { agent_id: agentId, content: "", reasoning: "", tool_calls: [], started: Date.now() / 1000, active: true, seq: 0 };
}

function applyDelta(s, d) {
  if (d.type === "begin") {
    s.gen = emptyGen(s.selected);
    return;
  }
  if (!s.gen) s.gen = emptyGen(s.selected);
  const g = s.gen;
  // Already in the snapshot this view started from (a resync sends one,
  // then the deltas buffered meanwhile): applied again, the text doubled.
  if (d.seq != null && g.seq != null) {
    if (d.seq <= g.seq) return;
    g.seq = d.seq;
  }
  switch (d.type) {
    case "reset":
      g.content = "";
      g.reasoning = "";
      g.tool_calls = [];
      break;
    case "content":
      g.content += d.text || "";
      break;
    case "reasoning":
      g.reasoning += d.text || "";
      break;
    case "tool_name":
      toolSlot(g, d.index).name = d.name;
      break;
    case "tool_args":
      toolSlot(g, d.index).arguments += d.text || "";
      break;
    case "end":
      g.active = false;
      g.ended = Date.now() / 1000;
      break;
  }
}

function toolSlot(g, index) {
  let slot = g.tool_calls.find((t) => t.index === index);
  if (!slot) {
    slot = { index, name: "", arguments: "" };
    g.tool_calls.push(slot);
    g.tool_calls.sort((a, b) => a.index - b.index);
  }
  return slot;
}

// -- actions -----------------------------------------------------------------

export function selectAgent(id, opts = {}) {
  const apply = (s) => {
    // (The one already shown keeps its details: the server sends them when an
    // agent is picked, not again for the same one.)
    if (id !== s.selected) {
      s.selected = id;
      s.detail = null;
      s.gen = null;
    }
    // Follow mode retargets the inspector quietly; only an explicit pick
    // opens it (on phones it's a full-screen sheet).
    if (!opts.keepFollow) {
      s.inspectorOpen = !!id;
      s.follow = false;
    }
  };
  if (opts.inPlace) apply(opts.inPlace);
  else update(apply);
  if (store.replay && id) loadReplayDetail(id);
}

async function loadReplayDetail(id) {
  // The agent as it was at the scrub position, not at the end.
  const { sid, until } = store.replay;
  try {
    // fields=detail: not its saved history (History fetches that once).
    const detail = await api(`/api/agents/${enc(id)}?session=${enc(sid)}&until=${until}&fields=detail`);
    update((s) => {
      if (s.selected === id && s.replay?.sid === sid && s.replay.until === until) s.detail = detail;
    });
  } catch (e) {
    toast(e.message, "error");
  }
}

// Bumped by every openReplay and closeReplay: a response that arrives
// after a newer request (or after the replay was closed) is dropped.
let replaySeq = 0;

export function setView(v) {
  update((s) => {
    s.view = v;
  });
  storageSet("tg.view2", v === "sessions" || v === "settings" ? "chat" : v);
  if (v === "sessions") loadSessions();
}

export async function loadSessions() {
  try {
    const data = await api("/api/sessions");
    update((s) => {
      s.sessions = data.sessions;
      s.server = data.server;
    });
  } catch (e) {
    toast(e.message, "error");
  }
}

/** The user's name for a session, running or saved: shown at once, put
 * back (and the error thrown) if the server doesn't keep it. */
export async function renameSession(sid, name, was) {
  const show = (text) => update((s) => {
    for (const snap of [s.session, s.replay?.snapshot]) {
      if (snap?.session_id === sid) snap.info = { ...snap.info, name: text };
    }
    for (const rows of [s.sessions, s.server?.running]) {
      const row = rows?.find((r) => r.session_id === sid);
      if (row) row.name = text;
    }
  });
  show(name);
  try {
    show((await socket.request({ t: "rename_session", session_id: sid, name })).name);
  } catch (e) {
    show(was);
    throw e;
  }
}

/** Show session `sid` as it was after `until` events. Returns false if
 * it couldn't be loaded, or a newer request replaced this one. */
export async function openReplay(sid, until) {
  const seq = ++replaySeq;
  try {
    const q = until === undefined ? "" : `?until=${until}`;
    const data = await api(`/api/sessions/${enc(sid)}/view${q}`);
    if (seq !== replaySeq) return false;
    // Stop the live inspector stream: the replay has its own agent details.
    update((s) => {
      s.gen = null;
      const keepPlaying = s.replay?.sid === sid ? s.replay.playing : false;
      s.replay = {
        sid,
        total: data.total,
        until: data.until,
        marks: data.marks,
        status: data.status,
        snapshot: data.snapshot,
        agents: new Map(Object.entries(data.snapshot.agents || {})),
        deliverables: readLists(data.snapshot.deliverables),
        files: data.files,
        finalReportHtml: data.final_report_html || null,
        playing: keepPlaying,
      };
      if (s.view === "sessions") s.view = "chat";
      if (s.selected && !s.replay.agents.has(s.selected)) {
        s.selected = null;
        s.detail = null;
      }
    });
    if (store.selected) loadReplayDetail(store.selected);
    return true;
  } catch (e) {
    if (seq === replaySeq) toast(e.message, "error");
    return false;
  }
}

export function closeReplay() {
  replaySeq++;
  update((s) => {
    s.replay = null;
    s.selected = null;
    s.detail = null;
    s.gen = null;
  });
}

export function toast(text, level = "info", s = null) {
  const add = (st) => {
    const id = Math.random().toString(36).slice(2);
    st.toasts.push({ id, text, level });
    if (st.toasts.length > 4) st.toasts.shift();
    setTimeout(() => update((x) => (x.toasts = x.toasts.filter((t) => t.id !== id))), level === "error" ? 8000 : 4500);
  };
  if (s) add(s);
  else update(add);
}

export function setPrefs(patch) {
  update((s) => (s.prefs = { ...s.prefs, ...patch }));
  storageSet("tg.prefs", store.prefs);
}

// -- notifications -------------------------------------------------------------

function maybeNotifyPrompt(prevId) {
  const p = store.session?.prompt;
  if (!p || p.id === prevId) return;
  const titles = {
    question: ["The CEO has a question", p.question],
    blocker: ["The CEO is blocked", p.reason],
    followup: [p.error ? "The run hit an error" : "Your turn", "The session is waiting for your next step."],
  };
  const [title, body] = titles[p.kind] || ["TaskGenie needs you", ""];
  notify(title, body || "");
}

let titleTimer = null;
const baseTitle = document.title;

export function notify(title, body) {
  if (!document.hidden && document.hasFocus()) {
    if (store.prefs.sound) beep();
    return;
  }
  if (store.prefs.sound) beep();
  if (navigator.vibrate) {
    try {
      navigator.vibrate(180);
    } catch {
      /* not allowed without a prior tap; fine */
    }
  }
  if (store.prefs.desktop && "Notification" in window && Notification.permission === "granted") {
    try {
      new Notification(title, { body: body.slice(0, 200), tag: "taskgenie" });
    } catch {
      /* some mobile browsers only allow notifications from a service worker */
    }
  }
  clearInterval(titleTimer);
  let on = false;
  titleTimer = setInterval(() => {
    on = !on;
    document.title = on ? `● ${title}` : baseTitle;
  }, 1000);
  const stop = () => {
    clearInterval(titleTimer);
    document.title = baseTitle;
    window.removeEventListener("focus", stop);
  };
  window.addEventListener("focus", stop);
}

let audio = null;
function beep() {
  try {
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const osc = audio.createOscillator();
    const gain = audio.createGain();
    osc.type = "sine";
    osc.frequency.value = 880;
    gain.gain.setValueAtTime(0.0001, audio.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.08, audio.currentTime + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, audio.currentTime + 0.35);
    osc.connect(gain).connect(audio.destination);
    osc.start();
    osc.stop(audio.currentTime + 0.4);
  } catch {
    /* audio blocked until the user interacts with the page */
  }
}

// -- the model queue ------------------------------------------------------------

let queueCache = { sched: null, rev: -1, map: new Map() };

/** agent id -> {position (1-based), total, lane} for agents waiting for a model
 *  slot. position is null past the part of a long queue the server lists. */
export function queuePositions() {
  const { sched, graphRev } = store;
  if (queueCache.sched === sched && queueCache.rev === graphRev) return queueCache.map;
  const map = new Map();
  if (sched) {
    const total = Object.values(sched.waiting || {}).reduce((n, k) => n + k, 0);
    // Each waiting request is [agent id, lane, seconds waited].
    sched.queue?.forEach(([agentId, lane, waited], i) => {
      if (agentId && !map.has(agentId)) map.set(agentId, { position: i + 1, total, lane, waited });
    });
    const running = new Set((sched.running_agents || []).map((r) => r.agent_id));
    if (total > (sched.queue?.length || 0)) {
      for (const id of store.live) if (!running.has(id) && !map.has(id)) map.set(id, { position: null, total });
    }
  }
  queueCache = { sched, rev: graphRev, map };
  return map;
}
