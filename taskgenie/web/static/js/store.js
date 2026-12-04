// Client state, the WebSocket link to the server, REST helpers, notifications.
//
// The server pushes a full `snapshot` on connect and then batched `patch`
// messages; this module folds them into `store`. Components re-render on
// `store.version` changes (batched per animation frame).

import { storageGet, storageSet } from "./util.js";

const LOG_CAP = 2000;
const CHAT_CAP = 500;
const ACTIVITY_CAP = 200;

export const store = {
  conn: "connecting", // connecting | open | reconnecting | locked
  server: null,
  session: null, // live session (without agents/log)
  agents: new Map(), // live agents by id
  log: [],
  chat: [], // the conversation with the CEO (live session)
  live: new Set(), // agent ids currently asking the model (queued or generating)
  sched: null, // the model queue: {slots, reserved, running, waiting, queue: [...]}
  selected: null,
  follow: true, // selection follows the most recently active agent
  detail: null, // view-model detail of the selected agent (activity...)
  gen: null, // live generation of the selected agent
  // The conversation is the default view (the key changed when it became so).
  view: storageGet("tg.view2", "chat"),
  replay: null, // {sid, total, until, marks, snapshot, agents: Map, files, ...}
  showFired: storageGet("tg.showFired", true),
  showWaits: storageGet("tg.showWaits", false),
  collapsed: new Set(), // teams you collapsed
  expanded: new Set(), // teams you expanded (overrides auto-collapse in big orgs)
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
      chat: snap.chat || [],
      live: new Set(),
    };
  }
  return {
    replay: false,
    session: store.session,
    agents: store.agents,
    log: store.log,
    chat: store.chat,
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
  return sid ? `session=${encodeURIComponent(sid)}` : "";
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

class Socket {
  constructor() {
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
    this.backoff = 500;
    this.timer = null;
  }

  connect() {
    clearTimeout(this.timer);
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    this.ws = ws;
    ws.onopen = () => {
      this.backoff = 500;
      update((s) => (s.conn = "open"));
      if (store.selected && !store.replay) this.send({ t: "watch", agent_id: store.selected });
    };
    ws.onmessage = (ev) => {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      handle(msg);
    };
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ws = null;
      for (const p of this.pending.values()) p.reject(new Error("Connection lost; try again."));
      this.pending.clear();
      update((s) => (s.conn = s.conn === "locked" ? "locked" : "reconnecting"));
      this.retry();
    };
  }

  async retry() {
    // Distinguish "signed out" (stop) from "server down" (keep trying).
    try {
      const res = await fetch("/api/server", { credentials: "same-origin" });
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

  request(msg) {
    return new Promise((resolve, reject) => {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
        reject(new Error("Not connected to TaskGenie."));
        return;
      }
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject });
      setTimeout(() => {
        if (this.pending.delete(id)) reject(new Error("No response from the server."));
      }, 20_000);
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
          notify("Another session needs you", r.task || r.session_id);
          toast(`Another session needs you: ${r.task}`, "warn");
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
      const { agents, log, chat, ...rest } = sess;
      s.session = rest;
      s.agents = new Map(Object.entries(agents || {}));
      s.log = (log || []).slice(-LOG_CAP);
      s.chat = (chat || []).slice(-CHAT_CAP);
    } else {
      s.session = null;
      s.agents = new Map();
      s.log = [];
      s.chat = [];
    }
    s.live = new Set(msg.live || []);
    s.sched = msg.sched || null;
    if (newSession) {
      s.selected = null;
      s.detail = null;
      s.gen = null;
      s.follow = true;
      s.collapsed = new Set();
      s.expanded = new Set();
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
    if (msg.chat?.length) {
      s.chat.push(...msg.chat);
      if (s.chat.length > CHAT_CAP) s.chat.splice(0, s.chat.length - CHAT_CAP);
    }
    if (msg.log?.length) {
      s.log.push(...msg.log);
      if (s.log.length > LOG_CAP) s.log.splice(0, s.log.length - LOG_CAP);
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
  return { agent_id: agentId, content: "", reasoning: "", tool_calls: [], started: Date.now() / 1000, active: true };
}

function applyDelta(s, d) {
  if (d.type === "begin") {
    s.gen = emptyGen(s.selected);
    return;
  }
  if (!s.gen) s.gen = emptyGen(s.selected);
  const g = s.gen;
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
    s.selected = id;
    s.detail = null;
    s.gen = null;
    // Follow mode retargets the inspector quietly; only an explicit pick
    // opens it (on phones it's a full-screen sheet).
    if (!opts.keepFollow) {
      s.inspectorOpen = !!id;
      s.follow = false;
    }
  };
  if (opts.inPlace) apply(opts.inPlace);
  else update(apply);
  if (store.replay) {
    if (id) loadReplayDetail(id);
  } else {
    socket.send({ t: "watch", agent_id: id });
  }
}

async function loadReplayDetail(id) {
  try {
    const detail = await api(`/api/agents/${encodeURIComponent(id)}?session=${encodeURIComponent(store.replay.sid)}`);
    update((s) => {
      if (s.selected === id) s.detail = detail;
    });
  } catch (e) {
    toast(e.message, "error");
  }
}

export function setView(v) {
  update((s) => {
    s.view = v;
  });
  storageSet("tg.view2", v === "sessions" ? "chat" : v);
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

export async function openReplay(sid, until) {
  try {
    const q = until === undefined ? "" : `?until=${until}`;
    const data = await api(`/api/sessions/${encodeURIComponent(sid)}/view${q}`);
    // Stop the live inspector stream: the replay has its own agent details.
    if (!store.replay) socket.send({ t: "watch", agent_id: null });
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
  } catch (e) {
    toast(e.message, "error");
  }
}

export function closeReplay() {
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

let queueCache = { sched: null, map: new Map() };

/** agent id -> {position (1-based), total, lane} for agents waiting for a model slot. */
export function queuePositions() {
  const sched = store.sched;
  if (queueCache.sched === sched) return queueCache.map;
  const map = new Map();
  const total = sched?.queue?.length || 0;
  sched?.queue?.forEach((q, i) => {
    if (q.agent_id && !map.has(q.agent_id)) map.set(q.agent_id, { position: i + 1, total, lane: q.lane, waited: q.waited });
  });
  queueCache = { sched, map };
  return map;
}
