// TaskGenie web UI. Preact + htm, no build step.

import {
  html, render, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState,
} from "../vendor/preact-htm-3.1.1.module.js";
import { ITEM_STATE, deliverablesTree, findRow, teamOf } from "./deliverables.js";
import { OrgGraph } from "./graph.js";
import { SettingsView } from "./settings.js";
import {
  api, closeReplay, isRunning, loadSessions, openReplay, queuePositions, renameSession, runningSessions, selectAgent,
  sessionQuery, sessionRunning, setPrefs, setView, setWatched, socket, store, subscribe, toast, update, view,
  watchSession,
} from "./store.js";
import {
  PHASE,
  ROLE_LABEL,
  STATUS,
  ago,
  clip,
  fmtBytes,
  fmtClock,
  fmtCount,
  fmtDateTime,
  fmtDuration,
  fmtShort,
  fmtTime,
  isTyping,
  prettyArgs,
  statusLabel,
  storageGet,
  storageSet,
  enc,
} from "./util.js";

// Re-render on store changes. Subscribing happens after the first render, so
// a change landing in between (the WebSocket snapshot often does) would be
// missed and the component left stale until the next change -- which, for a
// finished session, never comes. Catch up on subscribe.
function useStore() {
  const [, setVersion] = useState(0);
  const rendered = useRef(store.version);
  rendered.current = store.version;
  useLayoutEffect(() => {
    const unsubscribe = subscribe(setVersion);
    if (store.version !== rendered.current) setVersion(store.version);
    return unsubscribe;
  }, []);
  return store;
}

function useNow(intervalMs = 1000) {
  const [now, setNow] = useState(Date.now() / 1000);
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now() / 1000), intervalMs);
    return () => clearInterval(t);
  }, [intervalMs]);
  return now;
}

function useMedia(query) {
  const [match, setMatch] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const mq = window.matchMedia(query);
    const on = () => setMatch(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, [query]);
  return match;
}

const VIEWS = [
  ["chat", "Chat", "1"],
  ["org", "Org chart", "2"],
  ["log", "Log", "3"],
  ["files", "Files", "4"],
  ["story", "Story", "5"],
  ["stats", "Stats", "6"],
  ["report", "Report", "7"],
  ["sessions", "Sessions", "8"],
];

// -- small pieces -----------------------------------------------------------------

function StatusDot({ status }) {
  return html`<span class="dot" style=${`background:${STATUS[status]?.color || "var(--st-idle)"}`} aria-hidden="true"></span>`;
}

function StatusChip({ status }) {
  return html`<span class=${`chip st-${status}`}><${StatusDot} status=${status} />${statusLabel(status)}</span>`;
}

function PhaseChip({ phase, replay }) {
  const p = PHASE[phase] || { label: phase || "…", tone: "muted" };
  return html`<span class=${`chip phase tone-${p.tone}`}>${replay ? "Replay · " : ""}${p.label}</span>`;
}

function RoleBadge({ role }) {
  return html`<span class=${`role role-${role}`}>${ROLE_LABEL[role] || role}</span>`;
}

function Icon({ name }) {
  const paths = {
    menu: "M3 6h18M3 12h18M3 18h18",
    close: "M6 6l12 12M18 6L6 18",
    fit: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5",
    send: "M4 12l16-8-6 16-2-7-8-1z",
    pause: "M8 5v14M16 5v14",
    play: "M7 5l12 7-12 7z",
    fire: "M12 3c2 4 6 5 6 10a6 6 0 01-12 0c0-3 2-4 2-7 2 1 3 3 3 5 1-2 1-5 1-8z",
    phone: "M8 3h8a1 1 0 011 1v16a1 1 0 01-1 1H8a1 1 0 01-1-1V4a1 1 0 011-1zM11 18h2",
    help: "M12 18h.01M9.5 9a2.5 2.5 0 115 0c0 2-2.5 2-2.5 4M12 21a9 9 0 100-18 9 9 0 000 18z",
    bell: "M6 16V11a6 6 0 1112 0v5l2 2H4l2-2zM10 20a2 2 0 004 0",
    back: "M15 6l-6 6 6 6",
    edit: "M4 20h4L19 9l-4-4L4 16v4zM13 7l4 4",
    download: "M12 4v11M7 10l5 5 5-5M5 20h14",
    eye: "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 15a3 3 0 100-6 3 3 0 000 6z",
    follow: "M12 2v4M12 18v4M2 12h4M18 12h4M12 16a4 4 0 100-8 4 4 0 000 8z",
    search: "M11 18a7 7 0 100-14 7 7 0 000 14zM16 16l5 5",
    plus: "M12 5v14M5 12h14",
    minus: "M5 12h14",
    waits: "M4 6h7a5 5 0 015 5v8M12 15l4 4 4-4",
    collapse: "M4 14h6v6M20 10h-6V4M14 10l7-7M3 21l7-7",
    expand: "M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7",
    chevron: "M9 6l6 6-6 6",
    theme: "M12 3a9 9 0 100 18 7 7 0 010-18z",
  };
  return html`<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d=${paths[name] || ""} /></svg>`;
}

function Empty({ title, children }) {
  return html`<div class="empty"><div class="empty-title">${title}</div>${children ? html`<div class="empty-body">${children}</div>` : null}</div>`;
}

// A text box as tall as its text (up to `max` pixels), and short again once
// that's sent.
function GrowingText({ value, max = 180, boxRef, ...rest }) {
  const own = useRef();
  const ref = boxRef || own;
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    if (value) el.style.height = `${Math.min(el.scrollHeight + 2, max)}px`;
  }, [value]);
  return html`<textarea ref=${ref} value=${value} ...${rest}></textarea>`;
}

// -- dialogs & toasts ----------------------------------------------------------------

let dialogResolve = null;

// A download button. It asks the server first (?check=1): a download it
// refuses (gone, no release yet) is said here -- sent straight to the link,
// the browser saves the error text as a file. download="" (never a bare
// `download`: htm makes that download="true", and some browsers name the
// file "true"): the server's name is used.
function DownloadLink({ href, title, children }) {
  const onClick = async (e) => {
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    try {
      await api(`${href}&check=1`);
    } catch (err) {
      toast(`Can't download: ${err.message}`, "warn");
      return;
    }
    const a = document.createElement("a");
    a.href = href;
    a.download = "";
    document.body.appendChild(a);
    a.click();
    a.remove();
  };
  return html`<a class="btn small" href=${href} download="" title=${title} onClick=${onClick}>${children}</a>`;
}

export function confirmDialog(opts) {
  return new Promise((resolve) => {
    dialogResolve = resolve;
    update((s) => (s.dialog = { type: "confirm", ...opts }));
  });
}

function closeDialog(value) {
  const r = dialogResolve;
  dialogResolve = null;
  update((s) => (s.dialog = null));
  if (r) r(value);
}

function Dialogs() {
  const s = useStore();
  const d = s.dialog;
  if (!d) return null;
  const close = () => closeDialog(null);
  return html`<div class="overlay" onClick=${(e) => e.target === e.currentTarget && close()}>
    <div class="dialog" role="dialog" aria-modal="true">
      ${d.type === "confirm" && html`<${ConfirmBody} d=${d} />`}
      ${d.type === "pair" && html`<${PairBody} />`}
      ${d.type === "help" && html`<${HelpBody} />`}
    </div>
  </div>`;
}

function ConfirmBody({ d }) {
  const [value, setValue] = useState(d.input?.value || "");
  const ref = useRef();
  useEffect(() => ref.current?.focus(), []);
  const ok = () => closeDialog(d.input ? value : true);
  return html`<h2>${d.title}</h2>
    ${d.body && html`<p class="muted">${d.body}</p>`}
    ${d.input &&
    html`<textarea ref=${ref} rows="3" placeholder=${d.input.placeholder || ""} value=${value}
      onInput=${(e) => setValue(e.target.value)}
      onKeyDown=${(e) => e.key === "Enter" && (e.ctrlKey || e.metaKey) && ok()}></textarea>`}
    <div class="row end">
      <button class="btn" onClick=${() => closeDialog(null)}>Cancel</button>
      <button ref=${d.input ? null : ref} class=${`btn ${d.danger ? "danger" : "primary"}`} onClick=${ok}>${d.confirm || "OK"}</button>
    </div>`;
}

function PairBody() {
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => {
    api("/api/pair").then(setData, (e) => setErr(e.message));
  }, []);
  const url = data?.urls?.[0];
  const qr = useMemo(() => {
    if (!url || !window.qrcode) return null;
    const q = window.qrcode(0, "M");
    q.addData(url);
    q.make();
    return q.createDataURL(5, 8);
  }, [url]);
  return html`<div class="row between"><h2>Open on your phone</h2><button class="icon-btn" aria-label="Close" onClick=${() => closeDialog(null)}><${Icon} name="close" /></button></div>
    ${err && html`<p class="error">${err}</p>`}
    ${data && !data.lan && data.container && html`<div class="callout warn">
      <b>TaskGenie runs in Docker, which only publishes it on this computer.</b> For your phone (on your network or VPN), publish it on that address too, in
      <code>compose.override.yaml</code>, and set <code>TASKGENIE_PUBLIC_URL</code> to it in <code>.env</code> (README: On your phone); then <code>start.cmd update</code>. Access stays token-protected.
    </div>`}
    ${data && !data.lan && !data.container && html`<div class="callout warn">
      <b>The server only listens on this computer.</b> To reach it from your phone (on the same network or VPN), set
      <code>TASKGENIE_WEB_HOST=0.0.0.0</code> in <code>.env</code> (or pass <code>--host 0.0.0.0</code>) and restart. Access stays token-protected and limited to private networks.
    </div>`}
    ${qr && html`<div class="qr"><img src=${qr} alt="QR code with the sign-in link" /></div>`}
    ${data?.urls?.map((u) => html`<input class="mono url" readonly value=${u} onFocus=${(e) => e.target.select()} />`)}
    <p class="muted small">The link contains your access token: anyone who scans it can control this TaskGenie. Your phone stays signed in for a year.
    ${!data?.secure && " Browsers only allow notifications on HTTPS pages; on your phone you'll get in-page alerts instead (see TASKGENIE_WEB_CERT)."}</p>`;
}

function HelpBody() {
  const keys = [
    ["1-8", "Switch views (chat, org, log, files, story, stats, report, sessions)"],
    ["j / k", "Next / previous agent"],
    ["g", "Toggle follow mode (inspector follows the latest activity)"],
    ["f", "Show / hide fired agents"],
    ["w", "Show / hide who is waiting on whom"],
    [".", "Fit the org chart (+ / - and the arrows move it once it's clicked)"],
    ["m", "Message the selected agent"],
    ["/", "Search the log (on the org chart: find an agent)"],
    ["Esc", "Close dialog / inspector"],
    ["?", "This help"],
  ];
  return html`<div class="row between"><h2>Help</h2><button class="icon-btn" aria-label="Close" onClick=${() => closeDialog(null)}><${Icon} name="close" /></button></div>
    <h3>Keyboard</h3>
    <table class="keys">${keys.map(([k, v]) => html`<tr><td><kbd>${k}</kbd></td><td>${v}</td></tr>`)}</table>
    <h3>Org chart</h3>
    <p class="small muted">Every lead's team is a card: the lead on top, with how far the team is (done, working, stuck), its people below, and its
    leads' teams as cards inside. Click an agent to watch it, double-click a team to collapse it, scroll or pinch to zoom.
    A glowing ring means the agent is generating right now; a dotted one, that it's waiting for a free slot of the model. Dashed: paused by you.
    ✉: messages are waiting for its next turn.</p>
    <div class="legend">${Object.keys(STATUS).map((st) => html`<${StatusChip} status=${st} />`)}</div>
    <h3>Steering agents</h3>
    <p class="small muted">Select an agent to see what it's generating, its activity, full message history and charter. You can message it
    (delivered at its next turn), pause it at its next turn, or fire it (its manager is told).</p>`;
}

function Toasts() {
  const s = useStore();
  return html`<div class="toasts" aria-live="polite">${s.toasts.map((t) => html`<div class=${`toast ${t.level}`}>${t.text}</div>`)}</div>`;
}

function ConnectionBanner() {
  const s = useStore();
  const outage = s.conn === "open" && s.sched?.outage;
  if (outage) {
    // Nobody asks it while everyone holds: it may be back.
    const on = runningSessions();
    if (on.length && on.every((r) => r.hold === "paused" || r.hold === "jobs")) {
      return html`<div class="banner warn" title=${outage.error || ""}>
        The model server wasn't answering when the agents were paused (since ${fmtTime(outage.since)}). They ask it again when you resume.</div>`;
    }
    return html`<div class="banner warn" title=${outage.error || ""}>
      The model server isn't answering (since ${fmtTime(outage.since)}). Agents wait and retry; nothing is lost.</div>`;
  }
  if (s.conn === "open" || s.conn === "connecting") return null;
  if (s.conn === "locked")
    return html`<div class="banner error">Signed out. Open the link printed in the terminal (it carries the access token), or scan the pairing QR code.</div>`;
  return html`<div class="banner warn">Lost connection to TaskGenie. Reconnecting… ${s.server?.mode === "run" ? "(if the session ended, the process exited)" : ""}</div>`;
}

// -- header ------------------------------------------------------------------------

function Header() {
  const s = useStore();
  const v = view();
  const now = useNow(1000);
  const [menu, setMenu] = useState(false);
  const sess = v.session;
  const counters = sess?.counters || {};
  const statuses = counters.statuses || {};
  // The clock is time the team spent working: it runs while they work and
  // stops while waiting on you, once the session is over, and across the
  // gap before a resume.
  const working = sess?.phase === "running" && !v.replay;
  const start = counters.start_time;
  const sinceLast = counters.last_event_ts ? Math.max(0, Math.min(now - counters.last_event_ts, 300)) : 0;
  const elapsed = (counters.active_seconds || 0) + (working ? sinceLast : 0);
  // Prompt tokens the server read from its cache aren't spent again.
  const cached = counters.cached_tokens || 0;
  const cost = s.server?.cost_per_million > 0
    ? ((counters.prompt_tokens - cached + counters.completion_tokens) / 1e6) * s.server.cost_per_million
    : null;
  const cacheNote = cached && counters.prompt_tokens
    ? ` (${Math.round((100 * cached) / counters.prompt_tokens)}% of prompt tokens from the server's cache)`
    : "";
  const info = sess?.info;
  return html`<header class="topbar">
    <div class="brand" title=${`TaskGenie ${s.server?.version || ""}`}><span class="logo" aria-hidden="true">◆</span><span class="brand-name">TaskGenie</span></div>
    <div class="title">
      ${info?.name
        ? html`<${SessionName} sid=${sess.session_id} name=${info.name} task=${info.task} />`
        : html`<div class="task">${s.server?.mode === "serve" ? "No session yet: tell the CEO what you need" : "Starting…"}</div>`}
      ${sess &&
      html`<div class="meta">
        <${PhaseChip} phase=${sess.phase} replay=${v.replay} />
        <span class="stat" title="Agents by status">${counters.agents || 0} agents
          ${Object.entries(statuses).map(([st, n]) => html`<span class="mini" title=${`${n} ${statusLabel(st)}`}><${StatusDot} status=${st} />${n}</span>`)}</span>
        ${!v.replay && html`<${SlotsChip} sched=${s.sched} />`}
        <span class="stat hide-sm" title="LLM calls">${fmtCount(counters.llm_calls)} calls</span>
        <span class="stat hide-sm" title=${`Prompt / completion tokens${cacheNote}`}>${fmtCount(counters.prompt_tokens)} / ${fmtCount(counters.completion_tokens)} tok</span>
        ${cost !== null && html`<span class="stat hide-sm" title="Estimated cost">$${cost.toFixed(2)}</span>`}
        <span class="stat hide-sm" title="Tool calls">${fmtCount(counters.tool_calls)} tools</span>
        ${start && html`<span class="stat" title=${`Time the team spent working (started ${fmtDateTime(start)})`}>${fmtDuration(elapsed)}</span>`}
      </div>`}
    </div>
    <div class="actions">
      <${SessionSwitcher} current=${v.replay ? null : sess?.session_id} />
      <span class=${`conn ${s.conn}`} title=${s.conn === "open" ? "Connected" : "Not connected"}></span>
      <button class="icon-btn" aria-label="Pair phone" title="Open on your phone" onClick=${() => update((x) => (x.dialog = { type: "pair" }))}><${Icon} name="phone" /></button>
      <button class="icon-btn" aria-label="Menu" onClick=${() => setMenu(!menu)}><${Icon} name="menu" /></button>
      ${menu && html`<${Menu} close=${() => setMenu(false)} />`}
    </div>
  </header>`;
}

// A session's name (the CEO's, or yours), changed in place: Enter or a click
// elsewhere keeps what's typed, Escape doesn't.
function SessionName({ sid, name, task }) {
  const [draft, setDraft] = useState(null); // what's typed, while it's edited
  const dropped = useRef(false);
  const box = useRef(null);
  const editing = draft !== null;
  useEffect(() => setDraft(null), [sid]);
  useLayoutEffect(() => {
    if (editing) box.current.select();
  }, [editing]);
  const edit = () => {
    dropped.current = false;
    setDraft(name);
  };
  const keep = async () => {
    const text = draft?.trim();
    setDraft(null);
    if (dropped.current || !text || text === name) return;
    try {
      await renameSession(sid, text, name);
    } catch (e) {
      toast(e.message, "error");
    }
  };
  const onKey = (e) => {
    if (e.key === "Enter") e.target.blur();
    if (e.key !== "Escape") return;
    dropped.current = true;
    e.stopPropagation();
    e.target.blur();
  };
  if (editing) {
    return html`<input class="name-input" aria-label="Session name" maxlength="80" value=${draft} ref=${box}
      onInput=${(e) => setDraft(e.target.value)} onKeyDown=${onKey} onBlur=${keep} />`;
  }
  return html`<div class="named">
    <span class="task" title=${task || ""} onDblClick=${edit}>${name}</span>
    <button class="rename" aria-label="Rename this session" title="Rename" onClick=${edit}><${Icon} name="edit" /></button>
  </div>`;
}

// Which running session this tab shows, when there's more than one (or
// another one than the one on screen). Flags sessions waiting for you.
function SessionSwitcher({ current }) {
  const [open, setOpen] = useState(false);
  const running = runningSessions();
  useEffect(() => {
    if (!open) return undefined;
    const onDoc = (e) => !e.target.closest(".switcher") && setOpen(false);
    document.addEventListener("click", onDoc);
    return () => document.removeEventListener("click", onDoc);
  }, [open]);
  const others = running.filter((r) => r.session_id !== current);
  if (!others.length) return null;
  const waiting = others.some((r) => r.needs_you);
  return html`<div class="switcher">
    <button class=${`btn small ${waiting ? "attention" : ""}`} title="Running sessions" aria-haspopup="menu" aria-expanded=${open}
      onClick=${() => setOpen(!open)}>${waiting ? html`<span class="badge-dot"></span>` : null}${running.length} running ▾</button>
    ${open && html`<div class="menu switcher-menu" role="menu">
      ${running.map((r) => html`<button role="menuitem" class=${r.session_id === current ? "on" : ""} onClick=${() => { setOpen(false); watchSession(r.session_id); setView("chat"); }}>
        <span class="switcher-task">${r.name}</span>
        <span class="row gap small">${r.needs_you ? html`<span class="chip tone-asking">Needs you</span>` : html`<${PhaseChip} phase=${r.phase} />`}</span>
      </button>`)}
    </div>`}
  </div>`;
}

const LANE_LABEL = { ceo: "CEO", manager: "managers", system: "system", worker: "workers", background: "narrator" };

// The model queue at a glance: slots in use, and how many are waiting.
function SlotsChip({ sched }) {
  if (!sched) return null;
  const running = Object.values(sched.running || {}).reduce((a, b) => a + b, 0);
  const waiting = Object.values(sched.waiting || {}).reduce((a, b) => a + b, 0);
  if (!running && !waiting) return null;
  const detail = (counts) => Object.entries(counts || {}).filter(([, n]) => n).map(([lane, n]) => `${n} ${LANE_LABEL[lane] || lane}`).join(", ") || "none";
  const title = [
    `Model slots: ${running} of ${sched.slots} in use (${sched.reserved} kept for the CEO, managers and system calls)`,
    `Running: ${detail(sched.running)}`,
    `Waiting: ${detail(sched.waiting)}`,
  ].join("\n");
  return html`<span class=${`stat slots ${waiting ? "busy" : ""}`} title=${title}>
    ${running}/${sched.slots} slots${waiting ? html`<span class="queued-count">${"\u00a0·\u00a0"}${fmtCount(waiting)} queued</span>` : null}</span>`;
}

function Menu({ close }) {
  const s = useStore();
  const setTheme = (t) => {
    update((x) => (x.theme = t));
    storageSet("tg.theme", t);
  };
  const toggleDesktop = async () => {
    if (!s.prefs.desktop && "Notification" in window) {
      if (!window.isSecureContext) {
        toast("Desktop notifications need HTTPS or localhost; you'll get in-page alerts and sound instead.", "warn");
        return;
      }
      const perm = await Notification.requestPermission();
      if (perm !== "granted") {
        toast("Notifications were blocked by the browser.", "warn");
        return;
      }
    }
    setPrefs({ desktop: !s.prefs.desktop });
  };
  useEffect(() => {
    const onDoc = (e) => !e.target.closest('.menu, [aria-label="Menu"]') && close();
    document.addEventListener("click", onDoc);
    return () => document.removeEventListener("click", onDoc);
  }, []);
  return html`<div class="menu" role="menu">
    <button role="menuitem" onClick=${() => { setView("sessions"); close(); }}>Sessions</button>
    <button role="menuitem" onClick=${() => { setView("settings"); close(); }}>Settings</button>
    <button role="menuitem" onClick=${() => { update((x) => (x.dialog = { type: "help" })); close(); }}>Help & shortcuts</button>
    <div class="sep"></div>
    <div class="menu-label">Theme</div>
    <div class="seg">${["auto", "light", "dark"].map((t) => html`<button class=${s.theme === t ? "on" : ""} onClick=${() => setTheme(t)}>${t}</button>`)}</div>
    <div class="sep"></div>
    <label class="check"><input type="checkbox" checked=${s.prefs.sound} onChange=${() => setPrefs({ sound: !s.prefs.sound })} /> Sound when you're needed</label>
    <label class="check"><input type="checkbox" checked=${s.prefs.desktop} onChange=${toggleDesktop} /> Desktop notifications</label>
  </div>`;
}

function Tabs() {
  const s = useStore();
  const v = view();
  const hasReport = !!(v.session?.report || s.replay?.finalReportHtml);
  return html`<nav class="tabs" aria-label="Views">
    ${VIEWS.map(([id, label]) => html`<button class=${`tab ${s.view === id ? "on" : ""}`} onClick=${() => setView(id)}>
      ${label}${id === "report" && hasReport ? html`<span class="badge-dot"></span>` : null}
    </button>`)}
  </nav>`;
}

// -- org chart ------------------------------------------------------------------------

// The statuses worth finding agents by, and what the chart's colours mean.
const ORG_FILTERS = [
  { id: "working", label: "working", color: "working", has: ["working"] },
  { id: "stuck", label: "need attention", color: "blocked", has: ["blocked", "asking", "error", "exhausted"] },
  { id: "done", label: "done", color: "done", has: ["done"] },
  { id: "idle", label: "idle", color: "idle", has: ["idle"] },
  { id: "interrupted", label: "interrupted", color: "interrupted", has: ["interrupted"] },
  { id: "fired", label: "fired", color: "fired", has: ["fired"] },
];

function OrgView() {
  const s = useStore();
  const v = view();
  const box = useRef();
  const graph = useRef(null);
  const [hover, setHover] = useState(null);
  const [find, setFind] = useState("");
  const [only, setOnly] = useState(null); // the filter picked
  const [pick, setPick] = useState(null); // the deliverable whose team is shown
  const lists = useMemo(() => deliverablesTree(v.deliverables, v.session?.root_id), [v.deliverables, s.listRev, v.session?.root_id]);
  const picked = pick && findRow(lists.rows, pick);
  const team = picked && teamOf(picked, v.agents);

  useEffect(() => {
    graph.current = new OrgGraph(box.current, {
      onSelect: (id) => selectAgent(id),
      onHover: setHover,
      onToggleCluster: (id) => toggleTeam(id),
    });
    window.__tgGraph = graph.current;
    return () => {
      graph.current.destroy();
      if (window.__tgGraph === graph.current) window.__tgGraph = null;
    };
  }, []);

  const counts = {};
  let leads = 0;
  let waiting = false;
  for (const a of v.agents.values()) {
    counts[a.status] = (counts[a.status] || 0) + 1;
    if (a.children?.length) leads++;
    if (a.waiting_on?.length) waiting = true;
  }
  const filters = ORG_FILTERS.map((f) => ({ ...f, n: f.has.reduce((n, st) => n + (counts[st] || 0), 0) }));
  const filter = filters.find((f) => f.id === only && f.n);
  const words = find.trim().toLowerCase().split(/\s+/).filter(Boolean);
  let marked = null;
  if (filter || words.length || team?.size) {
    marked = new Set();
    for (const a of v.agents.values()) {
      if (team?.size && !team.has(a.id)) continue;
      if (filter && !filter.has.includes(a.status)) continue;
      const text = words.length ? `${a.name} ${a.task || ""}`.toLowerCase() : "";
      if (words.every((w) => text.includes(w))) marked.add(a.id);
    }
  }

  // Only when something the chart shows changed: a store update (a toast,
  // a chat line) re-renders this view, and going over a thousand agents on
  // every one adds up.
  useEffect(() => {
    graph.current?.sync(v.agents, {
      rootId: v.session?.root_id,
      live: v.live,
      queued: v.replay ? new Map() : queuePositions(),
      selected: s.selected,
      showFired: s.showFired,
      showWaits: s.showWaits,
      collapsed: new Set(s.collapsed),
      marked,
    });
  }, [s.graphRev, v.agents, v.session?.root_id, s.selected, s.showFired, s.showWaits,
    [...s.collapsed].sort().join(","), s.sched, s.replay?.sid, s.replay?.until, find, only, pick, s.listRev]);

  // Enter goes through what the search found, one agent at a time.
  const next = (step) => {
    const ids = graph.current.orderOf(marked);
    if (!ids.length) return;
    const id = ids[(ids.indexOf(s.selected) + step + ids.length) % ids.length];
    selectAgent(id);
    graph.current.focus(id);
  };
  const onFindKey = (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      next(e.shiftKey ? -1 : 1);
    } else if (e.key === "Escape") {
      e.stopPropagation();
      setFind("");
      e.target.blur();
    }
  };
  const onPick = (row) => {
    if (row.key === pick) {
      setPick(null);
      graph.current.fit();
    } else {
      setPick(row.key);
      graph.current.show(teamOf(row, v.agents));
    }
  };
  const hovered = hover && v.agents.get(hover.id);
  const below = hover && hover.y < 150;
  const tool = (icon, label, title, onClick, on) => html`<button class=${`tool ${on ? "on" : ""}`} title=${title} aria-label=${label} aria-pressed=${on === undefined ? undefined : !!on} onClick=${onClick}><${Icon} name=${icon} /><span>${label}</span></button>`;
  return html`<div class="org">
    <${Deliverables} lists=${lists} agents=${v.agents} picked=${picked?.key} onPick=${onPick} />
    ${v.agents.size > 0 && html`<div class="graph-tools">
      <div class="find">
        <${Icon} name="search" />
        <input id="org-search" type="search" placeholder="Find an agent" aria-label="Find an agent by name or task" value=${find}
          onInput=${(e) => setFind(e.target.value)} onKeyDown=${onFindKey} />
        ${marked && html`<span class="find-n" title="Enter: the next one">${marked.size}</span>`}
      </div>
      <div class="org-filters" role="group" aria-label="Show only">
        ${filters.filter((f) => f.n).map((f) => html`<button key=${f.id} class=${`filter ${filter?.id === f.id ? "on" : ""}`} aria-pressed=${filter?.id === f.id}
          title=${filter?.id === f.id ? "Show everyone" : `Only those ${f.label === "need attention" ? "who need attention" : f.label}`}
          onClick=${() => setOnly(only === f.id ? null : f.id)}><${StatusDot} status=${f.color} /><b>${f.n}</b> ${f.id === "stuck" && f.n === 1 ? "needs attention" : f.label}</button>`)}
      </div>
      <div class="tools">
        ${!v.replay && tool("follow", "Follow", "Follow activity (g)", () => update((x) => (x.follow = !x.follow)), s.follow)}
        ${(waiting || s.showWaits) && tool("waits", "Waits", "Show who is waiting on whom (w)", toggleWaits, s.showWaits)}
        ${counts.fired > 0 && tool("eye", s.showFired ? "Hide fired" : "Show fired", "Show or hide fired agents (f)", toggleFired)}
        ${leads > 1 && s.collapsed.size === 0 && tool("collapse", "Collapse", "Collapse every team (double-click a team for just that one)", () =>
          update((x) => (x.collapsed = new Set([...v.agents.values()].filter((a) => a.children?.length && a.role !== "ceo").map((a) => a.id)))))}
        ${s.collapsed.size > 0 && tool("expand", "Expand", "Expand every team", () => update((x) => (x.collapsed = new Set())))}
        <div class="zoomer">
          <button class="tool" title="Zoom out (-)" aria-label="Zoom out" onClick=${() => graph.current.zoomBy(1 / 1.6)}><${Icon} name="minus" /></button>
          <button class="tool" title="Zoom in (+)" aria-label="Zoom in" onClick=${() => graph.current.zoomBy(1.6)}><${Icon} name="plus" /></button>
          <button class="tool" title="The whole company (.)" aria-label="Fit" onClick=${() => graph.current.fit()}><${Icon} name="fit" /></button>
        </div>
      </div>
    </div>`}
    <div class="graph-box">
      <div class="graph" ref=${box}></div>
      ${!v.agents.size && html`<div class="graph-empty"><${Empty} title=${v.session ? "Waiting for the CEO…" : "No session"}>
        ${!v.session && html`<button class="btn primary" onClick=${() => setView("sessions")}>Start or open a session</button>`}</${Empty}></div>`}
      ${hovered && html`<div class=${`tooltip ${below ? "below" : ""}`} style=${`left:clamp(170px, ${hover.x}px, calc(100% - 170px));top:${below ? hover.bottom : hover.y}px`}>
        <div class="row gap"><b>${hovered.name}</b><${RoleBadge} role=${hovered.role} /><${StatusChip} status=${hovered.status} /></div>
        ${hovered.task && html`<div class="small">${clip(hovered.task, 160)}</div>`}
        ${(hovered.blocker?.reason || (hovered.status === "error" && hovered.last_error)) && html`<div class="small error">${clip(hovered.blocker?.reason || hovered.last_error, 160)}</div>`}
        ${hovered.last_tool && html`<div class="small muted">last tool: ${hovered.last_tool}</div>`}
        <div class="small muted">${fmtCount(hovered.prompt_tokens + hovered.completion_tokens)} tokens · ${hovered.llm_calls} calls</div>
      </div>`}
    </div>
  </div>`;
}

// -- deliverables: what the CEO has to deliver, above the chart ------------------

function Deliverables({ lists, agents, picked, onPick }) {
  const small = useMedia("(max-width: 760px)");
  const [open, setOpen] = useState(() => storageGet("tg.deliverables", null));
  const [unfolded, setUnfolded] = useState(() => new Set());
  const { rows, sum } = lists;
  if (!rows.length) return null;
  const shown = open ?? !small;
  const toggle = () => {
    setOpen(!shown);
    storageSet("tg.deliverables", !shown);
  };
  const unfold = (key) => setUnfolded((was) => {
    const now = new Set(was);
    if (!now.delete(key)) now.add(key);
    return now;
  });
  const stuck = (sum.by.blocked || 0) + rows.reduce((n, r) => n + r.stuck, 0);
  const more = [
    stuck && html`<span class="item-stuck">${stuck} blocked</span>`,
    sum.by.review && `${sum.by.review} awaiting review`,
    sum.later && `${sum.later} added`,
    sum.dropped && `${sum.dropped} dropped`,
  ].filter(Boolean);
  const line = (row, level) => html`<${DeliverableRow} key=${row.key} row=${row} level=${level} agents=${agents}
      open=${unfolded.has(row.key)} picked=${picked === row.key} onUnfold=${unfold} onPick=${onPick} />
    ${unfolded.has(row.key) && row.parts.map((p) => line(p, level + 1))}`;
  return html`<section class="items" aria-label="Deliverables">
    <button class="items-head" aria-expanded=${shown} onClick=${toggle} title=${shown ? "Hide the list" : "Show the list"}>
      <span class=${`fold ${shown ? "open" : ""}`}><${Icon} name="chevron" /></span>
      <b>Deliverables</b>
      <${Progress} sum=${sum} />
      <span class="items-more">${more.map((m, i) => html`${i > 0 && " · "}${m}`)}</span>
    </button>
    ${shown && html`<ul class="items-list">${rows.map((r) => line(r, 0))}</ul>`}
  </section>`;
}

function Progress({ sum }) {
  const review = sum.by.review || 0;
  const part = (what, n) => html`<i class=${`is-${what}`} style=${`width:${sum.total ? (100 * n) / sum.total : 0}%`}></i>`;
  return html`<span class="progress" title=${`${sum.done} of ${sum.total} done${review ? `, ${review} finished and awaiting review` : ""}`}>
    <span class="progress-bar" aria-hidden="true">${part("done", sum.done)}${part("review", review)}${part("active", sum.total - sum.done - review - (sum.by.todo || 0))}</span>
    <span>${sum.done} of ${sum.total}</span>
  </span>`;
}

function DeliverableRow({ row, level, agents, open, picked, onUnfold, onPick }) {
  const { item, parts } = row;
  const who = (item ? item.agents || [] : [row.owner]).map((id) => agents.get(id)).filter(Boolean);
  const state = item && ITEM_STATE[item.state];
  const title = item ? item.title : `${agents.get(row.owner)?.name || "A manager"}'s own list`;
  const hint = !who.length ? "Nobody has worked on it yet" : picked ? "Show everyone on the chart" : "Show who works on it on the chart";
  return html`<li class=${`item is-${item?.state || "list"} ${picked ? "picked" : ""}`} style=${`--level:${level}`}>
    ${parts.length
      ? html`<button class="item-fold" aria-expanded=${open} aria-label=${`Parts of ${title}`} onClick=${() => onUnfold(row.key)}><span class=${`fold ${open ? "open" : ""}`}><${Icon} name="chevron" /></span></button>`
      : html`<span class="item-fold"></span>`}
    <button class="item-name" title=${`${title}${item?.reason ? ` (dropped: ${item.reason})` : ""}\n${hint}`} aria-pressed=${picked} disabled=${!who.length} onClick=${() => onPick(row)}>
      <span class="item-title">${title}</span>
      ${item?.reason && html`<span class="item-note">${item.reason}</span>`}
      ${item?.reopened && item.state !== "done" && html`<span class="item-note">reopened</span>`}
    </button>
    <span class="item-who">${who.length > 0 && item && html`<${AgentLink} id=${who[0].id} name=${who[0].name} />${who.length > 1 && ` +${who.length - 1}`}`}</span>
    <span class="item-parts">${parts.length > 0 && html`<${Progress} sum=${row.sum} />`}</span>
    <span class="item-state">${row.stuck > 0 && item?.state !== "blocked"
      ? html`<span class="dot" style="background:var(--st-blocked)"></span>${row.stuck} blocked`
      : state && html`<span class="dot" style=${`background:${state.color}`}></span>${state.label}`}</span>
  </li>`;
}

function toggleFired() {
  update((x) => (x.showFired = !x.showFired));
  storageSet("tg.showFired", store.showFired);
}

function toggleWaits() {
  update((x) => (x.showWaits = !x.showWaits));
  storageSet("tg.showWaits", store.showWaits);
}

function toggleTeam(id) {
  update((x) => {
    if (!x.collapsed.delete(id)) x.collapsed.add(id);
  });
}

// -- inspector ---------------------------------------------------------------------

// Closing the inspector also stops follow mode, which would otherwise
// reopen it on the next bit of activity.
function closeInspector() {
  update((x) => {
    x.selected = null;
    x.detail = null;
    x.gen = null;
    x.inspectorOpen = false;
    x.follow = false;
  });
}

function Inspector() {
  const s = useStore();
  const v = view();
  const now = useNow(1000);
  const [tab, setTab] = useState("live");
  const agent = s.selected ? v.agents.get(s.selected) : null;
  if (!agent) {
    return html`<aside class="inspector empty-inspector">
      <${Empty} title="Select an agent">Click any agent in the org chart to see what it's generating right now, its activity, history and charter, and to message, pause or fire it.</${Empty}>
    </aside>`;
  }
  const parent = agent.parent_id ? v.agents.get(agent.parent_id) : null;
  const live = v.live.has(agent.id);
  const canControl = sessionRunning() && agent.status !== "fired";
  const tabs = [["live", "Live"], ["activity", "Activity"], ["history", "History"], ["charter", "Charter"], ["details", "Details"]];
  return html`<aside class="inspector">
    <div class="insp-head">
      <button class="icon-btn only-sm" aria-label="Back" onClick=${() => update((x) => (x.inspectorOpen = false))}><${Icon} name="back" /></button>
      <div class="insp-title">
        <div class="row gap wrap"><h2>${agent.name}</h2><${RoleBadge} role=${agent.role} /><${StatusChip} status=${agent.status} />
          ${agent.paused && html`<span class="chip warn">Paused</span>`}
          ${live && html`<span class="chip live-chip">Generating</span>`}</div>
        <div class="small muted facts">
          ${parent && html`<span>reports to <a href="#" onClick=${(e) => { e.preventDefault(); selectAgent(parent.id); }}>${parent.name}</a></span>`}
          ${agent.children?.length > 0 && html`<span>${agent.children.length} direct ${agent.children.length === 1 ? "report" : "reports"}</span>`}
          <span>active ${ago(agent.last_activity, now)}</span>
          <span>${fmtCount(agent.prompt_tokens + agent.completion_tokens)} tokens</span>
        </div>
        <${WaitLinks} agent=${agent} agents=${v.agents} />
      </div>
      ${!v.replay && html`<button class=${`icon-btn ${s.follow ? "on" : ""}`} title="Follow activity (g)" aria-label="Follow activity" onClick=${() => update((x) => (x.follow = !x.follow))}><${Icon} name="follow" /></button>`}
      <button class="icon-btn hide-sm" title="Close (Esc)" aria-label="Close inspector" onClick=${closeInspector}><${Icon} name="close" /></button>
    </div>
    ${canControl && html`<${Controls} agent=${agent} />`}
    <div class="subtabs" role="tablist">${tabs.map(([id, label]) => html`<button role="tab" class=${tab === id ? "on" : ""} onClick=${() => setTab(id)}>${label}</button>`)}</div>
    <div class="insp-body">
      ${tab === "live" && html`<${LivePane} agent=${agent} live=${live} />`}
      ${tab === "activity" && html`<${ActivityPane} agent=${agent} />`}
      ${tab === "history" && html`<${HistoryPane} agent=${agent} />`}
      ${tab === "charter" && html`<${CharterPane} agent=${agent} />`}
      ${tab === "details" && html`<${DetailsPane} agent=${agent} />`}
    </div>
    ${canControl && agent.role === "ceo" && s.session?.prompt
      ? html`<div class="composer-hint small muted">The CEO is waiting for you: <a href="#" onClick=${(e) => { e.preventDefault(); setView("chat"); }}>answer in the chat</a>.</div>`
      : canControl && html`<${Composer} key=${agent.id} agent=${agent} />`}
  </aside>`;
}

// Who this agent is blocked on (await_results), and who it is holding up.
function WaitLinks({ agent, agents }) {
  const active = (a) => a && a.status !== "done" && a.status !== "fired";
  const on = (agent.waiting_on || []).map((id) => agents.get(id)).filter(active);
  const by = [...agents.values()].filter((a) => a.waiting_on?.includes(agent.id) && a.status === "working");
  if (!on.length && !by.length) return null;
  const link = (a) => html`<a href="#" class="wait-link" onClick=${(e) => { e.preventDefault(); selectAgent(a.id); }}>${a.name}</a>`;
  const names = (who) => html`${who.slice(0, 5).map((a, i) => html`${i ? ", " : ""}${link(a)}`)}${who.length > 5 ? ` and ${who.length - 5} more` : ""}`;
  return html`<div class="small wait-links">
    ${on.length > 0 && html`<div>Waiting on ${names(on)}</div>`}
    ${by.length > 0 && html`<div>Holding up ${names(by)}</div>`}
  </div>`;
}

function Controls({ agent }) {
  const team = agent.children?.length > 0;
  const act = async (t, extra = {}) => {
    try {
      const r = await socket.request({ t, agent_id: agent.id, ...extra });
      return r;
    } catch (e) {
      toast(e.message, "error");
      return null;
    }
  };
  const pause = async (resume, subtree) => {
    const r = await act(resume ? "agent_resume" : "agent_pause", { subtree });
    if (r) toast(`${resume ? "Resumed" : "Pausing at its next turn:"} ${subtree ? `${agent.name} and team (${r.count})` : agent.name}`);
  };
  // Someone in the team may still be paused with the lead itself resumed.
  const pausedBelow = (id) => (view().agents.get(id)?.children || []).some((c) => view().agents.get(c)?.paused || pausedBelow(c));
  const teamPaused = team && (agent.paused || pausedBelow(agent.id));
  const fire = async () => {
    const reason = await confirmDialog({
      title: `Fire ${agent.name}?`,
      body: `${team ? "Their whole team is fired too. " : ""}Their work stops immediately and their manager is told you fired them.`,
      input: { placeholder: "Reason (shown to their manager)" },
      confirm: "Fire",
      danger: true,
    });
    if (reason === null) return;
    const r = await act("agent_fire", { reason });
    if (r) toast(r.result || `Fired ${agent.name}`);
  };
  // Pausing only means something for an agent that's running (or one you
  // already paused).
  const pausable = agent.paused || agent.status === "working";
  return html`<div class="controls">
    ${pausable && html`<button class="btn small" onClick=${() => pause(agent.paused, false)}><${Icon} name=${agent.paused ? "play" : "pause"} />${agent.paused ? "Resume" : "Pause"}</button>`}
    ${team && (pausable || teamPaused) && html`<button class="btn small" onClick=${() => pause(teamPaused, true)}>${teamPaused ? "Resume team" : "Pause team"}</button>`}
    ${team && html`<button class="btn small" onClick=${() => toggleTeam(agent.id)}>${store.collapsed.has(agent.id) ? "Expand team" : "Collapse team"}</button>`}
    ${agent.role !== "ceo" && html`<button class="btn small danger-ghost" onClick=${fire}><${Icon} name="fire" />Fire</button>`}
  </div>`;
}

// Unsent messages, per agent: the composer is one per agent (keyed), so a
// draft can never end up sent to another one, and switching back finds it.
const agentDrafts = new Map();

function Composer({ agent }) {
  const [text, setTextState] = useState(() => agentDrafts.get(agent.id) || "");
  const [busy, setBusy] = useState(false);
  const setText = (t) => {
    if (t) agentDrafts.set(agent.id, t);
    else agentDrafts.delete(agent.id);
    setTextState(t);
  };
  // Typing to an agent while Follow moves the selection would retarget the
  // message under your fingers: stop following.
  const stopFollowing = () => {
    if (store.follow) {
      update((x) => (x.follow = false));
      toast("Follow paused while you write.");
    }
  };
  const send = async () => {
    const t = text.trim();
    if (!t || busy) return;
    setBusy(true);
    // The box is free at once: what's typed while this one is on its way is
    // the next message.
    setText("");
    try {
      const r = await socket.request({ t: "agent_message", agent_id: agent.id, text: t });
      toast(`Sent to ${agent.name}; delivered ${r.delivery}.`);
    } catch (e) {
      toast(e.message, "error");
      // Back in the box, before anything typed since. (The box may show
      // another agent by now: then it's in this one's draft.)
      const since = agentDrafts.get(agent.id);
      setText(since ? `${t}\n${since}` : t);
    } finally {
      setBusy(false);
    }
  };
  return html`<div class="composer">
    <${GrowingText} id="composer" rows="1" max=${160} placeholder=${`Message ${agent.name} (${agent.status === "working" || agent.role === "ceo" ? "read at its next turn" : "idle: wakes to answer you"})`} value=${text}
      onFocus=${stopFollowing}
      onInput=${(e) => setText(e.target.value)}
      onKeyDown=${(e) => e.key === "Enter" && !e.shiftKey && !e.isComposing && (e.preventDefault(), send())} />
    <button class="btn primary" disabled=${busy || !text.trim()} onClick=${send} aria-label="Send"><${Icon} name="send" /></button>
  </div>`;
}

function LivePane({ agent, live }) {
  const s = useStore();
  const scroller = useRef();
  const g = s.gen && s.gen.agent_id === agent.id ? s.gen : null;
  useEffect(() => {
    const el = scroller.current;
    if (el && el.scrollHeight - el.scrollTop - el.clientHeight < 80) el.scrollTop = el.scrollHeight;
  });
  if (s.replay) {
    return html`<${Empty} title="Replay">Live generation isn't recorded. Use Activity and History to see what this agent did.</${Empty}>`;
  }
  const queued = queuePositions().get(agent.id);
  if (queued && live) {
    return html`<div class="pane">
      <p><span class="queued-dot"></span> Waiting for a model slot${queued.position ? html`: <b>${queued.position}</b> of ${queued.total} in line` : `, behind more than ${store.sched?.queue?.length || 0} others`}.</p>
      <p class="muted small">${queued.lane === "worker"
        ? "Workers queue behind the CEO, managers and system calls, and leave the reserved slots to them."
        : "Leads go to the front of the queue and can use the reserved slots."}</p>
      ${agent.narration && html`<div class="label">Last said</div><div class="bubble assistant">${agent.narration}</div>`}
    </div>`;
  }
  if (!g && !live) {
    return html`<div class="pane">
      <p class="muted">${agent.status === "working" ? "Not generating right now (running a tool or waiting on its team)." : `Not running (${statusLabel(agent.status)}).`}</p>
      ${agent.narration && html`<div class="label">Last said</div><div class="bubble assistant">${agent.narration}</div>`}
      ${agent.last_tool && html`<div class="label">Last tool</div><div class="mono small">${agent.last_tool}(${agent.last_tool_args})</div>`}
    </div>`;
  }
  return html`<div class="pane live" ref=${scroller}>
    <div class="row between small muted"><span>${g?.active !== false && live ? html`<span class="pulse-dot"></span> Generating…` : "Last reply"}</span>
      ${g?.started && html`<span>${fmtTime(g.started)}</span>`}</div>
    ${g?.reasoning && html`<details class="thinking" open=${!g.content}><summary>Thinking</summary><div class="pre">${g.reasoning}</div></details>`}
    ${g?.content && html`<div class="bubble assistant pre">${g.content}${g.active !== false && live ? html`<span class="caret"></span>` : null}</div>`}
    ${g?.tool_calls?.map((tc) => html`<div class="toolcall"><div class="tc-name">${tc.name || "…"}</div><div class="pre mono small">${prettyArgs(tc.arguments)}</div></div>`)}
    ${!g?.content && !g?.reasoning && !g?.tool_calls?.length && html`<p class="muted">Waiting for the first tokens…</p>`}
  </div>`;
}

const ACT_LABEL = {
  task: "task", narrate: "said", tool: "tool", result: "result", thinking: "thought", hire: "hired", assign: "assigned",
  review: "review", fire: "fired", rehire: "rehired", complete: "done", follow_up: "follow-up", blocked: "blocked",
  question: "asked", error: "error", compaction: "memory", user_message: "you", control: "you",
};

function ActivityPane({ agent }) {
  const s = useStore();
  const d = s.detail && s.detail.id === agent.id ? s.detail : null;
  const scroller = useRef();
  const opened = useRef(null);
  useEffect(() => {
    const el = scroller.current;
    if (!el) return;
    // Start at the newest entry; afterwards stick to the bottom only while
    // you're already there (so reading older entries isn't interrupted).
    const first = opened.current !== agent.id;
    if (first || el.scrollHeight - el.scrollTop - el.clientHeight < 120) el.scrollTop = el.scrollHeight;
    opened.current = agent.id;
  });
  if (!d) return html`<p class="muted pane">Loading…</p>`;
  if (!d.activity?.length) return html`<${Empty} title="No activity yet" />`;
  return html`<div class="pane activity" ref=${scroller}>
    ${d.activity.map((e) => html`<div class=${`act act-${e.kind} ${e.failed ? "failed" : ""}`}>
      <span class="act-time">${fmtTime(e.ts)}</span>
      <span class="act-kind">${ACT_LABEL[e.kind] || e.kind}</span>
      <span class="act-text">${e.kind === "tool" ? html`<b>${e.text}</b> <span class="muted mono">${argsLine(e.tool_args)}</span>` : e.text}</span>
    </div>`)}
  </div>`;
}

function argsLine(args) {
  if (!args) return "";
  return Object.entries(args).map(([k, v]) => `${k}=${clip(typeof v === "string" ? v : JSON.stringify(v), 60)}`).join(", ");
}

// Recently fetched agent histories / charters: (session, agent, fields) ->
// {at, data}. An agent's history can be MBs (1M-token windows); Follow
// moving the selection back and forth mustn't download it every time.
const agentCache = new Map();
const AGENT_CACHE_MS = 15000;

// `fields`: "charter" asks for the charter only (no history).
function useAgentFull(agent, fields = "") {
  const s = useStore();
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);
  const wanted = useRef(agent.id);
  wanted.current = agent.id;
  const sq = sessionQuery();
  const key = `${sq}|${agent.id}|${fields}`;
  const load = useCallback((force = false) => {
    const id = agent.id;
    const hit = agentCache.get(key);
    if (!force && hit && Date.now() - hit.at < AGENT_CACHE_MS) {
      setData(hit.data);
      setErr(null);
      return;
    }
    const q = [sq, fields ? `fields=${fields}` : ""].filter(Boolean).join("&");
    api(`/api/agents/${enc(id)}${q ? `?${q}` : ""}`).then((d) => {
      agentCache.set(key, { at: Date.now(), data: d });
      while (agentCache.size > 20) agentCache.delete(agentCache.keys().next().value);
      // Another agent selected meanwhile: this one's data mustn't show.
      if (wanted.current !== id) return;
      setData(d);
      setErr(null);
    }, (e) => wanted.current === id && setErr(e.message));
    // Not keyed on the replay position: history and charter are the saved
    // ones, the same at every step (re-downloading them per step was waste).
  }, [key, s.replay?.sid]);
  useEffect(() => {
    setData(null);
    setErr(null);
    // A moment's wait: Follow can move through several agents quickly.
    const timer = setTimeout(() => load(), 250);
    return () => clearTimeout(timer);
  }, [load]);
  return { data, err, load: () => load(true) };
}

function HistoryPane({ agent }) {
  const { data, err, load } = useAgentFull(agent);
  if (err) return html`<p class="error pane">${err}</p>`;
  if (!data) return html`<p class="muted pane">Loading…</p>`;
  const msgs = data.messages || [];
  return html`<div class="pane history">
    <div class="row between small muted"><span>${msgs.length} messages${data.live ? "" : " (as saved at the end of the session)"}</span>
      <button class="btn small" onClick=${load}>Refresh</button></div>
    ${msgs.map((m, i) => html`<${Message} m=${m} i=${i} aid=${agent.id} />`)}
  </div>`;
}

// A picture the agent looked at (view_image), as it saw it: only the
// bitmap data: URLs TaskGenie itself makes, never a link to elsewhere.
const PICTURE_URL = /^data:image\/(png|jpeg|gif|webp);base64,/;

function PictureImg({ url }) {
  return html`<a href=${url} download=${`view_image.${url.slice(11, url.indexOf(";")).replace("jpeg", "jpg")}`} title="Download"><img class="msg-image" src=${url} alt="The picture the agent looked at" loading="lazy" /></a>`;
}

// A picture in the history comes as a placeholder (its data would make the
// history MBs): loaded when asked for.
function Picture({ aid, part }) {
  const [url, setUrl] = useState(null);
  const [err, setErr] = useState(null);
  const show = () => {
    const q = [sessionQuery(), `id=${enc(part.id || "")}`].filter(Boolean).join("&");
    api(`/api/agents/${enc(aid)}/picture?${q}`).then(
      (d) => (PICTURE_URL.test(d.url || "") ? setUrl(d.url) : setErr("not a picture")),
      (e) => setErr(e.message),
    );
  };
  if (url) return html`<${PictureImg} url=${url} />`;
  return html`<div class="small muted">Picture (${(part.kind || "?").toUpperCase()}, ${fmtBytes(part.bytes || 0)})
    <button class="link small" onClick=${show}>Show</button>${err && html` <span class="error">${err}</span>`}</div>`;
}

function Message({ m, i, aid }) {
  const [open, setOpen] = useState(false);
  const parts = Array.isArray(m.content) ? m.content : null;
  const text = parts
    ? parts.filter((p) => p?.type !== "image_url" && p?.type !== "picture").map((p) => (typeof p === "string" ? p : p?.text || "")).join("\n")
    : typeof m.content === "string" ? m.content : JSON.stringify(m.content);
  const images = (parts || []).map((p) => (p?.type === "image_url" && p.image_url?.url) || "")
    .filter((u) => PICTURE_URL.test(u));
  const pictures = (parts || []).filter((p) => p?.type === "picture");
  const long = text.length > 900;
  const label = { system: "Charter (system prompt)", user: "Instruction", assistant: "Agent", tool: "Tool result" }[m.role] || m.role;
  // The model's reasoning, kept with its turn (see Agent._build_assistant_message).
  const thinking = m.reasoning_content || m.reasoning || "";
  return html`<div class=${`msg msg-${m.role}`}>
    <div class="msg-head"><span>${label}</span><span class="muted">#${i}</span></div>
    ${thinking && html`<details class="thinking"><summary>Thinking</summary><div class="pre">${thinking}</div></details>`}
    ${text && html`<div class="pre">${long && !open ? clip(text, 900) : text}</div>`}
    ${long && html`<button class="link small" onClick=${() => setOpen(!open)}>${open ? "Show less" : `Show all (${fmtCount(text.length)} chars)`}</button>`}
    ${images.map((u) => html`<${PictureImg} url=${u} />`)}
    ${pictures.map((p) => html`<${Picture} key=${p.id || p.n} aid=${aid} part=${p} />`)}
    ${m.tool_calls?.map((tc) => html`<div class="toolcall"><div class="tc-name">${tc.function?.name}</div><div class="pre mono small">${clip(prettyArgs(tc.function?.arguments || ""), 4000)}</div></div>`)}
  </div>`;
}

function CharterPane({ agent }) {
  const { data, err } = useAgentFull(agent, "charter");
  if (err) return html`<p class="error pane">${err}</p>`;
  if (!data) return html`<p class="muted pane">Loading…</p>`;
  return html`<div class="pane"><div class="label">Model</div><div class="mono small">${data.model || "(default)"}</div>
    <div class="label">System prompt</div><div class="pre charter">${data.system_prompt || ""}</div></div>`;
}

function DetailsPane({ agent }) {
  const s = useStore();
  const d = s.detail && s.detail.id === agent.id ? s.detail : agent;
  const c = agent.compaction || {};
  return html`<div class="pane details">
    ${d.task && html`<div class="label">Current task</div><div class="pre">${d.task}</div>`}
    ${agent.blocker && html`<div class="callout warn"><b>Blocked:</b> ${agent.blocker.reason}<br /><b>Needs:</b> ${agent.blocker.needs}
      ${agent.blocker.partial && html`<br /><b>Partial:</b> ${agent.blocker.partial}`}</div>`}
    ${agent.question && html`<div class="callout info"><b>Asked:</b> ${agent.question.question}</div>`}
    ${agent.last_error && html`<div class="callout error"><b>Last error:</b> ${agent.last_error}</div>`}
    ${d.report && html`<div class="label">Report</div><div class="pre">${d.report}</div>`}
    ${d.follow_ups?.length > 0 && html`<div class="label">Suggested follow-ups</div>
      <ul class="fu">${d.follow_ups.map((f) => html`<li><b>${f.what}</b>${f.rationale ? html` <span class="muted">${f.rationale}</span>` : ""}${f.who ? html` <i class="muted">(${f.who})</i>` : ""}</li>`)}</ul>`}
    <div class="label">Usage</div>
    <table class="kv">
      <tr><td>LLM calls</td><td>${agent.llm_calls}</td></tr>
      <tr><td>Tokens in / out</td><td>${fmtCount(agent.prompt_tokens)} / ${fmtCount(agent.completion_tokens)}</td></tr>
      <tr><td>Tool calls</td><td>${agent.tool_calls}</td></tr>
      <tr><td>Errors</td><td>${agent.errors}</td></tr>
      <tr><td>Memory compactions</td><td>${c.count || 0} done${c.skipped ? `, ${c.skipped} skipped` : ""}${c.failed ? `, ${c.failed} failed` : ""}${c.tokens_saved ? ` · saved ${fmtCount(c.tokens_saved)} tokens` : ""}</td></tr>
      ${agent.inbox_pending > 0 && html`<tr><td>Messages waiting for it</td><td>${agent.inbox_pending}</td></tr>`}
      <tr><td>Joined</td><td>${fmtTime(agent.spawn_ts)}</td></tr>
      <tr><td>Agent id</td><td class="mono small">${agent.id}</td></tr>
    </table>
  </div>`;
}

// -- the prompt card (CEO question / blocker / follow-up) ---------------------------------

// -- chat: the conversation with the CEO (the default view) -----------------------

// The follow-up commands, shared by the chat and the prompt card.
async function runCommand(name, confirm) {
  if (confirm && !(await confirmDialog(confirm))) return false;
  try {
    await socket.request({ t: "command", name, session_id: store.session?.session_id || null });
    return true;
  } catch (e) {
    toast(e.message, "error");
    return false;
  }
}

const END_SESSION_CONFIRM = (runMode) => ({
  title: "End this session?",
  body: runMode
    ? "TaskGenie will exit (this page will disconnect). The session is saved; resume it any time with taskgenie --resume."
    : "The session is saved; you can resume it later from Sessions.",
  confirm: "End session",
});

const RESET_CONFIRM = {
  title: "Reset the team?",
  body: "Every subordinate is fired; the CEO and the workspace stay. The next follow-up starts with a fresh team.",
  confirm: "Reset",
  danger: true,
};

function AgentLink({ id, name }) {
  const v = view();
  if (!id || !v.agents.has(id)) return html`<b>${name}</b>`;
  return html`<a href="#" class="agent-link" onClick=${(e) => { e.preventDefault(); selectAgent(id); }}>${name}</a>`;
}

function ChatEntry({ e, openQuestion, onOption, busy }) {
  const time = html`<span class="chat-time" title=${fmtTime(e.ts)}>${fmtClock(e.ts)}</span>`;
  switch (e.kind) {
    case "user":
      return html`<div class="chat-row me">
        <div class="bubble user-bubble">${e.to_name ? html`<div class="chat-to">to <${AgentLink} id=${e.to_id} name=${e.to_name} /></div>` : null}
          <div class="pre">${e.text}</div>${time}</div></div>`;
    case "ceo":
      return html`<div class="chat-row them"><div class="avatar" aria-hidden="true">◆</div>
        <div class="bubble ceo-bubble"><div class="chat-who">${e.name ? html`<${AgentLink} id=${e.agent_id} name=${e.name} />` : "CEO"}</div><div class="pre">${e.text}</div>${time}</div></div>`;
    case "question":
      return html`<div class="chat-row them"><div class="avatar" aria-hidden="true">◆</div>
        <div class="bubble ceo-bubble question-bubble"><div class="chat-who">The CEO asks</div>
          <div class="pre q">${e.text}</div>${e.context && html`<div class="muted small">${e.context}</div>`}
          ${openQuestion && e.options?.length > 0 && html`<div class="options">${e.options.map((o) => html`<button class="btn small" disabled=${busy} onClick=${() => onOption(o)}>${o}</button>`)}</div>`}
          ${time}</div></div>`;
    case "blocker":
      return html`<div class="chat-row them"><div class="avatar" aria-hidden="true">◆</div>
        <div class="bubble ceo-bubble blocker-bubble"><div class="chat-who">The CEO is blocked</div>
          <div class="pre">${e.text}</div>${e.needs && html`<div class="small"><b>Needs from you:</b> ${e.needs}</div>`}${time}</div></div>`;
    case "report":
      return html`<div class="chat-row them"><div class="avatar" aria-hidden="true">◆</div>
        <div class="bubble report-bubble"><div class="chat-who">Report</div>
          ${e.html
            ? html`<div class=${`markdown report-excerpt ${e.full || (e.text || "").split("\n").length > 12 ? "fade" : ""}`} dangerouslySetInnerHTML=${{ __html: e.html }}></div>`
            : html`<div class="pre report-excerpt">${e.text}</div>`}
          <div class="row gap"><button class="btn small" onClick=${() => setView("report")}>${e.full ? "Read the full report" : "Open the report"}</button>
            ${e.release && html`<${DownloadLink} href=${`/api/export?scope=release&${sessionQuery()}`}><${Icon} name="download" />Download release</${DownloadLink}>`}
            <button class="btn small" onClick=${() => setView("files")}>Files</button></div>${time}</div></div>`;
    case "mail":
      return html`<div class="chat-mail" title=${e.text}>
        <${AgentLink} id=${e.from_id} name=${e.from_name} />${` ${e.reply ? "replied to" : "→"} `}<${AgentLink} id=${e.to_id} name=${e.to_name} />${": "}<span class="mail-text">${clip(e.text, 280)}</span>${" "}${time}</div>`;
    case "hires":
      return html`<div class="chat-system">${e.boss} hired ${e.names.length > 8 ? `${e.names.slice(0, 7).join(", ")} and ${e.names.length - 7} more` : listed(e.names)} ${time}</div>`;
    default:
      return html`<div class=${`chat-system ${e.level === "warn" ? "warn" : ""}`}>${e.text} ${time}</div>`;
  }
}

function listed(names) {
  return names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

// The CEO hiring a dozen managers in a row is one line, not twelve.
function tidyChat(chat) {
  const out = [];
  for (const e of chat) {
    const m = e.kind === "system" && /^(.+?) hired (.+) as (manager|worker)$/.exec(e.text || "");
    const last = out[out.length - 1];
    if (!m) out.push(e);
    else if (last?.kind === "hires" && last.boss === m[1] && e.ts - last.ts < 120) out[out.length - 1] = { ...last, ts: e.ts, names: [...last.names, m[2]] };
    else out.push({ id: e.id, ts: e.ts, kind: "hires", boss: m[1], names: [m[2]] });
  }
  return out;
}

// Pause a running session (every agent finishes the turn it's in, then
// holds), or end its pause.
async function setHold(sid, on) {
  try {
    await socket.request({ t: on ? "pause_session" : "unpause_session", session_id: sid }, 60_000);
  } catch (e) {
    toast(e.message, "error");
  }
}

async function resumeSession(sid) {
  try {
    // (Reading a big session's files, or saving one, can take a while.)
    await socket.request({ t: "resume_session", session_id: sid }, 120_000);
    closeReplay();
    setView("chat");
  } catch (e) {
    toast(e.message, "error");
  }
}

// A running session, as the server last said (pushed with the sessions).
function holdOf(sid) {
  return runningSessions().find((r) => r.session_id === sid) || null;
}

function holdText(live) {
  if (live.hold === "paused") return "Paused: every agent is holding at a turn boundary. Stopping now loses nothing.";
  const jobs = jobsText(live);
  if (live.hold === "jobs") return `Agents paused, ${jobs} still running. The model is free; what a job returns is saved, without a model call.`;
  const n = live.finishing;
  return `Pausing: ${n ? `${n} agent${n === 1 ? " is" : "s are"}` : "agents are"} finishing a reply${live.jobs ? `, ${jobs} running` : ""}…`;
}

// "1 job": an agent whose tool (code, for the most part) is still running.
function jobsText(live) {
  return `${live.jobs} job${live.jobs === 1 ? "" : "s"}`;
}

const HOLD_CHIPS = {
  paused: () => "Paused",
  jobs: (live) => `Paused · ${jobsText(live)} running`,
  pausing: (live) => `Pausing${live.finishing ? ` · ${live.finishing} finishing` : "…"}`,
};

// What the CEO is up to while you're not being asked anything.
function ChatStatus({ ceo, prompt }) {
  const v = view();
  const sid = store.session?.session_id;
  const live = sid && sessionRunning() ? holdOf(sid) : null;
  if (live?.hold) {
    return html`<div class="chat-status you"><span class="queued-dot"></span>${holdText(live)}
      <button class="link small" onClick=${() => setHold(sid, false)}>Resume</button></div>`;
  }
  const pause = live && html` <button class="link small" title="Replies being written and code running are finished; agents waiting for the model hold at once. A safe stop" onClick=${() => setHold(sid, true)}>Pause</button>`;
  if (prompt) return html`<div class="chat-status you"><span class="queued-dot"></span>Waiting for you${pause}</div>`;
  if (!ceo || !sessionRunning()) return null;
  const queued = queuePositions().get(ceo.id);
  if (v.live.has(ceo.id) && !queued) return html`<div class="chat-status"><span class="pulse-dot"></span>The CEO is thinking…${pause}</div>`;
  if (queued) return html`<div class="chat-status"><span class="queued-dot"></span>The CEO is waiting for a model slot${queued.position ? ` (#${queued.position})` : ""}${pause}</div>`;
  const waits = (ceo.waiting_on || []).map((id) => v.agents.get(id)?.name).filter(Boolean);
  let working = 0, active = 0;
  for (const a of v.agents.values()) {
    if (a.status !== "working") continue;
    working++;
    // Active: doing something itself, not waiting on others (await_results,
    // wait_for_messages) or holding.
    if (!a.awaiting && !a.paused) active++;
  }
  const counts = working ? ` · ${working} working, ${active} active` : "";
  return html`<div class="chat-status"><span class="pulse-dot calm"></span>
    ${waits.length ? `The CEO is waiting on ${waits.join(", ")}` : "The team is working"}${counts}${pause}</div>`;
}

// Unsent chat text, per session: a tab that switches session (following the
// newest) shows that session's draft, and never sends one typed for another.
const chatDrafts = new Map();

function ChatView() {
  const s = useStore();
  const v = view();
  const sess = v.session;
  const chat = v.chat || [];
  const prompt = !v.replay ? sess?.prompt : null;
  const ceo = sess?.root_id ? v.agents.get(sess.root_id) : null;
  const running = sessionRunning();
  const serve = s.server?.mode === "serve";
  const runMode = s.server?.mode === "run";
  const scroller = useRef();
  const input = useRef();
  const [stick, setStick] = useState(true);
  const sid = s.session?.session_id || null;
  const draftSid = useRef(sid);
  const [text, setTextState] = useState(() => chatDrafts.get(sid) || "");
  // Apart: an Enter right after clicking an option was dropped while the
  // answer's acknowledgement was on its way (the text just stayed there).
  // Sent after the answer on the same socket, it reaches the CEO after it.
  const [sending, setSending] = useState(false);
  const [answering, setAnswering] = useState(false);
  useEffect(() => {
    if (draftSid.current === sid) return;
    draftSid.current = sid;
    setTextState(chatDrafts.get(sid) || "");
  }, [sid]);
  const setText = (t) => {
    if (t) chatDrafts.set(draftSid.current, t);
    else chatDrafts.delete(draftSid.current);
    setTextState(t);
  };
  useEffect(() => {
    if (stick && scroller.current) scroller.current.scrollTop = scroller.current.scrollHeight;
  });
  const lastQuestion = [...chat].reverse().find((e) => e.kind === "question");
  const send = async () => {
    const t = text.trim();
    if (!t || sending) return;
    // With the session the text was typed for: if the tab has switched
    // since, the server refuses rather than send it to another CEO.
    const to = draftSid.current;
    setSending(true);
    // The box is free at once: what's typed while this one is on its way is
    // the next message.
    setText("");
    setStick(true);
    try {
      await socket.request({ t: "chat_send", text: t, session_id: to });
    } catch (e) {
      toast(e.message, "error");
      // Back in that session's box, before anything typed since.
      const since = chatDrafts.get(to);
      const back = since ? `${t}\n${since}` : t;
      chatDrafts.set(to, back);
      if (draftSid.current === to) setTextState(back);
    } finally {
      setSending(false);
      input.current?.focus();
    }
  };
  // A question's option answers that question (by its id): never a newer
  // prompt that opened meanwhile.
  const answerOption = async (option) => {
    if (!prompt || prompt.kind !== "question" || answering || sending) return;
    setAnswering(true);
    try {
      await socket.request({ t: "reply", prompt_id: prompt.id, text: option });
      setStick(true);
    } catch (e) {
      toast(e.message, "error");
    } finally {
      setAnswering(false);
    }
  };
  const abandon = async () => {
    if (!prompt || !(await confirmDialog({ title: "Abandon this task?", body: "The session is saved; you can resume it later.", confirm: "Abandon", danger: true }))) return;
    try {
      await socket.request({ t: "abandon", prompt_id: prompt.id });
    } catch (e) {
      toast(e.message, "error");
    }
  };
  const ended = !!sess && !running && !v.replay;
  // Running: answer / message the CEO. No session yet: start one (serve).
  const canType = !v.replay && (running || (!sess && serve));
  const placeholder = v.replay ? "A replay: resume it to keep talking"
    : ended ? "This session has ended: resume it to keep talking"
    : !sess ? (serve ? "What should the team do?" : "Starting…")
    : prompt?.kind === "question" ? "Answer the CEO…"
    : prompt?.kind === "blocker" ? "Tell the CEO how to get unblocked…"
    : prompt?.kind === "followup" ? "Ask the CEO anything, or give the team more work…"
    : "Message the CEO: it answers between steps, even while the team works…";
  const onKey = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      send();
    }
  };
  return html`<div class="chatview">
    <div class="chat-thread" ref=${scroller} onScroll=${(e) => { const el = e.target; setStick(el.scrollHeight - el.scrollTop - el.clientHeight < 60); }}>
      ${!sess && html`<${Empty} title="Tell the CEO what you need">${serve
        ? "Describe the task below. The CEO hires a team, and you can talk to it here the whole time: ask how it's going, change the plan, answer its questions."
        : "Starting…"}</${Empty}>`}
      ${tidyChat(chat).map((e) => html`<${ChatEntry} key=${e.id} e=${e} busy=${answering || sending} onOption=${answerOption}
        openQuestion=${prompt?.kind === "question" && e === lastQuestion} />`)}
      ${prompt?.kind === "followup" && prompt.error && html`<div class="callout error chat-callout"><b>The run ended with an error:</b> ${prompt.error}</div>`}
      ${prompt?.kind === "followup" && prompt.notice && html`<div class="chat-system">${prompt.notice}</div>`}
      <${ChatStatus} ceo=${ceo} prompt=${prompt} />
    </div>
    ${!stick && html`<button class="jump" onClick=${() => setStick(true)}>Latest ↓</button>`}
    <div class="chat-composer">
      ${prompt?.kind === "followup" && html`<div class="row gap wrap chat-actions">
        <button class="btn small" onClick=${() => runCommand("retry")} title="Replay your last follow-up">Retry last</button>
        <button class="btn small" onClick=${() => runCommand("reset", RESET_CONFIRM)}>Reset team</button>
        <${DownloadLink} href=${`/api/export?${sessionQuery()}`}>Export zip</${DownloadLink}>
        <button class="btn small danger-ghost" onClick=${() => runCommand("done", END_SESSION_CONFIRM(runMode))}>End session</button>
      </div>`}
      ${(prompt?.kind === "question" || prompt?.kind === "blocker") && html`<div class="row gap chat-actions">
        <button class="btn small danger-ghost" onClick=${abandon}>Abandon the task</button></div>`}
      ${ended && serve && html`<div class="row gap chat-actions"><button class="btn small primary" onClick=${() => resumeSession(sess.session_id)}>Resume session</button>
        <button class="btn small" onClick=${() => setView("sessions")}>Sessions</button></div>`}
      <div class="chat-input">
        <${GrowingText} boxRef=${input} rows="1" value=${text} disabled=${!canType} placeholder=${placeholder}
          onInput=${(e) => setText(e.target.value)} onKeyDown=${onKey} />
        <button class="btn primary send" aria-label="Send" disabled=${!canType || sending || !text.trim()} onClick=${() => send()}><${Icon} name="send" /></button>
      </div>
    </div>
  </div>`;
}

// What's typed in the card, per prompt: the card goes away on the Chat tab.
const promptDrafts = new Map();

// Finished work asks nothing of you: a bar that opens when you want it. What
// the CEO needs from you (or what went wrong) shows at once.
const opensItself = (p) => !!p && (p.kind !== "followup" || !!p.error || !!p.notice);

function PromptCard() {
  const s = useStore();
  const p = !s.replay ? s.session?.prompt : null;
  const [text, setTextState] = useState(() => promptDrafts.get(p?.id) || "");
  const [busy, setBusy] = useState(false);
  const [min, setMin] = useState(() => !opensItself(p) && !text);
  const ref = useRef();
  const shown = useRef(p?.id);
  const setText = (t) => {
    if (t) promptDrafts.set(p?.id, t);
    else promptDrafts.delete(p?.id);
    setTextState(t);
  };
  useEffect(() => {
    if (shown.current === p?.id) return;
    shown.current = p?.id;
    promptDrafts.clear(); // (the last prompt is over)
    setTextState("");
    setMin(!opensItself(p));
  }, [p?.id]);
  // A card floating over the org chart changes the room the chart has:
  // re-fit when it appears, is minimized or goes away.
  useEffect(() => {
    const refit = () => requestAnimationFrame(() => window.__tgGraph?.resettle());
    refit();
    return refit;
  }, [p?.id, min]);
  if (!p) return null;
  const send = async (value, kind = "reply") => {
    if (busy) return;
    setBusy(true);
    try {
      await socket.request(kind === "reply" ? { t: "reply", prompt_id: p.id, text: value } : { t: kind, prompt_id: p.id });
      setText("");
    } catch (e) {
      toast(e.message, "error");
    } finally {
      setBusy(false);
    }
  };
  const command = async (name, confirm) => {
    setBusy(true);
    try {
      await runCommand(name, confirm);
    } finally {
      setBusy(false);
    }
  };
  const abandon = async () => {
    if (await confirmDialog({ title: "Abandon this task?", body: "The session is saved; you can resume it later.", confirm: "Abandon", danger: true })) send(null, "abandon");
  };
  const open = () => {
    setMin(false);
    setTimeout(() => ref.current?.focus(), 50);
  };
  if (min && p.kind === "followup") {
    return html`<div class="prompt-bar">
      <span class="prompt-bar-title"><${StatusDot} status=${p.error ? "error" : "done"} /> ${p.title || "Your turn"}</span>
      ${(s.session?.report || p.report) && s.view !== "report" && html`<button class="btn small" onClick=${() => setView("report")}>Read the report</button>`}
      <button class="btn small primary" onClick=${open}>Follow up</button>
    </div>`;
  }
  if (min) return html`<button class="prompt-pill" onClick=${open}>● The CEO needs you</button>`;
  const runMode = s.server?.mode === "run";
  const submit = (e) => e.key === "Enter" && (e.ctrlKey || e.metaKey) && text.trim() && send(text.trim());
  // Header and action row stay put; only the middle scrolls, so the
  // buttons can't slip out of view on a short window.
  return html`<section class=${`prompt prompt-${p.kind}`} aria-live="assertive">
    <div class="row between prompt-head">
      <h2>${p.kind === "question" ? "The CEO has a question" : p.kind === "blocker" ? "The CEO is blocked" : p.title || "Your turn"}</h2>
      <button class="icon-btn" aria-label="Minimize" title="Minimize" onClick=${() => setMin(true)}><${Icon} name="close" /></button>
    </div>
    <div class="prompt-body">
    ${p.kind === "question" && html`<p class="q">${p.question}</p>${p.context && html`<p class="muted small">${p.context}</p>`}
      ${p.options?.length > 0 && html`<div class="options">${p.options.map((o) => html`<button class="btn" disabled=${busy} onClick=${() => send(o)}>${o}</button>`)}</div>`}`}
    ${p.kind === "blocker" && html`<p><b>Reason:</b> ${p.reason}</p><p><b>Needs from you:</b> ${p.needs}</p>${p.partial_progress && html`<p class="muted small"><b>Partial progress:</b> ${p.partial_progress}</p>`}`}
    ${p.kind === "followup" && html`
      ${p.error && html`<div class="callout error"><b>The run ended with an error:</b> ${p.error}</div>`}
      ${p.notice && html`<p class="muted">${p.notice}</p>`}
      ${(s.session?.report || p.report) && html`<p class="small">The final report is ready: <a href="#" onClick=${(e) => { e.preventDefault(); setView("report"); }}>read it</a>, or browse the <a href="#" onClick=${(e) => { e.preventDefault(); setView("files"); }}>files</a>.</p>`}`}
    <textarea ref=${ref} rows="3" value=${text} onInput=${(e) => setText(e.target.value)} onKeyDown=${submit}
      placeholder=${p.kind === "question" ? "Your answer…" : p.kind === "blocker" ? "Guidance to unblock the team…" : "A follow-up task for the team…"}></textarea>
    </div>
    <div class="row between wrap gap prompt-actions">
      <div class="row gap wrap">
        ${p.kind !== "followup" && html`<button class="btn danger-ghost" disabled=${busy} onClick=${abandon}>Abandon</button>`}
        ${p.kind === "followup" && html`
          <button class="btn small" disabled=${busy} onClick=${() => command("retry")} title="Replay your last follow-up">Retry last</button>
          <button class="btn small" disabled=${busy} onClick=${() => command("reset", RESET_CONFIRM)}>Reset team</button>
          <${DownloadLink} href=${`/api/export?${sessionQuery()}`}>Export zip</${DownloadLink}>
          <button class="btn small danger-ghost" disabled=${busy} onClick=${() => command("done", END_SESSION_CONFIRM(runMode))}>End session</button>`}
      </div>
      <button class="btn primary" disabled=${busy || !text.trim()} onClick=${() => send(text.trim())}>${p.kind === "question" ? "Answer" : p.kind === "blocker" ? "Resume" : "Send follow-up"} <span class="kbd-hint">Ctrl+Enter</span></button>
    </div>
  </section>`;
}

// -- log ---------------------------------------------------------------------------------

// A line starts with whose it is (it's also printed in a terminal); here
// that has a column of its own.
function logText(e) {
  if (e.kind === "session" && e.text?.startsWith("session ")) {
    const phase = e.text.slice(8);
    return PHASE[phase]?.label || phase;
  }
  const text = String(e.text || "");
  if (!e.agent_name || !text.startsWith(e.agent_name)) return text;
  return text.slice(e.agent_name.length).replace(/^[:\s]+/, "");
}

// A stable key per log entry (they have no id): new lines push old ones out
// without the rest being drawn again.
const logKeys = new WeakMap();
let nextLogKey = 0;
function logKey(e) {
  if (!logKeys.has(e)) logKeys.set(e, ++nextLogKey);
  return logKeys.get(e);
}

// Lines drawn at once; the rest on request.
const LOG_PAGE = 300;

function LogView() {
  const s = useStore();
  const v = view();
  const [pages, setPages] = useState(1);
  const [q, setQ] = useState("");
  const [level, setLevel] = useState("all");
  // Whose lines: everyone, the selected agent, or the selected agent's
  // whole team (everyone under it).
  const [scope, setScope] = useState("all");
  const scroller = useRef();
  const [stick, setStick] = useState(true);
  const items = useMemo(() => {
    const needle = q.toLowerCase();
    let ids = null;
    if (scope !== "all" && s.selected) {
      ids = new Set([s.selected]);
      if (scope === "team") {
        const stack = [s.selected];
        while (stack.length) {
          for (const c of v.agents.get(stack.pop())?.children || []) {
            if (!ids.has(c)) {
              ids.add(c);
              stack.push(c);
            }
          }
        }
      }
    }
    return v.log.filter((e) =>
      (level === "all" || (level === "problems" ? e.level === "error" || e.level === "warn" : e.level === level)) &&
      (!ids || ids.has(e.agent_id)) &&
      (!needle || `${e.agent_name} ${e.text}`.toLowerCase().includes(needle)));
  }, [v.log, v.logSeq, q, level, scope, s.selected, v.agents]);
  const selected = s.selected ? v.agents.get(s.selected) : null;
  useEffect(() => {
    if (stick && scroller.current) scroller.current.scrollTop = scroller.current.scrollHeight;
  });
  // Drawn again only when they change, not on every update of the page.
  const lines = useMemo(() => items.slice(-LOG_PAGE * pages).map((e) => html`<div key=${logKey(e)} class=${`logline lv-${e.level}`}>
    <span class="lt">${fmtTime(e.ts)}</span>
    <a href="#" class="la" title=${e.agent_name} onClick=${(ev) => { ev.preventDefault(); if (view().agents.has(e.agent_id)) selectAgent(e.agent_id); }}>${e.agent_name || "Session"}</a>
    <span class="lx">${logText(e)}</span></div>`), [items, pages]);
  const older = items.length - lines.length;
  return html`<div class="logview">
    <div class="filters">
      <input id="log-search" type="search" placeholder="Search the log (/)" value=${q} onInput=${(e) => setQ(e.target.value)} />
      <div class="seg">${[["all", "All"], ["problems", "Problems"], ["user", "You"], ["success", "Milestones"]].map(([id, label]) => html`<button class=${level === id ? "on" : ""} onClick=${() => setLevel(id)}>${label}</button>`)}</div>
      ${selected && html`<div class="seg">${[["all", "Everyone"], ["agent", selected.name], ...(selected.children?.length ? [["team", `${selected.name}'s team`]] : [])]
        .map(([id, label]) => html`<button class=${scope === id ? "on" : ""} onClick=${() => setScope(id)}>${label}</button>`)}</div>`}
    </div>
    <div class="log" ref=${scroller} onScroll=${(e) => { const el = e.target; setStick(el.scrollHeight - el.scrollTop - el.clientHeight < 40); }}>
      ${items.length === 0 && html`<${Empty} title="Nothing here yet" />`}
      ${older > 0 && html`<button class="link small" onClick=${() => { setStick(false); setPages(pages + 1); }}>Show earlier lines (${older})</button>`}
      ${lines}
    </div>
    ${!stick && html`<button class="jump" onClick=${() => setStick(true)}>Jump to latest ↓</button>`}
  </div>`;
}

// -- files ---------------------------------------------------------------------------------

// Call `load(stopped)` now and then every `ms` while `active`: the next call
// waits for the last to finish (a slow server isn't asked again meanwhile),
// and nothing is fetched while the tab is hidden (a phone in a pocket).
function usePoll(load, ms, active, deps) {
  useEffect(() => {
    let stop = false;
    let timer = null;
    const stopped = () => stop;
    const tick = async () => {
      timer = null;
      if (stop) return;
      if (!document.hidden) {
        try {
          await load(stopped);
        } catch {
          // load reports its own errors
        }
      }
      if (!stop && active) timer = setTimeout(tick, ms);
    };
    const onVisible = () => {
      if (!document.hidden && timer) {
        clearTimeout(timer);
        tick();
      }
    };
    tick();
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      stop = true;
      if (timer) clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, deps);
}

// A picture in the workspace (an agent's screenshot), fitted to the pane; a
// click shows it at its actual size. The server sends it only if its bytes
// are a PNG, JPEG, GIF or WebP (never SVG: it can hold script). `src` changes
// when the file is written again (?v=mtime), and the picture reloads.
function FileImage({ src, kind, size }) {
  const [full, setFull] = useState(false);
  const [dims, setDims] = useState(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [src]);
  if (failed) return html`<${Empty} title="Can't show this picture">${fmtBytes(size)}: download it to open.</${Empty}>`;
  return html`<div class="file-image-wrap">
    <p class="small muted">${kind.toUpperCase()}${dims ? ` · ${dims[0]} × ${dims[1]}` : ""} · ${fmtBytes(size)} · click for ${full ? "fit to pane" : "actual size"}</p>
    <button class=${`file-image ${full ? "full" : ""}`} onClick=${() => setFull(!full)}
      aria-label=${full ? "Fit the picture to the pane" : "Show the picture at its actual size"}>
      <img src=${src} alt="Picture preview"
        onLoad=${(e) => setDims([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])}
        onError=${() => setFailed(true)} />
    </button>
  </div>`;
}

// Files by folder: [[folder, files], ...], those at the top first.
function byFolder(files) {
  const folders = new Map();
  for (const f of files) {
    const cut = f.path.lastIndexOf("/") + 1;
    const dir = f.path.slice(0, cut);
    if (!folders.has(dir)) folders.set(dir, []);
    folders.get(dir).push(f);
  }
  return [...folders].sort(([a], [b]) => (a === "" ? -1 : b === "" ? 1 : a < b ? -1 : 1));
}

// With more files than this, folders start closed.
const FILES_OPEN = 80;

function FileList({ files, sel, onPick }) {
  const [find, setFind] = useState("");
  const [flipped, setFlipped] = useState(() => new Set()); // folders you opened or closed
  const needle = find.trim().toLowerCase();
  const found = useMemo(() => byFolder(needle
    ? files.filter((f) => f.path.toLowerCase().includes(needle) || f.writes?.some((w) => w.agent_name.toLowerCase().includes(needle)))
    : files), [files, needle]);
  const shown = found.reduce((n, [, list]) => n + list.length, 0);
  const openAll = shown <= FILES_OPEN;
  const flip = (dir) => {
    const next = new Set(flipped);
    if (!next.delete(dir)) next.add(dir);
    setFlipped(next);
  };
  return html`${files.length > 12 && html`<div class="find"><${Icon} name="search" />
      <input type="search" placeholder=${`Find in ${files.length} files`} aria-label="Find a file by path or writer" value=${find} onInput=${(e) => setFind(e.target.value)} />
      ${needle && html`<span class="find-n">${shown}</span>`}</div>`}
    ${found.map(([dir, list]) => {
      const open = !dir || flipped.has(dir) !== openAll;
      return html`<div key=${dir} class="folder">
        ${dir && html`<button class="folder-name mono" aria-expanded=${open} onClick=${() => flip(dir)}><span class=${`twist ${open ? "open" : ""}`}>›</span>${dir}<span class="muted">${list.length}</span></button>`}
        ${open && list.map((f) => {
          const last = f.writes?.[f.writes.length - 1];
          return html`<button key=${f.path} class=${`file ${sel === f.path ? "on" : ""}`} title=${f.path} onClick=${() => onPick(f.path)}>
            <span class="fpath mono">${f.path.slice(dir.length)}</span>
            <span class="fmeta small muted">${fmtBytes(f.size)}${last ? html` · <span class="writer">${last.agent_name}</span>` : f.symlink ? " · symlink" : f.hardlink ? " · hardlink (not shown or downloaded)" : ""}</span>
          </button>`;
        })}
      </div>`;
    })}
    ${needle && !shown && html`<p class="small muted pane">No file matches.</p>`}`;
}

function FilesView() {
  const s = useStore();
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);
  const [sel, setSel] = useState(null);
  const [preview, setPreview] = useState(null);
  const q = sessionQuery();
  // The listing this tab has: the server says "unchanged" instead of
  // sending (and this drawing) thousands of rows again.
  const version = useRef(null);
  usePoll(async (stopped) => {
    try {
      const since = version.current ? `&since=${enc(version.current)}` : "";
      const d = await api(`/api/workspace?${q}${since}`);
      if (stopped()) return;
      setErr(null);
      if (d.unchanged) return;
      version.current = d.version || null;
      setData(d);
    } catch (e) {
      if (!stopped()) setErr(e.message);
    }
  }, 4000, sessionRunning(), [q, sessionRunning()]);
  const selected = useRef(sel);
  selected.current = sel;
  useEffect(() => {
    if (!sel) return setPreview(null);
    if (data?.files?.find((f) => f.path === sel)?.bad_name) {
      // Its name isn't UTF-8 (shown with U+FFFD): it can't be asked for by
      // that name -- said so, instead of "not found" (or another file).
      return setPreview({ error: "This file's name isn't valid UTF-8, so it can't be opened here. Export the project to get it." });
    }
    // Refreshing the same file (it was written): keep showing it meanwhile.
    setPreview((p) => (p && p.path === sel ? p : { loading: true }));
    api(`/api/workspace/file?path=${enc(sel)}&${q}`).then(
      (d) => selected.current === sel && setPreview(d),
      (e) => selected.current === sel && setPreview({ error: e.message }),
    );
  }, [sel, q, data?.files?.find((f) => f.path === sel)?.mtime]);
  if (err) return html`<${Empty} title="No workspace">${err}</${Empty}>`;
  if (!data) return html`<p class="muted pane">Loading…</p>`;
  const file = data.files.find((f) => f.path === sel);
  const hasRelease = Boolean(data.release);
  return html`<div class=${`files ${sel ? "has-sel" : ""}`}>
    <div class="filelist">
      <div class="row between files-head"><span class="small muted mono" title=${data.root}>${clip(data.root, 60)}</span>
        <${DownloadLink} href=${`/api/export?scope=${hasRelease ? "release" : "all"}&${q}`}
          title=${hasRelease ? "A zip of the release/ folder: what the CEO delivered" : "A zip of the whole project"}><${Icon} name="download" />${hasRelease ? "Download release" : "Download all"}</${DownloadLink}></div>
      ${data.files.length === 0 && html`<${Empty} title="No files yet">Workers write deliverables here with write_workspace.</${Empty}>`}
      <${FileList} files=${data.files} sel=${sel} onPick=${setSel} />
      ${data.truncated && html`<p class="small muted">Showing the first ${data.files.length} files.</p>`}
      ${data.skipped_dirs?.length > 0 && html`<p class="small muted">Not listed (dependencies, caches): ${data.skipped_dirs.join(", ")}</p>`}
    </div>
    <div class="preview">
      ${!sel && html`<${Empty} title="Pick a file">Every file shows which agent wrote it. Files written by running code (exec_workspace) have no writer recorded.</${Empty}>`}
      ${sel && html`<div class="row between preview-head"><button class="icon-btn only-sm" aria-label="Back" onClick=${() => setSel(null)}><${Icon} name="back" /></button>
        <span class="mono small">${sel}</span>
        ${!file?.bad_name && html`<${DownloadLink} href=${`/api/workspace/download?path=${enc(sel)}&${q}`}><${Icon} name="download" />Download</${DownloadLink}>`}</div>`}
      ${file?.writes?.length > 0 && html`<div class="writes small">${file.writes.map((w) => html`<span class="write"><a href="#" onClick=${(e) => { e.preventDefault(); selectAgent(w.agent_id); }}>${w.agent_name}</a> ${w.tool}${w.mode ? ` (${w.mode})` : ""} · ${fmtTime(w.ts)}</span>`)}</div>`}
      ${preview?.loading && html`<p class="muted">Loading…</p>`}
      ${preview?.error && html`<p class="error">${preview.error}</p>`}
      ${preview && !preview.loading && !preview.error && (preview.image
        ? html`<${FileImage} key=${sel} kind=${preview.image} size=${preview.size}
            src=${`/api/workspace/image?path=${enc(sel)}&${q}&v=${file?.mtime ?? ""}`} />`
        : preview.binary
        ? html`<${Empty} title="Binary file">${fmtBytes(preview.size)}: download it to open.</${Empty}>`
        : html`<pre class="code">${preview.text}</pre>${preview.truncated && html`<p class="small muted">Preview truncated; download for the full file.</p>`}`)}
    </div>
  </div>`;
}

// -- story / stats / report -------------------------------------------------------------------

// Where each session's story was scrolled to, so switching tabs and back
// doesn't drop you at the top: {top, atBottom} by session id.
const storyScroll = new Map();

function StoryView() {
  const s = useStore();
  const v = view();
  const story = v.session?.story || [];
  const current = v.session?.narrator_voices || [];
  const sid = v.session?.session_id || "";
  const scroller = useRef();
  // At the bottom (the first time, or where you left it): follow new entries.
  const [stick, setStick] = useState(storyScroll.get(sid)?.atBottom ?? true);
  useLayoutEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const saved = storyScroll.get(sid);
    el.scrollTop = saved && !saved.atBottom ? saved.top : el.scrollHeight;
    setStick(saved ? saved.atBottom : true);
  }, [sid]);
  useEffect(() => {
    if (stick && scroller.current) scroller.current.scrollTop = scroller.current.scrollHeight;
  });
  const on = !!v.session?.narrator_on;
  const live = sessionRunning();
  const voices = s.server?.narrator_voices || [];
  const nameOf = (id) => voices.find((x) => x.id === id)?.name || id || "Narrator";
  const onScroll = (e) => {
    const el = e.target;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
    setStick(atBottom);
    storyScroll.set(sid, { top: el.scrollTop, atBottom });
  };
  return html`<div class="storyview">
    <div class="story" ref=${scroller} onScroll=${onScroll}>
      ${!v.replay && html`<${VoicePicker} current=${current} live=${live} on=${on} />`}
      ${!story.length
        ? html`<${Empty} title=${!live ? "No story" : on ? "The narrator is warming up…" : "The narrator is off"}>${
          !live ? "A narrator can comment on a session while it runs."
            : on ? "Commentary on the run appears here every half minute or so."
            : "Switched on, it comments on the run every half minute or so (each time is one more call to the model)."}</${Empty}>`
        : story.map((e) => html`<${StoryEntry} entry=${e} nameOf=${nameOf} />`)}
    </div>
    ${!stick && story.length > 0 && html`<button class="jump" onClick=${() => { setStick(true); storyScroll.set(sid, { top: 0, atBottom: true }); }}>Latest ↓</button>`}
  </div>`;
}

// One narration: a single voice's paragraph, or a duo's turn -- under the
// speaker's name, in the color of its role (narrator, co-host) throughout.
function StoryEntry({ entry, nameOf }) {
  const lines = entry.lines?.length ? entry.lines : [{ voice: null, text: entry.text }];
  const cast = entry.voices?.length ? entry.voices : [...new Set(lines.map((l) => l.voice))];
  if (cast.length < 2) {
    const who = lines[0].voice ? ` · ${nameOf(lines[0].voice)}` : "";
    return html`<p class="story-p"><span class="muted small">${fmtTime(entry.ts)}${who}</span> ${lines.map((l) => l.text).join("\n")}</p>`;
  }
  return html`<div class="story-duo">
    ${lines.map((l, i) => html`<p class="story-line">${i === 0 && html`<span class="muted small">${fmtTime(entry.ts)}</span> `}<span class=${`speaker speaker-${cast.indexOf(l.voice) === 1 ? "b" : "a"}`}>${nameOf(l.voice)}</span> ${l.text}</p>`)}
  </div>`;
}

// Who narrates the running session: a voice, plus a co-host for a duo.
function VoicePicker({ current, live, on }) {
  const voices = useStore().server?.narrator_voices || [];
  const [a, b] = [current[0] || "", current[1] || ""];
  const choose = async (first, second) => {
    const next = [first, second].filter(Boolean);
    if (next.length === 2 && next[0] === next[1]) next.pop();
    if (!next.length) return;
    try {
      await socket.request({ t: "narrator_voices", voices: next });
    } catch (e) {
      toast(e.message, "error");
    }
  };
  const toggle = async (e) => {
    const want = e.target.checked;
    try {
      await socket.request({ t: "narrator_on", on: want });
    } catch (err) {
      e.target.checked = on; // (nothing changed: neither does the box)
      toast(err.message, "error");
    }
  };
  const options = (selected) => [
    ...voices.map((x) => html`<option value=${x.id} selected=${x.id === selected} title=${x.blurb}>${x.name}</option>`),
    html`<option value="surprise">Surprise me</option>`,
  ];
  const blurb = (id) => voices.find((x) => x.id === id)?.blurb || "";
  return html`<div class="story-bar">
    <label class="switch small"><input type="checkbox" role="switch" checked=${live && on} disabled=${!live} onChange=${toggle} />Narrator</label>
    <label class="row gap small">Voice
      <select disabled=${!live} onChange=${(e) => choose(e.target.value, b)}>${options(a)}</select></label>
    <label class="row gap small">Co-host
      <select disabled=${!live} onChange=${(e) => choose(a, e.target.value)}>
        <option value="" selected=${!b}>None</option>${options(b)}</select></label>
    <span class="muted small">${!live ? "The narrator can be changed while a session runs." : on ? [blurb(a), blurb(b)].filter(Boolean).join(" · ") : "Off for this session: no calls to the model."}</span>
  </div>`;
}

// Agents in the table at first: over a thousand rows take seconds to draw.
const ROWS = 100;
const NUMBERS = new Set(["llm_calls", "model_seconds", "queued_seconds", "tokens", "tools", "follow_ups_raised"]);

function StatsView() {
  const s = useStore();
  const [stats, setStats] = useState(null);
  const [err, setErr] = useState(null);
  const [sort, setSort] = useState(["tokens", -1]);
  const [all, setAll] = useState(false); // every agent's row, not just the first
  const sid = s.replay?.sid || s.session?.session_id;
  usePoll(async (stopped) => {
    if (!sid) return;
    try {
      const d = await api(`/api/stats?session=${enc(sid)}`);
      if (!stopped()) { setStats(d); setErr(null); }
    } catch (e) {
      if (!stopped()) setErr(e.message);
    }
  }, 8000, sessionRunning(), [sid, sessionRunning()]);
  if (!sid) return html`<${Empty} title="No session" />`;
  if (err) return html`<p class="error pane">${err}</p>`;
  if (!stats) return html`<p class="muted pane">Loading…</p>`;
  const rows = Object.entries(stats.agents).map(([id, a]) => ({ id, ...a, tokens: a.prompt_tokens + a.completion_tokens,
    tools: Object.values(a.tool_calls).reduce((x, y) => x + y, 0) }));
  const [key, dir] = sort;
  rows.sort((a, b) => (a[key] > b[key] ? 1 : a[key] < b[key] ? -1 : 0) * dir);
  const toolTotals = {};
  for (const r of rows) for (const [t, n] of Object.entries(r.tool_calls)) toolTotals[t] = (toolTotals[t] || 0) + n;
  const tools = Object.entries(toolTotals).sort((a, b) => b[1] - a[1]);
  const maxTool = tools[0]?.[1] || 1;
  const th = (k, label) => html`<th class=${`${key === k ? "sorted" : ""} ${NUMBERS.has(k) ? "num" : ""}`} aria-sort=${key === k ? (dir < 0 ? "descending" : "ascending") : undefined} onClick=${() => setSort([k, key === k ? -dir : -1])}>${label}${key === k ? (dir < 0 ? " ↓" : " ↑") : ""}</th>`;
  // Agents work and wait side by side, so their times add up to more than the
  // session's own: said per call and as how many at once, the sum only small.
  const seconds = Math.max(1, stats.duration_seconds || 0);
  const calls = Math.max(1, stats.llm_calls_total);
  const model = stats.model_seconds_total || 0;
  const queued = stats.queued_seconds_total || 0;
  const atOnce = (total) => (total / seconds >= 10 ? Math.round(total / seconds) : (total / seconds).toFixed(1));
  const cards = [
    ["Time working", stats.duration_seconds != null ? fmtDuration(stats.duration_seconds) : "–", "not counting waits for you"],
    ["Model calls", fmtCount(stats.llm_calls_total), `${fmtShort(model / calls)} each on average`],
    ["Replies at once", atOnce(model), `on average; ${fmtDuration(model)} added up`],
    ["Wait for a slot", fmtShort(queued / calls), "a call, on average"],
    ["Agents in line", atOnce(queued), `on average; ${fmtDuration(queued)} added up`],
    ["Tokens in", fmtCount(stats.prompt_tokens_total),
      stats.cached_tokens_total ? `${Math.round((100 * stats.cached_tokens_total) / Math.max(1, stats.prompt_tokens_total))}% from the server's cache` : null],
    ["Tokens out", fmtCount(stats.completion_tokens_total)],
    ["Tool calls", fmtCount(stats.tool_call_total)],
    ["Hired", stats.hires, `${stats.fires} fired`],
    ["Reviews passed", stats.reviews_accepted, `${stats.reviews_rejected} sent back`],
    ["Blockers", stats.blockers_total, `${stats.blockers_escalated_to_user} reached you`],
    ["Questions to you", stats.questions_asked],
    ["Follow-ups raised", stats.follow_ups_total],
  ];
  if (stats.estimated_cost) cards.push(["Est. cost", `$${stats.estimated_cost.toFixed(2)}`]);
  const narrator = [];
  if (stats.narrator_calls) {
    // Story Mode's own calls (in the totals too): long cached conversations
    // growing a turn at a time -- the server deep into context.
    const cachedPct = Math.round((100 * stats.narrator_cached_tokens) / Math.max(1, stats.narrator_prompt_tokens));
    narrator.push(
      `${fmtCount(stats.narrator_calls)} calls, ${cachedPct}% cached`,
      `deepest prompt ${fmtCount(stats.narrator_deepest_prompt)} tokens`,
      `${Math.round(stats.narrator_completion_tokens / Math.max(0.1, stats.narrator_model_seconds))} tokens a second`,
      `${stats.narrator_condenses} condensed`,
    );
  }
  return html`<div class="stats">
    <div class="cards">${cards.map(([k, v, more]) => html`<div class="card"><div class="card-k">${k}</div><div class="card-v">${v}</div>${more && html`<div class="card-more">${more}</div>`}</div>`)}</div>
    ${narrator.length > 0 && html`<p class="small muted">The narrator: ${narrator.join(" · ")}.</p>`}
    <div class="stats-grid">
      <div class="tablewrap"><table class="table">
        <thead><tr>${th("name", "Agent")}${th("role_type", "Role")}${th("status", "Status")}${th("llm_calls", "Calls")}${th("model_seconds", "Model")}${th("queued_seconds", "Queued")}${th("tokens", "Tokens")}${th("tools", "Tools")}${th("follow_ups_raised", "Follow-ups")}</tr></thead>
        <tbody>${rows.slice(0, all ? undefined : ROWS).map((r) => html`<tr key=${r.id} onClick=${() => view().agents.has(r.id) && selectAgent(r.id)}>
          <td>${r.name}</td><td><${RoleBadge} role=${r.role_type} /></td><td><${StatusChip} status=${r.status} /></td>
          <td class="num">${r.llm_calls}</td><td class="num">${fmtDuration(r.model_seconds || 0)}</td><td class="num">${fmtDuration(r.queued_seconds || 0)}</td><td class="num" title=${`${r.prompt_tokens} in / ${r.completion_tokens} out`}>${fmtCount(r.tokens)}</td><td class="num">${r.tools}</td><td class="num">${r.follow_ups_raised}</td></tr>`)}</tbody>
      </table>
      ${rows.length > ROWS && html`<button class="link small table-more" onClick=${() => setAll(!all)}>${all ? `Show the first ${ROWS}` : `Show all ${rows.length} agents`}</button>`}</div>
      <div class="toolbars"><h3>Tools used</h3>${tools.map(([t, n]) => html`<div class="bar"><span class="mono small">${t}</span><span class="bar-track"><span class="bar-fill" style=${`width:${(100 * n) / maxTool}%`}></span></span><span class="small">${n}</span></div>`)}</div>
    </div>
  </div>`;
}

function ReportView() {
  const s = useStore();
  const v = view();
  const report = v.session?.report;
  const htmlBody = report?.report_html || s.replay?.finalReportHtml;
  if (!htmlBody) return html`<${Empty} title="No report yet">The CEO's final report appears here when a turn finishes.</${Empty}>`;
  return html`<div class="report">
    ${report?.release && html`<p class="small"><${DownloadLink} href=${`/api/export?scope=release&${sessionQuery()}`}><${Icon} name="download" />Download release</${DownloadLink}></p>`}
    ${report?.artifacts && Object.keys(report.artifacts).length > 0 && html`<details class="artifacts small muted"><summary>Saved copies</summary>
      ${[...Object.values(report.artifacts), report.readme].filter(Boolean).map((p) => html`<div class="mono">${p}</div>`)}</details>`}
    <article class="markdown" dangerouslySetInnerHTML=${{ __html: htmlBody }}></article>
  </div>`;
}

// -- sessions -------------------------------------------------------------------------------------

function SessionsView() {
  const s = useStore();
  const [task, setTask] = useState("");
  const [project, setProject] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    loadSessions();
  }, []);
  const serve = s.server?.mode === "serve";
  const running = runningSessions();
  const full = running.length >= (s.server?.max_sessions || 1);
  const finished = running.filter((r) => r.phase === "awaiting_followup").length;
  const open = (sid) => {
    watchSession(sid);
    setView("chat");
  };
  const start = async () => {
    setBusy(true);
    try {
      await socket.request({ t: "start_session", task: task.trim(), project: project.trim() || null });
      setTask("");
      setProject("");
      closeReplay();
      setView("chat");
    } catch (e) {
      toast(e.message, "error");
    } finally {
      setBusy(false);
    }
  };
  const stop = async (sid) => {
    const live = holdOf(sid);
    const body = live?.hold === "paused"
      ? "Every agent is holding at a turn boundary: nothing in progress is lost. Resume it later."
      : live?.hold === "jobs"
      ? `The agents are paused, but ${jobsText(live)} ${live.jobs === 1 ? "is" : "are"} still running: stopping now cuts ${live.jobs === 1 ? "it" : "them"} off. Once it says "Paused", nothing is lost. The rest is saved; resume it later.`
      : "Work in progress is cut off (replies being written, code running) and the rest saved; resume it later. Pause first to let every agent finish its turn.";
    if (!(await confirmDialog({ title: "Stop this session?", body, confirm: "Stop", danger: true }))) return;
    try {
      await socket.request({ t: "stop_session", session_id: sid }, 120_000);
    } catch (e) {
      toast(e.message, "error");
    }
  };
  return html`<div class="sessions">
    ${serve
      ? html`<section class="newtask">
        <h2>New task</h2>
        ${running.length > 0 && html`<p class="muted small">${running.length === 1 ? "One session is" : `${running.length} sessions are`} running; they share the model's slots.
          ${full ? ` That's the limit (${s.server?.max_sessions}): stop one to start or resume another. It's saved, and can be resumed too. ` : ""}
          ${full && html`<button class="link small" onClick=${() => setView("settings")}>Change the limit</button>`}
          ${full && finished > 0 ? ` ${finished === 1 ? "One is" : `${finished} are`} done, and only waiting for you.` : ""}</p>`}
        ${full
          ? null
          : html`<textarea rows="3" placeholder="What should the team do?" value=${task} onInput=${(e) => setTask(e.target.value)}
              onKeyDown=${(e) => e.key === "Enter" && (e.ctrlKey || e.metaKey) && task.trim() && start()}></textarea>
            <div class="row gap wrap"><input placeholder="Project folder name (optional)" value=${project} onInput=${(e) => setProject(e.target.value)} />
            <button class="btn primary" disabled=${busy || !task.trim()} onClick=${start}>Start</button></div>`}
      </section>`
      : html`<p class="callout info small">This page belongs to a single run (<code>taskgenie "task"</code>). Run <code>taskgenie --serve</code> to start and resume sessions from the browser. Past sessions can still be replayed here.</p>`}
    <h2>Sessions</h2>
    ${!s.sessions && html`<p class="muted">Loading…</p>`}
    ${s.sessions?.length === 0 && html`<${Empty} title="No sessions yet" />`}
    <div class="session-list">
      ${s.sessions?.map((r) => {
        // Paused (or pausing), or waiting for you: as the server last said.
        const live = r.active ? holdOf(r.session_id) : null;
        const held = live?.hold ? live : null;
        // (The list is what's on disk: the name the CEO just gave isn't yet.)
        const name = live?.name || r.name;
        return html`<div class=${`session ${r.active ? "active" : ""}`}>
        <div class="session-main">
          <${SessionName} sid=${r.session_id} name=${name} task=${r.task} />
          ${r.task !== name && html`<div class="session-prompt small" title=${r.task}>${clip(r.task, 300)}</div>`}
          <div class="small muted">${fmtDateTime(r.started_at)} · ${r.agent_count || 0} agent${r.agent_count === 1 ? "" : "s"} · ${fmtCount(r.total_tokens)} tokens · <span class="mono">${r.session_id}</span></div>
        </div>
        <div class="session-side">
          ${!r.active
            ? html`<${PhaseChip} phase=${r.status} />`
            : held
              ? html`<span class="chip warn" title=${holdText(held)}>${HOLD_CHIPS[held.hold]?.(held)}</span>`
              : live?.needs_you
                ? html`<${PhaseChip} phase=${live.phase} />`
                : html`<span class="chip tone-working">Live</span>`}
          <div class="row gap">
            ${r.active
              ? html`<button class="btn small primary" onClick=${() => open(r.session_id)}>Open</button>
                <button class="btn small" title=${held ? "Every agent goes on" : "Replies being written and code running are finished; agents waiting for the model hold at once. A safe stop"}
                  onClick=${() => setHold(r.session_id, !held)}><${Icon} name=${held ? "play" : "pause"} />${held ? "Resume" : "Pause"}</button>
                ${serve && html`<button class="btn small danger-ghost" onClick=${() => stop(r.session_id)}>Stop</button>`}`
              : html`<button class="btn small" onClick=${() => openReplay(r.session_id)}>Replay</button>`}
            ${serve && !r.active && html`<button class="btn small" onClick=${() => resumeSession(r.session_id)}>Resume</button>`}
          </div>
        </div>
      </div>`;
      })}
    </div>
  </div>`;
}

// -- replay bar -------------------------------------------------------------------------------------

function ReplayBar() {
  const s = useStore();
  const r = s.replay;
  const [pos, setPos] = useState(r?.until || 0);
  const timer = useRef(null);
  // Each Play starts a new playback; a step of an older one (pause, then
  // play again quickly) sees it's stale and stops.
  const playGen = useRef(0);
  useEffect(() => setPos(r?.until || 0), [r?.until]);
  // Closing the replay (or switching to another) cancels a pending scrub
  // step and any playback: they'd open it again.
  useEffect(() => () => {
    clearTimeout(timer.current);
    playGen.current += 1;
  }, [r?.sid]);
  if (!r) return null;
  const go = (n) => {
    setPos(n);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => openReplay(r.sid, n), 120);
  };
  const play = () => {
    const gen = (playGen.current += 1);
    if (r.playing) return update((x) => (x.replay.playing = false));
    update((x) => (x.replay.playing = true));
    const step = Math.max(1, Math.round(r.total / 120));
    const stop = () => gen === playGen.current && update((x) => x.replay && (x.replay.playing = false));
    const tick = async () => {
      if (gen !== playGen.current || !store.replay?.playing) return;
      const next = Math.min(store.replay.total, store.replay.until + step);
      // A failed step stops playback (one error, not one every 350 ms).
      if (!(await openReplay(store.replay.sid, next))) return stop();
      if (gen !== playGen.current) return;
      if (next >= store.replay.total) return stop();
      setTimeout(tick, 350);
    };
    if (r.until >= r.total) openReplay(r.sid, 0).then((ok) => (ok ? setTimeout(tick, 350) : stop()));
    else tick();
  };
  const mark = r.marks?.reduce((best, m) => (m.i <= pos ? m : best), r.marks[0]);
  const live = isRunning(r.sid);
  return html`<div class="replaybar">
    <button class="icon-btn" aria-label=${r.playing ? "Pause replay" : "Play replay"} onClick=${play}><${Icon} name=${r.playing ? "pause" : "play"} /></button>
    <input type="range" min="0" max=${r.total} value=${pos} onInput=${(e) => go(Number(e.target.value))} aria-label="Replay position" />
    <span class="small muted nowrap">${pos}/${r.total}${mark?.ts ? ` · ${fmtTime(mark.ts)}` : ""}</span>
    ${!live && s.server?.mode === "serve" && html`<button class="btn small primary" onClick=${() => resumeSession(r.sid)}>Resume session</button>`}
    <button class="btn small" onClick=${() => { if (live) watchSession(r.sid); else { closeReplay(); setView("sessions"); } }}>${live ? "Back to live" : "Close"}</button>
  </div>`;
}

// -- app -------------------------------------------------------------------------------------------------

function MobileNav() {
  const s = useStore();
  const [more, setMore] = useState(false);
  const items = [["chat", "Chat"], ["org", "Org"], ["log", "Log"], ["files", "Files"]];
  // Everything else (Story, Stats, Report, Sessions) lives under More.
  const rest = VIEWS.filter(([id]) => !items.some(([i]) => i === id));
  const inRest = rest.some(([id]) => id === s.view);
  useEffect(() => {
    if (!more) return undefined;
    const onDoc = (e) => !e.target.closest(".mobilenav") && setMore(false);
    document.addEventListener("click", onDoc);
    return () => document.removeEventListener("click", onDoc);
  }, [more]);
  const go = (id) => {
    setMore(false);
    setView(id);
  };
  return html`<nav class="mobilenav">
    ${more && html`<div class="menu more-menu" role="menu">${rest.map(([id, label]) => html`<button role="menuitem" class=${s.view === id ? "on" : ""} onClick=${() => go(id)}>${label}</button>`)}</div>`}
    ${items.map(([id, label]) => html`<button class=${s.view === id ? "on" : ""} onClick=${() => go(id)}>${label}</button>`)}
    <button class=${inRest ? "on" : ""} aria-haspopup="menu" aria-expanded=${more} onClick=${() => setMore(!more)}>${inRest ? rest.find(([id]) => id === s.view)[1] : "More"} ▴</button>
  </nav>`;
}

function App() {
  const s = useStore();
  const small = useMedia("(max-width: 760px)");

  useEffect(() => {
    applyTheme(s.theme);
    // The canvas can't read CSS variables: recolour it now that the theme
    // attribute is in place (child effects run before this one).
    window.__tgGraph?.restyle();
  }, [s.theme]);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") {
        if (store.dialog) return closeDialog(null);
        if (small) return update((x) => (x.inspectorOpen = false));
        return closeInspector();
      }
      if (isTyping(e) || e.ctrlKey || e.metaKey || e.altKey) return;
      const v = VIEWS.find(([, , k]) => k === e.key);
      if (v) return setView(v[0]);
      if (e.key === "?") return update((x) => (x.dialog = { type: "help" }));
      if (e.key === "f") return toggleFired();
      if (e.key === "w") return toggleWaits();
      if (e.key === "g") return update((x) => (x.follow = !x.follow));
      if (e.key === ".") return window.__tgGraph?.fit();
      if (e.key === "/") {
        e.preventDefault();
        if (store.view === "org") return document.getElementById("org-search")?.focus();
        setView("log");
        setTimeout(() => document.getElementById("log-search")?.focus(), 50);
        return;
      }
      if (e.key === "m") {
        e.preventDefault();
        return document.getElementById("composer")?.focus();
      }
      if (e.key === "j" || e.key === "k") {
        // (On the chart: as it's drawn, and only what a search found.)
        const ids = window.__tgGraph?.order || [...view().agents.keys()];
        if (!ids.length) return;
        const i = ids.indexOf(store.selected);
        const next = ids[(i + (e.key === "j" ? 1 : -1) + ids.length) % ids.length];
        selectAgent(next);
        window.__tgGraph?.focus(next);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [small]);

  // The inspector only takes room when there's an agent to show (follow
  // mode picks one as soon as work starts); otherwise the view gets the
  // full width.
  // Beside the chat, the inspector only opens when you click an agent
  // (Follow alone would keep it open).
  const showInspector = !!view().session && !!s.selected && view().agents.has(s.selected)
    && (s.view !== "chat" || s.inspectorOpen);
  // Stream the inspected agent's details and tokens only while it's on
  // screen (on phones the inspector is a sheet that has to be opened).
  const watchTarget = showInspector && !s.replay && (!small || s.inspectorOpen) ? s.selected : null;
  useEffect(() => setWatched(watchTarget), [watchTarget]);
  const mainView = {
    chat: ChatView, org: OrgView, log: LogView, files: FilesView, story: StoryView, stats: StatsView, report: ReportView, sessions: SessionsView,
    settings: SettingsView,
  }[s.view] || ChatView;
  return html`<div class=${`app ${small ? "small" : ""} ${s.inspectorOpen ? "insp-open" : ""}`}>
    <${Header} />
    <${ConnectionBanner} />
    ${!small && html`<${Tabs} />`}
    <div class=${`body ${showInspector ? "with-inspector" : ""}`}>
      <main class="main">
        <${mainView} />
        ${s.view !== "chat" && html`<${PromptCard} />`}
      </main>
      ${showInspector && (!small || s.inspectorOpen) && html`<${Inspector} />`}
    </div>
    <${ReplayBar} />
    ${small && html`<${MobileNav} />`}
    <${Dialogs} />
    <${Toasts} />
  </div>`;
}

function applyTheme(theme) {
  const root = document.documentElement;
  if (theme === "auto") delete root.dataset.theme;
  else root.dataset.theme = theme;
}

// Before the first render, so the org chart's canvas is built in the right
// colours.
applyTheme(store.theme);
render(html`<${App} />`, document.getElementById("app"));
socket.connect();
