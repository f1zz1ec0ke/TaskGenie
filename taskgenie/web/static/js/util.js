// Small shared helpers: formatting, statuses, safe storage.

export const STATUS = {
  idle: { label: "Idle", color: "var(--st-idle)" },
  working: { label: "Working", color: "var(--st-working)" },
  done: { label: "Done", color: "var(--st-done)" },
  blocked: { label: "Blocked", color: "var(--st-blocked)" },
  asking: { label: "Asking", color: "var(--st-asking)" },
  fired: { label: "Fired", color: "var(--st-fired)" },
  error: { label: "Error", color: "var(--st-error)" },
  exhausted: { label: "Exhausted", color: "var(--st-exhausted)" },
  interrupted: { label: "Interrupted", color: "var(--st-interrupted)" },
};

// Raw hex values for the org chart (a canvas can't read CSS variables).
export const STATUS_HEX = {
  light: {
    idle: "#8b919c", working: "#2f6fec", done: "#1f9d5c", blocked: "#d9861a",
    asking: "#0e9fb5", fired: "#c94a4a", error: "#d93036", exhausted: "#8250df",
    interrupted: "#b85c12",
  },
  dark: {
    idle: "#7d838d", working: "#5b93ff", done: "#3fbf7f", blocked: "#f0a23a",
    asking: "#2cc6dc", fired: "#d86060", error: "#ff5d62", exhausted: "#a98bff",
    interrupted: "#e08034",
  },
};

export const PHASE = {
  idle: { label: "No session", tone: "muted" },
  running: { label: "Running", tone: "working" },
  asking: { label: "Waiting for you", tone: "asking" },
  blocked: { label: "Blocked: needs you", tone: "blocked" },
  awaiting_followup: { label: "Done: your turn", tone: "done" },
  error: { label: "Error: your turn", tone: "error" },
  interrupted: { label: "Interrupted", tone: "interrupted" },
  paused: { label: "Paused", tone: "interrupted" },
  ended: { label: "Ended", tone: "muted" },
  done: { label: "Done", tone: "done" },
  abandoned: { label: "Abandoned", tone: "muted" },
};

export const ROLE_LABEL = { ceo: "CEO", manager: "Manager", worker: "Worker" };

export function statusLabel(s) {
  return (STATUS[s] && STATUS[s].label) || s || "?";
}

export function fmtCount(n) {
  n = Number(n) || 0;
  if (n < 1000) return String(n);
  if (n < 1_000_000) return (n / 1000).toFixed(n < 10_000 ? 1 : 0) + "k";
  return (n / 1_000_000).toFixed(1) + "M";
}

export function fmtDuration(seconds) {
  seconds = Math.max(0, Math.floor(seconds || 0));
  if (seconds < 60) return `${seconds}s`;
  const m = Math.floor(seconds / 60), s = seconds % 60;
  if (m < 60) return `${m}m${String(s).padStart(2, "0")}s`;
  const h = Math.floor(m / 60);
  return `${h}h${String(m % 60).padStart(2, "0")}m`;
}

/** A short time, with the tenths that matter in one: "0.4s", "12s", "2m10s". */
export function fmtShort(seconds) {
  return seconds < 10 ? `${(seconds || 0).toFixed(1)}s` : fmtDuration(seconds);
}

export function fmtTime(ts) {
  if (!ts) return "";
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

/** Hours and minutes (a chat's times). */
export function fmtClock(ts) {
  return ts ? new Date(ts * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) : "";
}

export function fmtDateTime(iso) {
  if (!iso) return "";
  const d = typeof iso === "number" ? new Date(iso * 1000) : new Date(iso);
  if (isNaN(d)) return String(iso);
  return d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function ago(ts, now = Date.now() / 1000) {
  if (!ts) return "";
  const s = Math.max(0, now - ts);
  if (s < 5) return "just now";
  return fmtDuration(s) + " ago";
}

export function fmtBytes(n) {
  n = Number(n) || 0;
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

// encodeURIComponent, but never throwing: it throws on a lone surrogate
// (a file name that isn't UTF-8), and thrown during a render, nothing on the
// page rendered again until a reload.
export function enc(text) {
  const s = String(text ?? "");
  try {
    return encodeURIComponent(s);
  } catch {
    // Only a lone surrogate throws: it becomes U+FFFD, and real pairs
    // (an emoji) stay -- a blanket replace broke those on older browsers.
    let out = "";
    for (let i = 0; i < s.length; i++) {
      const c = s.charCodeAt(i);
      const next = s.charCodeAt(i + 1);
      if (c >= 0xd800 && c <= 0xdbff && next >= 0xdc00 && next <= 0xdfff) {
        out += s[i] + s[i + 1];
        i++;
      } else {
        out += c >= 0xd800 && c <= 0xdfff ? "\ufffd" : s[i];
      }
    }
    return encodeURIComponent(out);
  }
}

export function clip(text, n) {
  text = String(text ?? "");
  return text.length <= n ? text : text.slice(0, n - 1) + "…";
}

export function storageGet(key, fallback) {
  try {
    const raw = window.localStorage.getItem(key);
    return raw === null ? fallback : JSON.parse(raw);
  } catch {
    return fallback;
  }
}

export function storageSet(key, value) {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* private mode / blocked storage: preferences just won't persist */
  }
}

// Pretty-print a tool-call argument string if it's complete JSON.
export function prettyArgs(text) {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}

export function isTyping(ev) {
  const t = ev.target;
  return t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable);
}
