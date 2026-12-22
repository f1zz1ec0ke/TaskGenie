// The Settings page: what the environment / .env sets, changed and saved here
// (taskgenie/settings.py). Only what you changed is sent.

import { html, useEffect, useState } from "../vendor/preact-htm-3.1.1.module.js";
import { api, socket, store, toast } from "./store.js";

// What's typed and not saved yet, by name (null: back to the environment's).
// Kept while you look at another view.
let draft = {};

const WHEN = {
  restart: "Takes effect when TaskGenie is restarted.",
  session: "For sessions started or resumed from now on.",
};

/** A value as its field shows it. */
function shown(row, value) {
  if (row.kind === "bool") return !!value;
  const text = value === null || value === undefined ? "" : String(value);
  return row.kind === "choice" ? text.toUpperCase() : text;
}

function words(row, value) {
  if (row.kind === "bool") return value ? "on" : "off";
  return String(value ?? "") === "" ? "empty" : `${value}${row.unit ? ` ${row.unit}` : ""}`;
}

export function SettingsView() {
  const [state, setState] = useState(null);
  const [err, setErr] = useState(null);
  const [server, setServer] = useState(null); // {models, error}: what the model server says
  const [edits, setEdits] = useState(draft);
  const [busy, setBusy] = useState(false);
  const [refused, setRefused] = useState(""); // why the last save wasn't taken
  const change = (next) => {
    setRefused("");
    draft = next;
    setEdits(next);
  };
  const askServer = () => {
    setServer(null);
    api("/api/models").then(setServer, (e) => setServer({ models: [], error: e.message }));
  };
  useEffect(() => {
    api("/api/settings").then(setState, (e) => setErr(e.message));
    askServer();
  }, []);
  if (err) return html`<p class="error pane">${err}</p>`;
  if (!state) return html`<p class="muted pane">Loading…</p>`;

  const rows = new Map(state.settings.map((r) => [r.env, r]));
  // Typing a value back to what it was is no change.
  const edit = (row, value) => {
    const next = { ...edits, [row.env]: value };
    const same = value === null ? !row.saved : row.kind === "secret" ? value === "" : shown(row, value) === shown(row, row.value);
    if (same) delete next[row.env];
    change(next);
  };
  const names = Object.keys(edits).filter((name) => rows.has(name));
  const save = async (e) => {
    e?.preventDefault();
    if (!names.length || busy) return;
    setBusy(true);
    try {
      const changes = Object.fromEntries(names.map((name) => [name, edits[name]]));
      const { settings } = await socket.request({ t: "save_settings", changes }, 30_000);
      setState(settings);
      change({});
      const later = settings.settings.filter((r) => r.env in changes && r.waiting).map((r) => r.label);
      toast(later.length ? `Saved. After a restart: ${later.join(", ")}.` : "Saved.");
      if (names.some((n) => n === "TASKGENIE_BASE_URL" || n === "TASKGENIE_API_KEY")) askServer();
    } catch (error) {
      setRefused(error.message);
    } finally {
      setBusy(false);
    }
  };

  return html`<form class="settings" onSubmit=${save} autocomplete="off">
    <div class="settings-page">
      <h2>Settings</h2>
      <p class="muted small">Saved with TaskGenie's data, and used in place of what the environment or <code>.env</code> says. They hold for running
        sessions too, unless it says otherwise.</p>
      ${state.problem && html`<div class="callout warn">${state.problem} Until then, TaskGenie runs with the environment's.</div>`}
      <datalist id="model-names">${(server?.models || []).map((m) => html`<option value=${m} />`)}</datalist>
      ${state.groups.map((group) => html`<section class="settings-group" key=${group}>
        <h3>${group}</h3>
        ${state.settings.filter((r) => r.group === group).map((row) => html`<${Row} key=${row.env} row=${row} edit=${edits[row.env]}
          changed=${row.env in edits} set=${(value) => edit(row, value)} server=${server} rows=${rows} edits=${edits} />`)}
      </section>`)}
      <${Elsewhere} list=${state.elsewhere} />
    </div>
    ${names.length > 0 && html`<div class="settings-bar" role="status">
      ${refused ? html`<span class="error">${refused}</span>`
        : html`<span>${names.length === 1 ? "1 change" : `${names.length} changes`}, not saved</span>`}
      <button type="button" class="btn" disabled=${busy} onClick=${() => change({})}>Discard</button>
      <button type="submit" class="btn primary" disabled=${busy}>${busy ? "Saving…" : "Save"}</button>
    </div>`}
  </form>`;
}

function Row({ row, edit, changed, set, server, rows, edits }) {
  const id = `set-${row.env}`;
  const back = changed && edit === null;
  const value = back ? row.environment : changed ? edit : row.value;
  return html`<div class=${`setting ${changed ? "changed" : ""}`}>
    <div class="setting-what">
      <label for=${id}>${row.label}</label>
      ${row.help && html`<div class="muted small">${row.help}</div>`}
      <div class="setting-env mono muted">${row.env}</div>
    </div>
    <div class="setting-value">
      <${Field} id=${id} row=${row} value=${value} set=${set} back=${back} />
      ${row.kind === "secret" && html`<${KeyNote} row=${row} back=${back} set=${set} moved=${"TASKGENIE_BASE_URL" in edits && !changed} />`}
      ${row.env === "TASKGENIE_BASE_URL" && !changed && html`<${ServerNote} server=${server} />`}
      ${row.kind !== "secret" && row.saved && !back && html`<div class="small muted">Set here. ${row.from_environment ? "The environment says" : "The default is"} ${words(row, row.environment)}.
        ${" "}<button type="button" class="link small" onClick=${() => set(null)}>Use that</button></div>`}
      ${row.applies !== "now" && html`<div class=${`small ${row.waiting ? "setting-waits" : "muted"}`}>${row.waiting
        ? "Saved: it takes effect when TaskGenie is restarted." : WHEN[row.applies]}</div>`}
    </div>
  </div>`;
}

function Field({ id, row, value, set, back }) {
  if (row.kind === "bool") {
    return html`<label class="switch"><input id=${id} type="checkbox" role="switch" checked=${!!value} onChange=${(e) => set(e.target.checked)} />${value ? "On" : "Off"}</label>`;
  }
  if (row.kind === "choice") {
    return html`<select id=${id} onChange=${(e) => set(e.target.value)}>
      ${row.choices.map((c) => html`<option value=${c} selected=${c === shown(row, value)}>${c}</option>`)}</select>`;
  }
  if (row.kind === "voices") return html`<${Voices} id=${id} value=${String(value || "")} set=${set} />`;
  if (row.kind === "secret") {
    return html`<input id=${id} type="password" autocomplete="new-password" value=${back ? "" : value || ""}
      placeholder=${back ? "" : row.in_use ? "•••••••• (set)" : "none"} onInput=${(e) => set(e.target.value)} />`;
  }
  if (row.kind === "int" || row.kind === "float") {
    return html`<span class="row gap"><input id=${id} type="number" required value=${shown(row, value)} min=${row.least} max=${row.most}
      step=${row.kind === "int" ? 1 : "any"} onInput=${(e) => set(e.target.value)} />${row.unit && html`<span class="muted small">${row.unit}</span>`}</span>`;
  }
  return html`<input id=${id} type="text" spellcheck=${false} autocapitalize="off" list=${row.env.endsWith("_MODEL") ? "model-names" : undefined}
    value=${shown(row, value)} onInput=${(e) => set(e.target.value)} />`;
}

function KeyNote({ row, back, set, moved }) {
  if (back) return html`<div class="small muted">The saved key will be deleted.</div>`;
  if (moved && row.in_use) return html`<div class="small setting-waits">The key isn't sent to another server: enter the new one's here, if it needs one.</div>`;
  return html`${row.saved_for && html`<div class="small setting-waits">The saved key is for ${row.saved_for}: it isn't sent to this address.</div>`}
    ${row.saved && html`<div class="small muted">Set here. <button type="button" class="link small" onClick=${() => set(null)}>Delete it</button></div>`}`;
}

function ServerNote({ server }) {
  if (!server) return html`<div class="small muted">Asking the server…</div>`;
  if (server.error) return html`<div class="small error">It doesn't answer: ${server.error}</div>`;
  const n = server.models.length;
  return html`<div class="small muted">It answers, with ${n === 1 ? "1 model" : `${n} models`}.</div>`;
}

function Voices({ id, value, set }) {
  const voices = store.server?.narrator_voices || [];
  const [a, b] = value.split("+").map((v) => v.trim().toLowerCase());
  const options = (picked) => [
    ...voices.map((v) => html`<option value=${v.id} selected=${v.id === picked} title=${v.blurb}>${v.name}</option>`),
    html`<option value="surprise" selected=${picked === "surprise"}>Surprise me</option>`,
  ];
  return html`<span class="row gap wrap">
    <select id=${id} onChange=${(e) => set(b && b !== e.target.value ? `${e.target.value}+${b}` : e.target.value)}>${options(a)}</select>
    <span class="muted small">with</span>
    <select aria-label="Co-host" onChange=${(e) => set(e.target.value && e.target.value !== a ? `${a}+${e.target.value}` : a)}>
      <option value="" selected=${!b}>nobody</option>${options(b)}</select></span>`;
}

function Elsewhere({ list }) {
  const why = [...new Set(list.map((x) => x.why))];
  return html`<details class="settings-group small"><summary>Not here: what only the environment sets</summary>
    ${why.map((w) => html`<p><b>${w[0].toUpperCase() + w.slice(1)}:</b> ${list.filter((x) => x.why === w).map((x, i) => html`${i > 0 && ", "}<code>${x.env}</code>`)}.</p>`)}
  </details>`;
}
