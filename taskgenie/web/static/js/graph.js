// The org chart: teams as nested cards on a canvas (where they go: layout.js).
//
// Drawn by hand rather than with a graph library: with 1,600 agents the whole
// chart is redrawn in a few milliseconds, and what's drawn depends on how
// close you are -- names and what each agent is doing up close, from afar a
// map of who's working, done or stuck under the names of the departments.

import { buildTree, layout } from "./layout.js";
import { STATUS_HEX, clip, statusLabel } from "./util.js";

// The chart catches up with the session at most this often.
const SYNC_MS = 250;
const FONT = "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";
const MAX_ZOOM = 2.5;
const MOVE_MS = 260;
// Need someone: shown first wherever there's room for only one thing.
const STUCK = new Set(["blocked", "error", "asking", "exhausted"]);
// From afar a finished agent is quieter than one at work or in trouble.
const QUIET = { done: 0.62, idle: 0.5, interrupted: 0.75, fired: 0.3 };

function themeName() {
  const t = document.documentElement.dataset.theme;
  if (t) return t;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function palette() {
  const dark = themeName() === "dark";
  return {
    status: STATUS_HEX[dark ? "dark" : "light"],
    fg: dark ? "#e2e6ee" : "#1b2130",
    muted: dark ? "#949cab" : "#5f6878",
    tile: dark ? "#1f2636" : "#ffffff",
    // Cards in cards: each level a shade apart from the one it's in.
    cards: dark ? ["#141923", "#1a202d", "#151a25"] : ["#eef1f7", "#f8f9fc", "#eef1f7"],
    line: dark ? "#2d3648" : "#d9dfe9",
    track: dark ? "#2d3648" : "#dde2eb",
    accent: dark ? "#9d86ff" : "#6a4cf0",
    live: dark ? "#ffd166" : "#f0a500",
    fresh: dark ? "#5eead4" : "#14b8a6",
  };
}

const hexes = new Map(); // "#rrggbb" + alpha -> "rgba(...)" (made once each)
function alpha(hex, a) {
  const key = hex + a;
  let v = hexes.get(key);
  if (!v) {
    const n = parseInt(hex.slice(1), 16);
    v = `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
    hexes.set(key, v);
  }
  return v;
}

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/** What an agent is doing, in a few words (the second line of its tile). */
function doing(a, opts) {
  const said = (text) => clip(text.replace(/[#*`>|]+|-{3,}/g, " ").replace(/\s+/g, " ").trim(), 120);
  const status = statusLabel(a.status).toLowerCase();
  if (a.paused) return "paused by you";
  if (a.status !== "working") {
    if (a.status === "done" && a.report) return said(a.report);
    const why = a.blocker?.reason || a.question?.question || (a.status === "error" && a.last_error);
    return why ? `${status}: ${said(why)}` : status;
  }
  const q = opts.queued?.get(a.id);
  if (q) return q.position ? `waiting for a slot (${q.position} of ${q.total})` : "waiting for a slot";
  if (a.waiting_on?.length) return `waiting on ${a.waiting_on.length} ${a.waiting_on.length === 1 ? "agent" : "agents"}`;
  if (a.last_tool) return said(`${a.last_tool} ${a.last_tool_args || ""}`);
  return a.narration ? said(a.narration) : "getting started";
}

export class OrgGraph {
  constructor(container, { onSelect, onHover, onToggleCluster }) {
    this.container = container;
    this.onSelect = onSelect;
    this.onHover = onHover;
    this.onToggleCluster = onToggleCluster;
    this.canvas = document.createElement("canvas");
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute("role", "img");
    container.appendChild(this.canvas);
    this.ctx = this.canvas.getContext("2d");
    this.colors = palette();
    this.zoom = 1;
    this.pan = { x: 0, y: 0 };
    this.autoFit = true; // the view follows what's fitted: `framed`, or all
    this.framed = null;
    this.agents = new Map();
    this.opts = { live: new Set(), queued: new Map(), collapsed: new Set() };
    this.tree = null;
    this.plan = null; // what layout() returned
    this.stats = new Map(); // lead -> {all, done, working, stuck}
    this.moving = null; // {from: Map, start}: boxes on their way to a new place
    this.camera = null; // {from, to, start, ms}: the view on its way
    this.seen = new Set();
    this.widths = new Map();
    this.clipped = new Map();
    this.pulse = 1;
    this.drawMs = 2;
    this.still = window.matchMedia("(prefers-reduced-motion: reduce)");
    this.lines = window.matchMedia("(prefers-color-scheme: dark)");
    this.onTheme = () => this.restyle();
    this.lines.addEventListener("change", this.onTheme);
    this._listen();
    this._resize();
    this.resizeObserver = new ResizeObserver(() => this._resized());
    this.resizeObserver.observe(container);
    this._breathe();
  }

  destroy() {
    // Anything still scheduled must find the chart gone.
    this.destroyed = true;
    cancelAnimationFrame(this.frame);
    clearTimeout(this.syncTimer);
    clearTimeout(this.settleTimer);
    clearTimeout(this.pulseTimer);
    clearTimeout(this.freshTimer);
    this.resizeObserver.disconnect();
    this.lines.removeEventListener("change", this.onTheme);
    this.canvas.remove();
  }

  restyle() {
    if (this.destroyed) return;
    this.colors = palette();
    this.redraw();
  }

  // -- what the page's tests look at --

  /** Agents drawn (a collapsed team's members aren't). */
  get shown() {
    return this.plan?.boxes.size || 0;
  }

  /** The agents drawn, in the chart's order; with a search or filter on
   *  (`marked`, as the page has it: the chart follows a moment later), those
   *  it found. */
  orderOf(marked) {
    const ids = this.tree?.order || [];
    return marked ? ids.filter((id) => marked.has(id)) : ids;
  }

  /** The same, as the chart shows it now. */
  get order() {
    return this.orderOf(this.opts.marked);
  }

  /** Where an agent (or the collapsed team it's in) is on screen, in the
   *  chart's own pixels: {x, y, w, h}; null if it isn't drawn. */
  where(agentId) {
    const b = this.plan?.boxes.get(this._shown(agentId));
    return b ? { x: b.x * this.zoom + this.pan.x, y: b.y * this.zoom + this.pan.y, w: b.w * this.zoom, h: b.h * this.zoom } : null;
  }

  // -- the session's state --------------------------------------------------

  /**
   * Bring the chart up to date with `agents` (Map id -> summary).
   * opts: {rootId, live: Set, queued: Map (id -> place in the model queue),
   *        selected, showFired, showWaits, collapsed: Set,
   *        marked: Set or null (who a search or filter found: the rest dims)}
   *
   * At most every SYNC_MS: with hundreds of agents updates come 10 times a
   * second. The first after a quiet spell shows at once (a tap must), the
   * rest catch up together.
   */
  sync(agents, opts) {
    if (this.destroyed) return;
    this.lastSync = [agents, opts];
    if (this.syncTimer) return;
    const wait = (this.syncedAt || 0) + SYNC_MS - performance.now();
    if (wait <= 0) return this._syncNow(agents, opts);
    this.syncTimer = setTimeout(() => {
      this.syncTimer = null;
      if (!this.destroyed) this._syncNow(...this.lastSync);
    }, wait);
  }

  _syncNow(agents, opts) {
    this.syncedAt = performance.now();
    if (opts.rootId !== this.opts.rootId) {
      // Another session: nothing of the last one's view applies.
      this.plan = this.tree = this.moving = null;
      this.autoFit = true;
      this.framed = null;
      this.seen = new Set();
    }
    this.agents = agents;
    this.opts = opts;
    const tree = buildTree(agents, opts);
    if (tree.key !== this.tree?.key) {
      this.tree = tree;
      this._arrange();
    }
    this._count();
    const now = Date.now() / 1000;
    this.fresh = new Set();
    for (const id of this.tree.order) {
      if (this.seen.has(id)) continue;
      if (now - (agents.get(id)?.spawn_ts || 0) < 1.6) this.fresh.add(id);
      else this.seen.add(id);
    }
    clearTimeout(this.freshTimer);
    if (this.fresh.size) {
      this.freshTimer = setTimeout(() => {
        for (const id of this.fresh) this.seen.add(id);
        this.fresh = new Set();
        this.redraw();
      }, 1700);
    }
    // The chain above the selected agent is outlined too: where it sits.
    this.path = new Set();
    this.selectedShown = opts.selected ? this._shown(opts.selected) : null;
    for (let id = this.selectedShown; id; id = this.tree.parent.get(id)) this.path.add(id);
    this.markedCards = null;
    if (opts.marked) {
      this.markedCards = new Set();
      for (const m of opts.marked) {
        for (let id = this._shown(m); id && !this.markedCards.has(id); id = this.tree.parent.get(id)) this.markedCards.add(id);
      }
    }
    // Those someone is waiting for (anyone: Waits; or the selected agent):
    // outlined in dashes.
    this.awaited = new Set();
    for (const a of opts.showWaits ? agents.values() : [agents.get(opts.selected)]) {
      if (a?.status !== "working") continue;
      for (const id of a.waiting_on || []) {
        const st = agents.get(id)?.status;
        if (st && st !== "done" && st !== "fired") this.awaited.add(this._shown(id));
      }
    }
    this.canvas.setAttribute("aria-label", this._label());
    this.redraw();
  }

  /** The whole subtree of every lead by status, collapsed teams included. */
  _count() {
    const { agents, opts } = this;
    this.stats = new Map();
    const count = (id) => {
      const s = { all: 0, done: 0, working: 0, stuck: 0 };
      for (const c of agents.get(id)?.children || []) {
        const a = agents.get(c);
        if (!a || (!opts.showFired && a.status === "fired")) continue;
        s.all++;
        if (a.status === "done") s.done++;
        else if (a.status === "working") s.working++;
        else if (STUCK.has(a.status)) s.stuck++;
        if (!a.children?.length) continue;
        const under = count(c);
        for (const k in s) s[k] += under[k];
      }
      this.stats.set(id, s);
      return s;
    };
    for (const id of this.tree.roots) count(id);
  }

  _label() {
    const counts = {};
    for (const a of this.agents.values()) counts[a.status] = (counts[a.status] || 0) + 1;
    return `Org chart: ${this.agents.size} agents (${Object.entries(counts).map(([s, n]) => `${n} ${statusLabel(s).toLowerCase()}`).join(", ")})`;
  }

  /** The drawn box an agent is in: its own, or its collapsed team's. */
  _shown(agentId) {
    for (let id = agentId; id; id = this.agents.get(id)?.parent_id) if (this.plan?.boxes.has(id)) return id;
    return null;
  }

  // -- layout and view -------------------------------------------------------

  /** The part of the canvas the chart may use: clear of a prompt card floating
   *  over its right side. */
  _area() {
    let right = 0;
    const card = this.container.closest(".main")?.querySelector(":scope > .prompt");
    if (card && getComputedStyle(card).position === "absolute") right = Math.max(0, this.container.getBoundingClientRect().right - card.getBoundingClientRect().left);
    const pad = clamp(Math.min(this.w, this.h) * 0.025, 8, 18);
    return { x: pad, y: pad, w: Math.max(40, this.w - right - 2 * pad), h: Math.max(40, this.h - 2 * pad) };
  }

  _arrange({ keep = true } = {}) {
    const before = this.plan ? this._boxesNow() : null;
    this.plan = layout(this.tree, this._area(), keep ? this.plan : null);
    // (Nobody sees it move, or wants to: no moving.)
    this.moving = before && !this.still.matches && !document.hidden ? { from: before, start: performance.now() } : null;
    if (this.autoFit) this._fit(!!before);
    this.redraw();
  }

  /** Every box where it is right now (halfway, if they're moving). */
  _boxesNow() {
    if (!this.moving) return this.plan.boxes;
    const t = clamp((performance.now() - this.moving.start) / MOVE_MS, 0, 1);
    if (t >= 1) {
      this.moving = null;
      return this.plan.boxes;
    }
    const e = 1 - (1 - t) ** 3;
    const out = new Map();
    for (const [id, to] of this.plan.boxes) {
      const from = this.moving.from.get(id);
      out.set(id, from
        ? { ...to, x: from.x + (to.x - from.x) * e, y: from.y + (to.y - from.y) * e, w: from.w + (to.w - from.w) * e, h: from.h + (to.h - from.h) * e }
        : { ...to, born: e });
    }
    return out;
  }

  /** The whole company in view (never blown up past 100%). */
  fit(animate = true) {
    this.framed = null;
    this._fit(animate);
  }

  /** These agents in view, together, wherever the chart puts them. */
  show(ids) {
    this.framed = new Set(ids);
    this._fit(true);
  }

  _fit(animate) {
    if (this.destroyed || !this.plan?.boxes.size) return;
    this.autoFit = true;
    const boxes = [...(this.framed || [])].map((id) => this.plan.boxes.get(this._shown(id))).filter(Boolean);
    if (boxes.length) {
      const x = Math.min(...boxes.map((b) => b.x)), y = Math.min(...boxes.map((b) => b.y));
      const right = Math.max(...boxes.map((b) => b.x + b.w)), bottom = Math.max(...boxes.map((b) => b.y + b.h));
      return this._show({ x, y, w: right - x, h: bottom - y }, 1, animate);
    }
    this._show({ x: 0, y: 0, w: this.plan.w, h: this.plan.h }, 1, animate);
  }

  _show(box, maxZoom, animate) {
    const area = this._area();
    const zoom = Math.min(maxZoom, area.w / box.w, area.h / box.h);
    // In the middle, but with no empty space beside the chart for it.
    const at = (from, room, start, size, all) => {
      const middle = room / 2 - (start + size / 2) * zoom;
      const spare = room - all * zoom;
      return from + (spare >= 0 ? spare / 2 : clamp(middle, spare, 0));
    };
    this._goto(zoom, { x: at(area.x, area.w, box.x, box.w, this.plan.w), y: at(area.y, area.h, box.y, box.h, this.plan.h) }, animate);
  }

  focus(agentId) {
    const id = this._shown(agentId);
    const b = id && this.plan.boxes.get(id);
    if (!b || this.destroyed) return;
    this.autoFit = false;
    // Close enough to read it and those around it.
    const area = this._area();
    const zoom = b.kind === "card" ? clamp(Math.min(area.w / b.w, area.h / b.h), Math.min(this.zoom, 1), 1) : Math.max(this.zoom, 1);
    const cy = b.kind === "card" && b.h * zoom > area.h ? b.y + area.h / 2 / zoom : b.y + b.h / 2;
    this._goto(zoom, { x: area.x + area.w / 2 - (b.x + b.w / 2) * zoom, y: area.y + area.h / 2 - cy * zoom }, true);
  }

  zoomBy(factor, at = null, animate = true) {
    if (this.destroyed || !this.plan) return;
    this.autoFit = false;
    const p = at || { x: this.w / 2, y: this.h / 2 };
    const from = this.camera?.to || { zoom: this.zoom, pan: this.pan };
    const zoom = clamp(from.zoom * factor, Math.min(this.plan.zoom * 0.7, 0.5), MAX_ZOOM);
    const k = zoom / from.zoom;
    this._goto(zoom, { x: p.x - (p.x - from.pan.x) * k, y: p.y - (p.y - from.pan.y) * k }, animate);
  }

  _goto(zoom, pan, animate) {
    if (animate && !this.still.matches && !document.hidden) {
      this.camera = { from: { zoom: this.zoom, pan: this.pan }, to: { zoom, pan }, start: performance.now(), ms: 280 };
    } else {
      this.camera = null;
      this.zoom = zoom;
      this.pan = this._within(pan, zoom);
    }
    this._hover(null);
    this.redraw();
  }

  /** Some of the chart always stays in view. */
  _within(pan, zoom = this.zoom) {
    if (!this.plan) return pan;
    const m = 60;
    return {
      x: clamp(pan.x, m - this.plan.w * zoom, this.w - m),
      y: clamp(pan.y, m - this.plan.h * zoom, this.h - m),
    };
  }

  _resize() {
    this.w = this.container.clientWidth;
    this.h = this.container.clientHeight;
    // (A phone's 3x is 2.25 times the pixels of 2x, for no difference you'd
    // see.)
    this.ratio = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(this.w * this.ratio);
    this.canvas.height = Math.round(this.h * this.ratio);
  }

  /** The canvas changed size: the inspector opened, a prompt docked, the window
   *  was resized. The view keeps its middle, then (fitted) settles again --
   *  but not between the two clicks of a double click that opened it. */
  _resized() {
    if (this.destroyed) return;
    const was = { w: this.w, h: this.h };
    this._resize();
    if (!this.w || !this.h) return;
    if (was.w && was.h && !this.autoFit) this.pan = { x: this.pan.x + (this.w - was.w) / 2, y: this.pan.y + (this.h - was.h) / 2 };
    this._draw(); // (at once: a resized canvas is blank)
    this.resettle();
  }

  /** The room for the chart changed: fit again, in another shape if that shows
   *  it bigger. */
  resettle() {
    clearTimeout(this.settleTimer);
    this.settleTimer = setTimeout(() => {
      if (this.destroyed || !this.tree || !this.w || !this.autoFit) return;
      const area = this._area();
      const now = Math.min(1, area.w / this.plan.w, area.h / this.plan.h);
      if (!this.framed && layout(this.tree, area).zoom > now * 1.12) this._arrange({ keep: false });
      else this._fit(true);
    }, Math.max(30, (this.tappedAt || 0) + 420 - performance.now()));
  }

  // -- pointer and keys --------------------------------------------------------

  _at(e) {
    const r = this.canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  /** What's under a point: {id, box, part: "agent" | "team"} (the lead's name
   *  or a tile; or just inside a team's card). */
  _hit(p) {
    if (!this.plan) return null;
    const x = (p.x - this.pan.x) / this.zoom;
    const y = (p.y - this.pan.y) / this.zoom;
    let hit = null;
    for (const [id, b] of this.plan.boxes) {
      if (x < b.x || y < b.y || x > b.x + b.w || y > b.y + b.h) continue;
      if (!hit || b.depth > hit.box.depth) hit = { id, box: b };
    }
    if (hit) hit.part = hit.box.kind !== "card" || y <= hit.box.y + hit.box.band ? "agent" : "team";
    return hit;
  }

  _hover(hit) {
    const id = hit?.part === "agent" ? hit.id : null;
    if (id === (this.hovered || null)) return;
    this.hovered = id;
    this.canvas.style.cursor = id ? "pointer" : "";
    if (id) {
      const w = this.where(id);
      const h = hit.box.kind === "card" ? hit.box.band * this.zoom : w.h;
      this.onHover({ id, x: clamp(w.x + w.w / 2, 0, this.w), y: Math.max(0, w.y), bottom: w.y + h });
    } else this.onHover(null);
    this.redraw();
  }

  _tap(p, touch) {
    this.tappedAt = performance.now();
    const hit = this._hit(p);
    const again = this.lastTap && this.tappedAt - this.lastTap.at < 350 && Math.hypot(p.x - this.lastTap.x, p.y - this.lastTap.y) < 24;
    this.lastTap = again ? null : { at: this.tappedAt, ...p };
    if (!hit) return;
    // A double click folds or unfolds the team it's in.
    if (again) {
      const team = hit.box.kind !== "tile" ? hit.id : this.tree.parent.get(hit.id);
      if (team) this.onToggleCluster(team);
      return;
    }
    // Too small for a finger: closer first, to the team it's in.
    const tall = (hit.box.kind === "card" && hit.part === "agent" ? hit.box.band : hit.box.h) * this.zoom;
    const team = hit.box.kind === "tile" ? this.tree.parent.get(hit.id) : hit.id;
    if (touch && team && (hit.part === "team" ? this.zoom < 0.5 : tall < 16)) {
      const b = this.plan.boxes.get(team);
      this.autoFit = false;
      this.lastTap = null;
      this._show(b, 1, true);
      return;
    }
    if (hit.part === "agent") this.onSelect(hit.id);
  }

  _listen() {
    const c = this.canvas;
    const down = new Map(); // pointer id -> where it is
    let start = null; // one finger or the mouse: where it went down
    let pinch = null;
    c.addEventListener("pointerdown", (e) => {
      if (e.pointerType === "mouse" && e.button !== 0) return;
      c.setPointerCapture(e.pointerId);
      const p = this._at(e);
      down.set(e.pointerId, p);
      if (down.size === 1) start = { p, pan: this.camera?.to.pan || this.pan, dragging: false };
      else {
        start = null;
        pinch = null;
      }
    });
    c.addEventListener("pointermove", (e) => {
      const p = this._at(e);
      if (!down.has(e.pointerId)) {
        if (e.pointerType === "mouse") this._hover(this._hit(p));
        return;
      }
      down.set(e.pointerId, p);
      if (down.size === 1 && start) {
        const dx = p.x - start.p.x;
        const dy = p.y - start.p.y;
        if (!start.dragging && Math.hypot(dx, dy) < (e.pointerType === "mouse" ? 4 : 9)) return;
        if (!start.dragging) {
          start.dragging = true;
          this._hover(null);
          c.style.cursor = "grabbing";
        }
        this.autoFit = false;
        this.camera = null;
        this.pan = this._within({ x: start.pan.x + dx, y: start.pan.y + dy });
        this.redraw();
      } else if (down.size === 2) {
        const [a, b] = [...down.values()];
        const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
        const far = Math.max(10, Math.hypot(a.x - b.x, a.y - b.y));
        if (pinch) {
          this.camera = null;
          this.pan = { x: this.pan.x + mid.x - pinch.mid.x, y: this.pan.y + mid.y - pinch.mid.y };
          this.zoomBy(far / pinch.far, mid, false);
        }
        pinch = { mid, far };
      }
    });
    const up = (e) => {
      if (!down.delete(e.pointerId)) return;
      if (down.size === 1) {
        // (One finger left of a pinch goes on dragging from where it is.)
        start = { p: [...down.values()][0], pan: this.pan, dragging: true };
        pinch = null;
        return;
      }
      const tapped = start && !start.dragging && e.type === "pointerup";
      start = pinch = null;
      c.style.cursor = "";
      if (tapped) this._tap(this._at(e), e.pointerType !== "mouse");
    };
    c.addEventListener("pointerup", up);
    c.addEventListener("pointercancel", up);
    c.addEventListener("pointerleave", () => this._hover(null));
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      const by = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? this.h : 1;
      if (e.shiftKey && !e.ctrlKey) {
        this.autoFit = false;
        this.camera = null;
        this.pan = this._within({ x: this.pan.x - (e.deltaX || e.deltaY) * by, y: this.pan.y });
        this.redraw();
        return;
      }
      // (A trackpad's pinch arrives as ctrl + small steps.)
      this.zoomBy(Math.exp(-clamp(e.deltaY * by, -240, 240) * (e.ctrlKey ? 0.01 : 0.0016)), this._at(e), false);
    }, { passive: false });
    c.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const step = { ArrowLeft: [80, 0], ArrowRight: [-80, 0], ArrowUp: [0, 80], ArrowDown: [0, -80] }[e.key];
      if (step) {
        this.autoFit = false;
        const from = this.camera?.to.pan || this.pan;
        this._goto(this.camera?.to.zoom || this.zoom, this._within({ x: from.x + step[0], y: from.y + step[1] }), true);
      } else if (e.key === "+" || e.key === "=") this.zoomBy(1.4);
      else if (e.key === "-") this.zoomBy(1 / 1.4);
      else return;
      e.preventDefault();
    });
  }

  // -- drawing -------------------------------------------------------------------

  /** Those generating right now breathe: a redraw every so often, less often
   *  when a redraw takes longer (a phone), none that nobody sees. */
  _breathe() {
    this.pulseTimer = setTimeout(() => {
      if (this.destroyed) return;
      if (this.opts.live.size && !document.hidden && !this.still.matches) {
        this.pulse = 0.5 + 0.5 * Math.sin((performance.now() / 1300) * Math.PI);
        this.redraw();
      }
      this._breathe();
    }, clamp(this.drawMs * 25, 80, 650));
  }

  redraw() {
    if (this.frame || this.destroyed) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = null;
      this._draw();
    });
  }

  _draw() {
    if (this.destroyed) return;
    const t0 = performance.now();
    if (this.camera) {
      const { from, to, start, ms } = this.camera;
      const t = clamp((t0 - start) / ms, 0, 1);
      const e = 1 - (1 - t) ** 3;
      // The zoom eases by ratio, and the point it closes in on stays put.
      const zoom = from.zoom * (to.zoom / from.zoom) ** e;
      const k = to.zoom === from.zoom ? e : (zoom - from.zoom) / (to.zoom - from.zoom);
      this.zoom = zoom;
      this.pan = { x: from.pan.x + (to.pan.x - from.pan.x) * k, y: from.pan.y + (to.pan.y - from.pan.y) * k };
      if (t >= 1) {
        this.camera = null;
        this.zoom = to.zoom;
        this.pan = to.pan;
      }
    }
    const { ctx } = this;
    ctx.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    ctx.clearRect(0, 0, this.w, this.h);
    if (!this.plan) return;
    ctx.textBaseline = "middle";
    const boxes = this._boxesNow();
    const z = this.zoom;
    for (const [id, b] of boxes) {
      const a = this.agents.get(id);
      const x = b.x * z + this.pan.x;
      const y = b.y * z + this.pan.y;
      const w = b.w * z;
      const h = b.h * z;
      if (!a || x > this.w || y > this.h || x + w < 0 || y + h < 0) continue;
      const dim = this.opts.marked && !(b.kind === "tile" ? this.opts.marked.has(id) : this.markedCards.has(id));
      ctx.globalAlpha = (dim ? 0.16 : a.status === "fired" && b.kind !== "tile" ? 0.6 : 1) * (b.born ?? 1);
      if (b.kind === "tile") this._tile(a, x, y, w, h);
      else this._card(a, b, x, y, w, h);
    }
    ctx.globalAlpha = 1;
    this._whereabouts(boxes);
    this.drawMs = this.drawMs * 0.8 + (performance.now() - t0) * 0.2;
    if (this.moving || this.camera) this.redraw();
  }

  _round(x, y, w, h, r) {
    this.ctx.beginPath();
    this.ctx.roundRect(x, y, w, h, Math.max(0, Math.min(r, w / 2, h / 2)));
  }

  /** `size`, or as much smaller (7px at least) as `text` needs to fit `max`. */
  _fitSize(text, size, max) {
    const { w } = this._fitText(text, size, 600, Infinity);
    return w <= max ? size : Math.max(Math.min(size, 7), Math.floor((2 * size * max) / w) / 2);
  }

  /** `text` as wide as `max` allows at `size` px (weight 400 or 600), and its
   *  width: {text, w}. */
  _fitText(text, size, weight, max) {
    const { ctx } = this;
    const wide = (t) => {
      const key = weight + t;
      let v = this.widths.get(key);
      if (v === undefined) {
        ctx.font = `${weight} 100px ${FONT}`;
        v = ctx.measureText(t).width / 100;
        if (this.widths.size > 20_000) this.widths.clear();
        this.widths.set(key, v);
      }
      return v;
    };
    const full = wide(text) * size;
    if (full <= max) return { text, w: full };
    const room = Math.max(0, Math.floor((max / size) * 8) / 8);
    const key = `${weight}${room}|${text}`;
    let cut = this.clipped.get(key);
    if (cut === undefined) {
      let n = Math.floor((text.length * max) / full);
      while (n > 0 && wide(`${text.slice(0, n)}…`) > room) n--;
      cut = n > 1 ? `${text.slice(0, n).trimEnd()}…` : "";
      if (this.clipped.size > 20_000) this.clipped.clear();
      this.clipped.set(key, cut);
    }
    return { text: cut, w: cut ? wide(cut) * size : 0 };
  }

  _text(text, x, y, size, weight, color) {
    const { ctx } = this;
    ctx.font = `${weight} ${size}px ${FONT}`;
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
  }

  /** The agent's mark, in its status' colour: a hexagon (CEO), a rounded square
   *  (manager) or a circle (worker), ringed while it's generating. */
  _mark(a, cx, cy, size) {
    const { ctx, colors, opts } = this;
    const r = size / 2;
    const shape = (by) => {
      const q = r + by;
      ctx.beginPath();
      if (a.role === "ceo") {
        for (let i = 0; i < 6; i++) ctx.lineTo(cx + q * 1.08 * Math.cos((i * Math.PI) / 3), cy + q * 1.08 * Math.sin((i * Math.PI) / 3));
        ctx.closePath();
      } else if (a.role === "manager") ctx.roundRect(cx - q, cy - q, 2 * q, 2 * q, q * 0.4);
      else ctx.arc(cx, cy, q, 0, 7);
    };
    const queued = opts.queued?.has(a.id);
    const live = opts.live.has(a.id);
    if (live && !queued) {
      shape(Math.min(5, size * 0.22 + 1));
      ctx.fillStyle = alpha(colors.live, Math.round((0.28 + 0.42 * this.pulse) * 20) / 20);
      ctx.fill();
    }
    shape(0);
    ctx.fillStyle = colors.status[a.status] || colors.status.idle;
    ctx.fill();
    if (size < 7) return;
    if ((live && queued) || a.paused) {
      shape(size * 0.16 + 1);
      ctx.setLineDash(a.paused ? [4, 3] : [1.5, 2.5]);
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = a.paused ? colors.muted : colors.accent;
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  _outline(id, x, y, w, h, r) {
    const { ctx, colors } = this;
    const line = (color, width, out) => {
      this._round(x - out, y - out, w + 2 * out, h + 2 * out, r + out);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    };
    if (this.fresh?.has(id)) line(colors.fresh, 2, 1);
    if (this.awaited?.has(id)) {
      ctx.setLineDash([5, 3]);
      line(colors.live, 1.5, 0);
      ctx.setLineDash([]);
    }
    if (id === this.selectedShown) line(colors.accent, 2.5, 1.5);
    else if (id === this.hovered) line(alpha(colors.accent, 0.7), 1.5, 0.5);
    else if (this.path?.has(id)) line(alpha(colors.accent, 0.55), 1.5, 0);
  }

  _tile(a, x, y, w, h) {
    const { ctx, colors, opts } = this;
    const color = colors.status[a.status] || colors.status.idle;
    const fade = ctx.globalAlpha;
    const roomy = !this.plan.dense;
    // Names shrink slower than the chart, as far as their tile lets them.
    const size = Math.round(2 * Math.max((roomy ? 13 : 11.5) * this.zoom, Math.min(9, h * (roomy ? 0.36 : 0.7)))) / 2;
    const r = Math.min(8, h * 0.28);
    if (size < 7) {
      // From afar: a patch of its status' colour.
      const live = opts.live.has(a.id) && !opts.queued?.has(a.id);
      ctx.globalAlpha = fade * (live ? 1 : QUIET[a.status] ?? 1);
      ctx.fillStyle = color;
      if (h < 5) ctx.fillRect(x, y, w, h);
      else {
        this._round(x, y, w, h, r);
        ctx.fill();
      }
      ctx.globalAlpha = fade;
      if (live) {
        this._round(x - 1, y - 1, w + 2, h + 2, r + 1);
        ctx.strokeStyle = alpha(colors.live, Math.round((0.45 + 0.55 * this.pulse) * 20) / 20);
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      this._outline(a.id, x, y, w, h, r);
      return;
    }
    if (a.status === "fired") ctx.globalAlpha = fade * 0.5;
    this._round(x, y, w, h, r);
    ctx.fillStyle = colors.tile;
    ctx.fill();
    ctx.fillStyle = alpha(color, STUCK.has(a.status) ? 0.16 : a.status === "working" ? 0.09 : 0.03);
    ctx.fill();
    ctx.strokeStyle = STUCK.has(a.status) ? alpha(color, 0.6) : colors.line;
    ctx.lineWidth = 1;
    ctx.stroke();
    const mark = clamp(h * (roomy ? 0.3 : 0.4), 5, 18);
    const left = x + Math.min(h * 0.5, 22 * this.zoom + 4);
    this._mark(a, left, y + h / 2, mark);
    const tx = left + mark / 2 + Math.max(4, 7 * this.zoom);
    const max = x + w - tx - Math.max(3, 6 * this.zoom);
    const px = this._fitSize(this._name(a), size, max);
    const name = this._fitText(this._name(a), px, 600, max);
    const second = roomy && 11 * this.zoom >= 7.5;
    this._text(name.text, tx, second ? y + h * 0.34 : y + h / 2, px, 600, colors.fg);
    if (second) {
      const small = 11 * this.zoom;
      const line = this._fitText(doing(a, opts), small, 400, max);
      this._text(line.text, tx, y + h * 0.69, small, 400, STUCK.has(a.status) ? color : colors.muted);
    }
    ctx.globalAlpha = fade;
    this._outline(a.id, x, y, w, h, r);
  }

  _name(a) {
    return `${a.paused ? "⏸ " : ""}${a.name}${a.inbox_pending ? " ✉" : ""}`;
  }

  _card(a, b, x, y, w, h) {
    const { ctx, colors } = this;
    const z = this.zoom;
    const fold = b.kind === "fold";
    const r = clamp(12 * z, 2, 14);
    if (fold) {
      // A stack: there's a team under it.
      for (const i of [2, 1]) {
        this._round(x + i * 3 * z, y + i * 3 * z, w, h, r);
        ctx.fillStyle = colors.cards[b.depth % 2];
        ctx.fill();
        ctx.strokeStyle = colors.line;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
    this._round(x, y, w, h, r);
    ctx.fillStyle = fold ? colors.tile : colors.cards[b.depth ? 1 + ((b.depth - 1) % 2) : 0];
    ctx.fill();
    ctx.strokeStyle = colors.line;
    ctx.lineWidth = 1;
    ctx.stroke();
    this._header(a, b, x, y, w, fold ? h : b.band * z, fold);
    this._outline(a.id, x, y, w, h, r);
  }

  _header(a, b, x, y, w, band, fold) {
    const { ctx, colors, opts } = this;
    const z = this.zoom;
    const s = this.stats.get(a.id) || { all: 0, done: 0, working: 0, stuck: 0 };
    const pad = clamp(12 * z, 3, 14);
    // (In a thin header the bar would be in the name's way, and the tiles right
    // under it say the same.)
    const bar = s.all && band >= 14 ? clamp(band * 0.08, 2, 4) : 0;
    const room = band - (bar ? bar + clamp(band * 0.12, 1.5, 6) : 0);
    const second = !this.plan.dense && z > 0.65;
    // As large as its band allows: from afar a department's name is a title.
    const size = Math.round(2 * (second ? 15 * z : clamp(room * 0.5, Math.min(room * 0.8, 10), 22))) / 2;
    if (size >= 6.5) {
      const mid = y + room / 2 + (second ? z : 0);
      const mark = second ? 20 * z : clamp(size * 1.05, 5, 24);
      this._mark(a, x + pad + mark / 2, mid, mark);
      const tx = x + pad + mark + clamp(size * 0.6, 3, 10);
      let max = x + w - pad - tx;
      const top = second ? mid - 8.5 * z : mid;
      const small = second ? 11.5 * z : Math.max(Math.min(size * 0.8, 13), 7.5);
      const px = this._fitSize(this._name(a), size, max);
      const name = this._fitText(this._name(a), px, 600, max);
      this._text(name.text, tx, top, px, 600, colors.fg);
      if (second) {
        const line = this._fitText(doing(a, opts), small, 400, max);
        this._text(line.text, tx, mid + 9 * z, small, 400, STUCK.has(a.status) ? colors.status[a.status] : colors.muted);
      }
      // How the team's doing, as much of it as there's room for.
      max -= name.w + size * 0.9;
      const parts = [`${s.all} ${s.all === 1 ? "agent" : "agents"}`];
      if (s.working) parts.push(`${s.working} working`);
      if (s.stuck) parts.push(`${s.stuck} ${s.stuck === 1 ? "needs" : "need"} attention`);
      const says = [parts.join(" · "), s.stuck ? `${s.all} · ${s.stuck} stuck` : `${s.all} · ${s.working} working`, `${fold ? "+" : ""}${s.all}`];
      for (const text of s.all ? says : []) {
        const t = this._fitText(text, small, 400, 1e9);
        if (t.w > max) continue;
        this._text(text, x + w - pad - t.w, top, small, 400, s.stuck ? colors.status.blocked : colors.muted);
        break;
      }
    } else {
      // Too small for a name: a strip in the lead's colour.
      const tall = Math.max(1.5, band * 0.45);
      this._round(x + pad, y + (band - tall) / 2, w - 2 * pad, tall, tall / 2);
      ctx.fillStyle = colors.status[a.status] || colors.status.idle;
      ctx.fill();
    }
    if (!bar) return;
    // Done, working, stuck: how far along the team is.
    const bw = w - 2 * pad;
    const by = y + room;
    this._round(x + pad, by, bw, bar, bar / 2);
    ctx.fillStyle = colors.track;
    ctx.fill();
    let at = x + pad;
    for (const [n, c] of [[s.done, "done"], [s.working, "working"], [s.stuck, "error"]]) {
      if (!n) continue;
      const wide = (bw * n) / s.all;
      ctx.fillStyle = colors.status[c];
      this._round(at, by, wide, bar, bar / 2);
      ctx.fill();
      at += wide;
    }
  }

  /** Where you are, once the headers of the cards around you are out of view:
   *  "CEO › Physics › Collisions". */
  _whereabouts(boxes) {
    const { ctx, colors } = this;
    const x = (this.w / 2 - this.pan.x) / this.zoom;
    const y = (this.h / 2 - this.pan.y) / this.zoom;
    let around = null;
    for (const [id, b] of boxes) {
      if (b.kind !== "card" || x < b.x || y < b.y || x > b.x + b.w || y > b.y + b.h) continue;
      if (!around || b.depth > boxes.get(around).depth) around = id;
    }
    const names = [];
    let hidden = false;
    for (let id = around; id; id = this.tree.parent.get(id)) {
      const b = boxes.get(id);
      const top = b.y * this.zoom + this.pan.y;
      if (top + b.band * this.zoom * 0.7 < 0 || b.x * this.zoom + this.pan.x < -b.w * this.zoom * 0.5) hidden = true;
      names.unshift(this.agents.get(id)?.name || "?");
    }
    if (!hidden) return;
    const line = this._fitText(names.slice(-4).join("  ›  "), 12, 600, Math.max(60, this.w - 40));
    this._round(8, 8, line.w + 20, 26, 8);
    ctx.fillStyle = colors.tile;
    ctx.fill();
    ctx.strokeStyle = colors.line;
    ctx.lineWidth = 1;
    ctx.stroke();
    this._text(line.text, 18, 21.5, 12, 600, colors.fg);
  }
}
