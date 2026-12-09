// The org chart: Cytoscape on a canvas, with every manager's team drawn as a
// (nested) cluster box.
//
// Layout is computed here, not by a physics simulation, so it's stable: a
// team's members are placed in hire order, so hiring someone only appends to
// a grid (and later siblings shift over, animated). Hundreds of agents stay
// readable: worker labels hide when zoomed out, teams can be collapsed, and
// fired agents can be hidden.

import cytoscape from "../vendor/cytoscape-3.34.4.esm.min.js";
import { STATUS_HEX, clip } from "./util.js";

// The chart is brought up to date at most this often (ms): see sync().
const SYNC_MS = 250;
const SIZE = { ceo: 62, manager: 48, worker: 34 };
const SHAPE = { ceo: "round-hexagon", manager: "round-rectangle", worker: "ellipse" };
const CELL_W = 124; // horizontal room per leaf agent (node + label)
const CELL_H = 96;
const PAD = 30; // inside a cluster box
const GAP = 44; // between sibling clusters
const GUTTER = 56; // left lane for connectors in a team with several rows (<= 2*PAD)
// Widths (model units) a team's rows may wrap at. The layout picks the one
// whose overall shape best fits the canvas: wide on a desktop, narrow and
// tall on a phone held upright. Widest first; a narrower one has to earn it.
const WRAP_WIDTHS = [2600, 1800, 1300, 1000, 760, 560, 430];

function themeName() {
  const t = document.documentElement.dataset.theme;
  if (t === "light" || t === "dark") return t;
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function palette() {
  const dark = themeName() === "dark";
  return {
    status: STATUS_HEX[dark ? "dark" : "light"],
    fg: dark ? "#dfe3ea" : "#1d2330",
    muted: dark ? "#8f97a6" : "#5d6676",
    edge: dark ? "#4a5263" : "#b7bfcc",
    clusterBg: dark ? "#1b2130" : "#eef2f8",
    labelBg: dark ? "#161b26" : "#f3f6fb",
    clusterBorder: dark ? "#323b50" : "#cfd7e3",
    accent: dark ? "#9d86ff" : "#6a4cf0",
    live: dark ? "#ffd166" : "#f0a500",
    fresh: dark ? "#5eead4" : "#14b8a6",
    nodeBorder: dark ? "#0f1218" : "#ffffff",
  };
}

function stylesheet() {
  const p = palette();
  return [
    {
      selector: 'node[kind = "agent"]',
      style: {
        width: "data(size)",
        height: "data(size)",
        shape: "data(shape)",
        "background-color": "data(color)",
        "border-width": 2,
        "border-color": p.nodeBorder,
        label: "data(label)",
        color: p.fg,
        "font-size": 11,
        "font-family": "Inter, system-ui, sans-serif",
        "text-valign": "bottom",
        "text-halign": "center",
        "text-margin-y": 6,
        "text-max-width": CELL_W - 10,
        "text-wrap": "ellipsis",
        "text-background-color": p.labelBg,
        "text-background-opacity": 0.85,
        "text-background-padding": 2,
        "text-background-shape": "roundrectangle",
        "min-zoomed-font-size": 7,
        "underlay-color": p.live,
        "underlay-opacity": 0,
        "underlay-padding": 7,
        "underlay-shape": "ellipse",
        // No transitions: while one runs, the whole chart is redrawn every
        // frame -- with hundreds of agents starting and stopping, that was
        // nearly always, and half a phone's time. The pulse below switches.
      },
    },
    { selector: 'node[role = "ceo"]', style: { "font-size": 13, "font-weight": 600 } },
    { selector: 'node[role = "manager"]', style: { "font-size": 12, "font-weight": 600 } },
    {
      selector: 'node[kind = "cluster"]',
      style: {
        shape: "round-rectangle",
        "background-color": p.clusterBg,
        "background-opacity": 0.65,
        "border-width": 1,
        "border-color": p.clusterBorder,
        label: "data(label)",
        color: p.muted,
        "font-size": 11,
        "text-valign": "top",
        "text-halign": "center",
        "text-margin-y": -4,
        "min-zoomed-font-size": 6,
        padding: 16,
        "corner-radius": 14,
      },
    },
    // (The same padding pulsing or not: a change of size made every team box
    // around the node be measured again.)
    { selector: "node.live", style: { "underlay-opacity": 0.22, "underlay-padding": 11 } },
    { selector: "node.live.pulse", style: { "underlay-opacity": 0.42 } },
    { selector: "node.fresh", style: { "underlay-color": p.fresh, "underlay-opacity": 0.55, "underlay-padding": 12 } },
    { selector: "node.paused", style: { "border-style": "dashed", "border-width": 3, "border-color": p.muted } },
    {
      selector: "node.holds-selected",
      style: { "border-width": 3, "border-style": "dashed", "border-color": p.accent },
    },
    // Asked for the model, waiting in TaskGenie's queue for a slot.
    { selector: "node.queued", style: { "border-style": "dotted", "border-width": 3, "border-color": p.accent } },
    { selector: "node.fired", style: { opacity: 0.38 } },
    {
      selector: "node.collapsed",
      // Two-line label (name, then "+N in team") instead of an ellipsis.
      style: { "border-width": 4, "border-style": "double", "border-color": p.muted, "text-wrap": "wrap" },
    },
    {
      selector: "node.selected",
      style: {
        "border-width": 4,
        "border-color": p.accent,
        "underlay-color": p.accent,
        "underlay-opacity": 0.3,
        "underlay-padding": 9,
      },
    },
    {
      selector: "edge",
      style: {
        width: 1.3,
        "line-color": p.edge,
        "curve-style": "taxi",
        "taxi-direction": "downward",
        // Where the connector turns is decided by the layout (see layout()).
        "taxi-turn": "data(turn)",
        "taxi-turn-min-distance": 4,
        "target-arrow-shape": "none",
        opacity: 0.9,
      },
    },
    { selector: "edge.fired", style: { "line-style": "dashed", opacity: 0.35 } },
    // "Waits for" (await_results): from a lead to whoever it's blocked on.
    {
      selector: "edge.wait",
      style: {
        "curve-style": "bezier",
        "line-style": "dashed",
        "line-color": p.live,
        "target-arrow-shape": "triangle",
        "target-arrow-color": p.live,
        "arrow-scale": 0.9,
        width: 1.6,
        opacity: 0.85,
        "z-index": 5,
      },
    },
  ];
}

/** Add or remove a class only if that changes anything. */
function setClass(ele, cls, on) {
  if (ele.hasClass(cls) !== on) ele.toggleClass(cls, on);
}

export class OrgGraph {
  constructor(container, { onSelect, onHover, onToggleCluster }) {
    this.container = container;
    this.onSelect = onSelect;
    this.onHover = onHover;
    this.onToggleCluster = onToggleCluster;
    this.structureKey = "";
    this.rootId = null;
    this.autoFit = true;
    this.seen = new Set();
    this.cy = cytoscape({
      container,
      elements: [],
      style: stylesheet(),
      minZoom: 0.04,
      maxZoom: 2.5,
      boxSelectionEnabled: false,
      autoungrabify: true,
      selectionType: "single",
      // Every change repaints the whole canvas: at a phone's 3x that's 2.25
      // times the pixels of 2x, for no difference you can see at this size.
      pixelRatio: Math.min(window.devicePixelRatio || 1, 2),
    });
    const cy = this.cy;
    cy.on("tap", 'node[kind = "agent"]', (ev) => this.onSelect(ev.target.data("agentId")));
    cy.on("dbltap", "node", (ev) => {
      const n = ev.target;
      const mid = n.data("kind") === "cluster" ? n.data("managerId") : n.data("agentId");
      if (mid && (n.data("kind") === "cluster" || n.data("hasTeam"))) this.onToggleCluster(mid);
    });
    cy.on("mouseover", 'node[kind = "agent"]', (ev) => {
      const pos = ev.target.renderedPosition();
      this.onHover({ id: ev.target.data("agentId"), x: pos.x, y: pos.y });
    });
    cy.on("mouseout", 'node[kind = "agent"]', () => this.onHover(null));
    cy.on("viewport", () => this.onHover(null));
    // Any manual pan / zoom stops auto-fitting.
    cy.on("dragpan pinchzoom scrollzoom", () => (this.autoFit = false));
    container.addEventListener("wheel", () => (this.autoFit = false), { passive: true });
    this.pulseOn = false;
    this.pulseTimer = setInterval(() => {
      if (document.hidden) return; // (a repaint nobody sees)
      this.pulseOn = !this.pulseOn;
      cy.batch(() => cy.nodes(".live").toggleClass("pulse", this.pulseOn));
    }, 650);
    // When the canvas changes size (the inspector opens, a prompt card
    // docks below, the window is resized) Cytoscape keeps the top-left
    // corner fixed, so content would slide out on the right / bottom.
    // Re-fit if we're auto-fitting; otherwise keep the same point centred.
    this.lastSize = { w: container.clientWidth, h: container.clientHeight };
    this.resizeObserver = new ResizeObserver(() => {
      const prev = this.lastSize;
      const zoom = cy.zoom();
      const pan = cy.pan();
      const center = prev.w && prev.h
        ? { x: (prev.w / 2 - pan.x) / zoom, y: (prev.h / 2 - pan.y) / zoom }
        : null;
      cy.resize();
      const w = container.clientWidth;
      const h = container.clientHeight;
      this.lastSize = { w, h };
      // A big change of shape (a phone rotated) can call for another wrap
      // width; small ones (the inspector opening) keep the layout stable.
      if (this.lastTree && w && h) {
        const current = this._score(this.lastTree, this.layoutWrap);
        const best = this._chooseLayout(this.lastTree);
        if (best.wrap !== this.layoutWrap && best.zoom > current.zoom * 1.2) {
          this.layoutWrap = best.wrap;
          this._applyPositions(this.lastTree, best.result);
          return;
        }
      }
      if (this.autoFit) this.fit(false);
      else if (center) cy.pan({ x: w / 2 - center.x * zoom, y: h / 2 - center.y * zoom });
    });
    this.resizeObserver.observe(container);
    this.themeQuery = window.matchMedia("(prefers-color-scheme: dark)");
    this.onTheme = () => this.restyle();
    this.themeQuery.addEventListener?.("change", this.onTheme);
  }

  destroy() {
    // Anything still scheduled (a refit on the next frame, a store update
    // in flight) must find the graph gone, not call a destroyed Cytoscape.
    this.destroyed = true;
    clearInterval(this.pulseTimer);
    clearTimeout(this.fitTimer);
    clearTimeout(this.syncTimer);
    this.resizeObserver.disconnect();
    this.themeQuery.removeEventListener?.("change", this.onTheme);
    this.cy.destroy();
  }

  restyle() {
    if (this.destroyed) return;
    this.cy.style(stylesheet());
    this.lastColorKey = null;
    // Node colours are data set by sync (from the theme's palette): redo
    // them now, or they keep the old theme until the next update.
    if (this.lastSync) this.sync(...this.lastSync);
  }

  /** The canvas area the chart may use: below the floating toolbar, minus a margin. */
  _area() {
    const cy = this.cy;
    const tools = this.container.parentElement?.querySelector(".graph-tools");
    const top = tools
      ? Math.max(0, tools.getBoundingClientRect().bottom - this.container.getBoundingClientRect().top)
      : 0;
    // ...and of a prompt card floating over its right side (short, wide
    // windows).
    let right = 0;
    const card = this.container.closest(".main")?.querySelector(":scope > .prompt");
    if (card && getComputedStyle(card).position === "absolute") {
      const box = this.container.getBoundingClientRect();
      right = Math.max(0, box.right - card.getBoundingClientRect().left + 8);
    }
    const w = Math.max(cy.width() - right, 1);
    const h = Math.max(cy.height() - top, 1);
    // A fixed margin would swallow a short canvas (e.g. above a docked prompt).
    const pad = Math.min(48, Math.max(10, Math.min(w, h) * 0.08));
    return { top, w, h, pad };
  }

  /** The zoom a fit would reach with `tree` laid out at wrap width `wrap`. */
  _score(tree, wrap) {
    const result = layout(tree, wrap);
    const area = this._area();
    // Node labels hang below the boxes; allow for them.
    const zoom = Math.min(
      1,
      (area.w - 2 * area.pad) / Math.max(result.w, 1),
      (area.h - 2 * area.pad) / Math.max(result.h + 30, 1),
    );
    return { wrap, result, zoom };
  }

  _chooseLayout(tree) {
    let best = null;
    for (const wrap of WRAP_WIDTHS) {
      const scored = this._score(tree, wrap);
      if (!best || scored.zoom > best.zoom * 1.05) best = scored;
    }
    return best;
  }

  fit(animate = true) {
    if (this.destroyed) return;
    this.autoFit = true;
    const cy = this.cy;
    const eles = cy.elements();
    if (!eles.length) return;
    // Fit, but never blow a small org chart up past 100%.
    const bb = eles.boundingBox();
    const { top, w, h, pad } = this._area();
    const zoom = Math.min(1, (w - 2 * pad) / Math.max(bb.w, 1), (h - 2 * pad) / Math.max(bb.h, 1));
    const z = Math.max(cy.minZoom(), zoom);
    const pan = { x: w / 2 - z * (bb.x1 + bb.w / 2), y: top + h / 2 - z * (bb.y1 + bb.h / 2) };
    if (animate) cy.animate({ zoom: z, pan, duration: 300 });
    else cy.viewport({ zoom: z, pan });
  }

  /** The agent's node, or its nearest ancestor's if it's in a collapsed team. */
  _shownNode(agentId) {
    let id = agentId;
    while (id) {
      const node = this.cy.getElementById(`a:${id}`);
      if (node.length) return node;
      id = this.parents?.get(id);
    }
    return this.cy.collection();
  }

  focus(agentId) {
    if (this.destroyed) return;
    const node = this._shownNode(agentId);
    if (!node.length) return;
    this.autoFit = false;
    this.cy.animate({ center: { eles: node }, zoom: Math.max(this.cy.zoom(), 0.85), duration: 350 });
  }

  /** Move agents to their places (animated for ones already on the canvas). */
  _applyPositions(tree, { positions, turns }) {
    const cy = this.cy;
    // Connector turn points, as a distance below the parent node's bottom.
    for (const [id, turnY] of turns) {
      const edge = cy.getElementById(`e:${id}`);
      const parentId = tree.parent.get(id);
      const src = positions.get(parentId);
      if (!edge.length || !src) continue;
      const half = (SIZE[tree.role.get(parentId)] || SIZE.worker) / 2;
      const turn = Math.max(4, Math.round(turnY - (src.y + half)));
      if (edge.data("turn") !== turn) edge.data("turn", turn);
    }
    for (const id of tree.order) {
      const node = cy.getElementById(`a:${id}`);
      const pos = positions.get(id);
      if (!node.length || !pos) continue;
      const cur = node.position();
      if (Math.abs(cur.x - pos.x) > 0.5 || Math.abs(cur.y - pos.y) > 0.5) {
        if (node.data("_placed")) node.animate({ position: pos }, { duration: 260 });
        else node.position(pos);
      }
      node.data("_placed", true);
    }
    if (this.autoFit) {
      // Fit now, and again once moved nodes finish animating to their new
      // places (until then the bounding box is still the old one).
      requestAnimationFrame(() => this.autoFit && this.fit(false));
      clearTimeout(this.fitTimer);
      this.fitTimer = setTimeout(() => this.autoFit && this.fit(true), 320);
    }
  }

  /**
   * Bring the canvas in line with `agents` (Map id -> summary).
   * opts: {rootId, live: Set, queued: Map (id -> place in the model queue),
   *        selected, showFired, showWaits, collapsed: Set}
   */
  /** Bring the chart up to date -- at most every SYNC_MS: with hundreds of
   *  agents updates come 10 times a second, and each one repainted the
   *  whole canvas (a third of a phone's time). The first after a quiet spell
   *  is drawn at once (a tap shows at once), the rest catch up together. */
  sync(agents, opts) {
    if (this.destroyed) return;
    this.lastSync = [agents, opts];
    const wait = (this.syncedAt || 0) + SYNC_MS - performance.now();
    if (wait <= 0 && !this.syncTimer) {
      this._syncNow(agents, opts);
      return;
    }
    if (!this.syncTimer) {
      this.syncTimer = setTimeout(() => {
        this.syncTimer = null;
        if (!this.destroyed && this.lastSync) this._syncNow(...this.lastSync);
      }, Math.max(wait, 0));
    }
  }

  _syncNow(agents, opts) {
    this.syncedAt = performance.now();
    const cy = this.cy;
    const colors = palette().status;
    if (opts.rootId !== this.rootId) {
      cy.elements().remove();
      this.structureKey = "";
      this.seen = new Set();
      this.rootId = opts.rootId;
      this.autoFit = true;
    }
    const tree = buildTree(agents, opts);
    const now = Date.now() / 1000;

    // -- structure: which nodes/clusters/edges exist, and their parents --
    if (tree.key !== this.structureKey) {
      this.structureKey = tree.key;
      const chosen = this._chooseLayout(tree);
      this.layoutWrap = chosen.wrap;
      this.lastTree = tree;
      const positions = chosen.result.positions;
      const wanted = new Map(); // element id -> {group, data}
      for (const id of tree.order) {
        const a = agents.get(id);
        const parentCluster = tree.parentCluster.get(id) || null;
        if (tree.clusters.has(id)) {
          wanted.set(`c:${id}`, {
            group: "nodes",
            data: { id: `c:${id}`, kind: "cluster", managerId: id, parent: parentCluster, label: "" },
          });
        }
        wanted.set(`a:${id}`, {
          group: "nodes",
          data: {
            id: `a:${id}`,
            kind: "agent",
            agentId: id,
            role: a.role,
            size: SIZE[a.role] || SIZE.worker,
            shape: SHAPE[a.role] || "ellipse",
            parent: tree.clusters.has(id) ? `c:${id}` : parentCluster,
            // A collapsed manager still has a team (its members are just not
            // drawn), so double-clicking it must expand it again.
            hasTeam: (tree.children.get(id) || []).length > 0 || tree.collapsedCounts.has(id),
            color: colors[a.status] || colors.idle,
            label: a.name,
          },
          position: positions.get(id),
        });
        const parentId = tree.parent.get(id);
        // Connectors only to the leads of expanded teams: a single
        // member's box already shows whose it is, and hundreds of such
        // edges are just clutter.
        if (parentId && (tree.children.get(id) || []).length > 0) {
          wanted.set(`e:${id}`, {
            group: "edges",
            data: { id: `e:${id}`, source: `a:${parentId}`, target: `a:${id}`, turn: 22 },
          });
        }
      }
      cy.batch(() => {
        cy.elements().forEach((ele) => {
          // Wait arrows are kept in step by _syncWaits.
          if (!wanted.has(ele.id()) && !ele.hasClass("wait")) ele.remove();
        });
        // Parents before children so `parent` references resolve.
        for (const [eid, spec] of wanted) {
          if (spec.group !== "nodes" || !eid.startsWith("c:")) continue;
          this._ensureNode(eid, spec);
        }
        for (const [eid, spec] of wanted) {
          if (spec.group !== "nodes" || !eid.startsWith("a:")) continue;
          this._ensureNode(eid, spec);
        }
        for (const [eid, spec] of wanted) {
          if (spec.group === "edges" && !cy.getElementById(eid).length) cy.add(spec);
        }
      });
      this._applyPositions(tree, chosen.result);
    }

    this.parents = new Map([...agents.values()].map((a) => [a.id, a.parent_id]));
    const holder = opts.selected ? this._shownNode(opts.selected).data("agentId") : null;

    // -- appearance: colours, labels, classes --
    cy.batch(() => {
      for (const id of tree.order) {
        const a = agents.get(id);
        const node = cy.getElementById(`a:${id}`);
        if (!node.length) continue;
        const collapsed = tree.collapsedCounts.get(id);
        let label = a.name;
        if (a.paused) label = `⏸ ${label}`;
        if (a.inbox_pending) label = `${label} ✉`;
        if (collapsed) label = `${label}\n+${collapsed} in team`;
        // Only real changes: Cytoscape restyles on every write, and this
        // runs for every agent on every update (10 times a second).
        const color = colors[a.status] || colors.idle;
        if (node.data("color") !== color) node.data("color", color);
        if (node.data("label") !== label) node.data("label", label);
        const queued = !!opts.queued?.has(id);
        setClass(node, "queued", queued && opts.live.has(id));
        setClass(node, "live", opts.live.has(id) && !queued);
        setClass(node, "paused", !!a.paused);
        setClass(node, "fired", a.status === "fired");
        setClass(node, "collapsed", !!collapsed);
        setClass(node, "selected", opts.selected === id);
        // The selected agent is inside this collapsed team.
        setClass(node, "holds-selected", holder === id && opts.selected !== id);
        const fresh = now - (a.spawn_ts || 0) < 1.6;
        setClass(node, "fresh", fresh && !this.seen.has(id));
        if (!fresh) this.seen.add(id);
        const edge = cy.getElementById(`e:${id}`);
        if (edge.length) setClass(edge, "fired", a.status === "fired");
        if (tree.clusters.has(id)) {
          const cluster = cy.getElementById(`c:${id}`);
          const text = clusterLabel(a, tree, agents);
          if (cluster.data("label") !== text) cluster.data("label", text);
        }
      }
      this._syncWaits(agents, opts);
    });
  }

  /** Dashed arrows from each agent blocked in await_results to the agents
   *  it's still waiting on (or their collapsed team's lead). */
  _syncWaits(agents, opts) {
    const cy = this.cy;
    const wanted = new Map();
    if (opts.showWaits) {
      for (const [id, a] of agents) {
        if (!a.waiting_on?.length || !cy.getElementById(`a:${id}`).length) continue;
        for (const t of a.waiting_on) {
          const target = agents.get(t);
          if (!target || target.status === "done" || target.status === "fired") continue;
          let shown = t;
          while (shown && !cy.getElementById(`a:${shown}`).length) shown = agents.get(shown)?.parent_id;
          if (!shown || shown === id) continue;
          wanted.set(`w:${id}>${shown}`, { source: `a:${id}`, target: `a:${shown}` });
        }
      }
    }
    cy.edges(".wait").forEach((e) => {
      if (!wanted.has(e.id())) e.remove();
    });
    for (const [eid, ends] of wanted) {
      if (!cy.getElementById(eid).length) {
        cy.add({ group: "edges", classes: "wait", data: { id: eid, ...ends, turn: 0 } });
      }
    }
  }

  _ensureNode(eid, spec) {
    const cy = this.cy;
    const existing = cy.getElementById(eid);
    if (!existing.length) {
      cy.add({ group: "nodes", data: spec.data, position: spec.position });
      return;
    }
    const wantParent = spec.data.parent || null;
    const haveParent = existing.data("parent") || null;
    if (wantParent !== haveParent) existing.move({ parent: wantParent });
    for (const key of ["shape", "size", "hasTeam"]) {
      if (existing.data(key) !== spec.data[key]) existing.data(key, spec.data[key]);
    }
  }
}

function clusterLabel(manager, tree, agents) {
  // Everyone in the team, including members of collapsed sub-teams.
  const members = tree.allMembers(manager.id);
  let working = 0, done = 0, stuck = 0;
  for (const id of members) {
    const s = agents.get(id)?.status;
    if (s === "working") working++;
    else if (s === "done") done++;
    else if (s === "blocked" || s === "error" || s === "asking") stuck++;
  }
  const parts = [`${members.length} ${members.length === 1 ? "agent" : "agents"}`];
  if (working) parts.push(`${working} working`);
  if (done) parts.push(`${done} done`);
  if (stuck) parts.push(`${stuck} need attention`);
  return `${clip(manager.name, 40)} team · ${parts.join(" · ")}`;
}

// -- tree + layout ---------------------------------------------------------------

function buildTree(agents, opts) {
  const visible = (a) => a && (opts.showFired || a.status !== "fired");
  const children = new Map();
  const parent = new Map();
  let root = opts.rootId && agents.has(opts.rootId) ? opts.rootId : null;
  for (const a of agents.values()) {
    if (!a.parent_id || !agents.has(a.parent_id)) {
      if (!root) root = a.id;
    }
  }
  // Children in hire order (the server keeps `children` ordered).
  for (const a of agents.values()) {
    const kids = (a.children || []).filter((cid) => agents.has(cid));
    children.set(a.id, kids);
  }
  const order = [];
  const placed = new Set(); // (order, for lookups: hundreds of agents)
  const clusters = new Set();
  const parentCluster = new Map();
  const collapsedCounts = new Map();
  const descendants = new Map();
  const role = new Map();
  const visibleKids = new Map();
  const keyParts = [];

  const countAll = (id) => {
    let n = 0;
    for (const c of children.get(id) || []) {
      if (!visible(agents.get(c))) continue;
      n += 1 + countAll(c);
    }
    return n;
  };

  const walk = (id, clusterOfParent) => {
    const a = agents.get(id);
    if (!visible(a)) return [];
    order.push(id);
    placed.add(id);
    role.set(id, a.role);
    if (clusterOfParent) parentCluster.set(id, clusterOfParent);
    const kids = (children.get(id) || []).filter((c) => visible(agents.get(c)));
    const all = [];
    if (opts.collapsed.has(id) && kids.length) {
      collapsedCounts.set(id, countAll(id));
      visibleKids.set(id, []);
    } else {
      visibleKids.set(id, kids);
      if (kids.length) clusters.add(id);
      for (const c of kids) {
        parent.set(c, id);
        all.push(c, ...walk(c, `c:${id}`));
      }
    }
    descendants.set(id, all);
    keyParts.push(`${id}<${(visibleKids.get(id) || []).join(",")}>${collapsedCounts.get(id) || ""}`);
    return all;
  };
  if (root) walk(root, null);
  // Orphans (parent unknown to this projection) get their own root rows.
  for (const a of agents.values()) {
    if (!placed.has(a.id) && visible(a) && !parent.has(a.id) && a.id !== root) {
      if (!a.parent_id || !agents.has(a.parent_id)) walk(a.id, null);
    }
  }
  // Every (non-hidden) member under `id`, collapsed sub-teams included.
  const memberCache = new Map();
  const allMembers = (id) => {
    if (!memberCache.has(id)) {
      const out = [];
      for (const c of children.get(id) || []) {
        if (!visible(agents.get(c))) continue;
        out.push(c, ...allMembers(c));
      }
      memberCache.set(id, out);
    }
    return memberCache.get(id);
  };
  return {
    root,
    order,
    children: visibleKids,
    parent,
    clusters,
    parentCluster,
    collapsedCounts,
    descendants,
    allMembers,
    role,
    key: keyParts.join("|") + `#${root}`,
  };
}

function leafCols(n) {
  if (n <= 4) return n;
  return Math.min(8, Math.ceil(Math.sqrt(n * 2.4)));
}

/**
 * Absolute centre positions for every visible agent.
 *
 * A team box has its manager on top and, below it, a grid of its single
 * members -- workers, and managers whose team is collapsed (or not hired
 * yet) -- followed by its expanded sub-teams, side by side and top-aligned,
 * wrapping onto more rows at `wrapW` (less the box padding at each level of
 * nesting). When a row holds an expanded sub-team, the grid drops by PAD so
 * all the team leads' nodes line up.
 *
 * Connectors run only to the leads of expanded sub-teams (a single member's
 * box already says whose it is) and never through other members: with
 * one row the manager sits centred above it and each connector turns in the
 * gap just above the row; with several rows the manager moves to a gutter
 * on the left, the rows are indented past it, and each connector runs down
 * the gutter and turns in the gap above its own row.
 *
 * Returns {positions, turns, w, h}: centre per agent id, the y at which the
 * connector to each team lead turns, and the overall size.
 */
function layout(tree, wrapW) {
  const sizes = new Map();
  const isLeaf = (id) => !(tree.children.get(id) || []).length;

  const wrapRows = (items, avail) => {
    const rows = [];
    let row = [];
    let rowW = 0;
    const flush = () => {
      const offset = row.some((it) => it.kind === "team") ? PAD - 2 : 0;
      const h = Math.max(...row.map((it) => it.h + (it.kind === "team" ? 0 : offset)));
      rows.push({ items: row, w: rowW, h, offset });
      row = [];
      rowW = 0;
    };
    for (const it of items) {
      if (row.length && rowW + GAP + it.w > avail) flush();
      rowW += (row.length ? GAP : 0) + it.w;
      row.push(it);
    }
    if (row.length) flush();
    return rows;
  };

  const measure = (id, avail) => {
    const kids = tree.children.get(id) || [];
    if (!kids.length) {
      sizes.set(id, { w: CELL_W, h: CELL_H, leaf: true });
      return sizes.get(id);
    }
    const leaves = kids.filter(isLeaf);
    const blocks = kids.filter((k) => !isLeaf(k));
    // Sub-teams get at most avail - 2*PAD, which also leaves room for the
    // gutter (GUTTER <= 2*PAD) if this team ends up with several rows.
    for (const b of blocks) measure(b, Math.max(CELL_W, avail - 2 * PAD));
    const items = (cols) => {
      const out = [];
      if (leaves.length) {
        out.push({ kind: "grid", cols, w: cols * CELL_W, h: Math.ceil(leaves.length / cols) * CELL_H });
      }
      for (const b of blocks) {
        const sz = sizes.get(b);
        out.push({ kind: "team", id: b, w: sz.w, h: sz.h });
      }
      return out;
    };
    const colsFor = (width) => Math.max(1, Math.min(leafCols(leaves.length), Math.floor(width / CELL_W)));
    let gutter = 0;
    let rows = wrapRows(items(colsFor(avail)), avail);
    if (rows.length > 1) {
      gutter = GUTTER;
      rows = wrapRows(items(colsFor(avail - gutter)), avail - gutter);
    }
    const innerW = Math.max(CELL_W, gutter + Math.max(...rows.map((r) => r.w)));
    const rowsH = rows.reduce((h, r) => h + r.h, 0) + GAP * Math.max(0, rows.length - 1);
    sizes.set(id, { w: innerW + 2 * PAD, h: PAD + CELL_H + rowsH + PAD / 2, rows, leaves, gutter });
    return sizes.get(id);
  };

  const positions = new Map();
  const turns = new Map();
  const place = (id, x, y) => {
    const s = sizes.get(id);
    if (s.leaf) {
      positions.set(id, { x: x + CELL_W / 2, y: y + CELL_H / 2 - 12 });
      return;
    }
    const cx = s.gutter ? x + PAD + s.gutter / 2 : x + s.w / 2;
    positions.set(id, { x: cx, y: y + PAD + CELL_H / 2 - 14 });
    let ry = y + PAD + CELL_H;
    s.rows.forEach((r, ri) => {
      // Just under the manager's label for the first row; mid-gap after.
      const turnY = ri === 0 ? ry - 12 : ry - GAP / 2;
      let sx = s.gutter ? x + PAD + s.gutter : x + s.w / 2 - r.w / 2;
      for (const it of r.items) {
        if (it.kind === "grid") {
          s.leaves.forEach((wid, i) => {
            const col = i % it.cols;
            const rowI = Math.floor(i / it.cols);
            positions.set(wid, {
              x: sx + col * CELL_W + CELL_W / 2,
              y: ry + r.offset + rowI * CELL_H + CELL_H / 2 - 12,
            });
          });
        } else {
          turns.set(it.id, turnY);
          place(it.id, sx, ry + (it.kind === "team" ? 0 : r.offset));
        }
        sx += it.w + GAP;
      }
      ry += r.h + GAP;
    });
  };

  // Root plus any orphan roots, side by side.
  const roots = tree.order.filter((id) => !tree.parent.has(id));
  let x = 0;
  let h = 0;
  for (const r of roots) {
    const s = measure(r, Math.max(CELL_W, wrapW - 2 * PAD));
    place(r, x, 0);
    x += s.w + GAP * 2;
    h = Math.max(h, s.h);
  }
  return { positions, turns, w: Math.max(0, x - GAP * 2), h };
}
