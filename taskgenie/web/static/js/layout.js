// The org chart's layout: who is drawn, and where. No drawing here (see
// graph.js), and nothing but plain data in and out.
//
// Teams are nested cards: a header with the team's lead, the lead's own people
// as a grid of tiles, then its leads' cards. Cards are packed to fill the
// shape of the view, so a company of thousands is one screen, not a strip
// thirty screens tall.

// Sizes in chart units: pixels at 100%.
const ROOMY = { cellW: 188, cellH: 44, gap: 8, pad: 12, cardGap: 14, band: 56, minInner: 240, foldW: 240, foldH: 60 };
const DENSE = { cellW: 132, cellH: 24, gap: 5, pad: 9, cardGap: 12, band: 34, minInner: 170, foldW: 170, foldH: 44 };
// Up to this many agents on the chart, and while they're readable that way,
// tiles have room for what each is doing.
const ROOMY_UP_TO = 60;
const ROOMY_ZOOM = 0.8;
// Names stay readable with the whole company in view: headers grow as the
// chart shrinks, to be this tall on screen (up to so much on the chart) --
// the company's and its departments' [0], and the teams' below [1]. When even
// the tallest is too small to read, a team's is just a slim strip.
const BANDS = [
  { screen: 18, max: 130 },
  { screen: 11, max: 60 },
];

/**
 * The agents to draw, as a tree.
 * opts: {rootId, showFired, collapsed: Set}
 */
export function buildTree(agents, opts) {
  const visible = (a) => a && (opts.showFired || a.status !== "fired");
  const children = new Map(); // id -> the kids drawn (hire order)
  const parent = new Map();
  const folded = new Map(); // collapsed lead -> agents under it
  const order = [];
  const roots = [];
  const key = [];
  const under = (id) => {
    let n = 0;
    const stack = [id];
    while (stack.length) {
      for (const c of agents.get(stack.pop())?.children || []) {
        if (!visible(agents.get(c))) continue;
        n++;
        stack.push(c);
      }
    }
    return n;
  };
  const walk = (id, depth) => {
    order.push(id);
    const kids = (agents.get(id).children || []).filter((c) => visible(agents.get(c)));
    if (kids.length && opts.collapsed.has(id)) {
      folded.set(id, under(id));
      children.set(id, []);
      key.push(`${id}+`);
      return;
    }
    children.set(id, kids);
    key.push(`${id}<`);
    for (const c of kids) {
      parent.set(c, id);
      walk(c, depth + 1);
    }
    key.push(">");
  };
  const top = (id) => {
    if (!visible(agents.get(id)) || children.has(id)) return;
    roots.push(id);
    walk(id, 0);
  };
  if (opts.rootId && agents.has(opts.rootId)) top(opts.rootId);
  // (An agent whose manager this tab doesn't know gets a place of its own.)
  for (const a of agents.values()) if (!a.parent_id || !agents.has(a.parent_id)) top(a.id);
  return { roots, order, children, parent, folded, key: key.join(" ") };
}

/** Place `items` ({w, h}) in a strip `width` wide, each where it ends up
 *  highest (then leftmost), in order: cards of one size line up in rows, the
 *  rest fill in. Returns {at: [{x, y}], w, h}. */
function pack(items, width, gap) {
  let line = [{ x: 0, y: 0, w: width + gap }]; // the free edge, left to right
  const at = [];
  let w = 0;
  let h = 0;
  for (const it of items) {
    const need = it.w + gap;
    let best = null;
    for (let i = 0; i < line.length; i++) {
      const x = line[i].x;
      if (x + need > width + gap + 0.01) break;
      let y = 0;
      for (let j = i; j < line.length && line[j].x < x + need - 0.01; j++) y = Math.max(y, line[j].y);
      if (!best || y < best.y - 0.01) best = { x, y };
    }
    if (!best) best = { x: 0, y: Math.max(...line.map((s) => s.y)) }; // (wider than the strip)
    at.push(best);
    w = Math.max(w, best.x + it.w);
    h = Math.max(h, best.y + it.h);
    const end = best.x + need;
    const next = [];
    for (const s of line) {
      if (s.x + s.w <= best.x + 0.01 || s.x >= end - 0.01) {
        next.push(s);
        continue;
      }
      if (s.x < best.x) next.push({ x: s.x, y: s.y, w: best.x - s.x });
      if (s.x + s.w > end) next.push({ x: end, y: s.y, w: s.x + s.w - end });
    }
    next.push({ x: best.x, y: best.y + it.h + gap, w: need });
    line = next.sort((a, b) => a.x - b.x);
  }
  return { at, w, h };
}

/**
 * Where everything goes, in a view of `view.w` x `view.h` pixels.
 *
 * `last` (what an earlier call returned): a team keeps the shape it has while
 * that's nearly as good as the best one, so a hire doesn't reshuffle the
 * company.
 *
 * Returns {boxes: Map id -> {x, y, w, h, kind, band, depth}, w, h, dense,
 * zoom, shapes, bands}: kind "card" (a lead and its team; `band` its header's
 * height), "fold" (a collapsed team) or "tile"; `zoom` is what fits it all.
 */
export function layout(tree, view, last = null) {
  const roomy = last && last.dense ? { upTo: ROOMY_UP_TO * 0.75, zoom: ROOMY_ZOOM * 1.1 } : { upTo: ROOMY_UP_TO, zoom: ROOMY_ZOOM };
  if (tree.order.length <= roomy.upTo) {
    const done = settle(tree, view, ROOMY, last && !last.dense ? last : null);
    if (done.zoom >= roomy.zoom) return { ...done, dense: false };
  }
  return { ...settle(tree, view, DENSE, last?.dense ? last : null), dense: true };
}

/** `arrange`, with headers as tall as they need to be: that depends on how far
 *  the chart shrinks, which depends on the headers. A few rounds settle it. */
function settle(tree, view, size, last) {
  let bands = last?.bands || [size.band, size.band];
  let done = null;
  for (let round = 0; round < 3; round++) {
    done = arrange(tree, view, size, bands, last);
    const want = BANDS.map((b, i) => {
      const tall = b.screen / done.zoom;
      const slim = bands[i] < size.band;
      if (i && tall > b.max * (slim ? 1 : 1.2)) return size.band * 0.7;
      return Math.min(b.max, Math.max(size.band, tall));
    });
    if (want.every((w, i) => Math.abs(w - bands[i]) / bands[i] < 0.15)) break;
    bands = want.map((w) => Math.round(w / 4) * 4);
  }
  return { ...done, bands };
}

function arrange(tree, view, size, bands, last) {
  const shapes = new Map(); // id -> the inner width chosen (see `last`)
  const measured = new Map();
  const aspect = Math.min(3, Math.max(0.4, view.w / Math.max(1, view.h)));
  const cardAspect = Math.min(1.8, Math.max(0.8, Math.sqrt(aspect) * 1.2));
  // How much of the view a box of this shape would waste.
  const cost = (w, h, want) => w * h * (1 + 0.4 * Math.abs(Math.log(w / h / want)));
  const zoomFor = (w, h) => Math.min(1, view.w / Math.max(1, w), view.h / Math.max(1, h));

  const grid = (n, cols) => {
    const rows = Math.ceil(n / cols);
    const w = Math.max(size.minInner, cols * (size.cellW + size.gap) - size.gap);
    return { cols, w, h: rows * (size.cellH + size.gap) - size.gap };
  };
  const squarest = (n, extra) => {
    let best = null;
    for (let cols = 1; cols <= Math.min(n, 40); cols++) {
      const g = grid(n, cols);
      g.cost = cost(g.w + extra.w, g.h + extra.h, cardAspect);
      if (!best || g.cost < best.cost) best = g;
    }
    return best;
  };

  /** The best way to fill a card (or the whole view) with `tiles` and `cards`:
   *  try some widths, with the tiles as a strip on top or as one more block. */
  const fill = (id, tiles, cards, extra, score) => {
    const was = last?.shapes?.get(id);
    const options = [];
    if (!cards.length) {
      for (let cols = 1; cols <= Math.min(tiles, 40); cols++) options.push({ width: cols, ...grid(tiles, cols) });
    } else {
      const least = Math.max(size.minInner, ...cards.map((c) => c.w));
      let area = tiles * (size.cellW + size.gap) * (size.cellH + size.gap);
      for (const c of cards) area += (c.w + size.cardGap) * (c.h + size.cardGap);
      const ideal = Math.sqrt(area * (id === null ? aspect : cardAspect));
      const widths = new Set([least]);
      for (let f = 0.6; f <= 2; f *= 1.09) widths.add(Math.max(least, Math.round(ideal * f)));
      if (was) widths.add(Math.max(least, was));
      for (const width of widths) {
        const strips = tiles ? [grid(tiles, Math.max(1, Math.floor((width + size.gap) / (size.cellW + size.gap)))), squarest(tiles, { w: 0, h: 0 })] : [null];
        for (const g of strips) {
          if (g && g.w > width + 0.01) continue;
          const packed = pack(g ? [g, ...cards] : cards, width, size.cardGap);
          options.push({ width, cols: g?.cols, at: packed.at, w: Math.max(size.minInner, packed.w), h: packed.h });
        }
      }
    }
    let best = null;
    let kept = null;
    for (const o of options) {
      o.score = score(o.w + extra.w, o.h + extra.h);
      if (!best || o.score < best.score) best = o;
      if (was !== undefined && o.width === was && (!kept || o.score < kept.score)) kept = o;
    }
    if (kept && kept.score <= best.score * 1.12) best = kept;
    shapes.set(id, best.width);
    return best;
  };

  const measure = (id, depth) => {
    const kids = tree.children.get(id) || [];
    const isTile = (k) => !(tree.children.get(k) || []).length && !tree.folded.has(k);
    const tiles = kids.filter(isTile);
    const cards = kids.filter((k) => !isTile(k)).map((k) => (tree.folded.has(k) ? fold(k, depth + 1) : measure(k, depth + 1)));
    const band = bands[depth <= 1 ? 0 : 1];
    const extra = { w: 2 * size.pad, h: band + size.pad };
    const score = depth === 0 && tree.roots.length === 1 ? (w, h) => 1 / zoomFor(w, h) + (w * h) / 1e12 : (w, h) => cost(w, h, cardAspect);
    const best = fill(id, tiles.length, cards, extra, score);
    const m = { id, kind: "card", depth, band, tiles, cards, best, w: best.w + extra.w, h: best.h + extra.h };
    measured.set(id, m);
    return m;
  };
  const fold = (id, depth) => ({ id, kind: "fold", depth, w: size.foldW, h: size.foldH });
  const tile = (id, depth) => ({ id, kind: "tile", depth, w: size.cellW, h: size.cellH });

  const boxes = new Map();
  const place = (m, x, y) => {
    boxes.set(m.id, { x, y, w: m.w, h: m.h, kind: m.kind, band: m.band || 0, depth: m.depth });
    if (m.kind !== "card") return;
    const ix = x + size.pad;
    const iy = y + m.band;
    const { best } = m;
    const at = best.at ? best.at.slice() : [];
    if (m.tiles.length) {
      const g = best.at ? at.shift() : { x: 0, y: 0 };
      // (Few of them: they share the width there is.)
      const wide = best.at ? size.cellW : (best.w + size.gap) / best.cols - size.gap;
      m.tiles.forEach((id, i) => {
        boxes.set(id, {
          x: ix + g.x + (i % best.cols) * (wide + size.gap),
          y: iy + g.y + Math.floor(i / best.cols) * (size.cellH + size.gap),
          w: wide, h: size.cellH, kind: "tile", band: 0, depth: m.depth + 1,
        });
      });
    }
    m.cards.forEach((c, i) => place(c, ix + at[i].x, iy + at[i].y));
  };

  const tops = tree.roots.map((id) =>
    tree.folded.has(id) ? fold(id, 0) : (tree.children.get(id) || []).length ? measure(id, 0) : tile(id, 0));
  let w = 0;
  let h = 0;
  if (tops.length === 1) {
    place(tops[0], 0, 0);
    ({ w, h } = tops[0]);
  } else if (tops.length) {
    const best = fill(null, 0, tops, { w: 0, h: 0 }, (bw, bh) => 1 / zoomFor(bw, bh) + (bw * bh) / 1e12);
    tops.forEach((m, i) => place(m, best.at[i].x, best.at[i].y));
    ({ w, h } = best);
  }
  return { boxes, w, h, zoom: zoomFor(w, h), shapes };
}
