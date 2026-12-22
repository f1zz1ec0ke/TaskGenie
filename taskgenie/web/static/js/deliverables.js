// The deliverables of a session as the page shows them: the CEO's list, and
// under each item what the managers who work on it have on theirs (plain data
// in and out; taskgenie/deliverables.py keeps the lists).

export const ITEM_STATE = {
  todo: { label: "To do", color: "var(--st-idle)" },
  active: { label: "In progress", color: "var(--st-working)" },
  blocked: { label: "Blocked", color: "var(--st-blocked)" },
  review: { label: "Awaiting review", color: "var(--st-asking)" },
  rework: { label: "Sent back", color: "var(--st-exhausted)" },
  stopped: { label: "Stopped", color: "var(--st-interrupted)" },
  done: { label: "Done", color: "var(--st-done)" },
  dropped: { label: "Dropped", color: "var(--st-fired)" },
};

/** A session's lists as the server sends them ({agent id: [item]}). */
export function readLists(lists) {
  return new Map(Object.entries(lists || {}).map(([owner, items]) => [owner, new Map(items.map((i) => [i.id, i]))]));
}

/** Put the items that changed into `lists`. */
export function mergeLists(lists, changed) {
  for (const [owner, items] of Object.entries(changed || {})) {
    if (!lists.has(owner)) lists.set(owner, new Map());
    for (const item of items) lists.get(owner).set(item.id, item);
  }
}

// What's open first, then what's done, then what was dropped.
const rank = (n) => (n.item?.state === "done" ? 1 : n.item?.state === "dropped" ? 2 : 0);
const inOrder = (nodes) => nodes.map((n, i) => [n, i]).sort(([a, i], [b, j]) => rank(a) - rank(b) || i - j).map(([n]) => n);

function tally(nodes) {
  const by = {};
  let later = 0;
  for (const { item } of nodes) {
    by[item.state] = (by[item.state] || 0) + 1;
    if (item.later && item.state !== "dropped") later++;
  }
  const dropped = by.dropped || 0;
  return { by, later, dropped, done: by.done || 0, total: nodes.length - dropped };
}

/**
 * {rows, sum}: the rows to show and the count of the CEO's items ({by: {state:
 * n}, done, total, later, dropped}). A row is {key, owner, item, parts: [row],
 * sum (of its parts), stuck (parts blocked, at any depth, while it's open)}; `item` is null
 * for the list of a manager that isn't working on anyone's item.
 */
export function deliverablesTree(lists, rootId) {
  const nodes = new Map();
  for (const [owner, items] of lists) {
    for (const item of items.values()) nodes.set(`${owner}/${item.id}`, { key: `${owner}/${item.id}`, owner, item, parts: [] });
  }
  const own = [];
  const loose = new Map();
  for (const node of nodes.values()) {
    const above = node.item.under && nodes.get(node.item.under.join("/"));
    if (above) above.parts.push(node);
    else if (node.owner === rootId) own.push(node);
    else if (loose.has(node.owner)) loose.get(node.owner).push(node);
    else loose.set(node.owner, [node]);
  }
  const finish = (node) => {
    node.parts = inOrder(node.parts);
    node.sum = tally(node.parts);
    node.stuck = 0;
    for (const p of node.parts) {
      finish(p);
      node.stuck += p.stuck + (p.item.state === "blocked" ? 1 : 0);
    }
    // (Accepted as it is, or not wanted: what's stuck below doesn't matter.)
    if (rank(node)) node.stuck = 0;
    return node;
  };
  const rows = inOrder(own).map(finish);
  const others = [...loose].filter(([, parts]) => parts.some((p) => p.item.state !== "dropped")).map(([owner, parts]) => finish({ key: owner, owner, item: null, parts }));
  return { rows: [...rows, ...others], sum: tally(own.length ? own : others.flatMap((o) => o.parts)) };
}

/** Everyone who works on a row: those its tasks went to and their teams. */
export function teamOf(row, agents) {
  const team = new Set();
  const add = (id) => {
    if (team.has(id) || !agents.has(id)) return;
    team.add(id);
    for (const c of agents.get(id).children || []) add(c);
  };
  for (const id of row.item ? row.item.agents || [] : [row.owner]) add(id);
  return team;
}

export function findRow(rows, key) {
  for (const row of rows) {
    const found = row.key === key ? row : findRow(row.parts, key);
    if (found) return found;
  }
  return null;
}
