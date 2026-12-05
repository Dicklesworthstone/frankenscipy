/**
 * Same call, side by side: eight everyday SciPy calls, each run here by the Rust that replaces it
 * on the inputs SciPy was recorded with. Each tile holds a square per returned value, coloured by
 * how closely it agrees with SciPy's; picking a tile shows the two programs side by side.
 */
import { call, decodeAll } from "../client/engine";
import { recorded } from "../client/data";
import { $, $$, embedded, fmt, sci, ulps } from "./lib";
import { tile, type TileResult, type TileSpec } from "./_surface-rosetta";

interface Out {
  name: string;
  values: number[];
  count?: boolean;
}
interface Rec {
  examples: Record<string, { inputs: Record<string, unknown>; outputs: Out[] }>;
}
interface Meta {
  id: string;
  crate: string;
  label: string;
  spec: TileSpec;
}

/** A value within 10^-DIGITS of its output's largest value counts as agreeing to DIGITS digits. */
const DIGITS = 14;

/**
 * Each value's bucket, a note per output and the tile's verdict. Agreement is read the way the diff
 * tests read it, against the output's scale: the largest difference over the largest value, so an
 * entry that is exactly zero on one side is measured against the rest of its output.
 */
function judge(spec: TileSpec, rec: Out[], live: number[][]): TileResult {
  const buckets: number[][] = [];
  const notes: string[] = [];
  let close = true;
  let identical = true;
  let tolerant = false;
  let fewest = Infinity;
  for (const o of spec.outs) {
    const ref = rec[o.k]!.values;
    const got = live[o.k] ?? [];
    if (o.count) {
      const same = got[0] === ref[0];
      buckets.push(ref.map((r, i) => (got[i] === r ? 0 : 3)));
      notes.push(same ? `same, ${fmt(ref[0]!)}` : `${fmt(got[0]!)} vs ${fmt(ref[0]!)}`);
      if (!same) close = identical = false;
      continue;
    }
    const scale = Math.max(...ref.map(Math.abs)) || 1;
    let worst = 0;
    buckets.push(
      ref.map((r, i) => {
        const v = got[i]!;
        if (ulps(v, r) === 0) return 0;
        const d = Math.abs(v - r);
        worst = Math.max(worst, Number.isNaN(d) ? Infinity : d);
        if (o.tol) return d <= o.tol.abs ? 2 : 3;
        return d <= scale * 10 ** -DIGITS ? 1 : 3;
      }),
    );
    if (worst === 0) {
      notes.push("same bits");
      continue;
    }
    identical = false;
    if (o.tol) {
      tolerant = true;
      const ok = worst <= o.tol.abs;
      if (!ok) close = false;
      notes.push(ok ? `within ${o.tol.label}` : `|Δ| ${sci(worst, 1)}`);
      continue;
    }
    const digits = Number.isFinite(worst) ? Math.min(16, Math.floor(-Math.log10(worst / scale))) : 0;
    if (digits < DIGITS) close = false;
    fewest = Math.min(fewest, digits);
    notes.push(digits > 0 ? `${digits} digits` : `|Δ| ${sci(worst, 1)}`);
  }
  const mark = close ? "✓ " : "";
  const summary: [string, string] = identical
    ? [`${mark}same bits`, "as SciPy"]
    : tolerant
      ? [`${mark}within the test’s`, "tolerances"]
      : fewest === Infinity
        ? [`${mark}same values`, "as SciPy"]
        : [`${mark}agrees with SciPy`, `to ${fewest} digits`];
  return { buckets, notes, summary };
}

export default async function mount(root: HTMLElement) {
  const meta = embedded<Meta[]>(root, "surface-rosetta");
  const board = $(root, ".ro-board");
  const panel = $(root, "#ro-panel");
  const tabs = $$<HTMLButtonElement>(root, ".ro-tile");
  const codes = $$(root, "[data-code]");
  const further = root.querySelector<HTMLElement>(".ro-key .k-umore");
  const rec = await recorded<Rec>("surface-rosetta");
  const results = new Map<string, TileResult>();
  const errors = new Map<string, string>();

  /** Each tile is drawn as tall as the tallest in its row of the board, so the rows line up. */
  let tall: number[] = [];
  const widthOf = () => Math.max(140, Math.round(tabs[0]!.clientWidth));
  /**
   * The tiles' width when the board was last drawn whole. The tiles are equal columns of the board
   * (01-surface.css), so their width changes only when the board's does, and then the resize
   * observer draws the board whole. A tile drawn on its own takes the width from here: reading it
   * from the page would lay the page out again after every tile written before it.
   */
  let tileWidth = 0;
  function draw(id: string, w = tileWidth || widthOf()) {
    const i = meta.findIndex((m) => m.id === id);
    const button = tabs[i]!;
    const svg = $<SVGSVGElement>(button, "svg");
    const t = tile(meta[i]!.spec, w, results.get(id) ?? null);
    svg.setAttribute("viewBox", `0 0 ${w} ${Math.max(tall[i] ?? 0, t.height)}`);
    svg.innerHTML = t.svg;
    const r = results.get(id);
    const said = r ? `${r.summary.join(" ")}; ${meta[i]!.spec.outs.map((o, k) => `${o.name}: ${r.notes[k]}`).join(", ")}` : "running";
    svg.setAttribute("aria-label", `${meta[i]!.label}, ${meta[i]!.spec.call}: ${errors.get(id) ?? said}`);
    if (errors.has(id)) svg.querySelectorAll(".ro-s").forEach((s, k) => (s.textContent = k ? "" : "fsci did not answer"));
  }
  const drawAll = () => {
    const w = widthOf();
    const cols = Math.max(1, Math.round(board.clientWidth / (tabs[0]!.offsetWidth + 4)));
    const own = meta.map((m) => tile(m.spec, w, null).height);
    tall = own.map((_, i) => Math.max(...own.slice(i - (i % cols), i - (i % cols) + cols)));
    tileWidth = w;
    meta.forEach((m) => draw(m.id, w));
  };

  function pick(id: string, focus = false) {
    tabs.forEach((t) => {
      const on = t.dataset.ex === id;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      if (on) {
        panel.setAttribute("aria-labelledby", t.id);
        if (focus) t.focus();
      }
    });
    for (const c of codes) c.hidden = c.dataset.code !== id;
  }
  for (const t of tabs) t.addEventListener("click", () => pick(t.dataset.ex!));
  board.addEventListener("keydown", (event) => {
    const i = tabs.findIndex((t) => t === document.activeElement);
    if (i < 0) return;
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    const to = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : step ? (i + step + tabs.length) % tabs.length : -1;
    if (to < 0) return;
    event.preventDefault();
    pick(tabs[to]!.dataset.ex!, true);
  });

  // The observer's first call draws the board at the width it is shown.
  let width = 0;
  new ResizeObserver(() => {
    if (!board.isConnected) return;
    const w = Math.round(board.clientWidth);
    if (w === width) return;
    width = w;
    drawAll();
  }).observe(board);

  // Every call runs once, in order, so the board fills in tile by tile.
  for (const m of meta) {
    const ex = rec.examples[m.id]!;
    const reply = await call("coverage.rosetta", { example: m.id, inputs: ex.inputs });
    if (!reply.ok) errors.set(m.id, `${m.crate} did not answer: ${reply.error ?? "no reply"}`);
    else {
      const live = (reply.outputs as { values: unknown[] }[]).map((o) => decodeAll(o.values));
      const r = judge(m.spec, ex.outputs, live);
      results.set(m.id, r);
      // The key names the last colour only when a value needs it.
      if (further && r.buckets.some((b) => b.includes(3))) further.hidden = false;
    }
    draw(m.id);
  }
}
