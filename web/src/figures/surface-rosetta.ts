/**
 * Same call, same answer: eight everyday SciPy calls, each run here by the Rust that replaces it on
 * the inputs SciPy was recorded with. Each tile holds a square per returned value, coloured by its
 * distance from SciPy's; picking a tile shows the two programs side by side.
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

/** Above this many ulps, or with an exact zero on one side, only the absolute difference means anything. */
const ULP_SENSE = 1e6;

/** Each value's bucket, a note per output where any value differs, and the tile's summary line. */
function judge(outs: Out[], live: number[][]): TileResult {
  let total = 0;
  let same = 0;
  let most = 0;
  const buckets: number[][] = [];
  const notes: string[] = [];
  outs.forEach((o, k) => {
    let worst = 0;
    let gap = 0;
    let differs = false;
    buckets.push(
      o.values.map((ref, i) => {
        const v = live[k]![i]!;
        if (o.count) {
          if (v !== ref) differs = true;
          return v === ref ? 0 : 5;
        }
        total++;
        const u = ulps(v, ref);
        if (u === 0) {
          same++;
          return 0;
        }
        gap = Math.max(gap, Math.abs(v - ref));
        if (v === 0 || ref === 0) return 4;
        worst = Math.max(worst, u);
        return u <= 4 ? 1 : u <= 256 ? 2 : 3;
      }),
    );
    // Ulps say how close two doubles are until they are far apart or one is an exact zero; then |Δ|
    // does, written beside the output. The tile's line carries the largest ulp distance.
    const ulpOk = worst <= ULP_SENSE;
    if (ulpOk) most = Math.max(most, worst);
    notes.push(o.count ? (differs ? `${fmt(live[k]![0]!)} vs ${fmt(o.values[0]!)}` : "") : !ulpOk || (gap && !worst) ? `|Δ| ${sci(gap, 1)}` : "");
  });
  return { buckets, notes, summary: `${fmt(same)}/${fmt(total)} same bits${most ? ` · ≤ ${fmt(most)} ulp` : ""}` };
}

export default async function mount(root: HTMLElement) {
  const meta = embedded<Meta[]>(root, "surface-rosetta");
  const board = $(root, ".ro-board");
  const panel = $(root, "#ro-panel");
  const tabs = $$<HTMLButtonElement>(root, ".ro-tile");
  const codes = $$(root, "[data-code]");
  const rec = await recorded<Rec>("surface-rosetta");
  const results = new Map<string, TileResult>();
  const errors = new Map<string, string>();

  /** Each tile is drawn as tall as the tallest in its row of the board, so the rows line up. */
  let tall: number[] = [];
  const widthOf = () => Math.max(140, Math.round(tabs[0]!.clientWidth));
  function draw(id: string) {
    const i = meta.findIndex((m) => m.id === id);
    const button = tabs[i]!;
    const svg = $<SVGSVGElement>(button, "svg");
    const w = widthOf();
    const t = tile(meta[i]!.spec, w, results.get(id) ?? null);
    svg.setAttribute("viewBox", `0 0 ${w} ${Math.max(tall[i] ?? 0, t.height)}`);
    svg.innerHTML = t.svg;
    const r = results.get(id);
    svg.setAttribute(
      "aria-label",
      `${meta[i]!.label}, ${meta[i]!.spec.call}: ${errors.get(id) ?? (r ? `${r.summary}${r.notes.some(Boolean) ? `; ${r.notes.filter(Boolean).join(", ")}` : ""}` : "running")}`,
    );
    if (errors.has(id)) svg.querySelector(".ro-s")!.textContent = "fsci did not answer";
  }
  const drawAll = () => {
    const w = widthOf();
    const cols = Math.max(1, Math.round(board.clientWidth / (tabs[0]!.offsetWidth + 4)));
    const own = meta.map((m) => tile(m.spec, w, null).height);
    tall = own.map((_, i) => Math.max(...own.slice(i - (i % cols), i - (i % cols) + cols)));
    meta.forEach((m) => draw(m.id));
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

  let width = 0;
  new ResizeObserver(() => {
    if (!board.isConnected) return;
    const w = Math.round(board.clientWidth);
    if (w === width) return;
    width = w;
    drawAll();
  }).observe(board);
  drawAll();

  // Every call runs once, in order, so the board fills in tile by tile.
  for (const m of meta) {
    const ex = rec.examples[m.id]!;
    const reply = await call("coverage.rosetta", { example: m.id, inputs: ex.inputs });
    if (!reply.ok) errors.set(m.id, `${m.crate} did not answer: ${reply.error ?? "no reply"}`);
    else {
      const live = (reply.outputs as { values: unknown[] }[]).map((o) => decodeAll(o.values));
      results.set(m.id, judge(ex.outputs, live));
    }
    draw(m.id);
  }
}
