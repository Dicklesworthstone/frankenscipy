/**
 * The census of SciPy's public names, one row per name (tools/rec_surface.py records it), and the
 * order the map draws them in. Shared by the build, which draws the map into the page, and by the
 * map and lookup figures, which read the same rows to say what each square is.
 */

/** c: compared against a live SciPy in a diff test; r: implemented in Rust; m: no Rust item; n: not applicable. */
export type Status = "c" | "r" | "m" | "n";
/** [module index, SciPy name, status, Rust item, diff test files comparing it, disposition reason]. */
export type Row = [number, string, Status, string, string[], string];
export interface Symbols {
  commit: string;
  total: { scipy: number; na: number; real: number; compared: number };
  committed_compared: number;
  modules: { module: string; crate: string }[];
  rows: Row[];
}

/** Each status as the lookup's badge and the map's tooltip name it. */
export const STATUS: Record<Status, { short: string }> = {
  c: { short: "Compared" },
  r: { short: "Implemented" },
  m: { short: "Not ported" },
  n: { short: "Not applicable" },
};
const RANK: Record<Status, number> = { c: 0, r: 1, m: 2, n: 3 };

/** Each module's rows in drawing order: compared first, then implemented, missing, not applicable; by name within each. */
export function byModule(s: Symbols): Row[][] {
  const out: Row[][] = s.modules.map(() => []);
  for (const row of s.rows) out[row[0]]!.push(row);
  for (const rows of out) rows.sort((a, b) => RANK[a[2]] - RANK[b[2]] || (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
  return out;
}

/** Modules grouped under the fsci crate that implements them, largest crate first. */
export function byCrate(s: Symbols) {
  const groups = new Map<string, number[]>();
  s.modules.forEach((m, i) => groups.set(m.crate, [...(groups.get(m.crate) ?? []), i]));
  const size = (mods: number[]) => mods.reduce((n, i) => n + s.rows.filter((r) => r[0] === i).length, 0);
  return [...groups.entries()]
    .map(([crate, mods]) => ({ crate, mods, size: size(mods) }))
    .sort((a, b) => b.size - a.size || (a.crate < b.crate ? -1 : 1));
}

/* ---------- The mosaic: one square per name, a tile per crate ---------- */

/** One module's squares: they fill column by column from (x, y), `rows` high, in byModule order. */
export interface Block {
  m: number;
  x: number;
  y: number;
  rows: number;
  n: number;
}
export interface Mosaic {
  width: number;
  height: number;
  pitch: number;
  blocks: Block[];
  svg: string;
}

const MONO = 0.61; // JetBrains Mono's advance, in ems.
const HEAD = 11.5; // Crate names, px.
const SMALL = 10.5; // Module names and counts, px.
const TILE_GAP = 22;
const MOD_GAP = 5;

/**
 * Lays the census out at a width: each crate is a tile, its modules side by side inside it, every
 * module a block of squares that fills column by column (compared first, so a block reads as a
 * stacked bar). Tiles flow left to right. Every tile shares one height; the height is chosen so the
 * whole map is as short as it can be at this width. `arrange` chooses the layout; `mosaic` draws it.
 */
function arrange(s: Symbols, width: number) {
  const order = byModule(s);
  const crates = byCrate(s);
  const pitch = width < 640 ? 10 : width < 1000 ? 11 : 14;
  const sq = pitch - 2;
  // A module is named under its block only when the whole name fits there: "linalg" under fsci-sparse
  // would read as scipy.linalg.
  const short = (i: number) => s.modules[i]!.module.replace(/^scipy\./, "");
  const head = (c: (typeof crates)[number]) => {
    const comp = c.mods.reduce((k, i) => k + order[i]!.filter((r) => r[2] === "c").length, 0);
    return { name: width >= 1000 ? c.crate : c.crate.replace(/^fsci-/, ""), count: `${comp}/${c.size}` };
  };
  const headWidth = (c: (typeof crates)[number]) => {
    const h = head(c);
    return (h.name.length * HEAD + (h.count.length + 1) * SMALL) * MONO;
  };
  const blockWidth = (n: number, rows: number) => Math.ceil(n / rows) * pitch - 2;
  const tileWidth = (c: (typeof crates)[number], rows: number) =>
    Math.max(headWidth(c), c.mods.reduce((w, i) => w + blockWidth(order[i]!.length, rows), 0) + (c.mods.length - 1) * MOD_GAP);
  const lineHeight = (rows: number) => 20 + rows * pitch + 18;
  /** The lines a given block height makes, or null when a tile is wider than the map. */
  const flow = (rows: number) => {
    const lines: number[][] = [];
    let used = Infinity;
    for (let k = 0; k < crates.length; k++) {
      const w = tileWidth(crates[k]!, rows);
      if (w > width) return null;
      if (used + TILE_GAP + w > width) {
        lines.push([k]);
        used = w;
      } else {
        lines.at(-1)!.push(k);
        used += TILE_GAP + w;
      }
    }
    return lines;
  };
  let best: { rows: number; lines: number[][]; h: number } | null = null;
  for (let rows = 3; rows <= 40; rows++) {
    const lines = flow(rows);
    if (!lines) continue;
    const h = lines.length * lineHeight(rows);
    if (!best || h < best.h - 1) best = { rows, lines, h };
  }
  const { rows, lines } = best!;
  return { order, crates, pitch, sq, short, head, tileWidth, blockWidth, lineHeight, rows, lines };
}

/** The map's height at a width, without drawing it: the room the page keeps for it until it is drawn. */
export function mosaicHeight(s: Symbols, width: number) {
  const { lines, lineHeight, rows } = arrange(s, width);
  return lines.length * lineHeight(rows) - 4;
}

export function mosaic(s: Symbols, width: number): Mosaic {
  const { order, crates, pitch, sq, short, head, tileWidth, blockWidth, lineHeight, rows, lines } = arrange(s, width);
  const blocks: Block[] = [];
  let out = "";
  let y = 0;
  for (const line of lines) {
    let x = 0;
    for (const k of line) {
      const c = crates[k]!;
      const h = head(c);
      out += `<g class="cv-tile"><text class="cv-crate" x="${x}" y="${y + 12}">${esc(h.name)}<tspan class="cv-count" dx="${0.6 * SMALL * MONO}">${h.count}</tspan></text>`;
      let bx = x;
      for (const i of c.mods) {
        const rowsOf = order[i]!;
        const b: Block = { m: i, x: bx, y: y + 20, rows, n: rowsOf.length };
        blocks.push(b);
        const paths: Record<Status, string> = { c: "", r: "", m: "", n: "" };
        rowsOf.forEach((r, j) => {
          const cx = bx + Math.floor(j / rows) * pitch;
          const cy = b.y + (j % rows) * pitch;
          paths[r[2]] += r[2] === "n" ? `M${cx + 0.5} ${cy + 0.5}h${sq - 1}v${sq - 1}h${1 - sq}z` : `M${cx} ${cy}h${sq}v${sq}h${-sq}z`;
        });
        out += `<g class="cv-mod" data-m="${i}">${(["c", "r", "m", "n"] as const).map((k2) => (paths[k2] ? `<path class="${k2}" d="${paths[k2]}"/>` : "")).join("")}</g>`;
        const bw = blockWidth(rowsOf.length, rows);
        const label = short(i);
        if (c.mods.length > 1 && label.length * SMALL * MONO <= bw + MOD_GAP - 2)
          out += `<text class="cv-modname" x="${bx}" y="${b.y + rows * pitch + 11}">${esc(label)}</text>`;
        bx += bw + MOD_GAP;
      }
      out += "</g>";
      x += tileWidth(c, rows) + TILE_GAP;
    }
    y += lineHeight(rows);
  }
  const height = y - 4;
  return { width, height, pitch, blocks, svg: out };
}

/** The row under a point of the mosaic, if any: its module's block and its place in byModule order. */
export function cellAt(m: Mosaic, x: number, y: number) {
  for (const b of m.blocks) {
    if (x < b.x || y < b.y || y >= b.y + b.rows * m.pitch) continue;
    const col = Math.floor((x - b.x) / m.pitch);
    const j = col * b.rows + Math.floor((y - b.y) / m.pitch);
    if (j < b.n && col >= 0) return { block: b, j };
  }
  return null;
}

/** Where row j of a block is drawn. */
export const cellXY = (m: Mosaic, b: Block, j: number) => [b.x + Math.floor(j / b.rows) * m.pitch, b.y + (j % b.rows) * m.pitch] as const;

/** The repository path of a diff test file. */
export const diffPath = (file: string) => `crates/fsci-conformance/tests/${file}`;
/** A file in the repository on GitHub (layout.ts has the same; the figures run in the browser, where it cannot be imported). */
export const blobUrl = (path: string) => `https://github.com/Dicklesworthstone/frankenscipy/blob/main/${path}`;
export const esc = (s: string) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
