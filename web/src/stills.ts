/**
 * Draws the share cards: one for the home page and one per chapter, each 1200×630 (and 1200×600
 * for X). A card is a large headline over a picture that fills it, drawn from the project's own
 * data: SciPy's recorded runs, the census, the scoreboard, and the engine itself, the same
 * WebAssembly build the pages load, run here through the pages' own WASI shim. Every number on a
 * card is one the site shows too. Writes media/share/<id>.jpg and <id>-wide.jpg.
 *
 *   bun run wasm         (once: the engine the pictures run)
 *   bun src/stills.ts    then build again so the pages pick up the cards
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium } from "playwright-core";
import { run } from "./client/wasi";
import { census, crateList, facts, grouped } from "./data";
import { ACTION, STATES } from "./figures/_casp-common";
import { STARTER } from "./figures/_start-crates";
import { viridis } from "./figures/lib";
import { chapters } from "./home";
import { escape, mark } from "./layout";
import { ART } from "./parts";

const root = resolve(import.meta.dir, "..");
const dir = join(root, "media/share");
const artDir = join(root, "media/art");
mkdirSync(dir, { recursive: true });
mkdirSync(artDir, { recursive: true });
const data = (name: string) => JSON.parse(readFileSync(join(root, "static/data", `${name}.json`), "utf8"));
const doubles = (b64: string) => {
  const b = Buffer.from(b64, "base64");
  return new Float64Array(b.buffer, b.byteOffset, b.length / 8);
};
const f1 = (v: number) => v.toFixed(1);
const poly = (pts: [number, number][]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${f1(x)} ${f1(y)}`).join("");

/** The engine the pages load, compiled once. */
let module: WebAssembly.Module | undefined;
/** One request to the engine, run exactly as a page runs it, so a card's numbers match the page's. */
export async function engine(op: string, request: Record<string, unknown> = {}): Promise<any> {
  const wasm = join(root, "engine/dist/fsci-web.wasm");
  if (!existsSync(wasm)) throw Error(`${wasm} is missing: run bun run wasm`);
  module ??= new WebAssembly.Module(readFileSync(wasm));
  const r = await run(module, JSON.stringify({ op, ...request }));
  const reply = JSON.parse(new TextDecoder().decode(r.stdout));
  if (!reply.ok) throw Error(`${op}: ${reply.error}`);
  return reply;
}

/* ---------- Units in last place, as the figures count them ---------- */
const f64 = new Float64Array(1);
const i64 = new BigInt64Array(f64.buffer);
const ordinal = (v: number) => {
  f64[0] = v;
  const n = i64[0]!;
  return n < 0n ? -0x8000000000000000n - n : n;
};
const ulps = (a: number, b: number) => {
  if (Number.isNaN(a) || Number.isNaN(b)) return Number.isNaN(a) && Number.isNaN(b) ? 0 : Infinity;
  if (Object.is(a, b)) return 0;
  const d = ordinal(a) - ordinal(b);
  return Number(d < 0n ? -d : d);
};
/**
 * Significant digits two answers share, as the hero counts them: 16 for equal bits, else −log10 of
 * the relative difference, taken against `floor` near a function's zeros.
 */
const agreement = (f: number, s: number, floor: number) => {
  if (Object.is(f, s) || (Number.isNaN(f) && Number.isNaN(s))) return 16;
  if (!Number.isFinite(f) || !Number.isFinite(s)) return 0;
  return Math.min(16, Math.max(0, -Math.log10(Math.abs(f - s) / Math.max(Math.abs(s), floor))));
};
const num = (v: unknown) => (typeof v === "number" ? v : v === "inf" ? Infinity : v === "-inf" ? -Infinity : NaN);
const sci = (v: number) => {
  const e = Math.floor(Math.log10(Math.abs(v)));
  return `${(v / 10 ** e).toFixed(1)}e${e}`;
};

/* ---------- Colour and projection helpers ---------- */
const rgb = (c: string) => (c.startsWith("#") ? [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)) : c.match(/\d+/g)!.slice(0, 3).map(Number));
const shade = (c: string, k: number) => `rgb(${rgb(c).map((v) => Math.min(255, Math.round(v * k))).join(" ")})`;

/**
 * An isometric drawing: x runs down and to the right, y down and to the left, z straight up. Boxes
 * drawn in order of x + y cover the ones behind them.
 */
function iso(ox: number, oy: number, s: number) {
  const C = Math.cos(Math.PI / 6);
  const p = (x: number, y: number, z: number) => `${f1(ox + (x - y) * C * s)} ${f1(oy + (x + y) * 0.5 * s - z * s)}`;
  const at = (x: number, y: number, z: number): [number, number] => [ox + (x - y) * C * s, oy + (x + y) * 0.5 * s - z * s];
  const quad = (a: string, b: string, c: string, d: string, fill: string, extra = "") => `<path d="M${a}L${b}L${c}L${d}Z" fill="${fill}"${extra}/>`;
  const box = (x: number, y: number, w: number, d: number, h: number, colour: string, top = colour) =>
    quad(p(x + w, y, 0), p(x + w, y + d, 0), p(x + w, y + d, h), p(x + w, y, h), shade(colour, 0.56)) +
    quad(p(x, y + d, 0), p(x + w, y + d, 0), p(x + w, y + d, h), p(x, y + d, h), shade(colour, 0.36)) +
    quad(p(x, y, h), p(x + w, y, h), p(x + w, y + d, h), p(x, y + d, h), top);
  return { p, at, quad, box };
}

type V3 = [number, number, number];
const sub3 = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot3 = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross3 = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit3 = (a: V3): V3 => {
  const n = Math.hypot(...a);
  return [a[0] / n, a[1] / n, a[2] / n];
};
/**
 * A pinhole camera at `eye` looking at `at`, y up, with focal length `f` in pixels and the view's
 * centre at (cx, cy): a world point's place on the card, and `k`, how many pixels a world unit
 * spans there.
 */
function camera(eye: V3, at: V3, f: number, cx: number, cy: number) {
  const fwd = unit3(sub3(at, eye));
  const right = unit3(cross3([0, 1, 0], fwd));
  const up = cross3(fwd, right);
  return (p: V3) => {
    const d = sub3(p, eye);
    const z = dot3(d, fwd);
    return { x: cx + (f * dot3(d, right)) / z, y: cy - (f * dot3(d, up)) / z, k: f / z };
  };
}

/** The 1200×630 frame every picture is drawn in. */
const frame = (body: string, defs = "") =>
  `<svg viewBox="0 0 1200 630" width="1200" height="630" xmlns="http://www.w3.org/2000/svg"><defs><filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>${defs}</defs>${body}</svg>`;

/* ---------- Pictures ---------- */

/**
 * The overview's live gallery, in the order the wall shows it, far column first: each tile's still
 * (media/live/<tile>.svg), SciPy 1.17.1's answer for the tile's opening input, drawn by
 * tools/rec_live_<tile>.py, the picture the tile shows until its own engine answers and matches
 * it. `call` is the SciPy routine the tile ports.
 */
const GALLERY: [tile: string, call: string][] = [
  ["fit", "optimize.curve_fit"],
  ["spline", "interpolate.CubicSpline"],
  ["dist", "stats.gamma.fit"],
  ["chirp", "signal.spectrogram"],
  ["lorenz", "integrate.solve_ivp"],
  ["svd", "linalg.svd"],
  ["space", "spatial.Voronoi"],
  ["gamma", "special.gamma"],
  ["heat", "sparse.linalg.cg"],
];

/**
 * The gallery as a wall of its nine tiles, seen from the side, the nearest column largest. Only
 * tiles that are live on the page (a still and a script) are hung.
 */
function artGallery() {
  const hung = GALLERY.filter(([t]) => existsSync(join(root, "media/live", `${t}.svg`)) && existsSync(join(root, "src/figures", `overview-live-${t}.ts`)));
  if (hung.length !== GALLERY.length) console.warn(`the gallery card hangs ${hung.length} of ${GALLERY.length} tiles: the others have no still or no script`);
  const tiles = hung
    .map(([t, call]) => {
      const svg = readFileSync(join(root, "media/live", `${t}.svg`)).toString("base64");
      return `<figure class="g-tile"><img src="data:image/svg+xml;base64,${svg}" alt=""><figcaption>${escape(call)}</figcaption></figure>`;
    })
    .join("");
  return `<div class="tilt wall">${tiles}</div>`;
}

/** Every public SciPy name the census counts, as a city block each: tall where compared live. */
function artSurface() {
  const sym = data("surface-symbols");
  const rows: [number, string, string][] = sym.rows;
  const modules: { module: string }[] = sym.modules;
  const size = new Map<number, number>();
  for (const r of rows) size.set(r[0], (size.get(r[0]) ?? 0) + 1);
  const order: Record<string, number> = { c: 0, r: 1, m: 2, n: 3 };
  const sorted = [...rows].sort((a, b) => size.get(b[0])! - size.get(a[0])! || a[0] - b[0] || order[a[2]]! - order[b[2]]!);
  const COLS = 52;
  const { box, quad, p, at } = iso(730, 134, 10.2);
  const H: Record<string, number> = { c: 2.4, r: 1.15, m: 0.5, n: 0.08 };
  const tiles = sorted.map((r, k) => ({ x: k % COLS, y: Math.floor(k / COLS), r }));
  const rowsN = Math.ceil(sorted.length / COLS);
  // The floor, then the blocks from the back.
  let out = quad(p(-0.4, -0.4, 0), p(COLS + 0.2, -0.4, 0), p(COLS + 0.2, rowsN + 0.2, 0), p(-0.4, rowsN + 0.2, 0), "rgb(18 26 36 / .8)", ' stroke="rgb(190 210 230 / .14)"');
  for (const t of [...tiles].sort((a, b) => a.x + a.y - (b.x + b.y) || a.x - b.x)) {
    const st = t.r[2];
    const c = st === "c" ? viridis(0.74 + (0.26 * ((t.r[0] * 37) % 11)) / 10) : st === "r" ? "#21918c" : "#3a4452";
    out += box(t.x + 0.1, t.y + 0.1, 0.8, 0.8, H[st]!, c);
  }
  // The largest modules, named where their blocks begin; a label that would sit on another is raised.
  const seen = new Set<number>();
  const placed: [number, number][] = [];
  let labels = "";
  tiles.forEach((t) => {
    if (seen.has(t.r[0])) return;
    seen.add(t.r[0]);
    if (size.get(t.r[0])! < 70) return;
    const [x, y] = at(t.x + 0.5, t.y + 0.5, 2.4);
    let ty = y - 38;
    while (placed.some(([px, py]) => Math.abs(px - x) < 110 && Math.abs(py - ty) < 26)) ty -= 26;
    placed.push([x, ty]);
    labels += `<path d="M${f1(x)} ${f1(y)}V${f1(ty + 6)}" stroke="#fff" stroke-opacity=".5" stroke-width="1.3"/><circle cx="${f1(x)}" cy="${f1(y)}" r="3" fill="#fff"/><text x="${f1(x + 6)}" y="${f1(ty)}" class="lab">${escape(modules[t.r[0]]!.module.replace(/^scipy\./, ""))}</text>`;
  });
  return frame(out + labels);
}

/** The gauntlet in perspective: one strip per function, one cell per value, coloured by ulps from SciPy. */
async function artProof() {
  const rec = data("proof-gauntlet");
  const rows = rec.rows.map((r: any) => ({ fn: r.fn as string, xs: [...doubles(r.xs)], scipy: doubles(r.values) }));
  const reply = await engine("proof.battery", { rows: rows.map((r: any) => ({ fn: r.fn, xs: r.xs })) });
  let total = 0;
  let least = 16;
  const W = 820;
  const L = 150;
  const h = 560 / rows.length;
  let out = "";
  rows.forEach((r: any, i: number) => {
    const live: unknown[] = reply.rows[i].values;
    const w = (W - L) / live.length;
    let max = 0;
    for (const s of r.scipy) if (Number.isFinite(s)) max = Math.max(max, Math.abs(s));
    out += `<text x="${L - 14}" y="${f1(i * h + h / 2 + 6)}" text-anchor="end" class="fn">${escape(r.fn)}</text>`;
    live.forEach((v, j) => {
      const d = agreement(num(v), r.scipy[j], 1e-3 * max);
      total++;
      least = Math.min(least, d);
      const c = ulps(num(v), r.scipy[j]) === 0 ? "#fde725" : d >= 15 ? "#5ec962" : "#21918c";
      out += `<rect x="${f1(L + j * w)}" y="${f1(i * h + 4)}" width="${f1(w + 0.4)}" height="${f1(h - 8)}" fill="${c}"/>`;
    });
  });
  const svg = `<svg viewBox="0 0 ${W} 560" width="${W}" height="560" xmlns="http://www.w3.org/2000/svg">${out}</svg>`;
  return { html: `<div class="tilt proof-tilt">${svg}</div>`, total, least: Math.floor(least) };
}

/**
 * One solve's certificate, drawn as the document it is: Wilkinson's matrix at n = 64, solved by the
 * engine, with the condition estimate, the posterior, each action's expected loss, the attempts
 * (LU refused by the accuracy test, QR answering) and the digest that replays the decision.
 */
async function artCasp() {
  const r = await engine("casp.solve", { family: "wilkinson", n: 64, kappa: 1e8, seed: 7, mode: "strict" });
  const a: number[][] = r.a;
  const c = r.certificate;
  const n = a.length;
  const cell = 132 / n;
  let heat = "";
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const v = a[i]![j]!;
      if (v) heat += `<rect x="${f1(j * cell)}" y="${f1(i * cell)}" width="${f1(cell + 0.25)}" height="${f1(cell + 0.25)}" fill="${v > 0 ? "#fde725" : "#3b6fb6"}"/>`;
    }
  const post = (c.posterior as number[])
    .map((p, k) => (p > 0 ? `<i style="flex:${p};background:${STATES[k]!.colour}"></i>` : ""))
    .join("");
  const top = (c.posterior as number[]).indexOf(Math.max(...c.posterior));
  const losses = (["DirectLU", "PivotedQR", "SVDFallback"] as const)
    .map((k, i) => {
      const v = c.expected_losses[i] as number;
      return `<p class="loss"><span>${ACTION[k].short}</span><i style="width:${f1(14 + (Math.log10(v) / Math.log10(32)) * 120)}px;background:${ACTION[k].colour}"></i><em>${v.toFixed(2)}</em></p>`;
    })
    .join("");
  const attempt = (k: "DirectLU" | "PivotedQR", ok: boolean, err: number) =>
    `<div class="try ${ok ? "ok" : "no"}"><b>${ACTION[k].short} ${ok ? "✓" : "✕"}</b><span>backward error ${sci(err)}</span></div>`;
  return {
    html: `<div class="tilt cert-tilt"><div class="cert">
<p class="cert-head"><span>SolveCertificate</span><em>${escape(r.mode)} · ${escape(c.structural_evidence)}</em></p>
<div class="cert-top"><figure><svg viewBox="0 0 132 132" width="132" height="132">${heat}</svg><figcaption>Wilkinson, ${n} × ${n}</figcaption></figure>
<div class="cert-facts"><p class="k">rcond estimate</p><p class="v">${sci(c.rcond_estimate)}</p><p class="k">posterior</p><p class="post">${post}</p><p class="state">${escape(STATES[top]!.name)} ${Math.round(c.posterior[top] * 100)}%</p></div>
<div class="cert-loss"><p class="k">expected loss</p>${losses}</div></div>
<div class="cert-tries"><p class="k">attempts</p>${attempt("DirectLU", false, r.lu_backward_error)}<span class="arrow">→</span>${attempt("PivotedQR", true, r.backward_error)}</div>
<p class="digest">state_digest <span>${escape(String(c.decision.state_digest).slice(0, 38))}…</span></p>
</div></div>`,
  };
}

/** Rosenbrock's valley as a surface, with SciPy's recorded Nelder–Mead path running down it. */
function artPorts() {
  const rec = data("ports-minimize");
  const path: [number, number][] = rec.runs["nelder-mead"].path;
  const [xa, xb, ya, yb] = [-1.9, 1.7, -0.8, 2.6];
  const f = (x: number, y: number) => (1 - x) ** 2 + 100 * (y - x * x) ** 2;
  const zmax = Math.log10(1 + f(xa, ya));
  const zn = (x: number, y: number) => Math.log10(1 + f(x, y)) / zmax;
  const th = (-32 * Math.PI) / 180;
  const ph = (58 * Math.PI) / 180;
  const S = 700;
  const [cx, cy] = [850, 338];
  const proj = (x: number, y: number, z: number) => {
    const u = (x - xa) / (xb - xa) - 0.5;
    const v = -((y - ya) / (yb - ya) - 0.5);
    const xr = u * Math.cos(th) - v * Math.sin(th);
    const yr = u * Math.sin(th) + v * Math.cos(th);
    return { x: cx + xr * S, y: cy + yr * Math.sin(ph) * S - z * 0.36 * Math.cos(ph) * S, d: yr };
  };
  const N = 46;
  const quads: { d: number; path: string; z: number }[] = [];
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const xs = [xa + (i / N) * (xb - xa), xa + ((i + 1) / N) * (xb - xa)];
      const ys = [ya + (j / N) * (yb - ya), ya + ((j + 1) / N) * (yb - ya)];
      const corners = [proj(xs[0]!, ys[0]!, zn(xs[0]!, ys[0]!)), proj(xs[1]!, ys[0]!, zn(xs[1]!, ys[0]!)), proj(xs[1]!, ys[1]!, zn(xs[1]!, ys[1]!)), proj(xs[0]!, ys[1]!, zn(xs[0]!, ys[1]!))];
      const zc = zn((xs[0]! + xs[1]!) / 2, (ys[0]! + ys[1]!) / 2);
      quads.push({ d: corners.reduce((s, q) => s + q.d, 0) / 4, z: zc, path: `M${corners.map((q) => `${f1(q.x)} ${f1(q.y)}`).join("L")}Z` });
    }
  quads.sort((a, b) => a.d - b.d);
  let out = quads.map((q) => `<path d="${q.path}" fill="${viridis(0.04 + 0.8 * q.z)}" stroke="${viridis(0.2 + 0.8 * q.z, 0.55)}" stroke-width=".7"/>`).join("");
  const pts = path.map(([x, y]) => proj(x, y, zn(x, y) + 0.012)).map((q) => [q.x, q.y] as [number, number]);
  out += `<path d="${poly(pts)}" fill="none" stroke="#fff" stroke-width="3" stroke-linejoin="round" filter="url(#glow)"/>`;
  out += pts.map(([x, y]) => `<circle cx="${f1(x)}" cy="${f1(y)}" r="3.2" fill="#fff"/>`).join("");
  const [sx, sy] = pts[0]!;
  const end = proj(1, 1, zn(1, 1) + 0.012);
  out += `<circle cx="${f1(sx)}" cy="${f1(sy)}" r="10" fill="none" stroke="#fff" stroke-width="3"/><text x="${f1(sx - 16)}" y="${f1(sy + 6)}" text-anchor="end" class="lab">start (−1.2, 1)</text>`;
  out += `<circle cx="${f1(end.x)}" cy="${f1(end.y)}" r="9" fill="#fde725" filter="url(#glow)"/><text x="${f1(end.x - 16)}" y="${f1(end.y - 16)}" text-anchor="end" class="lab">minimum (1, 1)</text>`;
  // The recording starts at x0; every point after it is one iterate.
  return { svg: frame(out), iterates: path.length - 1 };
}

/**
 * The inputs the engine's `safety.modes` op sends to solve_with_audit, as engine/src/safety.rs
 * builds them (`modes`), in its order: each matrix, and for the two shape errors the cell that is
 * missing or one too many. artSafety stops if the reply's cases are no longer these, in this order.
 */
const BAD: { id: string; what: string; a: (number | null)[][]; b: number; extra?: "col" }[] = [
  { id: "nan", what: "A holds a NaN", a: [[4, 1, 0], [1, NaN, 1], [0, 1, 2]], b: 3 },
  { id: "rect", what: "A is 10 × 11", a: Array.from({ length: 10 }, (_, i) => Array.from({ length: 11 }, (_, j) => (i === j ? 2 : 0.1))), b: 10, extra: "col" },
  { id: "hilbert", what: "Hilbert 12 × 12", a: Array.from({ length: 12 }, (_, i) => Array.from({ length: 12 }, (_, j) => 1 / (i + j + 1))), b: 12 },
  { id: "rhs", what: "b is one short", a: [[2, 1, 0, 0], [1, 2, 1, 0], [0, 1, 2, 1], [0, 0, 1, 2]], b: 3 },
  { id: "ragged", what: "Ragged rows", a: [[2, 1, 0], [1, 2, null], [0, 1, 2]], b: 3 },
];

/** A matrix as the card draws it: one square per entry, tinted by size, the faulty entries lit. */
function glyph(c: (typeof BAD)[0], px: number) {
  const n = c.a.length;
  const m = Math.max(...c.a.map((r) => r.length));
  const cols = m + 1.5;
  const cell = px / Math.max(cols, n);
  const big = Math.max(...c.a.flat().filter((v): v is number => v !== null && Number.isFinite(v)).map(Math.abs));
  const pad = cell * (n > 6 ? 0.08 : 0.07);
  const sq = (x: number, y: number, fill: string, extra = "") =>
    `<rect x="${f1(x * cell + pad)}" y="${f1(y * cell + pad)}" width="${f1(cell - 2 * pad)}" height="${f1(cell - 2 * pad)}" rx="${f1(cell * 0.14)}" fill="${fill}"${extra}/>`;
  const miss = (x: number, y: number) => sq(x, y, "rgb(255 107 129 / .12)", ` stroke="#ff6b81" stroke-width="${f1(Math.max(1.4, cell * 0.05))}" stroke-dasharray="${f1(cell * 0.14)} ${f1(cell * 0.1)}"`);
  let out = "";
  c.a.forEach((row, i) => {
    for (let j = 0; j < m; j++) {
      const v = row[j];
      if (v === undefined || v === null) out += miss(j, i);
      else if (Number.isNaN(v)) out += sq(j, i, "rgb(255 107 129 / .3)", ` stroke="#ff6b81" stroke-width="${f1(Math.max(1.6, cell * 0.05))}"`);
      else out += sq(j, i, v === 0 ? "#141c27" : viridis(Math.max(0.06, 1 + Math.log10(Math.abs(v) / big) / 1.45)), c.extra === "col" && j === m - 1 ? ` stroke="#ff6b81" stroke-width="${f1(Math.max(1.4, cell * 0.1))}"` : "");
      if (n <= 4 && v !== undefined) {
        const t = v === null ? "" : Number.isNaN(v) ? "NaN" : String(v);
        if (t) out += `<text x="${f1((j + 0.5) * cell)}" y="${f1((i + 0.5) * cell + cell * 0.13)}" text-anchor="middle" class="gv${Number.isNaN(v) ? " nan" : ""}" style="font-size:${f1(cell * (t.length > 2 ? 0.3 : 0.38))}px">${t}</text>`;
      }
    }
  });
  // b, the right-hand side, a column apart; past its length, the entries A's rows expect are missing.
  for (let i = 0; i < n; i++) out += i < c.b ? sq(m + 0.5, i, "#3b6fb6") : miss(m + 0.5, i);
  return `<svg viewBox="0 0 ${f1(cols * cell)} ${f1(n * cell)}" width="${f1(cols * cell)}" height="${f1(n * cell)}">${out}</svg>`;
}

/**
 * Bad input, refused: the five inputs the chapter's modes figure sends, each solved by the engine
 * with solve_with_audit in Hardened mode, as cards cascading back from the nearest, each stamped
 * with the typed error it got and the fail-closed reason its audit ledger recorded.
 */
async function artSafety() {
  const reply = await engine("safety.modes", { check_finite: true });
  const cases = reply.cases as { id: string; hardened: { ok: boolean; error?: string; fail_closed: string[] } }[];
  if (cases.map((c) => c.id).join() !== BAD.map((c) => c.id).join()) throw Error(`safety.modes now sends ${cases.map((c) => c.id).join(", ")}: update BAD in stills.ts`);
  const cards = BAD.map((c, k) => {
    const h = cases[k]!.hardened;
    if (h.ok || !h.error || !h.fail_closed.length) throw Error(`safety.modes: Hardened mode no longer refuses ${c.id} with a logged fail-closed event; the card shows only those`);
    const front = k === 0;
    return `<div class="ec${front ? " ec-front" : ""}" style="--i:${k}">${glyph(c, front ? 144 : 64)}<div class="ec-out">${front ? `<p class="ec-in">${escape(c.what)}</p>` : ""}<p class="ec-err">Err(<b>${escape(h.error)}</b>)</p><p class="ec-ev">fail_closed · ${escape(h.fail_closed.join(", "))}</p></div></div>`;
  });
  return `<div class="tilt errs">${cards.reverse().join("")}</div>`;
}

/**
 * The measured wins as light trails on a track seen in perspective: one lane per workload, the
 * fastest nearest, each trail running from SciPy's time (1×, the start line) out to its speedup,
 * on a log scale ruled at every whole multiple and marked at 10× and 100×.
 */
async function artSpeed() {
  const { rows, factor } = await import("./figures/_speed-board");
  const wins = rows.filter((r) => r.ratio >= 1).sort((a, b) => b.ratio - a.ratio);
  const n = wins.length;
  const best = wins[0]!.ratio;
  // World units: x runs down the track, 1× at 0 and the best at LEN; lane k sits at z = k.
  const LEN = 12;
  const X = (r: number) => (Math.log10(r) / Math.log10(best)) * LEN;
  const cam = camera([LEN * 0.72, 13.2, -11.5], [LEN * 0.5, 0, n * 0.46], 712, 724, 290);
  const P = (x: number, z: number, y = 0) => cam([x, y, z]);
  const pt = (q: { x: number; y: number }) => `${f1(q.x)} ${f1(q.y)}`;
  const line = (a: { x: number; y: number }, b: { x: number; y: number }, attrs: string) => `<path d="M${pt(a)}L${pt(b)}" ${attrs}/>`;
  const [z0, z1] = [-0.6, n - 0.4];
  let floor = "";
  let defs = "";
  let trails = "";
  let marks = "";
  // The track: lane edges, then the scale across it, every whole multiple up to the best.
  for (let k = 0; k <= n; k++) floor += line(P(-1.4, k - 0.5), P(LEN + 1.4, k - 0.5), `stroke="#bed2e6" stroke-opacity="${k === 0 || k === n ? 0.22 : 0.08}" stroke-width="1.2"`);
  for (const d of [1, 10, 100])
    for (let m = 2; m <= 10 && d * m <= best; m++) {
      const major = m === 10;
      floor += line(P(X(d * m), z0), P(X(d * m), z1), `stroke="#bed2e6" stroke-opacity="${major ? 0.38 : 0.1}" stroke-width="${major ? 1.8 : 1.1}"`);
      if (major) {
        const q = P(X(d * m), z0 - 0.55);
        marks += `<text x="${f1(q.x)}" y="${f1(q.y)}" text-anchor="middle" class="tick" style="font-size:${f1(Math.min(22, 0.5 * q.k))}px">${d * m}×</text>`;
      }
    }
  // SciPy's time: the start line, lit.
  floor += line(P(0, z0), P(0, z1), `stroke="#fff" stroke-width="3.2" stroke-linecap="round" filter="url(#glow)"`);
  const s = P(0, z1 + 0.35);
  marks += `<text x="${f1(s.x - 10)}" y="${f1(s.y)}" text-anchor="end" class="tick" style="fill:#fff">SciPy = 1×</text>`;
  // The trails, back to front so the nearer cover the farther.
  for (let i = n - 1; i >= 0; i--) {
    const r = wins[i]!;
    const c = viridis(0.42 + 0.58 * Math.min(1, Math.log10(r.ratio) / Math.log10(best)));
    const x = X(r.ratio);
    const [a, b] = [P(0, i), P(x, i)];
    const w = 0.3;
    defs += `<linearGradient id="tr${i}" gradientUnits="userSpaceOnUse" x1="${f1(a.x)}" y1="${f1(a.y)}" x2="${f1(b.x)}" y2="${f1(b.y)}"><stop offset="0" stop-color="${c}" stop-opacity="0"/><stop offset=".55" stop-color="${c}" stop-opacity=".35"/><stop offset="1" stop-color="${c}" stop-opacity=".95"/></linearGradient>`;
    trails += `<path d="M${pt(P(0, i - w))}L${pt(P(x, i - w))}L${pt(P(x + 0.02, i))}L${pt(P(x, i + w))}L${pt(P(0, i + w))}Z" fill="url(#tr${i})"/>`;
    trails += line(P(x * 0.25, i), b, `stroke="url(#tr${i})" stroke-width="${f1(Math.max(1.6, 0.07 * b.k))}" stroke-linecap="round" filter="url(#glow)"`);
    trails += `<circle cx="${f1(b.x)}" cy="${f1(b.y)}" r="${f1(0.5 * b.k)}" fill="${c}" opacity=".5" filter="url(#bloom)"/><circle cx="${f1(b.x)}" cy="${f1(b.y)}" r="${f1(Math.max(2.4, 0.11 * b.k))}" fill="#fff"/>`;
    // Labels grow with the win, so the board reads from its best.
    const t = Math.log10(r.ratio) / Math.log10(best);
    const fs = 17 + 15 * t;
    const ns = 12.5 + 3.5 * t;
    const lx = b.x + 0.36 * b.k;
    marks += `<text x="${f1(lx)}" y="${f1(b.y + fs * 0.36)}" class="val" style="font-size:${f1(fs)}px" fill="${c}">${factor(r.ratio)}<tspan class="nm" style="font-size:${f1(ns)}px" dx="${f1(0.4 * ns)}">${escape(r.short)}</tspan></text>`;
  }
  return frame(floor + trails + marks, `<filter id="bloom" x="-1" y="-1" width="3" height="3"><feGaussianBlur stdDeviation="9"/></filter>${defs}`);
}

/** A squarified treemap (Bruls, Huizing and van Wijk) of `values` in a W by D rectangle, largest first. */
function squarify(values: number[], W: number, D: number) {
  const total = values.reduce((a, b) => a + b, 0);
  const items = values.map((v, i) => ({ i, a: (v / total) * W * D })).sort((p, q) => q.a - p.a);
  const out: { i: number; x: number; y: number; w: number; d: number }[] = [];
  let [x, y, w, d] = [0, 0, W, D];
  const worst = (row: number[], side: number) => {
    const s = row.reduce((a, b) => a + b, 0);
    return Math.max(...row.map((a) => Math.max((side * side * a) / (s * s), (s * s) / (side * side * a))));
  };
  let k = 0;
  while (k < items.length) {
    const side = Math.min(w, d);
    const row = [items[k]!];
    while (k + row.length < items.length && worst([...row, items[k + row.length]!].map((r) => r.a), side) <= worst(row.map((r) => r.a), side)) row.push(items[k + row.length]!);
    const s = row.reduce((a, r) => a + r.a, 0);
    const thick = s / side;
    let at = 0;
    for (const r of row) {
      const len = r.a / thick;
      out.push(w >= d ? { i: r.i, x, y: y + at, w: thick, d: len } : { i: r.i, x: x + at, y, w: len, d: thick });
      at += len;
    }
    if (w >= d) [x, w] = [x + thick, w - thick];
    else [y, d] = [y + thick, d - thick];
    k += row.length;
  }
  return out;
}

/**
 * The library crates as a pile of crates in isometric view, each crate's footprint in proportion
 * to its lines of source (a squarified treemap) and its height half its footprint's shorter side,
 * so a larger crate is a larger box. The two crates the chapter's `cargo add` names are lifted out
 * of the pile and lit; their places in it are drawn empty.
 */
function artStart() {
  const list = crateList.filter((c) => c.name !== "fsci-conformance");
  const [W, D] = [11.4, 8.2];
  const rects = squarify(
    list.map((c) => c.lines),
    W,
    D,
  );
  const S = 29;
  const { p, at, quad } = iso(792, 184, S);
  const max = Math.log10(Math.max(...list.map((c) => c.lines)));
  const min = Math.log10(Math.min(...list.map((c) => c.lines)));
  const GAP = 0.09;
  const crates = rects.map((r) => {
    const c = list[r.i]!;
    const lift = STARTER.includes(c.name) ? 1.5 : 0;
    const [x, y, w, d] = [r.x + GAP, r.y + GAP, r.w - 2 * GAP, r.d - 2 * GAP];
    return { c, x, y, w, d, h: Math.min(w, d) / 2, lift, t: (Math.log10(c.lines) - min) / (max - min) };
  });
  // Painter's order: a crate wholly behind another along x or y, where the two overlap along the
  // other axis, is drawn first. The lifted crates float above the pile and are drawn last.
  const behind = (a: (typeof crates)[0], b: (typeof crates)[0]) =>
    (a.x + a.w <= b.x + 1e-6 && a.y < b.y + b.d) || (a.y + a.d <= b.y + 1e-6 && a.x < b.x + b.w);
  const order: typeof crates = [];
  const left = crates.filter((c) => !c.lift);
  while (left.length) {
    const i = left.findIndex((a) => !left.some((b) => b !== a && behind(b, a)));
    order.push(...left.splice(i < 0 ? 0 : i, 1));
  }
  order.push(...crates.filter((c) => c.lift).sort((a, b) => a.x + a.y - (b.x + b.y)));
  const crate = (k: (typeof crates)[0]) => {
    const { x, y, w, d, h } = k;
    const z = k.lift;
    const colour = viridis(0.22 + 0.78 * k.t);
    const P = (a: number, b: number, c: number) => p(a, b, c + z);
    const edge = ` stroke="${shade(colour, 1.25)}" stroke-opacity=".55" stroke-width="1"`;
    let s = "";
    // The two faces toward the viewer, each with two slats, then the lid with its rim.
    s += quad(P(x + w, y, 0), P(x + w, y + d, 0), P(x + w, y + d, h), P(x + w, y, h), shade(colour, 0.58), edge);
    s += quad(P(x, y + d, 0), P(x + w, y + d, 0), P(x + w, y + d, h), P(x, y + d, h), shade(colour, 0.38), edge);
    for (const f of [1 / 3, 2 / 3]) {
      s += `<path d="M${P(x + w, y + 0.04, h * f)}L${P(x + w, y + d - 0.04, h * f)}M${P(x + 0.04, y + d, h * f)}L${P(x + w - 0.04, y + d, h * f)}" stroke="#05080c" stroke-opacity=".35" stroke-width="1.6"/>`;
    }
    s += quad(P(x, y, h), P(x + w, y, h), P(x + w, y + d, h), P(x, y + d, h), colour, edge);
    const i = Math.min(0.16, Math.min(w, d) * 0.1);
    s += quad(P(x + i, y + i, h), P(x + w - i, y + i, h), P(x + w - i, y + d - i, h), P(x + i, y + d - i, h), shade(colour, 0.86));
    if (z) s += quad(P(x, y, h), P(x + w, y, h), P(x + w, y + d, h), P(x, y + d, h), "none", ` stroke="#fff" stroke-width="2.2" filter="url(#glow)"`);
    return s;
  };
  // Names: on the lid, as large as fits across it, at the first spot clear of the lifted crates and
  // of the names already set; else beside the pile's front edge with a leader to the lid. Drawn
  // after every crate, so none is covered.
  type Box = [number, number, number, number];
  const hit = (a: Box, b: Box) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
  /** A lifted crate's outline on the card: the hexagon its box projects to. */
  const outline = (k: (typeof crates)[0]) => {
    const [t, b] = [k.lift + k.h, k.lift];
    return [at(k.x, k.y, t), at(k.x + k.w, k.y, t), at(k.x + k.w, k.y, b), at(k.x + k.w, k.y + k.d, b), at(k.x, k.y + k.d, b), at(k.x, k.y + k.d, t)];
  };
  const inside = (hex: [number, number][], [px, py]: [number, number]) =>
    hex.every(([ax, ay], i) => {
      const [bx, by] = hex[(i + 1) % hex.length]!;
      return (bx - ax) * (py - ay) - (by - ay) * (px - ax) >= 0;
    });
  const covers = (hex: [number, number][], b: Box) =>
    ([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]], [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]] as [number, number][]).some((q) => inside(hex, q));
  const taken: Box[] = [];
  const spots = [[0.5, 0.5], [0.7, 0.5], [0.5, 0.7], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7], [0.3, 0.5], [0.5, 0.3]];
  const named = [...crates]
    .sort((a, b) => b.lift - a.lift || b.w * b.d - a.w * a.d)
    .map((k) => {
      const name = k.c.name.replace("fsci-", "");
      const room = (k.w + k.d) * Math.cos(Math.PI / 6) * S * 0.82;
      const size = Math.max(14, Math.min(24, 9 * Math.sqrt(k.w * k.d), room / (name.length * 0.6)));
      const block = k.lift ? [] : crates.filter((o) => o.lift).map(outline);
      for (const fs of [size, Math.max(14, size * 0.8), 14])
        for (const [u, v] of spots) {
          const [lx, ly] = at(k.x + k.w * u!, k.y + k.d * v!, k.h + k.lift);
          const tw = name.length * fs * 0.6;
          const box: Box = [lx - tw / 2 - 3, ly - fs * 0.45, lx + tw / 2 + 3, ly + fs * 0.45];
          if (tw <= room + 0.5 && !block.some((h) => covers(h, box)) && !taken.some((b) => hit(b, box))) {
            taken.push(box);
            return { k, name, size: fs, lx, ly, fits: true };
          }
        }
      const [lx, ly] = at(k.x + k.w / 2, k.y + k.d / 2, k.h + k.lift);
      return { k, name, size, lx, ly, fits: false };
    });
  let names = "";
  for (const n of named.filter((n) => n.fits))
    names += `<text x="${f1(n.lx)}" y="${f1(n.ly + n.size * 0.35)}" text-anchor="middle" class="crate" style="font-size:${f1(n.size)}px">${escape(n.name)}</text>`;
  const [fx, fy] = at(W, D, 0);
  const [rx, ry] = at(W, 0, 0);
  const slope = (ry - fy) / (rx - fx);
  named
    .filter((n) => !n.fits)
    .sort((a, b) => b.ly - a.ly)
    .forEach((n, i) => {
      const ty = fy + 2 - i * 19;
      const tx = fx + 34 + (ty - fy) / slope;
      names += `<path d="M${f1(n.lx)} ${f1(n.ly)}L${f1(tx - 6)} ${f1(ty - 5)}" stroke="#fff" stroke-opacity=".45" stroke-width="1.2"/><circle cx="${f1(n.lx)}" cy="${f1(n.ly)}" r="2.6" fill="#fff"/><text x="${f1(tx)}" y="${f1(ty)}" class="crate" style="font-size:15px">${escape(n.name)}</text>`;
    });
  // The floor under the pile, then each lifted crate's empty place: its outline, lit, and a beam up to it.
  let out = quad(p(-0.35, -0.35, 0), p(W + 0.35, -0.35, 0), p(W + 0.35, D + 0.35, 0), p(-0.35, D + 0.35, 0), "rgb(18 26 36 / .85)", ' stroke="rgb(190 210 230 / .16)"');
  const lifted = crates.filter((c) => c.lift);
  for (const k of lifted) out += quad(p(k.x, k.y, 0), p(k.x + k.w, k.y, 0), p(k.x + k.w, k.y + k.d, 0), p(k.x, k.y + k.d, 0), "rgb(253 231 37 / .1)", ' stroke="#fde725" stroke-opacity=".7" stroke-width="1.6" stroke-dasharray="5 4"');
  for (const k of order) {
    if (k.lift) {
      const c = viridis(0.22 + 0.78 * k.t);
      out += quad(p(k.x, k.y + k.d, 0), p(k.x + k.w, k.y + k.d, 0), p(k.x + k.w, k.y + k.d, k.lift), p(k.x, k.y + k.d, k.lift), "url(#beam)");
      out += quad(p(k.x + k.w, k.y, 0), p(k.x + k.w, k.y + k.d, 0), p(k.x + k.w, k.y + k.d, k.lift), p(k.x + k.w, k.y, k.lift), "url(#beam)");
      out += `<ellipse cx="${f1(at(k.x + k.w / 2, k.y + k.d / 2, k.lift + k.h)[0])}" cy="${f1(at(k.x + k.w / 2, k.y + k.d / 2, k.lift + k.h)[1])}" rx="${f1(S * (k.w + k.d) * 0.62)}" ry="${f1(S * (k.w + k.d) * 0.36)}" fill="${c}" opacity=".22" filter="url(#bloom)"/>`;
    }
    out += crate(k);
  }
  return frame(out + names, `<filter id="bloom" x="-1" y="-1" width="3" height="3"><feGaussianBlur stdDeviation="22"/></filter><linearGradient id="beam" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#fde725" stop-opacity=".22"/><stop offset="1" stop-color="#fde725" stop-opacity="0"/></linearGradient>`);
}

/* ---------- The card ---------- */
interface Card {
  id: string;
  kicker: string;
  headline: string;
  /** One plain line under the headline, where the card needs to say what the project is. */
  sub?: string;
  /** Short facts along the foot, each a number and what it counts. */
  pills: [string, string][];
  /** One line of live data at the foot's right, as HTML. */
  readout?: string;
  colour: string;
  /** The picture: SVG or HTML laid out in a 1200×630 frame. */
  art: string;
  url: string;
  gradient?: boolean;
  /** The headline's width, where the picture needs more room. */
  width?: number;
}

// The site's own fonts, inlined: a page set from a string cannot load file:// URLs.
const font = (path: string) => `url(data:font/woff2;base64,${readFileSync(join(root, "node_modules/@fontsource-variable", path)).toString("base64")}) format("woff2")`;
const INTER = font("inter/files/inter-latin-opsz-normal.woff2");
const MONO = font("jetbrains-mono/files/jetbrains-mono-latin-wght-normal.woff2");

/** The picture alone, for the chapter's opener: the region of the card it is clipped to. */
const ART_CLIP = { x: 440, y: 40, width: 760, height: 560 };

function html(c: Card, height: number, bare = false) {
  const headline = escape(c.headline).replace(/\*(.+?)\*/g, "<em>$1</em>");
  const size = c.headline.replace(/\*/g, "").length > 30 ? 80 : 88;
  return `<!doctype html><html><head><style>
@font-face{font-family:Inter;src:${INTER};font-weight:100 900}
@font-face{font-family:Mono;src:${MONO};font-weight:100 800}
*{box-sizing:border-box;margin:0}
body{width:1200px;height:${height}px;overflow:hidden;background:#05080c;color:#e9eef5;font-family:Inter,sans-serif;position:relative;--k:${c.colour}}
.grid{position:absolute;inset:0;background-image:linear-gradient(rgb(190 210 230/.05) 1px,transparent 1px),linear-gradient(90deg,rgb(190 210 230/.05) 1px,transparent 1px);background-size:40px 40px;mask-image:radial-gradient(ellipse 70% 90% at 75% 45%,#000 10%,transparent 75%)}
.orb{position:absolute;border-radius:50%}
.o1{width:900px;height:900px;right:-260px;top:-300px;background:radial-gradient(circle,color-mix(in srgb,var(--k) 26%,transparent),transparent 60%)}
.o2{width:700px;height:700px;left:-300px;bottom:-380px;background:radial-gradient(circle,rgb(59 82 139/.32),transparent 62%)}
.art{position:absolute;left:0;top:${(height - 630) / 2}px;width:1200px;height:630px}
.art>svg{position:absolute;inset:0;overflow:visible}
.scrim{position:absolute;inset:0;background:linear-gradient(90deg,#05080c 0%,rgb(5 8 12/.93) 30%,rgb(5 8 12/.55) 47%,rgb(5 8 12/0) 62%),linear-gradient(0deg,rgb(5 8 12/.9) 0%,rgb(5 8 12/0) 24%)}
.brand{position:absolute;left:64px;top:52px;display:flex;align-items:center;gap:14px;font-weight:800;font-size:30px;letter-spacing:-.025em;color:#fff}
.brand svg{width:52px;height:42px;overflow:visible}.brand .br{fill:none;stroke:#fff;stroke-width:2.4;stroke-linecap:round;stroke-linejoin:round}.brand .wv{fill:none;stroke-width:2.3;stroke-linecap:round;stroke-linejoin:round}
.url{position:absolute;top:52px;right:56px;padding:12px 18px;border:1px solid rgb(190 210 230/.22);border-radius:12px;background:rgb(5 8 12/.72);font:500 20px/1 Mono,monospace;color:#dfe6ee;letter-spacing:.01em}
.kick{position:absolute;left:64px;top:${height === 630 ? 140 : 128}px;display:flex;align-items:center;gap:14px;font:600 18px/1 Mono,monospace;letter-spacing:.16em;text-transform:uppercase;color:var(--k)}
.kick::before{content:"";width:12px;height:12px;border-radius:50%;background:var(--k);box-shadow:0 0 0 5px color-mix(in srgb,var(--k) 22%,transparent),0 0 18px var(--k)}
.head{position:absolute;left:62px;top:${height === 630 ? 184 : 172}px;width:${c.width ?? 660}px}
h1{font-weight:800;font-size:${size}px;line-height:.97;letter-spacing:-.052em;color:#fff;text-wrap:balance;text-shadow:0 4px 40px rgb(0 0 0/.7)}
h1 em{font-style:normal;${c.gradient ? "background:linear-gradient(96deg,#6f9ce8,#2fc6b0 36%,#8fdc52 70%,#fde725);-webkit-background-clip:text;color:transparent" : "color:var(--k)"}}
.sub{margin:22px 0 0 2px;font-weight:500;font-size:26px;line-height:1.3;letter-spacing:-.012em;color:#c9d2de;text-wrap:balance;text-shadow:0 2px 20px rgb(0 0 0/.8)}
.sub b{font-weight:650;color:#fff}
.foot{position:absolute;left:64px;right:56px;bottom:${height === 630 ? 50 : 40}px;display:flex;gap:12px;align-items:center}
.pill{padding:14px 18px;border:1px solid color-mix(in srgb,var(--k) 38%,transparent);border-radius:12px;background:rgb(5 8 12/.8);font:500 21px/1 Mono,monospace;color:#c3ccd8;white-space:nowrap}
.pill b{color:color-mix(in srgb,var(--k) 55%,#fff);font-weight:600}
.read{margin-left:auto;padding:14px 18px;border:1px solid rgb(190 210 230/.24);border-radius:12px;background:rgb(5 8 12/.86);font:500 21px/1 Mono,monospace;color:#dfe6ee;white-space:nowrap}
.read .ok{color:#5fd38d}.read .no{color:#ff6b81}.read .dim{color:#7a8799}.read .sq{display:inline-block;width:12px;height:12px;border-radius:3px;margin:0 7px 0 2px;vertical-align:-1px}
.bar{position:absolute;left:0;right:0;bottom:0;height:8px;background:linear-gradient(90deg,#46327e,#365c8d 18%,#277f8e 36%,#1fa187 54%,#4ac16d 72%,#a0da39 88%,#fde725)}
.lab{font:600 17px Mono,monospace;fill:#fff;paint-order:stroke;stroke:#05080c;stroke-width:5px}
.crate{font:600 16px Mono,monospace;fill:#fff;paint-order:stroke;stroke:#05080c;stroke-width:5px}
.fn{font:500 15px Mono,monospace;fill:#94a1b2}.axis{font:500 14px Mono,monospace;fill:#c3ccd8}
.val{font:700 17px Mono,monospace;paint-order:stroke;stroke:#05080c;stroke-width:5px;stroke-linejoin:round}.val .nm{font-weight:500;fill:#c3ccd8}
.tick{font:600 18px Mono,monospace;fill:#94a1b2;paint-order:stroke;stroke:#05080c;stroke-width:5px;stroke-linejoin:round}
.tilt{position:absolute;transform-style:preserve-3d}
.wall{right:10px;top:14px;display:grid;grid-template-rows:repeat(3,192px);grid-auto-columns:256px;grid-auto-flow:column;gap:14px;transform:perspective(1400px) rotateY(-27deg) rotateX(3deg);transform-origin:100% 50%}
.g-tile{position:relative;margin:0;border-radius:16px;overflow:hidden;background:#0a1017;border:1px solid rgb(190 210 230/.2);box-shadow:0 24px 60px rgb(0 0 0/.55),inset 0 1px 0 rgb(255 255 255/.06)}
.g-tile img{position:absolute;inset:0;width:100%;height:100%;display:block}
.g-tile figcaption{position:absolute;left:10px;bottom:9px;padding:6px 10px;border-radius:8px;border:1px solid rgb(190 210 230/.18);background:rgb(5 8 12/.84);font:600 14px/1 Mono,monospace;color:#e9eef5;letter-spacing:.01em}
.proof-tilt{right:-34px;top:44px;transform:perspective(1500px) rotateY(-26deg) rotateX(5deg);transform-origin:100% 50%;filter:drop-shadow(0 0 26px rgb(253 231 37/.22))}
.speed-tilt{right:40px;top:112px;transform:perspective(1500px) rotateY(-18deg) rotateX(3deg);transform-origin:100% 50%}
.errs{right:34px;top:84px;display:flex;flex-direction:column;align-items:flex-start;gap:6px;transform:perspective(1500px) rotateY(-21deg) rotateX(4deg);transform-origin:100% 50%}
.ec{display:flex;align-items:center;gap:16px;margin-left:calc((4 - var(--i)) * 52px);padding:7px 20px 7px 11px;border:1px solid rgb(190 210 230/.2);border-radius:16px;background:rgb(8 13 19/.92);box-shadow:0 22px 50px rgb(0 0 0/.55);font-family:Mono,monospace;white-space:nowrap}
.ec svg{display:block;flex:none}
.ec-in{font-size:13.5px;font-weight:500;color:#94a1b2}
.ec-err{font-size:22px;font-weight:600;color:#c3ccd8}.ec-err b{font-weight:700;color:var(--k)}
.ec-ev{margin-top:4px;font-size:14px;color:#7a8799}
.ec-front{gap:24px;padding:16px 26px 16px 18px;border-color:color-mix(in srgb,var(--k) 60%,transparent);box-shadow:0 30px 80px rgb(0 0 0/.65),0 0 70px color-mix(in srgb,var(--k) 22%,transparent)}
.ec-front .ec-in{font-size:16px;color:#c3ccd8}.ec-front .ec-err{margin-top:8px;font-size:30px}.ec-front .ec-err b{text-shadow:0 0 18px color-mix(in srgb,var(--k) 60%,transparent)}.ec-front .ec-ev{margin-top:8px;font-size:15px}
.gv{font-family:Mono,monospace;font-weight:700;fill:#fff;paint-order:stroke;stroke:#05080c;stroke-width:3px;stroke-linejoin:round}.gv.nan{fill:#ffd6dc}
${bare ? ".grid,.orb,.scrim,.brand,.url,.kick,.head,.foot,.bar{display:none}" : ""}
.cert-tilt{right:40px;top:112px;transform:perspective(1600px) rotateY(-15deg) rotateX(5deg);transform-origin:100% 50%}
.cert{width:620px;padding:22px 26px 20px;border:1px solid color-mix(in srgb,var(--k) 45%,rgb(190 210 230/.2));border-radius:20px;background:rgb(8 13 19/.92);box-shadow:0 30px 80px rgb(0 0 0/.55),0 0 60px color-mix(in srgb,var(--k) 16%,transparent);font-family:Mono,monospace}
.cert-head{display:flex;align-items:baseline;justify-content:space-between;padding-bottom:14px;border-bottom:1px solid rgb(190 210 230/.14);font-size:21px;font-weight:600;color:#fff}.cert-head em{font-style:normal;font-size:15px;color:#94a1b2;font-weight:500}
.cert-top{display:flex;gap:22px;margin-top:16px}
.cert figure{margin:0}.cert figure svg{display:block;border-radius:6px;background:#121a24;outline:1px solid rgb(190 210 230/.18)}.cert figcaption{margin-top:8px;font-size:13px;color:#94a1b2;white-space:nowrap}
.k{font-size:12.5px;letter-spacing:.14em;text-transform:uppercase;color:#7a8799}
.cert-facts{width:172px;flex:none}.cert-facts .v{margin:4px 0 12px;font-size:25px;font-weight:600;color:#fff;white-space:nowrap}
.post{display:flex;height:14px;margin-top:8px;border-radius:5px;overflow:hidden}.post i{display:block}
.state{margin-top:7px;font-size:14px;color:#fde725;white-space:nowrap}
.cert-loss{flex:1}
.loss{display:flex;align-items:center;gap:10px;margin-top:9px;font-size:16px;color:#c3ccd8}.loss span{width:38px}.loss i{height:14px;border-radius:5px}.loss em{font-style:normal;color:#94a1b2;font-size:15px}
.cert-tries{display:flex;align-items:center;gap:12px;margin-top:18px;padding-top:16px;border-top:1px solid rgb(190 210 230/.14)}.cert-tries .k{width:84px}
.try{padding:10px 14px;border-radius:12px;border:1.5px solid}.try b{display:block;font:800 21px Inter;color:#fff}.try span{display:block;margin-top:3px;font-size:13.5px}
.try.no{border-color:#ff6b81;background:rgb(255 107 129/.08)}.try.no span,.try.no b{color:#ff8b9c}.try.ok{border-color:#2fd0a4;background:rgb(47 208 164/.1)}.try.ok span,.try.ok b{color:#5fe0bb}
.arrow{font-size:24px;color:#94a1b2}
.digest{margin-top:14px;font-size:14px;color:#7a8799}.digest span{color:#c3ccd8}
</style></head><body><div class="grid"></div><div class="orb o1"></div><div class="orb o2"></div>
<div class="art">${c.art}</div><div class="scrim"></div>
<div class="brand">${mark()}FrankenSciPy</div><p class="url">${escape(c.url)}</p>
<p class="kick">${escape(c.kicker)}</p><div class="head"><h1>${headline}</h1>${c.sub ? `<p class="sub">${c.sub}</p>` : ""}</div>
<div class="foot">${c.pills.map(([v, l]) => `<p class="pill"><b>${escape(v)}</b> ${escape(l)}</p>`).join("")}${c.readout ? `<p class="read">${c.readout}</p>` : ""}</div>
<div class="bar"></div></body></html>`;
}

/** The cards, one for the home page and one for each chapter. */
export async function cards(): Promise<Card[]> {
  const t = census.total;
  const chapter = (id: string) => chapters.find((c) => c.id === id)!;
  const base = (id: string, art: string, pills: [string, string][], readout?: string, headline?: string): Card => {
    const c = chapter(id);
    return {
      id,
      kicker: `${c.number} · ${c.label}`,
      headline: headline ?? c.card?.headline ?? c.title,
      pills,
      readout,
      colour: c.colour,
      art,
      url: `frankenscipy.com/${id}`,
    };
  };
  /** A chapter's opener fact, by position: the same number the chapter shows. */
  const fact = (id: string, i: number) => {
    const f = chapter(id).facts?.[i];
    if (!f) throw Error(`chapter ${id} has no fact ${i}`);
    return f[0];
  };
  const gallery = artGallery();
  const proof = await artProof();
  const casp = await artCasp();
  const ports = artPorts();
  const safety = await artSafety();
  const { rows: speedRows, factor } = await import("./figures/_speed-board");
  const faster = speedRows.filter((r) => r.ratio >= 1);
  const best = Math.max(...faster.map((r) => r.ratio));
  const sq = (c: string) => `<span class="sq" style="background:${c}"></span>`;
  return [
    {
      id: "home",
      kicker: "SciPy, rebuilt in Rust",
      headline: "SciPy’s math, *without the Python*.",
      sub: "Safe Rust. Checked against SciPy. Runs anywhere, <b>even in a browser tab</b>.",
      pills: [
        [grouped(t.real), `of ${grouped(t.applicable)} SciPy names`],
        [grouped(t.compared), "checked live"],
        ["0", "lines of unsafe"],
      ],
      colour: "#2fc6b0",
      art: gallery,
      url: "frankenscipy.com",
      gradient: true,
      width: 560,
    },
    {
      ...base(
        "surface",
        artSurface(),
        [
          [grouped(t.real), `of ${grouped(t.applicable)} implemented`],
          [grouped(t.compared), "compared live"],
        ],
        `${sq("#fde725")}compared live ${sq("#21918c")}implemented`,
      ),
      width: 560,
    },
    base(
      "proof",
      proof.html,
      [
        [grouped(facts.diffFiles), "diff tests"],
        [grouped(facts.toleranceContracts), "tolerances"],
      ],
      `${grouped(proof.total)} values <span class="dim">·</span> <span class="ok">each agrees to ${proof.least}+ digits</span>`,
    ),
    {
      ...base("casp", casp.html, [
        [fact("casp", 2), "calibration matrices"],
        [fact("casp", 3), "solves replayed"],
      ]),
      width: 500,
    },
    base("ports", ports.svg, [[fact("ports", 3), "classic SciPy codes ported"]], `Nelder–Mead <span class="dim">·</span> ${ports.iterates} iterates <span class="dim">·</span> <span class="ok">SciPy’s exact bits</span>`),
    {
      ...base("safety", safety, [
        [fact("safety", 0), "crates forbid unsafe"],
        [fact("safety", 2), "audited APIs"],
      ]),
      width: 500,
    },
    {
      ...base(
        "speed",
        await artSpeed(),
        [
          [factor(best), "faster at best"],
          [String(faster.length), "workloads faster"],
        ],
      ),
      width: 520,
    },
    {
      ...base(
        "start",
        artStart(),
        [
          [`v${facts.version}`, "on crates.io"],
          [String(crateList.length - 1), "crates"],
        ],
        `<span class="dim">$</span> cargo add fsci-linalg fsci-stats`,
      ),
      width: 520,
    },
  ];
}

if (import.meta.main) {
  const only = process.env.ONLY;
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    for (const c of await cards()) {
      if (only && c.id !== only) continue;
      for (const [name, height] of [[c.id, 630], [`${c.id}-wide`, 600]] as const) {
        const page = await browser.newPage({ viewport: { width: 1200, height }, deviceScaleFactor: 1 });
        await page.setContent(html(c, height), { waitUntil: "load" });
        await page.evaluate(() => document.fonts.ready);
        const over = await page.evaluate(() => {
          const foot = document.querySelector(".foot") as HTMLElement;
          return foot.scrollWidth > foot.clientWidth + 1;
        });
        if (over) console.warn(`${name}: the foot's pills overflow`);
        writeFileSync(join(dir, `${name}.jpg`), await page.screenshot({ type: "jpeg", quality: 90 }));
        await page.close();
      }
      if (c.id !== "home") {
        const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: ART.w / ART_CLIP.width });
        await page.setContent(html(c, 630, true), { waitUntil: "load" });
        await page.evaluate(() => document.fonts.ready);
        writeFileSync(join(artDir, `${c.id}.jpg`), await page.screenshot({ type: "jpeg", quality: 80, clip: ART_CLIP }));
        await page.close();
      }
      console.log(`drew media/share/${c.id}.jpg and ${c.id}-wide.jpg${c.id === "home" ? "" : `, and media/art/${c.id}.jpg`}`);
    }
  } finally {
    await browser.close();
  }
}
