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
import { baseline, ridge, ridgeTone, scaleFor, xAt } from "./figures/_ridges";
import { ACTION, STATES } from "./figures/_casp-common";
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
const num = (v: unknown) => (typeof v === "number" ? v : v === "inf" ? Infinity : v === "-inf" ? -Infinity : NaN);
const sci = (v: number) => {
  const e = Math.floor(Math.log10(Math.abs(v)));
  return `${(v / 10 ** e).toFixed(1)}e${e}`;
};

/* ---------- Colour and projection helpers ---------- */
const rgb = (c: string) => (c.startsWith("#") ? [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)) : c.match(/\d+/g)!.slice(0, 3).map(Number));
const shade = (c: string, k: number) => `rgb(${rgb(c).map((v) => Math.round(v * k)).join(" ")})`;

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

/** The 1200×630 frame every picture is drawn in. */
const frame = (body: string, defs = "") =>
  `<svg viewBox="0 0 1200 630" width="1200" height="630" xmlns="http://www.w3.org/2000/svg"><defs><filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>${defs}</defs>${body}</svg>`;

/* ---------- Pictures ---------- */

/**
 * The hero's twenty Bessel ridges as SciPy recorded them, running off the card, with one value
 * pinned: SciPy's and FrankenSciPy's answers for the same input, and the ulps between them.
 */
async function artHome() {
  const rec = data("hero-jv");
  const v = doubles(rec.values);
  const n: number = rec.params.length;
  const cols: number = rec.xs.length;
  const scale = scaleFor(v);
  const live = await engine("hero.ridges", { family: "jv", params: rec.params, xs: rec.xs });
  const [T, K] = [318, 0.985];
  let out = `<g transform="translate(${T} 6) scale(${K})">`;
  for (let i = 0; i < n; i++) {
    const { line, fill } = ridge(v, i, n, cols, scale, 2);
    const c = viridis(ridgeTone(i, n));
    out += `<path d="${fill}" fill="#05080c" fill-opacity=".96"/><path d="${line}" fill="none" stroke="${c}" stroke-width="2.7" style="filter:drop-shadow(0 0 7px ${c})"/>`;
  }
  out += "</g>";
  // The pinned value: order 12 at its tallest point.
  const i = 12;
  let j = 0;
  for (let k = 1; k < cols; k++) if (v[i * cols + k]! > v[i * cols + j]!) j = k;
  const px = T + xAt(i, n, j, cols) * K;
  const py = 6 + (baseline(i, n) - v[i * cols + j]! * scale) * K;
  const sc = v[i * cols + j]!;
  const rs = num((live.rows as unknown[][])[i]![j]);
  const u = ulps(rs, sc);
  const tone = viridis(ridgeTone(i, n));
  // Seventeen significant digits name a double exactly; the digits the two answers share are lit.
  const [a17, b17] = [sc.toPrecision(17), rs.toPrecision(17)];
  let k = 0;
  while (k < a17.length && a17[k] === b17[k]) k++;
  const digits = a17.slice(0, k).replace(/^0\.0*/, "").replace(".", "").length;
  const lit = (s: string) => `<b>${s.slice(0, k)}</b><i>${s.slice(k)}</i>`;
  const [bx, by] = [px + 64, py - 250];
  out += `<circle cx="${f1(px)}" cy="${f1(py)}" r="16" fill="none" stroke="#fff" stroke-opacity=".55" stroke-width="2"/><circle cx="${f1(px)}" cy="${f1(py)}" r="6.5" fill="#fff" filter="url(#glow)"/><path d="M${f1(px + 11)} ${f1(py - 11)}L${f1(bx + 24)} ${f1(by + 178)}" stroke="#fff" stroke-opacity=".6" stroke-width="1.6" fill="none"/>`;
  out += `<foreignObject x="${f1(bx)}" y="${f1(by)}" width="390" height="190"><div xmlns="http://www.w3.org/1999/xhtml" class="pin" style="--k:${tone}"><p class="pin-call">jv(${rec.params[i]}, ${Number(rec.xs[j]).toFixed(3)})<small>one call, both sides</small></p><p><span class="py">SciPy</span>${lit(a17)}</p><p><span class="rs">Rust</span>${lit(b17)}</p><p class="pin-u">${u === 0 ? "identical bits" : `same to ${digits} digits · ${u} ulp${u === 1 ? "" : "s"} apart`}</p></div></foreignObject>`;
  return frame(out);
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
    const c = st === "c" ? viridis(0.74 + (0.26 * ((t.r[0] * 37) % 11)) / 10) : st === "r" ? "#21918c" : st === "m" ? "#ff6b81" : "#3a4452";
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
  const count = { same: 0, four: 0, more: 0, total: 0 };
  const W = 820;
  const L = 150;
  const h = 560 / rows.length;
  let out = "";
  rows.forEach((r: any, i: number) => {
    const live: unknown[] = reply.rows[i].values;
    const w = (W - L) / live.length;
    out += `<text x="${L - 14}" y="${f1(i * h + h / 2 + 6)}" text-anchor="end" class="fn">${escape(r.fn)}</text>`;
    live.forEach((v, j) => {
      const u = ulps(num(v), r.scipy[j]);
      count.total++;
      if (u === 0) count.same++;
      else if (u <= 4) count.four++;
      else count.more++;
      const c = u === 0 ? "#fde725" : u <= 4 ? "#5ec962" : u <= 256 ? "#21918c" : "#3b528b";
      out += `<rect x="${f1(L + j * w)}" y="${f1(i * h + 4)}" width="${f1(w + 0.4)}" height="${f1(h - 8)}" fill="${c}"/>`;
    });
  });
  const svg = `<svg viewBox="0 0 ${W} 560" width="${W}" height="560" xmlns="http://www.w3.org/2000/svg">${out}</svg>`;
  return { html: `<div class="tilt proof-tilt">${svg}</div>`, count };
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
  return { svg: frame(out), iterates: path.length };
}

/** One solve fingerprinted twice, with 0.0 and with −0.0 in one entry: the digits that change are lit. */
async function artSafety() {
  const a = [
    [4, 1, 0],
    [1, 3, 1],
    [0, 1, 2],
  ];
  const b = [1, 2, 3];
  const zero = (await engine("safety.audit", { a, b })).fingerprint as string;
  const neg = (await engine("safety.audit", { a: [[4, 1, "-0"], [1, 3, 1], [0, 1, 2]], b })).fingerprint as string;
  const hex = (s: string) => s.replace(/^blake3:/, "");
  const [p, q] = [hex(zero), hex(neg)];
  if (p.length !== 64 || q.length !== 64) throw Error("safety.audit returned no 64-digit fingerprint");
  let differ = 0;
  for (let k = 0; k < 64; k++) differ += p[k] !== q[k] ? 1 : 0;
  const grid = (s: string, other: string, label: string) =>
    `<div class="hexg"><p class="hexl">${label}</p><div class="hex">${[...s]
      .map((d, k) => (d !== other[k] ? `<b style="--k:${viridis(0.55 + (0.45 * ((k * 5) % 8)) / 7)}">${d}</b>` : `<i>${d}</i>`))
      .join("")}</div></div>`;
  return { html: `<div class="tilt safety-tilt">${grid(p, q, "A[0][2] = 0.0")}<span class="neq">≠</span>${grid(q, p, "A[0][2] = −0.0")}</div>`, differ };
}

/** The scoreboard in perspective: every same-run ratio from the fastest win to the slowest loss. */
async function artSpeed() {
  const { rows, factor } = await import("./figures/_speed-board");
  const sorted = [...rows].sort((a, b) => b.ratio - a.ratio);
  const W = 640;
  const H = 330;
  const lo = Math.log10(0.05);
  const hi = Math.log10(150);
  const x = (r: number) => 150 + ((Math.log10(r) - lo) / (hi - lo)) * (W - 150 - 64);
  const h = H / sorted.length;
  let out = `<line x1="${f1(x(1))}" y1="-8" x2="${f1(x(1))}" y2="${H + 8}" stroke="#fff" stroke-opacity=".6" stroke-width="2" stroke-dasharray="4 5"/><text x="${f1(x(1))}" y="-18" text-anchor="middle" class="axis">same speed as SciPy</text>`;
  sorted.forEach((r, i) => {
    const y = i * h;
    const a = Math.min(x(1), x(r.ratio));
    const w = Math.max(3, Math.abs(x(r.ratio) - x(1)));
    const c = r.ratio >= 1 ? viridis(0.45 + 0.55 * Math.min(1, Math.log10(r.ratio) / 2.1)) : "#ff6b81";
    out += `<rect x="${f1(a)}" y="${f1(y + h * 0.14)}" width="${f1(w)}" height="${f1(h * 0.72)}" rx="${f1(h * 0.18)}" fill="${c}"/>`;
    // The extremes are named; the rest read as the shape of the board.
    if (i < 3 || i >= sorted.length - 2) {
      const right = r.ratio >= 1;
      out += `<text x="${f1(right ? a - 10 : x(1) + 10)}" y="${f1(y + h / 2 + 5)}" text-anchor="${right ? "end" : "start"}" class="fn">${escape(r.label)}</text><text x="${f1(right ? x(r.ratio) + 8 : a - 8)}" y="${f1(y + h / 2 + 6)}" text-anchor="${right ? "start" : "end"}" class="val" fill="${c}">${factor(r.ratio)}</text>`;
    }
  });
  out += `<text x="${f1(x(1) + 14)}" y="${H + 30}" class="axis">faster →</text><text x="${f1(x(1) - 14)}" y="${H + 30}" text-anchor="end" class="axis">← slower</text>`;
  const svg = `<svg viewBox="0 -40 ${W} ${H + 80}" width="${W}" height="${H + 80}" xmlns="http://www.w3.org/2000/svg">${out}</svg>`;
  return `<div class="tilt speed-tilt">${svg}</div>`;
}

/** The crates as blocks, tall and bright by their lines of source, each named. */
function artStart() {
  const list = crateList.filter((c) => c.name !== "fsci-conformance").sort((a, b) => b.lines - a.lines);
  const COLS = 6;
  const GAP = 2.7;
  const { box, at, quad, p } = iso(850, 214, 20);
  const max = Math.log10(list[0]!.lines);
  const min = Math.log10(Math.min(...list.map((c) => c.lines)));
  const tiles = list.map((c, k) => ({ c, x: (k % COLS) * GAP, y: Math.floor(k / COLS) * GAP, t: (Math.log10(c.lines) - min) / (max - min) }));
  const rowsN = Math.ceil(list.length / COLS);
  let out = quad(p(-0.6, -0.6, 0), p(COLS * GAP - 0.5, -0.6, 0), p(COLS * GAP - 0.5, rowsN * GAP - 0.5, 0), p(-0.6, rowsN * GAP - 0.5, 0), "rgb(18 26 36 / .8)", ' stroke="rgb(190 210 230 / .16)"');
  // Each block is labelled on its own top, so a label is drawn with its block and the blocks in front cover both.
  for (const t of [...tiles].sort((a, b) => a.x + a.y - (b.x + b.y) || a.x - b.x)) {
    const h = 0.7 + 4.2 * t.t;
    const colour = viridis(0.25 + 0.75 * t.t);
    out += box(t.x, t.y, 1.6, 1.6, h, colour);
    const [lx, ly] = at(t.x + 0.8, t.y + 0.8, h);
    out += `<text x="${f1(lx)}" y="${f1(ly + 5)}" text-anchor="middle" class="crate">${escape(t.c.name.replace("fsci-", ""))}</text>`;
  }
  return frame(out);
}

/* ---------- The card ---------- */
interface Card {
  id: string;
  kicker: string;
  headline: string;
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
.kick{position:absolute;left:64px;top:140px;display:flex;align-items:center;gap:14px;font:600 18px/1 Mono,monospace;letter-spacing:.16em;text-transform:uppercase;color:var(--k)}
.kick::before{content:"";width:12px;height:12px;border-radius:50%;background:var(--k);box-shadow:0 0 0 5px color-mix(in srgb,var(--k) 22%,transparent),0 0 18px var(--k)}
h1{position:absolute;left:62px;top:184px;width:${c.width ?? 660}px;font-weight:800;font-size:${size}px;line-height:.97;letter-spacing:-.052em;color:#fff;text-wrap:balance;text-shadow:0 4px 40px rgb(0 0 0/.7)}
h1 em{font-style:normal;${c.gradient ? "background:linear-gradient(96deg,#6f9ce8,#2fc6b0 36%,#8fdc52 70%,#fde725);-webkit-background-clip:text;color:transparent" : "color:var(--k)"}}
.foot{position:absolute;left:64px;right:56px;bottom:${height === 630 ? 50 : 40}px;display:flex;gap:12px;align-items:center}
.pill{padding:14px 18px;border:1px solid color-mix(in srgb,var(--k) 38%,transparent);border-radius:12px;background:rgb(5 8 12/.8);font:500 19px/1 Mono,monospace;color:#c3ccd8;white-space:nowrap}
.pill b{color:color-mix(in srgb,var(--k) 55%,#fff);font-weight:600}
.read{margin-left:auto;padding:14px 18px;border:1px solid rgb(190 210 230/.24);border-radius:12px;background:rgb(5 8 12/.86);font:500 19px/1 Mono,monospace;color:#dfe6ee;white-space:nowrap}
.read .ok{color:#5fd38d}.read .no{color:#ff6b81}.read .dim{color:#7a8799}.read .sq{display:inline-block;width:12px;height:12px;border-radius:3px;margin:0 7px 0 2px;vertical-align:-1px}
.bar{position:absolute;left:0;right:0;bottom:0;height:8px;background:linear-gradient(90deg,#46327e,#365c8d 18%,#277f8e 36%,#1fa187 54%,#4ac16d 72%,#a0da39 88%,#fde725)}
.lab{font:600 17px Mono,monospace;fill:#fff;paint-order:stroke;stroke:#05080c;stroke-width:5px}
.crate{font:600 16px Mono,monospace;fill:#fff;paint-order:stroke;stroke:#05080c;stroke-width:5px}
.fn{font:500 15px Mono,monospace;fill:#94a1b2}.axis{font:500 14px Mono,monospace;fill:#c3ccd8}.val{font:700 17px Mono,monospace}
.pin{padding:16px 18px;border:1px solid color-mix(in srgb,var(--k) 60%,transparent);border-radius:14px;background:rgb(8 13 19/.9);box-shadow:0 0 40px color-mix(in srgb,var(--k) 25%,transparent);font:500 17px/1.25 Mono,monospace;color:#c3ccd8}
.pin p{display:flex;gap:12px;align-items:baseline}.pin p+p{margin-top:8px}
.pin .pin-call{color:#fff;font-weight:600;font-size:19px;margin-bottom:12px}
.pin span{width:52px;font-size:14px;letter-spacing:.06em;text-transform:uppercase}.pin .py{color:#6f9ce8}.pin .rs{color:#f0a35e}
.pin b{color:#fff;font-weight:500}.pin i{font-style:normal;color:#5b6676}.pin small{margin-left:auto;font-size:13px;color:#7a8799;font-weight:500}.pin .pin-u{margin-top:12px;color:#fde725;font-weight:700}
.tilt{position:absolute;transform-style:preserve-3d}
.proof-tilt{right:-34px;top:44px;transform:perspective(1500px) rotateY(-26deg) rotateX(5deg);transform-origin:100% 50%;filter:drop-shadow(0 0 26px rgb(253 231 37/.22))}
.speed-tilt{right:40px;top:112px;transform:perspective(1500px) rotateY(-18deg) rotateX(3deg);transform-origin:100% 50%}
.safety-tilt{right:28px;top:120px;display:flex;align-items:center;gap:26px;transform:perspective(1400px) rotateY(-20deg) rotateX(8deg);transform-origin:100% 50%}
.hexg{padding:20px 22px 22px;border:1px solid rgb(190 210 230/.2);border-radius:18px;background:rgb(8 13 19/.82)}
.hexl{font:600 16px Mono,monospace;color:#94a1b2;margin-bottom:12px}
.hex{display:grid;grid-template-columns:repeat(8,26px);row-gap:2px;font:700 33px/1.32 Mono,monospace;text-align:center}
.hex i{font-style:normal;color:#2c3542}.hex b{color:var(--k);text-shadow:0 0 14px var(--k)}
.neq{font:800 56px Inter;color:#fff;text-shadow:0 0 24px #fff}
${bare ? ".grid,.orb,.scrim,.brand,.url,.kick,h1,.foot,.bar{display:none}" : ""}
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
<p class="kick">${escape(c.kicker)}</p><h1>${headline}</h1>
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
  const home = await artHome();
  const proof = await artProof();
  const casp = await artCasp();
  const ports = artPorts();
  const safety = await artSafety();
  const { rows: speedRows, factor } = await import("./figures/_speed-board");
  const faster = speedRows.filter((r) => r.ratio >= 1);
  const best = Math.max(...speedRows.map((r) => r.ratio));
  const worst = Math.min(...speedRows.map((r) => r.ratio));
  const sq = (c: string) => `<span class="sq" style="background:${c}"></span>`;
  return [
    {
      id: "home",
      kicker: "SciPy, rebuilt in Rust",
      headline: "SciPy’s math, *without the Python*.",
      pills: [
        [grouped(t.real), `of ${grouped(t.applicable)} names`],
        [grouped(t.compared), "checked live"],
        ["0", "lines of unsafe"],
        [grouped(facts.tests), "tests"],
      ],
      colour: "#2fc6b0",
      art: home,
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
        `${sq("#fde725")}compared ${sq("#21918c")}implemented ${sq("#ff6b81")}missing`,
      ),
      width: 560,
    },
    base(
      "proof",
      proof.html,
      [
        [grouped(facts.diffFiles), "diff test files"],
        [grouped(facts.toleranceContracts), "tolerance contracts"],
      ],
      `${grouped(proof.count.total)} values <span class="dim">·</span> ${sq("#fde725")}${grouped(proof.count.same)} same bits`,
    ),
    {
      ...base("casp", casp.html, [
        [fact("casp", 2), "calibration matrices"],
        [fact("casp", 3), "solves replayed"],
      ]),
      width: 500,
    },
    base("ports", ports.svg, [[fact("ports", 3), "algorithms ported"]], `Nelder–Mead <span class="dim">·</span> ${ports.iterates} iterates <span class="dim">·</span> <span class="ok">SciPy’s exact bits</span>`),
    {
      ...base("safety", safety.html, [[fact("safety", 0), "crates forbid unsafe"]], `0.0 vs −0.0 <span class="dim">·</span> <span class="ok">${safety.differ} of 64</span> digits change`, "Every call, *fingerprinted*."),
      width: 500,
    },
    {
      ...base("speed", await artSpeed(), [
        [factor(best), "fastest"],
        [factor(worst), "slowest"],
      ], `<span class="ok">${faster.length} faster</span> <span class="dim">·</span> <span class="no">${speedRows.length - faster.length} slower</span> <span class="dim">· same run, same machine</span>`),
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
