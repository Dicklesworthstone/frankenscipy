/**
 * The same battery run twice: in this tab by the WebAssembly engine, and natively by the machine
 * that built the page (recorded by tools/rec_safety.py). Every value is one cell of a glyph grid,
 * filled where the two builds agree bit for bit and hollow where they do not.
 */
import { call, decode } from "../client/engine";
import { recorded } from "../client/data";
import { $, clamp, exact, failed, fmt, sci, ulps } from "./lib";

interface Row {
  id: string;
  label: string;
  crate: string;
  values: unknown[];
  digest: string | null;
}
interface Native {
  engine: { commit: string; target: string };
  rows: Row[];
}
interface Line {
  id: string;
  name: string;
  what: string;
  crate: string;
  here: number[];
  there: number[];
  same: boolean[];
  differ: number;
  gap: number;
  matched: boolean;
}

const esc = (s: string) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const range = (n: number, f: (i: number) => string) => Array.from({ length: n }, (_, i) => f(i));
/** What each value is, as tools/rec_safety.py and the engine's battery lay them out. */
const NAMES: Record<string, string[]> = {
  casp: [...range(6, (i) => `x[${i}]`), "rcond", ...range(4, (i) => `posterior[${i}]`), ...range(6, (i) => `expected loss[${i}]`), "backward error"],
  hilbert: range(8, (i) => `x[${i}]`),
  gamma: [0.5, 1.5, 4.5, 10.25, -1.5, 30.5, 170.5, 0.001].map((v) => `gamma(${exact(v)})`),
  gammaln: [0.5, 1.5, 4.5, 10.25, 1.5, 30.5, 170.5, 0.001].map((v) => `gammaln(${exact(v)})`),
  jv: [0.1, 1, 2.5, 7.3, 12, 25, 40, 99.5].map((v) => `jv(2.5, ${v})`),
  erf: [-3, -1, -0.25, 0, 0.1, 0.5, 1.5, 4].map((v) => `erf(${exact(v)})`),
  ppf: ["Normal", "Beta(2, 5)"].flatMap((d) => ["1e−10", "0.01", "0.2", "0.5", "0.8", "0.975", "0.999"].map((q) => `${d} ppf(${q})`)),
  lsoda: ["final A", "final B", "final C", "steps", "evaluations"],
  rfft: range(66, (i) => `bin ${i >> 1}, ${i % 2 ? "imaginary" : "real"}`),
};
/** Where a row's cells break into groups: after these indices. */
const BREAKS: Record<string, number[]> = { casp: [5, 6, 10, 16], ppf: [6] };

export default async function mount(root: HTMLElement) {
  const head = $(root, "[data-head]");
  const plot = $(root, "[data-plot]");
  const svg = $<SVGSVGElement>(root, "[data-svg]");
  const tip = $(root, "[data-tip]");
  const digest = $(root, "[data-digest]");
  const [native, reply] = await Promise.all([recorded<Native>("safety-native"), call("safety.bits")]);
  if (!reply.ok) {
    failed(plot, reply.error);
    head.textContent = "";
    return;
  }
  const lines: Line[] = (reply.rows as Row[]).map((r) => {
    const there = native.rows.find((n) => n.id === r.id);
    const here = r.values.map(decode);
    const ref = (there?.values ?? []).map(decode);
    let gap = 0;
    const same = here.map((v, i) => {
      const w = ref[i];
      const s = w !== undefined && ulps(v, w) === 0;
      if (!s && w !== undefined && Number.isFinite(v - w)) gap = Math.max(gap, Math.abs(v - w));
      return s;
    });
    const differ = same.filter((s) => !s).length;
    const [name, what = ""] = r.label.split(": ");
    return {
      id: r.id,
      // Each cell is one point, so "at 8 points" says nothing the row does not show.
      name: name!.replace(/ at \d+ points$/, ""),
      what,
      crate: r.crate,
      here,
      there: ref,
      same,
      differ,
      gap,
      matched: differ === 0 && here.length === ref.length && (!r.digest || r.digest === there?.digest),
    };
  });
  const values = lines.reduce((n, l) => n + l.here.length, 0);
  const sameN = lines.reduce((n, l) => n + l.here.length - l.differ, 0);
  const rowsSame = lines.filter((l) => l.matched).length;
  head.innerHTML = `<b>${fmt(sameN)} of ${fmt(values)}</b> values identical here and on ${esc(native.engine.target)} · <b>${rowsSame} of ${lines.length}</b> rows entirely`;
  plot.setAttribute(
    "aria-label",
    `Every value of the battery, this tab against the build machine. ${lines.map((l) => `${l.name}: ${l.here.length - l.differ} of ${l.here.length} with the same bits.`).join(" ")} Arrow keys move between values.`,
  );

  const casp = reply.rows.find((r: Row) => r.id === "casp") as Row | undefined;
  const nativeCasp = native.rows.find((n) => n.id === "casp");
  if (casp?.digest && nativeCasp?.digest) {
    const ok = casp.digest === nativeCasp.digest;
    digest.hidden = false;
    digest.innerHTML = `<span>Portfolio state digest after the 6×6 solve</span><code title="${esc(casp.digest)}">${esc(casp.digest.slice(0, 19))}…${esc(casp.digest.slice(-6))}</code><b class="${ok ? "ok-text" : "warn-text"}">${ok ? "the same in both builds" : `build machine: ${esc(nativeCasp.digest.slice(0, 19))}…`}</b>`;
  }

  /* ---------- The grid ---------- */
  let cells: { x: number; y: number; s: number; row: number; i: number }[] = [];
  let sel = -1;
  let width = 0;

  function draw() {
    const W = Math.max(280, Math.round(plot.clientWidth));
    width = W;
    const wide = W >= 700;
    const LW = wide ? clamp(Math.round(W * 0.2), 190, 250) : 0;
    const VW = wide ? 170 : 0;
    // rfft's 33 bins run as two lines, real over imaginary; on a phone its 66 values wrap at 22.
    const cols = wide ? 33 : 22;
    const c = wide ? clamp(Math.floor((W - LW - VW - 20) / (cols + 1)), 10, 24) : clamp(Math.floor(W / cols), 7, 16);
    const s = c - Math.max(2, Math.round(c * 0.2));
    let y = wide ? 4 : 0;
    let g = "";
    cells = [];
    lines.forEach((l, r) => {
      const perLine = l.id === "rfft" ? cols : l.here.length;
      const nLines = Math.ceil(l.here.length / perLine);
      const gridH = nLines * c;
      const RH = wide ? Math.max(38, gridH + 14) : 24 + gridH + 12;
      const top = y;
      g += `<line class="rule" x1="0" x2="${W}" y1="${top}" y2="${top}"/>`;
      if (wide) {
        g += `<text class="lb" x="0" y="${top + RH / 2 - 2}">${esc(l.name)}</text><text class="cr" x="0" y="${top + RH / 2 + 14}">${esc(l.crate)}</text>`;
      } else {
        g += `<text class="lb" x="0" y="${top + 17}">${esc(l.name)}</text>`;
      }
      const vx = W;
      const vy = wide ? top + RH / 2 + (l.matched ? 4 : -3) : top + 17;
      g += l.matched
        ? `<text class="vd ok big" x="${vx}" y="${vy}" text-anchor="end">✓</text>`
        : `<text class="vd warn" x="${vx}" y="${vy}" text-anchor="end">${l.differ} of ${l.here.length} differ</text>${wide ? `<text class="vg" x="${vx}" y="${vy + 16}" text-anchor="end">largest gap ${sci(l.gap)}</text>` : ""}`;
      const gx = wide ? LW : 0;
      const gy = wide ? top + (RH - gridH) / 2 : top + 26;
      const breaks = BREAKS[l.id] ?? [];
      l.here.forEach((_, i) => {
        const col = i % perLine;
        const line = Math.floor(i / perLine);
        const shift = breaks.filter((b) => i > b).length * Math.max(3, Math.round(c * 0.35));
        const x = gx + col * c + shift;
        const cy = gy + line * c;
        const same = l.same[i];
        g += same
          ? `<rect class="cs" x="${x}" y="${cy}" width="${s}" height="${s}" rx="${s > 12 ? 2.5 : 1.5}"/>`
          : `<rect class="cd" x="${x + 0.75}" y="${cy + 0.75}" width="${s - 1.5}" height="${s - 1.5}" rx="${s > 12 ? 2.5 : 1.5}"/><path class="cdx" d="M${x + 2} ${cy + s - 2}L${x + s - 2} ${cy + 2}"/>`;
        cells.push({ x, y: cy, s, row: r, i });
      });
      if (l.id === "rfft" && wide) g += `<text class="cr" x="${gx - 8}" y="${gy + s - 1}" text-anchor="end">re</text><text class="cr" x="${gx - 8}" y="${gy + c + s - 1}" text-anchor="end">im</text>`;
      y += RH;
    });
    g += `<line class="rule" x1="0" x2="${W}" y1="${y}" y2="${y}"/><rect class="sel" data-sel x="0" y="0" width="0" height="0" rx="3" visibility="hidden"/>`;
    svg.setAttribute("viewBox", `0 0 ${W} ${y + 2}`);
    svg.setAttribute("width", String(W));
    svg.setAttribute("height", String(y + 2));
    svg.innerHTML = g;
    if (sel >= 0) show(sel);
  }

  function show(k: number) {
    const cell = cells[k];
    if (!cell) return hide();
    sel = k;
    const l = lines[cell.row]!;
    const v = l.here[cell.i]!;
    const w = l.there[cell.i];
    const u = w === undefined ? Infinity : ulps(v, w);
    const box = svg.querySelector("[data-sel]")!;
    box.setAttribute("x", String(cell.x - 2.5));
    box.setAttribute("y", String(cell.y - 2.5));
    box.setAttribute("width", String(cell.s + 5));
    box.setAttribute("height", String(cell.s + 5));
    box.setAttribute("visibility", "visible");
    tip.innerHTML = `<b>${esc(l.name)} · ${esc(NAMES[l.id]?.[cell.i] ?? `value ${cell.i + 1}`)}</b><span><i>this tab</i>${exact(v)}</span><span><i>native</i>${w === undefined ? "–" : exact(w)}</span><span class="${u === 0 ? "ok-text" : "warn-text"}">${u === 0 ? "same bits" : `${Number.isFinite(u) ? fmt(u) : "∞"} ulp apart`}</span>`;
    tip.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = `${clamp(cell.x + cell.s / 2 - tw / 2, 4, width - tw - 4)}px`;
    tip.style.top = `${cell.y + cell.s + 8}px`;
  }
  function hide() {
    sel = -1;
    tip.hidden = true;
    svg.querySelector("[data-sel]")?.setAttribute("visibility", "hidden");
  }

  plot.addEventListener("pointermove", (e) => {
    const b = svg.getBoundingClientRect();
    const px = e.clientX - b.left;
    const py = e.clientY - b.top;
    const k = cells.findIndex((h) => px >= h.x - 1.5 && px < h.x + h.s + 1.5 && py >= h.y - 1.5 && py < h.y + h.s + 1.5);
    if (k >= 0 && k !== sel) show(k);
    else if (k < 0 && document.activeElement !== plot) hide();
  });
  plot.addEventListener("pointerleave", () => {
    if (document.activeElement !== plot) hide();
  });
  // Keyboard: start on the first value that differs, if any.
  plot.addEventListener("focus", () => show(sel >= 0 ? sel : Math.max(0, cells.findIndex((h) => !lines[h.row]!.same[h.i]))));
  plot.addEventListener("blur", hide);
  plot.addEventListener("keydown", (e) => {
    const cur = cells[Math.max(0, sel)];
    if (!cur) return;
    let k = -1;
    if (e.key === "ArrowRight") k = Math.min(cells.length - 1, sel + 1);
    else if (e.key === "ArrowLeft") k = Math.max(0, sel - 1);
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      const row = clamp(cur.row + (e.key === "ArrowDown" ? 1 : -1), 0, lines.length - 1);
      const inRow = cells.filter((h) => h.row === row);
      const near = inRow.reduce((best, h) => (Math.abs(h.x - cur.x) < Math.abs(best.x - cur.x) ? h : best), inRow[0]!);
      k = cells.indexOf(near);
    } else if (e.key === "Escape") return hide();
    else return;
    e.preventDefault();
    show(k);
  });

  new ResizeObserver(() => {
    if (Math.abs(plot.clientWidth - width) > 1) draw();
  }).observe(plot);
  draw();
}
