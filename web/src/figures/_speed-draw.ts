/**
 * The speed chapter's two charts, drawn as SVG markup. The build draws them once, for the first
 * paint and for readers without scripts; the figures redraw them at the width they are shown, so
 * their text keeps its size on a phone. Nothing here touches the page or the file system.
 */

/** 145.1 as "145×", 0.47 as "2.1×": the factor by which the faster side won. */
export function factor(r: number) {
  const f = r >= 1 ? r : 1 / r;
  return `${f >= 10 ? Math.round(f).toLocaleString("en-US") : f.toFixed(f >= 2 ? 1 : 2)}×`;
}

const esc = (s: string) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const f1 = (v: number) => v.toFixed(1);

/* ---------- The scoreboard ---------- */

/** The ratio axis: FrankenSciPy 250× faster at the right; at the left, parity, or SciPy 25× faster where a row is a loss. */
export const LO = 0.04;
export const HI = 250;
const TICKS: [ratio: number, label: string][] = [
  [0.1, "10×"],
  [1, "1×"],
  [3, "3×"],
  [10, "10×"],
  [30, "30×"],
  [100, "100×"],
];

export interface BoardRow {
  /** The row's name inside the plot, short enough for a phone. */
  short: string;
  /** SciPy's time over FrankenSciPy's: above 1, FrankenSciPy finished first. */
  ratio: number;
  ci?: [number, number];
  /** What a screen reader hears for the row. */
  say: string;
}

export interface Board {
  svg: string;
  width: number;
  height: number;
  /** The middle of each row, in the chart's own units. */
  ys: number[];
}

/**
 * Every row as a bar from parity with the factor at its end. With a loss on the board, parity sits
 * where the log scale puts it and each name goes on its bar's empty side; with wins only, the
 * names take a column of their own, left of parity.
 */
export function drawBoard(rows: BoardRow[], W: number): Board {
  const narrow = W < 560;
  const font = narrow ? 10.5 : 12;
  const rowH = narrow ? 26 : 32;
  const top = narrow ? 28 : 32;
  const bottom = 28;
  const pad = 2;
  const losses = rows.some((r) => r.ratio < 1);
  const left = losses ? pad : Math.ceil(Math.max(...rows.map((r) => r.short.length)) * font * 0.62) + 18;
  const lo = Math.log10(losses ? LO : 1);
  const hi = Math.log10(HI);
  const x = (r: number) => left + ((Math.log10(r) - lo) / (hi - lo)) * (W - pad - left);
  const H = top + rows.length * rowH + bottom;
  const one = x(1);
  const foot = H - bottom;
  // One gradient across each side, so a bar's colour at its tip says how far it reached.
  let g = `<defs><linearGradient id="sbc-win" gradientUnits="userSpaceOnUse" x1="${f1(one)}" x2="${W - pad}" y1="0" y2="0"><stop offset="0" stop-color="#1fa187"/><stop offset=".5" stop-color="#7ad151"/><stop offset="1" stop-color="#e3ea3a"/></linearGradient>${losses ? `<linearGradient id="sbc-loss" gradientUnits="userSpaceOnUse" x1="${f1(one)}" x2="${pad}" y1="0" y2="0"><stop offset="0" stop-color="#a8405a"/><stop offset="1" stop-color="#ff6b81"/></linearGradient>` : ""}</defs>`;
  // The sides, faintly tinted, and the axis: decoration to a screen reader, which hears each row instead.
  g += `<g aria-hidden="true">${losses ? `<rect class="sbc-side loss" x="${pad}" y="${top - 8}" width="${f1(one - pad)}" height="${foot - top + 16}"/>` : ""}<rect class="sbc-side win" x="${f1(one)}" y="${top - 8}" width="${f1(W - pad - one)}" height="${foot - top + 16}"/>`;
  for (const [t, label] of TICKS) {
    if (t < 10 ** lo || t > HI) continue;
    // On a phone the 30× tick would crowd its neighbours.
    if (t === 30 && narrow) continue;
    const cls = t === 1 ? " one" : t === 3 ? " bar3" : "";
    g += `<line class="sbc-grid${cls}" x1="${f1(x(t))}" x2="${f1(x(t))}" y1="${top - 8}" y2="${foot + 8}"/><text class="sbc-tick${cls}" x="${f1(x(t))}" y="${H - 6}" text-anchor="middle" font-size="${narrow ? 10 : 11}">${label}</text>`;
  }
  const dir = narrow ? 10 : 11.5;
  if (losses) g += `<text class="sbc-dir loss" x="${f1(one - 10)}" y="${top - 14}" text-anchor="end" font-size="${dir}">← SciPy faster</text>`;
  g += `<text class="sbc-dir win" x="${f1(one + 10)}" y="${top - 14}" font-size="${dir}">FrankenSciPy faster →</text>`;
  g += "</g>";
  const ys: number[] = [];
  const bh = Math.round(rowH * 0.56);
  rows.forEach((r, i) => {
    const y0 = top + i * rowH;
    const cy = y0 + rowH / 2;
    ys.push(cy);
    const win = r.ratio >= 1;
    const end = x(r.ratio);
    const [a, b] = win ? [one, end] : [end, one];
    const label = factor(r.ratio);
    const tw = label.length * font * 0.62 + 2;
    // The factor goes past the bar's end, and its whisker, where there is room, and inside the bar where there is not.
    const reach = r.ci ? (win ? Math.max(end, x(r.ci[1])) : Math.min(end, x(r.ci[0]))) : end;
    const outside = win ? W - pad - reach >= tw + 12 : reach - pad >= tw + 12;
    const inner = r.ci ? (win ? Math.min(end, x(r.ci[0])) : Math.max(end, x(r.ci[1]))) : end;
    const vx = win ? (outside ? reach + 7 : inner - 6) : outside ? reach - 7 : inner + 6;
    const anchor = win === outside ? "start" : "end";
    g += `<g class="sbc-row ${win ? "win" : "loss"}" data-i="${i}" role="option" aria-selected="false" tabindex="-1" style="--i:${i}"><desc>${esc(r.say)}</desc>`;
    g += `<rect class="sbc-hit" x="0" y="${y0}" width="${W}" height="${rowH}" rx="5"/>`;
    g += `<rect class="sbc-fill" x="${f1(a)}" y="${f1(cy - bh / 2)}" width="${f1(Math.max(1.5, b - a))}" height="${bh}" rx="3" fill="url(#sbc-${win ? "win" : "loss"})"/>`;
    if (r.ci) {
      const [c0, c1] = [x(r.ci[0]), x(r.ci[1])];
      g += `<path class="sbc-ci" d="M${f1(c0)} ${f1(cy)}H${f1(c1)}M${f1(c0)} ${f1(cy - 4)}v8M${f1(c1)} ${f1(cy - 4)}v8"/>`;
    }
    g += `<text class="sbc-name" x="${f1(win ? one - 8 : one + 8)}" y="${f1(cy + font * 0.36)}" text-anchor="${win ? "end" : "start"}" font-size="${font}">${esc(r.short)}</text>`;
    g += `<text class="sbc-val${outside ? "" : " in"}" x="${f1(vx)}" y="${f1(cy + font * 0.36)}" text-anchor="${anchor}" font-size="${font}">${label}</text>`;
    g += "</g>";
  });
  return { svg: g, width: W, height: H, ys };
}

/* ---------- The optimization loop ---------- */

export type Tone = "bad" | "good" | "ok" | "";
export const STEPS = ["Baseline", "Profile", "Lever", "Prove", "Measure", "Decide"];

export interface LoopCase {
  id: string;
  /** SciPy ÷ FrankenSciPy at the baseline and at the re-measure: below 1 SciPy is faster. */
  before: number;
  after: number;
  /** The number and the word under it, at each measured end. */
  from: [string, string];
  to: [string, string];
  /** What each step found, in a word or two; empty where the plot carries the number. */
  tokens: string[];
  tones: Tone[];
  kept: boolean;
}

/** One change as a path on the ratio scale, above a rail of the six steps it went through. */
export function drawLoop(c: LoopCase, W: number) {
  const narrow = W < 440;
  const PT = 20;
  const PB = 164;
  const RAIL = 208;
  const H = RAIL + (narrow ? 44 : 48);
  const pad = 6;
  const cx = (i: number) => pad + ((W - 2 * pad) * (i + 0.5)) / 6;
  const lo = Math.log10(1 / 200);
  const hi = Math.log10(200);
  const y = (r: number) => PB - ((Math.log10(r) - lo) / (hi - lo)) * (PB - PT);
  const one = y(1);
  const [x1, y1] = [cx(0), y(c.before)];
  const [x5, y5] = [cx(4), y(c.after)];
  const xm = (x1 + x5) / 2;
  const id = `lpg-${c.id}`;
  const small = narrow ? 9.5 : 11;
  let g = `<defs><linearGradient id="${id}" gradientUnits="userSpaceOnUse" x1="${f1(x1)}" y1="${f1(y1)}" x2="${f1(x5)}" y2="${f1(y5)}"><stop offset="0" stop-color="#ff6b81"/><stop offset="1" stop-color="${c.kept ? "#7ad151" : "#f6c453"}"/></linearGradient></defs>`;
  g += `<rect class="lp-zone up" x="${pad}" y="${PT}" width="${W - 2 * pad}" height="${f1(one - PT)}"/><rect class="lp-zone down" x="${pad}" y="${f1(one)}" width="${W - 2 * pad}" height="${f1(PB - one)}"/>`;
  for (let i = 0; i < 6; i++) g += `<line class="lp-guide" x1="${f1(cx(i))}" x2="${f1(cx(i))}" y1="${PT}" y2="${RAIL}"/>`;
  g += `<line class="lp-one" x1="${pad}" x2="${W - pad}" y1="${f1(one)}" y2="${f1(one)}"/>`;
  // The sides are named at the left, where the path is still flat; the right is kept for the result.
  g += `<text class="lp-zl up" x="${pad + 6}" y="${f1(one - 7)}" font-size="${small}">↑ FrankenSciPy faster</text><text class="lp-zl down" x="${pad + 6}" y="${f1(one + 6 + small)}" font-size="${small}">↓ SciPy faster</text>`;
  g += `<path class="lp-path" pathLength="1" d="M${f1(x1)} ${f1(y1)}C${f1(xm)} ${f1(y1)} ${f1(xm)} ${f1(y5)} ${f1(x5)} ${f1(y5)}" stroke="url(#${id})"/>`;
  const big = narrow ? 16 : 20;
  const label = (tone: string, num: string, word: string, x: number, y: number, oneLine: boolean) =>
    oneLine
      ? `<text class="lp-num ${tone}" x="${f1(x)}" y="${f1(y)}" font-size="${big}">${esc(num)}<tspan class="lp-word" dx="5" font-size="${small}">${esc(word)}</tspan></text>`
      : `<text class="lp-num ${tone}" x="${f1(x)}" y="${f1(y)}" font-size="${big}">${esc(num)}</text><text class="lp-word" x="${f1(x)}" y="${f1(y + small + 3)}" font-size="${small}">${esc(word)}</text>`;
  const width = (num: string, word: string) => num.length * big * 0.62 + 5 + word.length * small * 0.55;
  const toTone = c.kept ? "good" : "bad";
  // The start's label sits under its point, clear of the path, which leaves it level; the result's
  // label sits to the right of its point, on one line where there is room for it.
  g += `<g class="lp-p from"><circle class="lp-pt bad" cx="${f1(x1)}" cy="${f1(y1)}" r="6"/>${label("bad", ...c.from, x1 - 6, y1 + 7 + big * 0.85, true)}</g>`;
  const fits = W - pad - (x5 + 11) >= width(...c.to);
  g += `<g class="lp-p to"><circle class="lp-pt ${toTone}" cx="${f1(x5)}" cy="${f1(y5)}" r="6"/>${label(toTone, ...c.to, x5 + 11, fits ? y5 + big * 0.34 : y5 + big * 0.3, fits)}</g>`;
  // The rail: one numbered stop per step, the verdict last.
  g += `<line class="lp-rail" x1="${f1(cx(0))}" x2="${f1(cx(5))}" y1="${RAIL}" y2="${RAIL}"/>`;
  for (let i = 0; i < 6; i++) {
    const last = i === 5;
    const r = last ? 10 : 8;
    const mark = last
      ? c.kept
        ? `<path class="lp-glyph" d="M${f1(cx(i) - 4)} ${RAIL}l3 3 5-6"/>`
        : `<path class="lp-glyph" d="M${f1(cx(i) - 3.5)} ${RAIL - 3.5}l7 7m0-7-7 7"/>`
      : `<text class="lp-n" x="${f1(cx(i))}" y="${RAIL + 3.5}" text-anchor="middle">${i + 1}</text>`;
    g += `<circle class="lp-stop ${c.tones[i] ?? ""}${last ? " last" : ""}" cx="${f1(cx(i))}" cy="${RAIL}" r="${r}"/>${mark}`;
    g += `<text class="lp-step" x="${f1(cx(i))}" y="${RAIL + 24}" text-anchor="middle" font-size="${small}">${STEPS[i]}</text>`;
    if (c.tokens[i]) g += `<text class="lp-tok ${c.tones[i] ?? ""}" x="${f1(cx(i))}" y="${RAIL + (narrow ? 39 : 42)}" text-anchor="middle" font-size="${narrow ? 10.5 : 12.5}">${esc(c.tokens[i]!)}</text>`;
  }
  return { svg: g, width: W, height: H };
}
