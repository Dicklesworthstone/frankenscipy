/**
 * The battery: fourteen special functions and two distributions on SciPy's recorded grids,
 * evaluated by FrankenSciPy in one engine call and compared bit for bit. One strip per function, a
 * cell per input, coloured by the distance in ulps; how closely each strip agrees is written beside it.
 */
import { recorded } from "../client/data";
import { call, decodeAll } from "../client/engine";
import { $, doubles, fmt, reduced, ulps } from "./lib";
import { gauntletFrame } from "./_proof-draw";

interface Row {
  fn: string;
  py: string;
  rs: string;
  /** The grid in words: "x from 0.05 to 30". */
  dom: string;
  xs: string;
  values: string;
}
interface Done {
  buckets: Uint8Array;
  same: number;
  /** The largest relative difference from SciPy in the strip; 0 when every value has SciPy's bits. */
  rel: number;
  max: number;
  us: number;
}

/** The strip's colours, the same buckets as the hero's: same bits, ≤ 4, ≤ 256, more. */
const BUCKET = ["#fde725", "#5ec962", "#21918c", "#3b528b"];
const bucket = (u: number) => (u === 0 ? 0 : u <= 4 ? 1 : u <= 256 ? 2 : 3);
/** The relative difference the headline counts within. */
const CLOSE = 1e-14;
/** SciPy's call, short enough for the strip's label: "gamma(x)", "t.cdf(x, 5)". */
const short = (py: string) => py.replace(/^scipy\.(special|stats)\./, "");
/**
 * A time as the read-out writes it, rounded to at most three figures so it is never wider than
 * "999 µs": a slower device's time then cannot push the read-outs onto a second row on a phone.
 */
function time(us: number) {
  if (Number(us.toFixed(1)) < 10) return `${us.toFixed(1)} µs`;
  if (Math.round(us) < 1000) return `${Math.round(us)} µs`;
  const ms = us / 1000;
  return Number(ms.toFixed(1)) < 10 ? `${ms.toFixed(1)} ms` : `${Math.round(ms)} ms`;
}
/** How closely a finished strip agrees: "same bits", "15 digits", or its ulps where a value sits at zero. */
const verdict = (d: Done, n: number) =>
  d.same === n ? "same bits" : Number.isFinite(d.rel) ? `${Math.min(16, Math.floor(-Math.log10(d.rel)))} digits` : `≤ ${fmt(d.max)} ulp`;

export default async function mount(root: HTMLElement) {
  const svg = $<SVGSVGElement>(root, "[data-rows]");
  const button = $<HTMLButtonElement>(root, "[data-run]");
  const more = root.querySelector<HTMLElement>(".gt-key .k-umore");
  const sum = (k: string) => $(root, `[data-sum="${k}"]`);
  const caption = $(root, ".gt-big > span");
  const said = caption.innerHTML;
  const rec = await recorded<{ rows: Row[] }>("proof-gauntlet");
  const grids = rec.rows.map((r) => ({ ...r, x: doubles(r.xs), scipy: doubles(r.values) }));
  const total = grids.reduce((n, g) => n + g.scipy.length, 0);
  sum("total").textContent = fmt(total);
  const done: (Done | null)[] = grids.map(() => null);

  /** The width the strips were last drawn at, as the resize observer reads it, and their frame. */
  let width = 0;
  let frame = gauntletFrame(0, grids.length);
  /** One strip's markup, in the frame the strips were last drawn in. */
  function strip(i: number) {
    const { W, narrow, L, R, rowH, stripH } = frame;
    const sw = W - L - R;
    const row = grids[i]!;
    const y = i * rowH + (narrow ? 16 : 0);
    const d = done[i];
    let g = `<g class="gt-row${d ? " done" : ""}"><title>${row.py} against ${row.rs}; ${row.dom}${d ? `; ${d.same} of ${d.buckets.length} with SciPy’s exact bits, ${time(d.us)}` : ""}</title>`;
    g += narrow
      ? `<text class="gt-name" x="0" y="${y - 5}">${short(row.py)}</text>`
      : `<text class="gt-name" x="${L - 12}" y="${y + stripH / 2 + 4}" text-anchor="end">${short(row.py)}</text>`;
    if (!d) g += `<rect class="gt-wait" x="${L}" y="${y}" width="${sw}" height="${stripH}" rx="3"/>`;
    else {
      // Runs of one colour become one rectangle.
      const n = d.buckets.length;
      let k = 0;
      while (k < n) {
        let j = k;
        while (j + 1 < n && d.buckets[j + 1] === d.buckets[k]) j++;
        const x0 = L + (sw * k) / n;
        const x1 = L + (sw * (j + 1)) / n;
        g += `<rect x="${x0.toFixed(2)}" y="${y}" width="${(x1 - x0 + 0.3).toFixed(2)}" height="${stripH}" fill="${BUCKET[d.buckets[k]!]}"/>`;
        k = j + 1;
      }
      const ok = d.rel <= CLOSE;
      const text = `${ok ? "✓ " : ""}${verdict(d, n)}`;
      g += narrow
        ? `<text class="gt-same${ok ? " all" : ""}" x="${W}" y="${y - 5}" text-anchor="end">${text}</text>`
        : `<text class="gt-same${ok ? " all" : ""}" x="${W - R + 14}" y="${y + stripH / 2 + 4}">${text}</text>`;
    }
    return `${g}</g>`;
  }
  /** Every strip, at the width the figure is shown. */
  function draw() {
    const shown = svg.parentElement!.clientWidth;
    width = Math.round(shown);
    frame = gauntletFrame(shown, grids.length);
    svg.setAttribute("viewBox", `0 0 ${frame.W} ${frame.H}`);
    svg.innerHTML = grids.map((_, i) => strip(i)).join("");
  }
  /**
   * One strip again, with the others left as they are. The frame is the last full drawing's: when
   * the width changes, the resize observer draws every strip again before the frame is painted.
   */
  function redraw(i: number) {
    svg.children[i]!.outerHTML = strip(i);
  }

  const wait = (ms: number) => new Promise((r) => setTimeout(r, reduced ? 0 : ms));
  async function run() {
    button.disabled = true;
    root.classList.add("running");
    // A run again clears the strips; the first run finds them clear already, as the mount drew them.
    if (done.some((d) => d)) {
      done.fill(null);
      draw();
    }
    // A run after a failed one puts the headline's words back.
    caption.innerHTML = said;
    for (const k of ["close", "same", "le4", "ms"]) sum(k).textContent = "–";
    const reply = await call("proof.battery", { rows: grids.map((g) => ({ fn: g.fn, xs: [...g.x] })) });
    if (!reply.ok) {
      caption.textContent = `fsci did not answer: ${reply.error}`;
      button.disabled = false;
      root.classList.remove("running");
      return;
    }
    let same = 0;
    let close = 0;
    let le4 = 0;
    let us = 0;
    for (const [i, g] of grids.entries()) {
      const out = reply.rows[i] as { values: unknown[]; us: number };
      const live = decodeAll(out.values);
      const buckets = new Uint8Array(live.length);
      let rowSame = 0;
      let rowMax = 0;
      let rowRel = 0;
      for (let k = 0; k < live.length; k++) {
        const s = g.scipy[k]!;
        const f = live[k]!;
        const u = ulps(f, s);
        const rel = u === 0 ? 0 : s === 0 ? Infinity : Math.abs(f - s) / Math.abs(s);
        if (u === 0) rowSame++;
        if (u <= 4) le4++;
        if (rel <= CLOSE) close++;
        rowMax = Math.max(rowMax, u);
        rowRel = Math.max(rowRel, Number.isNaN(rel) ? Infinity : rel);
        buckets[k] = bucket(u);
      }
      if (rowMax > 256 && more) more.hidden = false;
      done[i] = { buckets, same: rowSame, rel: rowRel, max: rowMax, us: out.us };
      same += rowSame;
      us += out.us;
      sum("close").textContent = fmt(close);
      redraw(i);
      await wait(60);
    }
    sum("same").textContent = fmt(same);
    sum("le4").textContent = `${fmt(le4)} (${((100 * le4) / total).toFixed(1)}%)`;
    sum("ms").textContent = time(us);
    root.classList.remove("running");
    root.dataset.ran = "";
    button.disabled = false;
  }
  button.addEventListener("click", () => void run());

  // The observer's first report finds the width the mount drew at, and draws nothing.
  new ResizeObserver(() => {
    if (!svg.isConnected) return;
    if (Math.round(svg.parentElement!.clientWidth) === width) return;
    draw();
  }).observe(svg.parentElement!);
  draw();

  // Runs once by itself when the top of the figure reaches the upper part of the screen.
  const watch = new IntersectionObserver(
    (entries) => {
      if (!entries.some((e) => e.isIntersecting)) return;
      watch.disconnect();
      void run();
    },
    { rootMargin: "0px 0px -30% 0px", threshold: 0 },
  );
  watch.observe(root);
}
