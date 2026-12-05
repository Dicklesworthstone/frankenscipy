/**
 * The battery: fourteen special functions and two distributions on SciPy's recorded grids,
 * evaluated by FrankenSciPy in one engine call and compared bit for bit. One strip per function, a
 * cell per input, coloured by the distance in ulps; the counts are written beside each strip.
 */
import { recorded } from "../client/data";
import { call, decodeAll } from "../client/engine";
import { $, doubles, fmt, reduced, sci, ulps } from "./lib";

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
  max: number;
  us: number;
}

/** The strip's colours, the same buckets as the hero's: same bits, ≤ 4, ≤ 256, more. */
const BUCKET = ["#fde725", "#5ec962", "#21918c", "#3b528b"];
const bucket = (u: number) => (u === 0 ? 0 : u <= 4 ? 1 : u <= 256 ? 2 : 3);
/** SciPy's call, short enough for the strip's label: "gamma(x)", "t.cdf(x, 5)". */
const short = (py: string) => py.replace(/^scipy\.(special|stats)\./, "");
const time = (us: number) => (us >= 1000 ? `${(us / 1000).toFixed(2)} ms` : `${us < 10 ? us.toFixed(1) : Math.round(us)} µs`);

export default async function mount(root: HTMLElement) {
  const svg = $<SVGSVGElement>(root, "[data-rows]");
  const button = $<HTMLButtonElement>(root, "[data-run]");
  const sum = (k: string) => $(root, `[data-sum="${k}"]`);
  const rec = await recorded<{ rows: Row[] }>("proof-gauntlet");
  const grids = rec.rows.map((r) => ({ ...r, x: doubles(r.xs), scipy: doubles(r.values) }));
  const total = grids.reduce((n, g) => n + g.scipy.length, 0);
  sum("total").textContent = fmt(total);
  const done: (Done | null)[] = grids.map(() => null);

  function draw() {
    const W = Math.max(280, Math.round(svg.parentElement!.clientWidth));
    // On a phone each name and count sit on a line above a full-width strip.
    const narrow = W < 640;
    const L = narrow ? 0 : 168;
    const R = narrow ? 0 : 196;
    const rowH = narrow ? 36 : 30;
    const stripH = narrow ? 14 : 20;
    const sw = W - L - R;
    let g = "";
    grids.forEach((row, i) => {
      const y = i * rowH + (narrow ? 16 : 0);
      const d = done[i];
      g += `<g class="gt-row${d ? " done" : ""}"><title>${row.py} against ${row.rs}; ${row.dom}${d ? `; ${time(d.us)}` : ""}</title>`;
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
        const all = d.same === n;
        const ulp = d.max === 0 ? "same bits" : `≤ ${fmt(d.max)} ulp`;
        g += narrow
          ? `<text class="gt-same${all ? " all" : ""}" x="${W}" y="${y - 5}" text-anchor="end">${d.same}/${n} <tspan class="gt-ulp">${ulp}</tspan></text>`
          : `<text class="gt-same${all ? " all" : ""}" x="${W - R + 12}" y="${y + stripH / 2 + 4}">${d.same}/${n}</text><text class="gt-ulp" x="${W - R + 82}" y="${y + stripH / 2 + 4}">${ulp}</text>`;
      }
      g += "</g>";
    });
    svg.setAttribute("viewBox", `0 0 ${W} ${grids.length * rowH - (rowH - stripH) + (narrow ? 16 : 0)}`);
    svg.innerHTML = g;
  }

  const wait = (ms: number) => new Promise((r) => setTimeout(r, reduced ? 0 : ms));
  async function run() {
    button.disabled = true;
    root.classList.add("running");
    done.fill(null);
    draw();
    for (const k of ["same", "le4", "rel", "ms"]) sum(k).textContent = "–";
    const reply = await call("proof.battery", { rows: grids.map((g) => ({ fn: g.fn, xs: [...g.x] })) });
    if (!reply.ok) {
      $(root, ".gt-big span").textContent = `fsci did not answer: ${reply.error}`;
      button.disabled = false;
      root.classList.remove("running");
      return;
    }
    let same = 0;
    let le4 = 0;
    let worst = 0;
    let us = 0;
    for (const [i, g] of grids.entries()) {
      const out = reply.rows[i] as { values: unknown[]; us: number };
      const live = decodeAll(out.values);
      const buckets = new Uint8Array(live.length);
      let rowSame = 0;
      let rowMax = 0;
      for (let k = 0; k < live.length; k++) {
        const s = g.scipy[k]!;
        const f = live[k]!;
        const u = ulps(f, s);
        if (u === 0) rowSame++;
        if (u <= 4) le4++;
        rowMax = Math.max(rowMax, u);
        const rel = s === 0 ? (f === 0 ? 0 : Infinity) : Math.abs(f - s) / Math.abs(s);
        worst = Math.max(worst, rel);
        buckets[k] = bucket(u);
      }
      done[i] = { buckets, same: rowSame, max: rowMax, us: out.us };
      same += rowSame;
      us += out.us;
      sum("same").textContent = fmt(same);
      draw();
      await wait(60);
    }
    sum("le4").textContent = `${fmt(le4)} (${((100 * le4) / total).toFixed(1)}%)`;
    sum("rel").textContent = sci(worst);
    sum("ms").textContent = time(us);
    root.classList.remove("running");
    root.dataset.ran = "";
    button.disabled = false;
  }
  button.addEventListener("click", () => void run());

  let width = 0;
  new ResizeObserver(() => {
    if (!svg.isConnected) return;
    const w = Math.round(svg.parentElement!.clientWidth);
    if (w === width) return;
    width = w;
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
