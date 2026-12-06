/**
 * Tile 6 of the overview's live gallery, statistics: a sample NumPy drew from Gamma(2.5, 1.6), and
 * fsci-stats fitting it. The slider takes the first n values of the sample, the button the next of
 * four recorded samples; for each, the engine fits a gamma by maximum likelihood with the location
 * fixed at zero, smooths the sample with a Gaussian KDE (Scott's rule), and tests it against the
 * fit with a Kolmogorov–Smirnov test. The drawing is the sample's histogram under the fitted
 * density, the KDE and the true density, and the KS test as its bridge, the sample's ECDF minus the
 * fitted CDF, inside the test's 5% band. Every answer is compared with SciPy 1.17.1's for the same
 * values, recorded when the page was built (tools/rec_live_dist.py).
 */
import { call, decode, warm } from "../client/engine";
import { agreement, doubles } from "./lib";
import { addRange, bytes, floats32, frames, oneAtATime, recorded, STAGE, tile, type Digits } from "./_live-common";

interface Rec {
  /** The distribution the samples were drawn from. */
  a: number;
  scale: number;
  /** The samples' unit: a value is its integer over `per`. */
  per: number;
  seeds: number[];
  /** The sizes the slider offers, and the histogram's bins at each. */
  sizes: number[];
  bins: number[];
  /** The seed and size the tile opens on, as indices, which its still shows. */
  open: [seed: number, size: number];
  /** The curves' grid, numpy.linspace(lo, hi, points), and the KDE's comparison points, every `every`-th. */
  grid: [lo: number, hi: number, points: number, every: number];
  /** The KS bridge's range and columns. */
  span: [lo: number, hi: number, cols: number];
  /** Each seed's 5,000 values, whole thousandths as little-endian u16, base64. */
  samples: string[];
  /** For each seed, then size, `width` doubles: shape, scale, KS statistic, p-value, 5% band, the KDE at the comparison points. */
  width: number;
  scipy: string;
}

/**
 * Where things sit on the 400×300 stage, the same numbers as tools/rec_live_dist.py, which draws
 * the still. The density plot: x from LO to HI across X0…X1, density 0 at BASE up to YMAX at TOP.
 * The KS panel in the top right: its box, and inside it the bridge across BX0…BX1, zero at BMID
 * and ±1 bridge scale at BMID ∓ BHALF.
 */
const [X0, X1, BASE, TOP, YMAX] = [16, 386, 250, 22, 0.26];
const PANEL = { x: 236, y: 14, w: 150, h: 96 };
const [BX0, BX1, BMID, BHALF] = [246, 376, 70, 30];
/** The legend's left edge and its rows, under the panel. */
const KEY = { x: 246, y: 128, row: 16 };
/**
 * Colours, as the recorder's: the fit, the KDE, the truth, the KS gap and band. The bars run along
 * viridis from T0 at LO to T1 at HI, and fade from FADE[0] at TOP to FADE[1] at BASE.
 */
const MLE = "#ffffff";
const KDE = "#c8e04a";
const TRUE = "rgba(233,238,245,0.62)";
const GAP = "#fde725";
const BAND = "rgb(95,211,141)";
const [T0, T1] = [0.3, 1];
const FADE = [1, 0.5];
const NS = "http://www.w3.org/2000/svg";
const VIRIDIS = [
  [68, 1, 84],
  [72, 36, 117],
  [65, 68, 135],
  [53, 95, 141],
  [42, 120, 142],
  [33, 145, 140],
  [34, 168, 132],
  [68, 191, 112],
  [122, 209, 81],
  [189, 223, 38],
  [253, 231, 37],
];
/** Viridis as the recorder writes it, rgb(r,g,b), so the live gradient's stops are the still's to the digit. */
function tone(t: number) {
  const x = Math.min(1, Math.max(0, t)) * 10;
  const i = Math.min(9, Math.floor(x));
  const f = x - i;
  const [a, b] = [VIRIDIS[i]!, VIRIDIS[i + 1]!];
  return `rgb(${[0, 1, 2].map((k) => Math.round(a[k]! + (b[k]! - a[k]!) * f)).join(",")})`;
}

const group = (n: number) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
const ms = (v: number) => (Number.isNaN(v) ? "–" : `${v.toFixed(v < 0.1 ? 2 : v < 10 ? 1 : 0)} ms`);
/** A p-value in three significant digits, or as a power of ten when it is small. */
const pv = (p: number) => (p >= 0.001 ? p.toFixed(3) : p.toExponential(1));
/** A coordinate to a hundredth of a stage unit, for path data: quicker than toFixed in the loops that draw. */
const r2 = (v: number) => Math.round(v * 100) / 100;

/** What one fit gave: from the engine, or for the readout before it answers, from SciPy's recording. */
interface Fit {
  a: number;
  scale: number;
  d: number;
  p: number;
  band: number;
  kde: ArrayLike<number>;
}
/** And what only the engine draws. */
interface Drawn extends Fit {
  pdf: Float32Array;
  truth: Float32Array;
  bridge: Float32Array;
  gap: [x: number, dev: number];
  times: [fit: number, kde: number, ks: number];
}

export default async function mount(root: HTMLElement) {
  const t = tile(root, "fsci-stats");

  /* ---------- The drawing: one SVG over the stage, its parts made once, their shapes set per fit ---------- */
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${STAGE.w} ${STAGE.h}`);
  svg.setAttribute("class", "lvd-over");
  svg.setAttribute("aria-hidden", "true");
  let stops = "";
  for (let j = 0; j <= 8; j++) stops += `<stop offset="${j / 8}" stop-color="${tone(T0 + ((T1 - T0) * j) / 8)}"/>`;
  const { x: px0, y: py0, w: pw, h: ph } = PANEL;
  const key = (i: number, stroke: string, extra: string, text: string) => {
    const y = KEY.y + i * KEY.row;
    return `<path d="M${KEY.x} ${y - 3.5}h16" stroke="${stroke}" ${extra}/><text class="lvd-t" x="${KEY.x + 22}" y="${y}">${text}</text>`;
  };
  svg.innerHTML =
    `<defs><linearGradient id="lvd-tone" gradientUnits="userSpaceOnUse" x1="${X0}" y1="0" x2="${X1}" y2="0">${stops}</linearGradient>` +
    `<linearGradient id="lvd-fade" gradientUnits="userSpaceOnUse" x1="0" y1="${TOP}" x2="0" y2="${BASE}"><stop offset="0" stop-color="#fff" stop-opacity="${FADE[0]}"/><stop offset="1" stop-color="#fff" stop-opacity="${FADE[1]}"/></linearGradient>` +
    `<mask id="lvd-mask" maskUnits="userSpaceOnUse" x="0" y="0" width="${STAGE.w}" height="${STAGE.h}"><rect width="${STAGE.w}" height="${STAGE.h}" fill="url(#lvd-fade)"/></mask></defs>` +
    `<path d="M${X0} ${BASE + 0.5}H${X1}" stroke="rgba(190,210,230,0.28)"/>` +
    `<path class="lvd-bars" fill="url(#lvd-tone)" mask="url(#lvd-mask)"/>` +
    `<path class="lvd-tops" stroke="url(#lvd-tone)" stroke-width="1.5" fill="none"/>` +
    `<path class="lvd-true" fill="none" stroke="${TRUE}" stroke-width="1.4" stroke-dasharray="5 4"/>` +
    `<path class="lvd-kde" fill="none" stroke="${KDE}" stroke-width="1.6" stroke-linejoin="round"/>` +
    `<path class="lvd-mle" fill="none" stroke="${MLE}" stroke-width="2.4" stroke-linejoin="round"/>` +
    `<rect x="${px0 + 0.5}" y="${py0 + 0.5}" width="${pw - 1}" height="${ph - 1}" rx="7.5" fill="rgba(3,6,10,0.8)" stroke="rgba(190,210,230,0.16)"/>` +
    `<rect class="lvd-band" x="${BX0}" width="${BX1 - BX0}" fill="${BAND}" fill-opacity="0.1"/>` +
    `<path class="lvd-edges" stroke="${BAND}" stroke-opacity="0.55" stroke-dasharray="3 3"/>` +
    `<path d="M${BX0} ${BMID}H${BX1}" stroke="rgba(190,210,230,0.3)" stroke-width="0.8"/>` +
    `<path class="lvd-bridge" fill="#e9eef5" stroke="#e9eef5" stroke-width="0.9" stroke-linejoin="round"/>` +
    `<path class="lvd-stem" stroke="${GAP}" stroke-width="1.2"/>` +
    `<circle class="lvd-dot" r="2.6" fill="${GAP}" stroke="#05080c"/>` +
    `<text class="lvd-t" x="${px0 + 9}" y="${py0 + 15}">ECDF − fit</text>` +
    `<text class="lvd-t lvd-d" x="${px0 + pw - 9}" y="${py0 + 15}" text-anchor="end"></text>` +
    key(0, MLE, `stroke-width="2.4"`, "Gamma fit, MLE") +
    key(1, KDE, `stroke-width="1.6"`, "Gaussian KDE") +
    key(2, TRUE, `stroke-width="1.4" stroke-dasharray="5 4"`, "True Γ(2.5, 1.6)") +
    key(3, BAND, `stroke-opacity="0.8" stroke-dasharray="3 3"`, "KS 5% band");
  const part = (name: string) => svg.querySelector(`.lvd-${name}`)!;
  const bars = part("bars");
  const tops = part("tops");
  const truePath = part("true");
  const kdePath = part("kde");
  const mlePath = part("mle");
  const band = part("band");
  const edges = part("edges");
  const bridge = part("bridge");
  const stem = part("stem");
  const dot = part("dot");
  const dLabel = part("d");
  t.stage.append(svg);

  /* ---------- The controls: the sample's size, and which sample ---------- */
  // Made at mount. Until the recording arrives they only move the numbers they hold.
  let sizes = [50, 100, 200, 500, 1000, 2000, 5000];
  let seed = 0;
  let size = 4;
  let samples = 4;
  let changed = () => {};
  addRange(t, {
    name: "n",
    label: "Sample size n",
    min: 0,
    max: sizes.length - 1,
    step: 1,
    value: size,
    shown: (i) => group(sizes[i]!),
    onInput: (i) => {
      size = i;
      changed();
    },
  });
  // The same button as the curve-fitting tile's (overview-live-fit.ts), in the toggle's pill.
  t.controls.insertAdjacentHTML(
    "beforeend",
    `<button type="button" class="toggle lvd-new"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M13.2 8.6A5.3 5.3 0 1 1 11.6 4.3M12 1.8v2.9H9.1"/></svg>New sample</button>`,
  );
  const next = t.controls.lastElementChild as HTMLButtonElement;
  const entitle = () => (next.title = `Sample ${seed + 1} of ${samples}. Shows the next of the ${samples} samples NumPy drew`);
  entitle();
  next.addEventListener("click", () => {
    seed = (seed + 1) % samples;
    entitle();
    changed();
  });

  // Nothing is fetched until the tile is about to be seen; the still holds the stage meanwhile.
  await t.near();
  warm("live");
  const rec = await recorded<Rec>("live-dist");
  sizes = rec.sizes;
  samples = rec.samples.length;
  [seed, size] = [seed % samples, Math.min(size, sizes.length - 1)];
  const scipy = doubles(rec.scipy);
  const [LO, HI, POINTS, EVERY] = rec.grid;
  const [SLO, SHI, COLS] = rec.span;
  const values = new Map<number, Uint16Array>();
  const sample = (s: number) => {
    let v = values.get(s);
    if (!v) values.set(s, (v = new Uint16Array(bytes(rec.samples[s]!).buffer)));
    return v;
  };
  /** SciPy's answers for a seed and size. */
  const recordedFit = (s: number, i: number): Fit => {
    const r = scipy.subarray((s * sizes.length + i) * rec.width, (s * sizes.length + i + 1) * rec.width);
    return { a: r[0]!, scale: r[1]!, d: r[2]!, p: r[3]!, band: r[4]!, kde: r.subarray(5) };
  };

  /* ---------- The readout, the description and the chip ---------- */
  function report(fit: Fit, n: number, s: number, times?: Drawn["times"]) {
    const total = times ? times[0] + times[1] + times[2] : NaN;
    t.readout([
      [
        "Shape, scale",
        `${fit.a.toFixed(2)}<span class="lvd-u">,</span> ${fit.scale.toFixed(2)}`,
        `The maximum-likelihood gamma for the first ${group(n)} values, location fixed at 0: shape a = ${fit.a.toPrecision(6)}, scale θ = ${fit.scale.toPrecision(6)}. The sample was drawn with a = ${rec.a}, θ = ${rec.scale}.`,
      ],
      [
        "KS p-value",
        pv(fit.p),
        `The Kolmogorov–Smirnov test of the sample against the fitted gamma: D = ${fit.d.toPrecision(4)} against a 5% critical value of ${fit.band.toPrecision(3)}, and p = ${fit.p.toPrecision(4)} from the exact law of D, as scipy.stats.kstest gives it.`,
      ],
      [
        "Fit·KDE·KS",
        ms(total),
        times
          ? `fsci-stats’s own time in this tab: the fit ${ms(times[0])}, the KDE at ${POINTS} points ${ms(times[1])}, the KS test ${ms(times[2])}`
          : "fsci-stats’s own time in this tab, once the engine answers",
      ],
    ]);
    t.describe(
      `A histogram of the first ${group(n)} values of sample ${s + 1} of ${samples}, drawn from a gamma distribution of shape ${rec.a} and scale ${rec.scale}, under the maximum-likelihood gamma fit (shape ${fit.a.toFixed(2)}, scale ${fit.scale.toFixed(2)}), a Gaussian KDE and the true density. Beside it, the sample's ECDF minus the fitted CDF ${fit.p >= 0.05 ? "stays inside" : "crosses"} the 5% Kolmogorov–Smirnov band: D = ${fit.d.toFixed(3)}, p = ${pv(fit.p)}.`,
    );
  }
  /** The engine's answers against SciPy's, value by value: each scalar to its own size, the KDE floored at a thousandth of its peak. */
  function compare(live: Fit, ref: Fit): Digits {
    const d: number[] = [];
    let same = 0;
    const one = (f: number, s: number, floor: number) => {
      d.push(agreement(f, s, floor));
      if (Object.is(f, s)) same++;
    };
    for (const k of ["a", "scale", "d", "p", "band"] as const) one(live[k], ref[k], 1e-3 * Math.abs(ref[k]));
    let peak = 0;
    for (let i = 0; i < ref.kde.length; i++) peak = Math.max(peak, Math.abs(ref.kde[i]!));
    for (let i = 0; i < ref.kde.length; i++) one(live.kde[i * EVERY]!, ref.kde[i]!, 1e-3 * peak);
    d.sort((x, y) => x - y);
    return { min: d[0] ?? 0, median: d[d.length >> 1] ?? 0, same, n: d.length };
  }
  report(recordedFit(seed, size), sizes[size]!, seed);

  /* ---------- Drawing a fit ---------- */
  const xpx = (x: number) => X0 + ((x - LO) / (HI - LO)) * (X1 - X0);
  const ypx = (v: number) => BASE - (v / YMAX) * (BASE - TOP);
  // The x of every point of a curve and of every column of the bridge never change: written once,
  // as the start of each point's path command.
  const step = (HI - LO) / (POINTS - 1);
  const atX: string[] = [];
  for (let i = 0; i < POINTS; i++) atX.push(`${i ? "L" : "M"}${r2(xpx(i === POINTS - 1 ? HI : LO + i * step))} `);
  const atCol: string[] = [];
  for (let j = 0; j < COLS; j++) atCol.push(`${r2(BX0 + ((j + 0.5) * (BX1 - BX0)) / COLS)} `);
  const curve = (v: ArrayLike<number>) => {
    let d = "";
    for (let i = 0; i < POINTS; i++) d += atX[i]! + r2(ypx(v[i]!));
    return d;
  };
  /** The histogram as numpy.histogram(x, bins=k, range=(LO, HI)) counts it, each bin's density its count over n and its width. */
  function histogram(x: Uint16Array, n: number, k: number) {
    const counts = new Float64Array(k);
    const width = (HI - LO) / k;
    const edge = (i: number) => (i === k ? HI : LO + i * width);
    for (let i = 0; i < n; i++) {
      const v = x[i]! / rec.per;
      if (v < LO || v > HI) continue;
      let j = Math.trunc(((v - LO) / (HI - LO)) * k);
      if (j === k) j--;
      if (v < edge(j)) j--;
      else if (v >= edge(j + 1) && j !== k - 1) j++;
      counts[j]!++;
    }
    let b = "";
    let tp = "";
    for (let j = 0; j < k; j++) {
      if (!counts[j]) continue;
      const y = r2(ypx(counts[j]! / (n * width)));
      const [l, r] = [r2(xpx(edge(j)) + 0.5), r2(xpx(edge(j + 1)) - 0.5)];
      b += `M${l} ${BASE}V${y}H${r}V${BASE}Z`;
      tp += `M${l} ${y}H${r}`;
    }
    bars.setAttribute("d", b);
    tops.setAttribute("d", tp);
  }
  /** The KS panel: the 5% band, the bridge as a ribbon from its lows to its highs, and its largest gap. */
  function panel(f: Drawn) {
    const scale = 1.3 * Math.max(f.band, Math.abs(f.gap[1]));
    const by = (d: number) => BMID - (d / scale) * BHALF;
    let d = "M";
    for (let j = 0; j < COLS; j++) d += (j ? "L" : "") + atCol[j]! + r2(by(f.bridge[2 * j + 1]!));
    for (let j = COLS - 1; j >= 0; j--) d += "L" + atCol[j]! + r2(by(f.bridge[2 * j]!));
    bridge.setAttribute("d", `${d}Z`);
    const [hi, lo] = [r2(by(f.band)), r2(by(-f.band))];
    band.setAttribute("y", String(hi));
    band.setAttribute("height", String(r2(lo - hi)));
    edges.setAttribute("d", `M${BX0} ${hi}H${BX1}M${BX0} ${lo}H${BX1}`);
    const gx = String(r2(BX0 + ((Math.min(Math.max(f.gap[0], SLO), SHI) - SLO) / (SHI - SLO)) * (BX1 - BX0)));
    const gy = String(r2(by(f.gap[1])));
    stem.setAttribute("d", `M${gx} ${BMID}V${gy}`);
    dot.setAttribute("cx", gx);
    dot.setAttribute("cy", gy);
    dLabel.textContent = `D ${f.d.toFixed(3)}`;
  }

  /* ---------- The engine, one request at a time, the newest next ---------- */
  // A fit is drawn over two frames, to keep each short on a phone: the histogram and the curves,
  // then the KS panel, the readout and the chip. The still gives way once the first fit is whole;
  // a fit that arrives between the two frames starts again from the first.
  type Shown = { fit: Drawn; seed: number; size: number } | null;
  let shown: Shown = null;
  let half: Shown = null;
  let drawn = false;
  const redraw = frames(root, () => {
    if (!shown) return false;
    const { fit, seed: s, size: i } = shown;
    if (half !== shown) {
      histogram(sample(s), sizes[i]!, rec.bins[i]!);
      truePath.setAttribute("d", curve(fit.truth));
      kdePath.setAttribute("d", curve(fit.kde));
      mlePath.setAttribute("d", curve(fit.pdf));
      half = shown;
      return true;
    }
    panel(fit);
    report(fit, sizes[i]!, s, fit.times);
    t.agree(compare(fit, recordedFit(s, i)), `values (shape, scale, the KS statistic, p-value and 5% band, and the KDE at ${rec.width - 5} points)`);
    shown = null;
    if (!drawn) {
      drawn = true;
      t.live();
    }
    return false;
  });
  const run = oneAtATime(async ([s, i]: [number, number]) => {
    const reply = await call("live.dist", {
      data: rec.samples[s],
      n: sizes[i],
      per: rec.per,
      lo: LO,
      hi: HI,
      points: POINTS,
      span: [SLO, SHI, COLS],
      truth: [rec.a, rec.scale],
    });
    if (!reply.ok) return t.fail(reply.error);
    const [d, p] = (reply.ks as unknown[]).map(decode) as [number, number];
    const gap = (reply.gap as unknown[]).map(decode) as [number, number];
    shown = {
      seed: s,
      size: i,
      fit: {
        a: decode(reply.a),
        scale: decode(reply.scale),
        d,
        p,
        band: decode(reply.band),
        kde: doubles(reply.kde as string),
        pdf: floats32(reply.pdf as string),
        truth: floats32(reply.truth as string),
        bridge: floats32(reply.bridge as string),
        gap,
        times: [Number(reply.fit_ms), Number(reply.kde_ms), Number(reply.ks_ms)],
      },
    };
    redraw();
  });
  changed = () => {
    if (!root.hasAttribute("data-failed")) run([seed, size]);
  };
  run([seed, size]);
}
