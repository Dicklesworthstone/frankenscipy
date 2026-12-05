/**
 * The hero's ridgeline: one ridge per parameter value, back to front. Shared by the build, which
 * draws SciPy's recorded values into the page so the hero is complete without scripts, and by the
 * figure, which redraws it from FrankenSciPy's live values.
 */

export const VIEW = { w: 1000, h: 640 };
const TOP = 78;
const BOTTOM = 600;
const LEFT = 24;
const RIGHT = 976;
/** Back ridges are narrower, which reads as depth. */
const INSET = 110;
/** How tall the tallest value in a family stands above its baseline, in view units. */
const AMP = 118;

export interface Family {
  id: string;
  /** The seg button's text. */
  label: string;
  crate: string;
  py: string;
  rs: string;
  /** The parameter's name and how one is written, for the tooltip: `jv(7, 12.3)`. */
  call: (p: number, x: number) => string;
  /** One line on what the ridges show. */
  about: string;
}

export const families: Family[] = [
  {
    id: "jv",
    label: "Bessel J",
    crate: "fsci-special",
    py: "scipy.special.jv(v, x)",
    rs: "fsci_special::jv(&v, &x, mode)",
    call: (p, x) => `jv(${p}, ${x.toFixed(3)})`,
    about: "Orders v = 0 to 19, x from 0 to 40",
  },
  {
    id: "legendre",
    label: "Legendre P",
    crate: "fsci-special",
    py: "scipy.special.eval_legendre(n, x)",
    rs: "fsci_special::eval_legendre(n, x)",
    call: (p, x) => `eval_legendre(${p}, ${x.toFixed(4)})`,
    about: "Degrees n = 0 to 19, x from −1 to 1",
  },
  {
    id: "gamma",
    label: "Gamma pdf",
    crate: "fsci-stats",
    py: "scipy.stats.gamma.pdf(x, a)",
    rs: "GammaDist::new(a, 1.0).pdf(x)",
    call: (p, x) => `gamma(${p}).pdf(${x.toFixed(3)})`,
    about: "Shapes a = 1 to 20, x from 0 to 30",
  },
  {
    id: "butter",
    label: "Butterworth",
    crate: "fsci-signal",
    py: "signal.freqs(*signal.zpk2tf(*signal.buttap(N)), worN=w)",
    rs: "freqs(&ba.b, &ba.a, &w) // ba = zpk2tf(&buttap(N)?)",
    call: (p, x) => `|H(${x.toPrecision(4)}j)|, N = ${p}`,
    about: "Analog prototypes of order N = 1 to 20, |H(jω)| for ω from 0.1 to 10",
  },
];

/** The scale that makes a family's largest magnitude stand AMP units tall. */
export function scaleFor(values: ArrayLike<number>) {
  let max = 0;
  for (let i = 0; i < values.length; i++) {
    const v = Math.abs(values[i]!);
    if (Number.isFinite(v) && v > max) max = v;
  }
  return max > 0 ? AMP / max : 1;
}

export const baseline = (i: number, n: number) => TOP + ((BOTTOM - TOP) * i) / Math.max(1, n - 1);
export const span = (i: number, n: number) => {
  const inset = INSET * (1 - i / Math.max(1, n - 1));
  return [LEFT + inset, RIGHT - inset] as const;
};

/** Where sample j of `cols` falls along ridge i. */
export const xAt = (i: number, n: number, j: number, cols: number) => {
  const [a, b] = span(i, n);
  return a + ((b - a) * j) / Math.max(1, cols - 1);
};

/**
 * The ridge's stroke and the fill that hides the ridges behind it. `step` thins the samples for the
 * build's static drawing. Values are read from row i of a row-major array.
 */
export function ridge(values: ArrayLike<number>, i: number, n: number, cols: number, scale: number, step = 1) {
  const base = baseline(i, n);
  let line = "";
  let first = "";
  let lastX = 0;
  for (let j = 0; j < cols; j += step) {
    const jj = Math.min(j, cols - 1);
    const v = values[i * cols + jj]!;
    const x = xAt(i, n, jj, cols);
    const y = base - (Number.isFinite(v) ? v : 0) * scale;
    const pt = `${x.toFixed(1)} ${y.toFixed(1)}`;
    line += (line ? "L" : "M") + pt;
    if (!first) first = pt;
    lastX = x;
    if (jj === cols - 1) break;
  }
  if (step > 1 && (cols - 1) % step) {
    const v = values[i * cols + cols - 1]!;
    const x = xAt(i, n, cols - 1, cols);
    line += `L${x.toFixed(1)} ${(base - (Number.isFinite(v) ? v : 0) * scale).toFixed(1)}`;
    lastX = x;
  }
  const floor = (base + AMP + 8).toFixed(1);
  const [a] = span(i, n);
  const fill = `${line}L${lastX.toFixed(1)} ${floor}L${a.toFixed(1)} ${floor}Z`;
  return { line, fill };
}

/**
 * One ridge from its own row of values, at a fractional position `s` between the back (0) and the
 * front (n − 1): the flowing hero draws ridges between slots.
 */
export function ridgeAt(row: ArrayLike<number>, s: number, n: number, scale: number) {
  const base = baseline(s, n);
  const [a, b] = span(s, n);
  const cols = row.length;
  let line = "";
  for (let j = 0; j < cols; j++) {
    const v = row[j]!;
    const x = a + ((b - a) * j) / Math.max(1, cols - 1);
    line += `${j ? "L" : "M"}${x.toFixed(1)} ${(base - (Number.isFinite(v) ? v : 0) * scale).toFixed(1)}`;
  }
  const floor = (base + AMP + 8).toFixed(1);
  return { line, fill: `${line}L${b.toFixed(1)} ${floor}L${a.toFixed(1)} ${floor}Z` };
}

/** The ridge whose line passes nearest the point (x, y) in view units, and the sample under x. */
export function nearest(values: ArrayLike<number>, n: number, cols: number, scale: number, x: number, y: number) {
  let best = -1;
  let bestJ = 0;
  let bestD = Infinity;
  for (let i = 0; i < n; i++) {
    const [a, b] = span(i, n);
    if (x < a || x > b) continue;
    const j = Math.round(((x - a) / (b - a)) * (cols - 1));
    const v = values[i * cols + j]!;
    const d = Math.abs(baseline(i, n) - v * scale - y);
    // Ridges in front cover those behind, so a tie goes to the front.
    if (d <= bestD) {
      bestD = d;
      best = i;
      bestJ = j;
    }
  }
  return bestD < 40 ? { i: best, j: bestJ } : null;
}

/** Viridis from the back ridge to the front one, skipping the darkest purples that vanish on the page. */
export const ridgeTone = (i: number, n: number) => 0.22 + (0.78 * i) / Math.max(1, n - 1);
