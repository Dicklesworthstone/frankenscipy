/**
 * The overview between the hero and chapter 01: what is inside, as a live gallery of nine tiles,
 * and what changes for a user, as before-and-after stories. Each tile runs one area of the library
 * in the page, on the gallery's own engine (fsci-live.wasm), and checks its answer against SciPy's
 * recorded one; until its script runs it shows a still. A tile that has no still of its own yet
 * shows its card's picture from before the gallery, drawn here at build time from real data:
 * SciPy's recorded runs and function families, the Hilbert matrix, a Laplacian's actual sparsity.
 */
import { brotliCompressSync } from "node:zlib";
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { census, facts, grouped } from "../data";
import { factor, rows as speedRows } from "../figures/_speed-board";
import { viridis } from "../figures/lib";
import { escape } from "../layout";
import { copy, icon, section } from "../parts";

const root = resolve(import.meta.dir, "../..");
const data = (name: string) => JSON.parse(readFileSync(join(root, "static/data", `${name}.json`), "utf8"));
const doubles = (b64: string) => {
  const b = Buffer.from(b64, "base64");
  return new Float64Array(b.buffer, b.byteOffset, b.length / 8);
};
const f1 = (v: number) => v.toFixed(1);
const W = 400;
const H = 220;
const svg = (label: string, body: string) =>
  `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${escape(label)}">${body}</svg>`;
const poly = (pts: [number, number][]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${f1(x)} ${f1(y)}`).join("");

/* ---------- The pictures ---------- */

/** The 5-point Laplacian on a 7×7 grid: its 49×49 sparsity, and the grid it comes from. */
function artSparse() {
  const g = 7;
  const n = g * g;
  const s = 3.3;
  const x0 = 26;
  const y0 = 28;
  let dots = "";
  for (let i = 0; i < n; i++) {
    const nb = [i];
    if (i % g) nb.push(i - 1);
    if ((i + 1) % g) nb.push(i + 1);
    if (i >= g) nb.push(i - g);
    if (i + g < n) nb.push(i + g);
    for (const j of nb) dots += `<rect x="${f1(x0 + j * s)}" y="${f1(y0 + i * s)}" width="2.6" height="2.6" fill="${i === j ? "#fde725" : viridis(0.45 + (0.35 * Math.abs(i - j)) / g)}"/>`;
  }
  let grid = "";
  const gx = 248;
  const gy = 36;
  const step = 22;
  for (let r = 0; r < g; r++)
    for (let q = 0; q < g; q++) {
      if (q < g - 1) grid += `<line x1="${gx + q * step}" y1="${gy + r * step}" x2="${gx + (q + 1) * step}" y2="${gy + r * step}"/>`;
      if (r < g - 1) grid += `<line x1="${gx + q * step}" y1="${gy + r * step}" x2="${gx + q * step}" y2="${gy + (r + 1) * step}"/>`;
    }
  for (let r = 0; r < g; r++)
    for (let q = 0; q < g; q++) grid += `<circle cx="${gx + q * step}" cy="${gy + r * step}" r="3.4" fill="${viridis(0.3 + (0.6 * (r + q)) / (2 * g - 2))}"/>`;
  return svg("The sparsity pattern of a 49 by 49 Laplacian, beside the 7 by 7 grid graph it encodes", `<rect x="${x0 - 6}" y="${y0 - 6}" width="${n * s + 12}" height="${n * s + 12}" rx="6" class="frame"/>${dots}<g class="edges">${grid}</g>`);
}

/** Rosenbrock's valley as a heat field, with the path SciPy's Nelder–Mead took (recorded). */
function artOpt() {
  const rec = data("ports-minimize");
  const path: [number, number][] = rec.runs["nelder-mead"].path;
  const [xa, xb, ya, yb] = [-2, 2, -0.6, 2.6];
  const px = (x: number) => 20 + ((x - xa) / (xb - xa)) * 360;
  const py = (y: number) => 205 - ((y - ya) / (yb - ya)) * 190;
  let cells = "";
  const nx = 64;
  const ny = 34;
  for (let i = 0; i < nx; i++)
    for (let j = 0; j < ny; j++) {
      const x = xa + ((i + 0.5) / nx) * (xb - xa);
      const y = ya + ((j + 0.5) / ny) * (yb - ya);
      const f = (1 - x) ** 2 + 100 * (y - x * x) ** 2;
      const t = Math.min(1, Math.log10(1 + f) / 3.3);
      cells += `<rect x="${f1(px(xa + (i / nx) * (xb - xa)))}" y="${f1(py(ya + ((j + 1) / ny) * (yb - ya)))}" width="5.8" height="5.8" fill="${viridis(0.08 + 0.7 * t)}"/>`;
    }
  const pts = path.map(([x, y]) => [px(x), py(y)] as [number, number]);
  return svg(
    "Rosenbrock's function as a heat field, with the path SciPy's Nelder-Mead took from (-1.2, 1) to (1, 1)",
    `<g opacity=".78">${cells}</g><path d="${poly(pts)}" fill="none" stroke="#fde725" stroke-width="2" stroke-linejoin="round"/><circle cx="${f1(pts[0]![0])}" cy="${f1(pts[0]![1])}" r="5" fill="none" stroke="#fff" stroke-width="2"/><circle cx="${f1(px(1))}" cy="${f1(py(1))}" r="5.5" fill="#fff"/>`,
  );
}

/** Robertson's kinetics as SciPy's LSODA solved it (recorded), with the Adams and BDF stretches. */
function artIntegrate() {
  const rec = data("ports-lsoda");
  const t: number[] = rec.t;
  const y = doubles(rec.y);
  const mused: number[] = rec.mused;
  const lt = t.map((v) => Math.log10(Math.max(v, 1e-5)));
  const [a, b] = [lt[1]!, lt[lt.length - 1]!];
  const px = (v: number) => 18 + ((v - a) / (b - a)) * 364;
  const series = (k: number, scale: number) =>
    poly(t.slice(1).map((_, i) => [px(lt[i + 1]!), 168 - Math.min(1, y[(i + 1) * 3 + k]! * scale) * 140]));
  let band = "";
  for (let i = 1; i < t.length - 1; i++) {
    band += `<rect x="${f1(px(lt[i]!))}" y="186" width="${f1(px(lt[i + 1]!) - px(lt[i]!) + 0.4)}" height="12" fill="${mused[i] === 2 ? "#a0da39" : "#2fb4c0"}"/>`;
  }
  return svg(
    "The three species of Robertson's stiff chemistry against log time, with the stretch LSODA ran Adams steps and the stretch it ran BDF",
    `<line x1="18" y1="168" x2="382" y2="168" class="axis"/><path d="${series(0, 1)}" fill="none" stroke="#6f9ce8" stroke-width="2.2"/><path d="${series(1, 1e4 / 0.4)}" fill="none" stroke="#2fd0a4" stroke-width="2.2"/><path d="${series(2, 1)}" fill="none" stroke="#fde725" stroke-width="2.2"/>${band}<text x="22" y="214" class="k">ADAMS</text><text x="338" y="214" class="k">BDF</text>`,
  );
}

/** A family of rows from one of the hero's recordings, as overlapping filled curves. */
/** `fill` places the curves on a floor (densities, responses); `lines` draws them without shading. */
function family(name: string, rows: number[], label: string, opts: { from?: number; to?: number; fill?: boolean; lines?: boolean }) {
  const rec = data(name);
  const v = doubles(rec.values);
  const cols = rec.xs.length;
  const [j0, j1] = [Math.floor((opts.from ?? 0) * cols), Math.floor((opts.to ?? 1) * (cols - 1))];
  let max = 0;
  for (const r of rows) for (let j = j0; j <= j1; j++) max = Math.max(max, Math.abs(v[r * cols + j]!));
  let out = "";
  rows.forEach((r, k) => {
    const pts: [number, number][] = [];
    for (let j = j0; j <= j1; j++) pts.push([18 + ((j - j0) / (j1 - j0)) * 364, 112 - (v[r * cols + j]! / max) * (opts.fill ? 180 : 88)]);
    if (opts.fill) for (const p of pts) p[1] += 90;
    const c = viridis(0.25 + (0.75 * k) / Math.max(1, rows.length - 1));
    if (opts.fill && !opts.lines) out += `<path d="${poly(pts)}L382 202L18 202Z" fill="${c}" opacity=".16"/>`;
    out += `<path d="${poly(pts)}" fill="none" stroke="${c}" stroke-width="2"/>`;
  });
  return svg(label, `<line x1="18" y1="${opts.fill ? 202 : 112}" x2="382" y2="${opts.fill ? 202 : 112}" class="axis"/>${out}`);
}

/** Ten knots and the not-a-knot cubic spline SciPy put through them (recorded). */
function artInterp() {
  const ex = data("surface-rosetta").examples.spline;
  const xs: number[] = ex.inputs.x;
  const ys: number[] = ex.inputs.y;
  const xq: number[] = ex.inputs.xq;
  const sq: number[] = ex.outputs[0].values;
  const px = (x: number) => 26 + (x / 9) * 348;
  const py = (y: number) => 172 - ((y + 1.2) / 3.4) * 140;
  const curve = poly(xq.map((x, i) => [px(x), py(sq[i]!)]));
  const knots = xs.map((x, i) => `<circle cx="${f1(px(x))}" cy="${f1(py(ys[i]!))}" r="5" fill="#05080c" stroke="${viridis(0.3 + (0.7 * i) / 9)}" stroke-width="2.4"/>`).join("");
  return svg("Ten data points and the cubic spline through them", `<path d="${curve}" fill="none" stroke="#2fd0a4" stroke-width="2.4"/>${knots}`);
}

/** Three clusters of points around their centroids, with the cuts between them. */
function artSpatial() {
  let s = 7;
  const rnd = () => {
    s = (s * 16807) % 2147483647;
    return s / 2147483647;
  };
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const centres: [number, number, number][] = [
    [110, 80, 0.3],
    [270, 66, 0.62],
    [210, 160, 0.92],
  ];
  let pts = "";
  for (const [cx, cy, tone] of centres)
    for (let i = 0; i < 26; i++) pts += `<circle cx="${f1(cx + gauss() * 26)}" cy="${f1(cy + gauss() * 18)}" r="3.3" fill="${viridis(tone)}" opacity=".9"/>`;
  const marks = centres.map(([cx, cy]) => `<path d="M${cx - 7} ${cy}H${cx + 7}M${cx} ${cy - 7}V${cy + 7}" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/>`).join("");
  return svg("Three clusters of points with their centroids and the boundaries between them", `<path d="M190 14 L176 112 L52 206 M176 112 L360 196" class="cut"/>${pts}${marks}`);
}

/* ---------- What's inside: the live gallery ---------- */

/**
 * One tile of the gallery, in gallery order. A tile's own files carry its id: its script
 * src/figures/overview-live-<tile>.ts, its op engine/src/live/<tile>.rs, its recording
 * static/data/live-<tile>.json and its still media/live/<tile>.svg (both from
 * tools/rec_live_<tile>.py), its styles src/styles/00c-live-<tile>.css. The tile guide in
 * web/.redesign-plan.md says how they fit together. Each tile owns its entry below and nothing else.
 */
interface Card {
  tile: string;
  verb: string;
  title: string;
  /** One line under the title: what the tile shows. */
  line: string;
  /** What the still shows, for screen readers; the tile's script keeps it current once live. */
  label: string;
  /** The SciPy modules the census line counts. */
  modules: string[];
  crates: string[];
  /** The card's picture from before the gallery: the still of a tile that has none of its own. */
  art?: () => string;
}
const cards: Card[] = [
  {
    tile: "svd",
    verb: "Solve",
    title: "Linear algebra",
    line: "A photograph rebuilt from its largest singular values. Slide k and watch it sharpen.",
    label: "A 128 by 128 photograph of people climbing stairs, rebuilt from its 20 largest singular values, beside all 208 singular values on a log scale with the first 20 lit.",
    modules: ["scipy.linalg", "scipy.linalg.interpolative"],
    crates: ["fsci-linalg"],
  },
  {
    tile: "heat",
    verb: "Factor",
    title: "Sparse matrices and graphs",
    line: "Heat spreading across a plate: a sparse Laplacian, solved by conjugate gradients.",
    label: "The sparsity pattern of a 49 by 49 Laplacian, beside the 7 by 7 grid graph it encodes",
    modules: ["scipy.sparse", "scipy.sparse.csgraph", "scipy.sparse.linalg"],
    crates: ["fsci-sparse"],
    art: artSparse,
  },
  {
    tile: "fit",
    verb: "Minimize",
    title: "Optimization",
    line: "curve_fit pulls a damped oscillation out of noisy samples, with its error bars.",
    label: "Rosenbrock's function as a heat field, with the path SciPy's Nelder-Mead took",
    modules: ["scipy.optimize", "scipy.optimize.elementwise", "scipy.differentiate"],
    crates: ["fsci-opt"],
    art: artOpt,
  },
  {
    tile: "lorenz",
    verb: "Integrate",
    title: "ODEs and quadrature",
    line: "The Lorenz attractor, integrated by solve_ivp: two starts a billionth apart drift into chaos.",
    label: "The three species of Robertson's stiff chemistry, solved by LSODA",
    modules: ["scipy.integrate"],
    crates: ["fsci-integrate"],
    art: artIntegrate,
  },
  {
    tile: "gamma",
    verb: "Evaluate",
    title: "Special functions",
    line: "The Gamma function across the complex plane, coloured by phase, its poles in plain view.",
    label: "Bessel functions J0 to J4",
    modules: ["scipy.special"],
    crates: ["fsci-special"],
    art: () => family("hero-jv", [0, 1, 2, 3, 4], "Bessel functions J0 to J4", { to: 0.5 }),
  },
  {
    tile: "dist",
    verb: "Test",
    title: "Statistics",
    line: "Draw a sample, fit its distribution by maximum likelihood, smooth it with a KDE.",
    label: "Gamma densities of shape 1 to 7",
    modules: ["scipy.stats", "scipy.stats.contingency", "scipy.stats.mstats", "scipy.stats.qmc", "scipy.stats.sampling"],
    crates: ["fsci-stats"],
    art: () => family("hero-gamma", [0, 1, 2, 3, 4, 5, 6], "Gamma densities of shape 1 to 7", { to: 0.55, fill: true }),
  },
  {
    tile: "chirp",
    verb: "Filter",
    title: "Signal processing and FFT",
    line: "A noisy chirp, its spectrogram, and a Butterworth filter that cleans it up.",
    label: "Butterworth responses of increasing order",
    modules: ["scipy.signal", "scipy.signal.windows", "scipy.fft", "scipy.fftpack"],
    crates: ["fsci-signal", "fsci-fft"],
    art: () => family("hero-butter", [0, 1, 2, 3, 5, 8, 12, 19], "Butterworth responses of increasing order", { fill: true, lines: true }),
  },
  {
    tile: "spline",
    verb: "Fit",
    title: "Interpolation",
    line: "Drag the points: CubicSpline, PCHIP and Akima each bend their own way.",
    label: "Ten data points and the cubic spline through them",
    modules: ["scipy.interpolate"],
    crates: ["fsci-interpolate"],
    art: artInterp,
  },
  {
    tile: "space",
    verb: "Search",
    title: "Spatial, clusters and images",
    line: "Voronoi cells, k-means clusters and image edges, one tab each.",
    label: "Three clusters of points with their centroids and the boundaries between them",
    modules: ["scipy.spatial", "scipy.spatial.distance", "scipy.spatial.transform", "scipy.cluster.hierarchy", "scipy.cluster.vq", "scipy.ndimage"],
    crates: ["fsci-spatial", "fsci-cluster", "fsci-ndimage"],
    art: artSpatial,
  },
];

const counted = (modules: string[]) => {
  const rows = census.modules.filter((m) => modules.includes(m.module));
  if (rows.length !== modules.length) throw Error(`overview: a card names a module the census lacks: ${modules.join(", ")}`);
  return { real: rows.reduce((n, m) => n + m.real, 0), compared: rows.reduce((n, m) => n + m.compared, 0) };
};

/**
 * The tile's still: media/live/<tile>.svg when its recorder has drawn one, an image the stage's
 * shape (400×300), else the card's old picture.
 */
function still(c: Card) {
  const file = join(root, "media/live", `${c.tile}.svg`);
  if (existsSync(file)) {
    const v = Bun.hash(readFileSync(file)).toString(16).padStart(16, "0").slice(0, 10);
    return `<img class="lv-still" data-still src="/media/live/${c.tile}.svg?v=${v}" alt="" width="400" height="300" loading="lazy" decoding="async">`;
  }
  return `<div class="lv-still lv-art" data-still>${c.art?.() ?? ""}</div>`;
}

/**
 * One tile. Every part has its size before any script runs, so a tile's mount moves nothing: the
 * stage keeps its 4:3 shape, and a live tile's controls row and readout strip their fixed height
 * (00c-live.css). The chip reads as a recording until the tile's script compares its own answer.
 */
function tile(c: Card, i: number) {
  const n = counted(c.modules);
  const share = Math.round((100 * n.compared) / n.real);
  const live = existsSync(join(root, "src/figures", `overview-live-${c.tile}.ts`));
  const tone = viridis(0.3 + (0.7 * i) / (cards.length - 1));
  const drawing = live
    ? `<div class="lv-draw" data-stage role="img" aria-label="${escape(c.label)}">${still(c)}</div>`
    : `<div class="lv-draw" data-stage>${still(c)}</div>`;
  return `<li class="lv-tile reveal${live ? " is-live" : ""}" id="fig-overview-live-${c.tile}" data-fig="overview-live-${c.tile}" style="--tone:${tone}">
<header class="lv-head"><p class="lv-verb">${escape(c.verb)}</p><h3>${escape(c.title)}</h3><p class="lv-line">${copy(c.line)}</p></header>
<div class="lv-stage">${drawing}${live ? `<p class="lv-chip" data-chip><i aria-hidden="true"></i>Recorded by SciPy 1.17.1</p>` : ""}</div>${
    live ? `<div class="lv-controls" data-controls></div><dl class="lv-read" data-read></dl>` : ""
  }
<footer class="lv-foot"><p class="lv-count"><b>${grouped(n.real)}</b> names<i></i><b>${grouped(n.compared)}</b> compared live</p><span class="lv-meter" role="img" aria-label="${share}% of these names compared against a live SciPy"><i style="width:${share}%"></i></span><p class="lv-crates">${c.crates.map((k) => `<a class="tag" href="https://crates.io/crates/${k}">${k}</a>`).join("")}</p></footer></li>`;
}

const inside = () => {
  const shown = new Set(cards.flatMap((c) => c.modules));
  const rest = census.modules.filter((m) => !shown.has(m.module));
  const restCount = counted(rest.map((m) => m.module));
  const restNames = [...new Set(rest.map((m) => m.module.split(".").slice(0, 2).join(".")))];
  return section({
    id: "inside",
    eyebrow: "What’s inside",
    title: "SciPy’s toolbox, *live in this tab*.",
    kicker: "Every tile is the real crate, compiled to WebAssembly and running right here, and every answer is checked against the one SciPy 1.17.1 gave for the same input.",
    body: `<ul class="lv-grid">${cards.map(tile).join("")}</ul><p class="ov-rest">${grouped(census.total.real)} of SciPy’s ${grouped(census.total.applicable)} public names, in ${facts.crates} crates you add one at a time. Also in the workspace: ${restNames.map((n) => `<code>${escape(n)}</code>`).join(", ")}, another ${grouped(restCount.real)} names. <a class="txt" href="#map">See every name on the map</a>.</p>`,
  });
};

/* ---------- What changes for you ---------- */

const engineKB = Math.round(brotliCompressSync(readFileSync(join(root, "engine/dist/fsci-web.wasm"))).length / 1024);

/** The batched-fit row of the scoreboard, quoted by the curve-fitting story. */
const fitMany = speedRows.find((r) => r.id === "curve-fit-many");
if (!fitMany) throw Error("overview: the scoreboard has no curve-fit-many row");

interface Story {
  title: string;
  /** The job today, as the steps it takes; a step starting "!" is where it hurts. */
  before: string[];
  today: string;
  /** The same job with FrankenSciPy; a step starting "✓" is what you get. */
  after: string[];
  with: string;
  /** Where the page shows it, and what that link says. */
  to: string;
  link: string;
}
const stories: Story[] = [
  {
    title: "Call SciPy’s statistics from a Rust service",
    before: ["Rust service", "PyO3", "CPython + GIL", "NumPy", "SciPy"],
    today: "Embed CPython, ship NumPy and SciPy beside the binary, and send every call through the GIL.",
    after: ["Rust service", "fsci_stats::ttest_ind_welch", "✓ p-value"],
    with: "An ordinary Rust call: synchronous, no interpreter, built by Cargo alone.",
    to: "rosetta",
    link: "Eight calls, side by side",
  },
  {
    title: "Know which algorithm produced a number",
    before: ["solve(A, b)", "LAPACK", "x", "! no record of how"],
    today: "Which factorization ran, and how near singular the matrix was, are not in the result.",
    after: ["solve(A, b)", "CASP", "x", "✓ certificate"],
    with: "rcond, a posterior over condition states, each algorithm’s expected loss, the one that answered and its backward error.",
    to: "decide",
    link: "Watch a solve decide",
  },
  {
    title: "Replay a decision for an audit",
    before: ["log line", "re-run", "! hope it matches"],
    today: "Hope the library version, the flags and every internal state still match.",
    after: ["certificate", "replay_decision", "✓ digest checked"],
    with: "The choice is rebuilt from the certificate; a portfolio whose BLAKE3 state digest differs is refused.",
    to: "replay",
    link: "Replay one, then tamper with it",
  },
  {
    title: "Port a SciPy pipeline and keep its answers",
    before: ["translate each call", "! compare by eye"],
    today: "A handful of inputs, checked by hand.",
    after: ["same names", "diff tests", `✓ ${grouped(census.total.compared)} compared live`],
    with: `Same names, defaults and edge cases, compared against a live SciPy in ${grouped(facts.diffFiles)} test files.`,
    to: "lookup",
    link: "Look up the functions you use",
  },
  {
    title: "Refuse bad input instead of answering it",
    before: ["NaN in A", "solve", "! NaNs out"],
    today: "A nearly singular system comes back as a confident answer, too.",
    after: ["NaN in A", "Hardened mode", "✓ typed error + audit event"],
    with: "Also refused: rcond below 10⁻¹⁴ and matrices over 10,000 rows.",
    to: "modes",
    link: "Send it five hostile inputs",
  },
  {
    title: "Fit thousands of curves in one call",
    before: ["2,000 datasets", "! curve_fit × 2,000"],
    today: "One call per dataset, or the whole study packed into one large least-squares problem.",
    after: ["2,000 datasets", "curve_fit_many", `✓ ${factor(fitMany.ratio)} faster`],
    with: "Against the fastest of five SciPy routes, in a same-run measurement on 32 cores.",
    to: "board",
    link: "Every win, measured",
  },
  {
    title: "Run SciPy’s math in a browser",
    before: ["Python for wasm", "NumPy", "SciPy", "! then the first call"],
    today: "An interpreter and two libraries load before anything runs.",
    after: ["the crates you need", "wasm32", `✓ ${engineKB} KB engine`],
    with: "This page’s engine carries ten crates in that, compressed.",
    to: "engine",
    link: "Meet this page’s engine",
  },
  {
    title: "Solve stiff ODEs the way SciPy does",
    before: ["another solver", "! other steps, other answers"],
    today: "Different step choices, and slightly different results.",
    after: ["LSODA, from SciPy’s C", "✓ SciPy’s step counts"],
    with: "Its test requires SciPy’s step counts, evaluation counts and switch history.",
    to: "lsoda",
    link: "Watch LSODA switch methods",
  },
];

/** A job's steps as chips joined by arrows. */
const chain = (steps: string[]) =>
  `<ol class="ov-chain">${steps
    .map((s) => {
      const kind = s.startsWith("!") ? " bad" : s.startsWith("✓") ? " good" : "";
      return `<li class="ov-step${kind}"><span>${escape(s.replace(/^[!✓]\s*/, ""))}</span></li>`;
    })
    .join("")}</ol>`;

const changes = () =>
  section({
    id: "changes",
    eyebrow: "What changes for you",
    title: "Eight jobs it’s *built for*.",
    kicker: "Everyday problems with SciPy’s math outside a Python notebook, how they go today, and how they go with FrankenSciPy.",
    body: `<div class="fig ov-stories reveal" id="fig-overview-stories" data-fig="overview-stories"><ol class="ov-list" role="tablist" aria-label="Jobs">${stories
      .map(
        (s, i) =>
          `<li role="presentation"><button type="button" role="tab" id="ovt-${i}" aria-controls="ovp-${i}" aria-selected="${i === 0}" tabindex="${i ? -1 : 0}" data-story="${i}"><span class="num">${String(i + 1).padStart(2, "0")}</span><b>${escape(s.title)}</b></button></li>`,
      )
      .join("")}</ol><div class="ov-stage">${stories
      .map(
        (s, i) =>
          `<div class="ov-story${i ? "" : " on"}" role="tabpanel" id="ovp-${i}" aria-labelledby="ovt-${i}" data-panel="${i}"><h3>${escape(s.title)}</h3><div class="ov-ba"><div class="ov-before"><p class="micro">Today</p>${chain(s.before)}<p>${copy(s.today)}</p></div><div class="ov-after"><p class="micro">With FrankenSciPy</p>${chain(s.after)}<p>${copy(s.with)}</p></div></div><a class="more" href="#${s.to}">${escape(s.link)}${icon("right")}</a></div>`,
      )
      .join("")}<div class="ov-nav"><button type="button" class="btn sm" data-prev aria-label="Previous job">${icon("left")}</button><span class="num" data-at>1 of ${stories.length}</span><button type="button" class="btn sm" data-next aria-label="Next job">${icon("right")}</button></div></div></div>`,
  });

/** The overview sits under the page's h1 with no chapter opener above it, so its titles are h2. */
const promote = (html: string) => html.replace(/<h3 class="d3"([^>]*)>(.*?)<\/h3>/, '<h2 class="d3"$1>$2</h2>');
export const renderOverview = () => `<div class="overview" style="--chapter:#a6dd3c">${promote(inside())}${promote(changes())}</div>`;
