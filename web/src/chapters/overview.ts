/**
 * The overview between the hero and chapter 01: what is inside, as a live gallery of nine tiles,
 * and what changes for a user, as before-and-after stories. Each tile runs one area of the library
 * in the page, on the gallery's own engine (fsci-live.wasm), and checks its answer against SciPy's
 * recorded one; until its script runs it shows its still, the picture its recorder drew from
 * SciPy's answer for the same input (media/live/<tile>.svg).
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
    line: "Click the plate to add heat, drag to move it: fsci-sparse solves 4,096 unknowns.",
    label: "A square plate with its edges held cold, two heaters and a sink on it: SciPy’s steady temperatures as a thermal image with isotherms, beside a column of how much of the plate sits at each temperature",
    modules: ["scipy.sparse", "scipy.sparse.csgraph", "scipy.sparse.linalg"],
    crates: ["fsci-sparse"],
  },
  {
    tile: "fit",
    verb: "Minimize",
    title: "Optimization",
    line: "curve_fit pulls a damped wave out of noise. Draw a new sample and watch it converge.",
    label: "72 noisy samples of a damped oscillation, noise σ = 0.35, with the true curve dashed and SciPy’s curve_fit in bold inside its ±1σ band and the decay envelope it found: τ = 3.73 ± 0.55 against a true 4, ω = 2.986 ± 0.040 against a true 3. A thin line joins each sample to the fit.",
    modules: ["scipy.optimize", "scipy.optimize.elementwise", "scipy.differentiate"],
    crates: ["fsci-opt"],
  },
  {
    tile: "lorenz",
    verb: "Integrate",
    title: "ODEs and quadrature",
    line: "Two Lorenz runs start a billionth apart and fly as one, until chaos splits them.",
    label: "The Lorenz attractor at ρ = 28, a butterfly in 3D: two runs of SciPy’s solve_ivp from (−11, −15, 25), 10⁻⁹ apart in x, trace one white path until they part at t ≈ 20.5, marked by a ring, then a cyan and an orange path on different wings.",
    modules: ["scipy.integrate"],
    crates: ["fsci-integrate"],
  },
  {
    tile: "gamma",
    verb: "Evaluate",
    title: "Special functions",
    line: "Γ(z) across the complex plane: hue is phase, bands are size, poles in plain view.",
    label: "The Gamma function over the complex plane, Re z from −5.5 to 4.5 and Im z from −3.75 to 3.75: the hue is the phase, and the brightness steps at every factor of e in the modulus. The poles at 0, −1, −2, −3, −4 and −5 sit on the real axis, each ringed by every hue.",
    modules: ["scipy.special"],
    crates: ["fsci-special"],
  },
  {
    tile: "dist",
    verb: "Test",
    title: "Statistics",
    line: "A gamma fit, a KDE and a KS test on a skewed sample. Grow n to close in on the truth.",
    label: "A histogram of 1,000 values drawn from a gamma distribution of shape 2.5 and scale 1.6, under the maximum-likelihood gamma fit (shape 2.60, scale 1.52), a Gaussian KDE and the true density. Beside it, the sample's ECDF minus the fitted CDF stays inside the 5% Kolmogorov–Smirnov band: D = 0.014, p = 0.983.",
    modules: ["scipy.stats", "scipy.stats.contingency", "scipy.stats.mstats", "scipy.stats.qmc", "scipy.stats.sampling"],
    crates: ["fsci-stats"],
  },
  {
    tile: "chirp",
    verb: "Filter",
    title: "Signal processing and FFT",
    line: "A Butterworth filter digs a chirp out from under a loud whine. Slide the cutoff.",
    label: "A spectrogram of two seconds of a chirp rising from 20 to 200 hertz under a steady 360 hertz whine and white noise, through a low-pass filter at 220 hertz: what the filter keeps in colour, what it removes in grey. Below, the noisy waveform faint and the filtered one bright; the filter raises the signal-to-noise ratio by 19.0 decibels.",
    modules: ["scipy.signal", "scipy.signal.windows", "scipy.fft", "scipy.fftpack"],
    crates: ["fsci-signal", "fsci-fft"],
  },
  {
    tile: "spline",
    verb: "Fit",
    title: "Interpolation",
    line: "Move a point: CubicSpline swings past the jump; PCHIP never overshoots.",
    label: "Ten points with a sharp jump and three curves through them: CubicSpline swings 0.26 past the points, Akima 0.05, PCHIP not at all",
    modules: ["scipy.interpolate"],
    crates: ["fsci-interpolate"],
  },
  {
    tile: "space",
    verb: "Search",
    title: "Spatial, clusters and images",
    line: "Tap to add Voronoi cells, watch k-means converge, and trace a photograph’s edges.",
    label: "40 points, their Voronoi cells coloured from dark to bright by area, their Delaunay triangulation and their convex hull.",
    modules: ["scipy.spatial", "scipy.spatial.distance", "scipy.spatial.transform", "scipy.cluster.hierarchy", "scipy.cluster.vq", "scipy.ndimage"],
    crates: ["fsci-spatial", "fsci-cluster", "fsci-ndimage"],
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
 * The head, the stage, the controls and the readout sit in one block, `.lv-body`, rather than
 * directly in the tile's flex column, so that each of the last three can lay out on its own when
 * its contents change (a flex item cannot).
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
<div class="lv-body"><header class="lv-head"><p class="lv-verb">${escape(c.verb)}</p><h3>${escape(c.title)}</h3><p class="lv-line">${copy(c.line)}</p></header>
<div class="lv-stage">${drawing}${live ? `<p class="lv-chip" data-chip><i aria-hidden="true"></i>Recorded by SciPy 1.17.1</p>` : ""}</div>${
    live ? `<div class="lv-controls" data-controls></div><dl class="lv-read" data-read></dl>` : ""
  }</div>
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

/**
 * The crates each engine carries, from engine/Cargo.toml: fsci-web.wasm the ones it always links,
 * and the gallery's fsci-live.wasm those and the ones only its space tile turns on (optional). The
 * browser story says both counts in words, so the build stops if the manifest no longer agrees.
 */
const linked = [...readFileSync(join(root, "engine/Cargo.toml"), "utf8").matchAll(/^fsci-[a-z]+ = \{ path = "[^"]+"(, optional = true)?/gm)];
const always = linked.filter((m) => !m[1]).length;
if (always !== 10 || linked.length !== 13) throw Error(`overview: the browser story says ten and thirteen crates; engine/Cargo.toml links ${always} and ${linked.length}`);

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
    with: "This page’s main engine carries ten crates in that, compressed; the live gallery brings a second, with thirteen, only when you scroll to it.",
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
