import { census, facts, grouped } from "../data";
import { cards, closure, gated, harness, STARTER, toolchain, type CrateCard } from "../figures/_start-crates";
import { viridis } from "../figures/lib";
import { blob, escape, readmeUrl } from "../layout";
import { chapterClose, chapterOpen, copy, deep, embed, figure, icon, section, spell, type Chapter } from "../parts";

const minor = facts.version.split(".").slice(0, 2).join(".");
const nightlyCount = cards.filter((c) => c.nightly).length;
const missing = census.total.applicable - census.total.real;
const pinDate = toolchain.replace(/^nightly-/, "");

export const start: Chapter = {
  id: "start",
  number: "07",
  label: "Get started",
  short: "Start",
  colour: "#fde725",
  title: "Add a crate. *Keep your Rust.*",
  thesis: `Every \`fsci-*\` crate is on crates.io at ${facts.version}. Each pulls in only the fsci crates it needs, and none pulls in Python, a BLAS or a LAPACK.`,
  facts: [
    [String(cards.length), "crates on crates.io", "install"],
    [facts.version, "every crate’s version", "install"],
    [pinDate, "the pinned nightly toolchain", "install"],
    [grouped(facts.tests), "`#[test]` functions", "install"],
  ],
  sections: [
    ["install", "Install"],
    ["migrate", "Port a SciPy call"],
    ["fit", "When to reach for it"],
  ],
  blurb: `Every fsci-* crate is on crates.io at version ${facts.version}. How to install them, port a SciPy call to Rust, and decide whether FrankenSciPy fits your project.`,
  card: {
    figure: "start-install",
    crop: ".ci-map",
    headline: "Add a crate. *Keep your Rust.*",
    line: `${cards.length} crates on crates.io at ${facts.version}, from scipy.linalg to scipy.stats.`,
  },
};

/* ---------- Install ---------- */
const add = (names: string[]) => `cargo add ${names.join(" ")}`;
const toml = (names: string[]) => `[dependencies]\n${names.map((n) => `${n} = "${minor}"`).join("\n")}`;
const pulled = (names: string[]) => {
  const all = new Set<string>();
  for (const n of names) for (const d of closure(n)) all.add(d);
  for (const n of names) all.delete(n);
  return [...all].sort();
};
const pullsLine = (names: string[]) => {
  const more = pulled(names);
  return more.length ? `Also builds ${more.map((n) => `<code>${n}</code>`).join(", ")}.` : "No other fsci crate comes with it.";
};
const toolLine = (names: string[]) =>
  names.some((n) => cards.find((c) => c.name === n)?.nightly)
    ? `Needs nightly: <code>rustup toolchain install ${escape(toolchain)}</code>, named in your <code>rust-toolchain.toml</code>.`
    : "Builds on stable Rust.";

/** 79,519 as "79.5k", 669 as "0.7k". */
const k = (n: number) => `${n >= 100_000 ? Math.round(n / 1000) : (n / 1000).toFixed(1)}k`;
const share = (c: CrateCard) => (c.coverage.applicable ? c.coverage.compared / c.coverage.applicable : -1);
/** A crate's colour: viridis by the share of its SciPy names compared live; grey where it has none. */
/** The shares run from about a fifth to four fifths, so the colour scale spans that range, as the legend says. */
const [S0, S1] = [0.2, 0.8];
const tone = (c: CrateCard) => Math.min(1, Math.max(0, (share(c) - S0) / (S1 - S0)));
const tint = (c: CrateCard) => (share(c) < 0 ? "rgb(112 124 140)" : viridis(tone(c)));
/** Dark text on the bright end of viridis, light text on the dark end. */
const ink = (c: CrateCard) => (share(c) >= 0 && tone(c) >= 0.62 ? "dark" : "light");

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}
/** A squarified treemap (Bruls, Huizing and van Wijk): areas in proportion to `values`, tiles as near square as the order allows. */
function squarify(values: number[], W: number, H: number): Box[] {
  const total = values.reduce((a, b) => a + b, 0);
  const items = values.map((v, i) => ({ i, a: (v / total) * W * H })).sort((p, q) => q.a - p.a);
  const out: Box[] = [];
  let [x, y, w, h] = [0, 0, W, H];
  const worst = (row: { a: number }[], side: number) => {
    const s = row.reduce((n, r) => n + r.a, 0);
    return Math.max(...row.map((r) => Math.max((side * side * r.a) / (s * s), (s * s) / (side * side * r.a))));
  };
  for (let k = 0; k < items.length; ) {
    const side = Math.min(w, h);
    const row = [items[k]!];
    let j = k + 1;
    while (j < items.length && worst([...row, items[j]!], side) <= worst(row, side)) row.push(items[j++]!);
    const s = row.reduce((n, r) => n + r.a, 0);
    if (w >= h) {
      const cw = s / h;
      let at = y;
      for (const r of row) {
        out[r.i] = { x, y: at, w: cw, h: r.a / cw };
        at += r.a / cw;
      }
      x += cw;
      w -= cw;
    } else {
      const rh = s / w;
      let at = x;
      for (const r of row) {
        out[r.i] = { x: at, y, w: r.a / rh, h: rh };
        at += r.a / rh;
      }
      y += rh;
      h -= rh;
    }
    k = j;
  }
  return out;
}

/** Crates big enough to draw to scale; the rest sit in a strip under the map. */
const SMALL = 12_000;
const mapped = cards.filter((c) => c.lines >= SMALL);
const strip = cards.filter((c) => c.lines < SMALL).sort((a, b) => b.lines - a.lines);
/** The two shapes the map takes: wide beside the command, tall on a phone. */
const LAYOUTS = { w: [1000, 640], t: [600, 820] } as const;
const GAP = 2.5;
const boxes = Object.fromEntries(
  (Object.keys(LAYOUTS) as (keyof typeof LAYOUTS)[]).map((key) => {
    const [W, H] = LAYOUTS[key];
    return [key, squarify(mapped.map((c) => c.lines), W, H).map((b) => ({ x: b.x + GAP, y: b.y + GAP, w: b.w - 2 * GAP, h: b.h - 2 * GAP }))];
  }),
) as Record<keyof typeof LAYOUTS, Box[]>;
const p = (v: number, of: number) => `${((v / of) * 100).toFixed(3)}%`;

function mapSvg(key: keyof typeof LAYOUTS) {
  const [W, H] = LAYOUTS[key];
  const rects = mapped
    .map((c, i) => {
      const b = boxes[key][i]!;
      return `<rect data-c="${c.name}" x="${b.x.toFixed(1)}" y="${b.y.toFixed(1)}" width="${b.w.toFixed(1)}" height="${b.h.toFixed(1)}" rx="7" fill="${tint(c)}"/><rect x="${b.x.toFixed(1)}" y="${b.y.toFixed(1)}" width="${b.w.toFixed(1)}" height="${b.h.toFixed(1)}" rx="7" fill="url(#ci-sheen-${key})"/>`;
    })
    .join("");
  return `<svg class="ci-svg ${key}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="ci-sheen-${key}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity=".16"/><stop offset=".5" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity=".16"/></linearGradient></defs>${rects}</svg>`;
}

const pct = (c: CrateCard) => (share(c) < 0 ? "–" : `${Math.round(share(c) * 100)}%`);
const pick = (c: CrateCard) =>
  `<input type="checkbox" data-pick value="${c.name}"${STARTER.includes(c.name) ? " checked" : ""}><span class="ci-tick" aria-hidden="true">${icon("check")}</span>`;
const isOn = (c: CrateCard) => (STARTER.includes(c.name) ? " on" : pulled(STARTER).includes(c.name) ? " dep" : "");

function tile(c: CrateCard, i: number) {
  const [w, t] = [boxes.w[i]!, boxes.t[i]!];
  const [W, H] = LAYOUTS.w;
  const [TW, TH] = LAYOUTS.t;
  const pos = `--x:${p(w.x, W)};--y:${p(w.y, H)};--w:${p(w.w, W)};--h:${p(w.h, H)};--tx:${p(t.x, TW)};--ty:${p(t.y, TH)};--tw:${p(t.w, TW)};--th:${p(t.h, TH)}`;
  return `<label class="ci-tile ${ink(c)}${isOn(c)}" data-crate="${c.name}" style="${pos}">${pick(c)}<span class="ci-tn"><span class="ci-pre">fsci-</span>${c.name.replace("fsci-", "")}</span><span class="ci-tm"><b class="num">${pct(c)}</b><span class="ci-tw"> compared</span></span><span class="ci-tl num">${k(c.lines)}<span class="ci-tw"> lines</span></span></label>`;
}

const chip = (c: CrateCard) =>
  `<li><label class="ci-chip${isOn(c)}" data-crate="${c.name}" style="--c:${tint(c)}">${pick(c)}<span class="ci-tn">${c.name.replace("fsci-", "")}</span><span class="ci-cm num">${share(c) < 0 ? "" : `${pct(c)} · `}${k(c.lines)}</span></label></li>`;

/** What the line under the map says about the crate last pointed at. */
function about(c: CrateCard) {
  const top = c.modules.filter((m) => !c.modules.some((o) => o !== m && m.startsWith(`${o}.`)));
  const subs = c.modules.length - top.length;
  // A crate's role, where it has one, says what its numbers cannot: what it is for, or what it is not.
  const mods = top.length ? `${top.map((m) => `<code>${escape(m)}</code>`).join(", ")}${subs ? ` +${subs}` : ""}` : "";
  const where = [mods, c.role ? copy(c.role) : ""].filter(Boolean).join(" · ");
  const { applicable, compared, real } = c.coverage;
  const cov = applicable ? ` · <b class="num">${grouped(compared)}</b> of ${grouped(applicable)} names compared live${real < applicable ? `, ${applicable - real} missing` : ""}` : "";
  return `<b>${c.name}</b> ${where}${cov} · <span class="num">${grouped(c.tests)}</span> tests${c.nightly ? " · nightly" : ""}`;
}

const install = () =>
  section({
    id: "install",
    eyebrow: `Version ${facts.version}`,
    title: "Pick the crates, *copy one line*.",
    kicker: `Tick what you need and copy one \`cargo add\` line. Each tile’s area is the crate’s source; its colour, how much of its SciPy surface is compared against a live SciPy.`,
    more: ["Installation in the README", `${readmeUrl.replace("#readme", "")}#installation`],
    body:
      figure({
        name: "start-install",
        todo: "Tick crates to build the command; dashed tiles come along as dependencies",
        kind: "repo",
        source: ["repo", "census"],
        room: [1000, 920, 700],
        note: `Area is \`wc -l\` over each crate’s \`src/\`; crates under ${SMALL / 1000}k lines sit in the strip, not to scale. Colour is the census share of a crate’s SciPy names compared live; grey crates have none. ${spell(nightlyCount, true)} of the ${spell(cards.length)} need nightly Rust. \`fsci-conformance\` is the test harness; leave it out of your dependencies.`,
        body: `<div class="ci">
<div class="ci-pick"><div class="ci-legend" aria-hidden="true"><span>Area: lines of source</span><span class="ci-grad"><span>${S0 * 100}%</span><i></i><span>${S1 * 100}% compared live</span></span></div>
<div class="ci-map">${mapSvg("w")}${mapSvg("t")}${mapped.map(tile).join("")}</div>
<ul class="ci-small" aria-label="Smaller crates">${strip.map(chip).join("")}</ul>
<p class="ci-read" data-read>${about(cards.find((c) => c.name === STARTER[0])!)}</p></div>
<div class="ci-out"><p class="micro">Command</p><p class="ci-cmd"><code data-cmd>${add(STARTER)}</code><button type="button" class="copy" data-copy="${add(STARTER)}" data-copy-cmd aria-label="Copy the cargo add command">${icon("copy")}<span>Copy</span></button></p><p class="ci-pulls" data-pulls>${pullsLine(STARTER)}</p>
<p class="micro">Or in Cargo.toml</p><pre class="code ci-toml" data-toml>${escape(toml(STARTER))}</pre>
<p class="micro">Toolchain</p><p class="ci-tc" data-tc>${toolLine(STARTER)}</p></div>
${embed("start-crates", {
  minor,
  toolchain,
  crates: Object.fromEntries(cards.map((c) => [c.name, { deps: [...closure(c.name)], nightly: c.nightly, about: about(c) }])),
})}</div>`,
      }) +
      deep(
        "Why most crates need nightly Rust",
        `<p>${gated.map((g) => `<code>${g.name}</code>`).join(", ")} enable the unstable <code>portable_simd</code> feature for their vector kernels, so they and every crate that depends on them build only on a nightly toolchain. The repository pins <code>${escape(toolchain)}</code> in its <code>rust-toolchain.toml</code>, and CI checks that the pin and the toolchain it installs agree. Pin the same one to build exactly what the tests ran against.</p>`,
      ),
  });

/* ---------- Migrate ---------- */
interface Pair {
  py: string;
  rs: string;
  note: string;
}
interface Domain {
  id: string;
  label: string;
  /** The crates whose SciPy names the area covers, for its bar. */
  crates: string[];
  use: string;
  pairs: Pair[];
}
const domains: Domain[] = [
  {
    id: "linalg",
    label: "Linear algebra",
    crates: ["fsci-linalg"],
    use: "use fsci_linalg::{eigh, expm, lstsq, solve, DecompOptions, LstsqOptions, SolveOptions};",
    pairs: [
      { py: "x = scipy.linalg.solve(a, b)", rs: "let x = solve(&a, &b, SolveOptions::default())?.x;", note: "Rows as `Vec<Vec<f64>>`; the result also carries a certificate." },
      { py: "x, res, rank, sv = scipy.linalg.lstsq(a, b)", rs: "let r = lstsq(&a, &b, LstsqOptions::default())?;", note: "One struct: `r.x`, `r.residuals`, `r.rank`, `r.singular_values`." },
      { py: "w, v = scipy.linalg.eigh(a)", rs: "let r = eigh(&a, DecompOptions::default())?;", note: "Eigenvalues ascending, eigenvectors as columns, as in SciPy." },
      { py: "e = scipy.linalg.expm(a)", rs: "let e = expm(&a, DecompOptions::default())?;", note: "Padé with scaling and squaring, SciPy’s algorithm." },
    ],
  },
  {
    id: "sparse",
    label: "Sparse",
    crates: ["fsci-sparse"],
    use: "use fsci_sparse::{cg, spsolve, CsrMatrix, IterativeSolveOptions, Shape2D, SolveOptions};",
    pairs: [
      { py: "a = csr_matrix((data, indices, indptr), shape=(m, n))", rs: "let a = CsrMatrix::from_components(Shape2D::new(m, n), data, indices, indptr, true)?;", note: "`true` sorts the indices and sums duplicates." },
      { py: "x = spsolve(a, b)", rs: "let x = spsolve(&a, &b, SolveOptions::default())?.solution;", note: "The result also names the backend and ordering used." },
      { py: "x, info = cg(a, b)", rs: "let r = cg(&a, &b, None, IterativeSolveOptions::default())?;", note: "`info` becomes `r.converged`; the third argument is the start." },
    ],
  },
  {
    id: "optimize",
    label: "Optimize",
    crates: ["fsci-opt"],
    use: "use fsci_opt::{bfgs, brentq, lbfgsb, MinimizeOptions, RootOptions};",
    pairs: [
      { py: 'res = minimize(f, x0, method="BFGS")', rs: "let res = bfgs(&f, &x0, MinimizeOptions::default())?;", note: "`f` is any `Fn(&[f64]) -> f64`." },
      {
        py: 'res = minimize(f, x0, method="L-BFGS-B",\n               bounds=[(0, None)] * n)',
        rs: "let bounds = vec![(Some(0.0), None); n];\nlet res = lbfgsb(&f, &x0, MinimizeOptions::default(), Some(&bounds))?;",
        note: "Each bound is an `(Option<f64>, Option<f64>)` pair.",
      },
      { py: "root = brentq(f, a, b)", rs: "let root = brentq(f, (a, b), RootOptions::default())?.root;", note: "Also reports `converged`, `iterations`, `function_calls`." },
    ],
  },
  {
    id: "integrate",
    label: "Integrate",
    crates: ["fsci-integrate"],
    use: "use fsci_integrate::{quad, solve_ivp, QuadOptions, SolveIvpOptions, SolverKind};",
    pairs: [
      {
        py: 'sol = solve_ivp(f, (0, 10), y0, method="LSODA")',
        rs: "let sol = solve_ivp(&mut f, &SolveIvpOptions {\n    t_span: (0.0, 10.0),\n    y0: &y0,\n    method: SolverKind::Lsoda,\n    ..Default::default()\n})?;",
        note: "RK23, RK45, DOP853, Radau, BDF and LSODA, with SciPy’s defaults.",
      },
      { py: "val, err = quad(f, a, b)", rs: "let r = quad(f, a, b, QuadOptions::default())?;", note: "A port of QUADPACK’s qagse, the routine SciPy calls." },
    ],
  },
  {
    id: "signal",
    label: "Signal, FFT",
    crates: ["fsci-signal", "fsci-fft"],
    use: "use fsci_fft::{rfft, FftOptions};\nuse fsci_signal::{butter, filtfilt, FilterType};",
    pairs: [
      { py: "spec = scipy.fft.rfft(x)", rs: "let spec = rfft(&x, &FftOptions::default())?;", note: "Bins come back as `(re, im)` pairs." },
      { py: 'b, a = butter(4, [lo, hi], btype="bandpass")', rs: "let ba = butter(4, &[lo, hi], FilterType::Bandpass)?;", note: "Frequencies normalized to Nyquist, as in SciPy." },
      { py: "y = filtfilt(b, a, x)", rs: "let y = filtfilt(&ba.b, &ba.a, &x)?;", note: "Zero-phase, with SciPy’s default padding." },
    ],
  },
  {
    id: "stats",
    label: "Statistics",
    crates: ["fsci-stats"],
    use: "use fsci_stats::{ttest_ind_welch, BetaDist, ContinuousDistribution, Normal};",
    pairs: [
      { py: "p = scipy.stats.norm.pdf(x, loc, scale)", rs: "let p = Normal::new(loc, scale).pdf(x);", note: "Needs the `ContinuousDistribution` trait in scope." },
      { py: "q = scipy.stats.beta(2, 5).ppf(0.5)", rs: "let q = BetaDist::new(2.0, 5.0).ppf(0.5);", note: "Panics on invalid parameters, the one exception to typed errors." },
      { py: "t, p = ttest_ind(a, b, equal_var=False)", rs: "let t = ttest_ind_welch(&a, &b);", note: "Welch’s test is its own function." },
    ],
  },
  {
    id: "special",
    label: "Special",
    crates: ["fsci-special"],
    use: "use fsci_runtime::RuntimeMode;\nuse fsci_special::{elliprf, gamma, SpecialTensor};",
    pairs: [
      { py: "g = scipy.special.gamma(x)", rs: "let g = gamma(&SpecialTensor::RealScalar(x), RuntimeMode::Strict)?;", note: "Takes a scalar, a vector or complex values, plus a mode." },
      { py: "rf = scipy.special.elliprf(x, y, z)", rs: "let rf = elliprf(x, y, z);", note: "Carlson integrals are plain `f64` functions." },
    ],
  },
  {
    id: "spatial",
    label: "Spatial",
    crates: ["fsci-spatial"],
    use: "use fsci_spatial::KDTree;",
    pairs: [{ py: "d, i = KDTree(points).query(q)", rs: "let (i, d) = KDTree::new(&points)?.query(&q)?;", note: "Index first, then distance: the reverse of SciPy." }],
  },
];

/** A little highlighting for Python and Rust: strings, numbers, keywords and comments. */
const KEYWORDS = /^(?:let|mut|use|fn|Some|None|Ok|Err|true|false|vec|import|from|def|True|False)$/;
function hl(code: string) {
  let out = "";
  for (const [tok] of code.matchAll(/(\/\/[^\n]*|#[^\n]*|"(?:[^"\\]|\\.)*"|\b\d[\d_.]*\b|\b[A-Za-z_]\w*\b|\s+|.)/g)) {
    const t = escape(tok);
    if (tok.startsWith("//") || tok.startsWith("#")) out += `<span class="c">${t}</span>`;
    else if (tok.startsWith('"')) out += `<span class="s">${t}</span>`;
    else if (/^\d/.test(tok)) out += `<span class="n">${t}</span>`;
    else if (KEYWORDS.test(tok)) out += `<span class="k">${t}</span>`;
    else out += t;
  }
  return out;
}
/** One side of a pair, a line at a time, its language in the gutter of the first. */
const lines = (code: string, lang: "py" | "rs") =>
  code
    .split("\n")
    .map((l, i) => `<span class="mg-l ${lang}"><i>${i ? "" : lang}</i>${hl(l)}</span>`)
    .join("");

/** How much of an area SciPy has, as the census counts it: compared live, implemented, and in all. */
const areaCov = (d: Domain) => {
  const cs = cards.filter((c) => d.crates.includes(c.name));
  const sum = (key: "applicable" | "real" | "compared") => cs.reduce((n, c) => n + c.coverage[key], 0);
  return { applicable: sum("applicable"), real: sum("real"), compared: sum("compared") };
};

/** The picker: one row per area, each with a bar of its SciPy names compared, implemented and missing. */
function picker() {
  const W = 340;
  const rowH = 34;
  const top = 22;
  const [x0, x1] = [118, W - 70];
  let g = `<g aria-hidden="true"><text class="mgp-h" x="10" y="12">Area</text><text class="mgp-h" x="${W - 6}" y="12" text-anchor="end">compared / names</text></g>`;
  domains.forEach((d, i) => {
    const y = top + i * rowH;
    const cy = y + rowH / 2;
    const c = areaCov(d);
    const span = x1 - x0;
    const [wc, wr] = [(span * c.compared) / c.applicable, (span * (c.real - c.compared)) / c.applicable];
    const on = i === 0;
    g += `<g class="mgp-row" data-domain="${d.id}" role="radio" aria-checked="${on}" tabindex="${on ? 0 : -1}" aria-label="${escape(d.label)}: ${c.compared} of ${c.applicable} SciPy names compared live">`;
    g += `<rect class="mgp-hit" x="0" y="${y + 2}" width="${W}" height="${rowH - 4}" rx="7"/><rect class="mgp-mark" x="0" y="${y + 8}" width="3" height="${rowH - 16}" rx="1.5"/>`;
    g += `<text class="mgp-l" x="12" y="${cy + 4.5}">${escape(d.label)}</text>`;
    g += `<rect class="mgp-m" x="${x0}" y="${cy - 4}" width="${span}" height="8" rx="4"/><rect class="mgp-r" x="${x0}" y="${cy - 4}" width="${(wc + wr).toFixed(1)}" height="8" rx="4"/><rect class="mgp-c" x="${x0}" y="${cy - 4}" width="${wc.toFixed(1)}" height="8" rx="4"/>`;
    g += `<text class="mgp-n" x="${W - 6}" y="${cy + 4}" text-anchor="end"><tspan class="mgp-nb">${c.compared}</tspan> / ${c.applicable}</text></g>`;
  });
  const H = top + domains.length * rowH + 4;
  return `<svg class="mgp" viewBox="0 0 ${W} ${H}" role="radiogroup" aria-label="Area of SciPy">${g}</svg>`;
}

const rules: [title: string, py: string, rs: string][] = [
  ["Keyword arguments become an options struct, with SciPy’s defaults in `Default`", 'minimize(f, x0, tol=1e-10, options={"maxiter": 500})', "MinimizeOptions {\n    tol: Some(1e-10),\n    maxiter: Some(500),\n    ..Default::default()\n}"],
  ["Tuples become named result structs", "w, v = scipy.linalg.eigh(a)", "let r = eigh(&a, opts)?;\n// r.eigenvalues, r.eigenvectors"],
  ["Plain `solve` keeps a portfolio per thread; pass your own, or a ledger, when you need one", "x = scipy.linalg.solve(a, b)", "solve_with_audit(&a, &b, opts,\n                 &mut portfolio, &ledger)?"],
];

const migrate = () =>
  section({
    id: "migrate",
    eyebrow: "From Python",
    title: "The same call, *spelled in Rust*.",
    kicker: "Names and defaults follow SciPy, so most ports are mechanical.",
    more: ["The full migration table", `${readmeUrl.replace("#readme", "")}#migrating-from-scipy-python-code`],
    body:
      figure({
        name: "start-migrate",
        todo: "Pick an area of SciPy to see it in Rust",
        kind: "example",
        source: ["repo", "census"],
        room: [860, 780, 440],
        note: `Signatures checked against the crate source at commit ${facts.commit}; \`?\` marks calls that return a \`Result\`.`,
        body: `<div class="mg"><div class="mg-side">${picker()}<ul class="mg-key" aria-hidden="true"><li class="c">compared live</li><li class="r">implemented</li><li class="m">missing</li></ul></div>
<div class="mg-panels">${domains
          .map(
            (d, i) =>
              `<section class="mg-panel" data-domain="${d.id}" aria-label="${escape(d.label)}"${i ? " data-later" : ""}><h4 class="mg-title">${escape(d.label)}</h4><pre class="code mg-use" aria-label="Imports">${hl(d.use)}</pre><ol class="mg-diff">${d.pairs
                .map((pr) => `<li><pre class="code mg-pair">${lines(pr.py, "py")}${lines(pr.rs, "rs")}</pre><p class="mg-note">${copy(pr.note)}</p></li>`)
                .join("")}</ol></section>`,
          )
          .join("")}</div></div>`,
      }) +
      deep(
        "Three patterns cover most ports",
        `<ol class="rules">${rules
          .map(
            ([t, py, rs], i) =>
              `<li><span class="num rule-n">${i + 1}</span><div><h4>${copy(t)}</h4><pre class="code rule-code"><span class="c"># SciPy</span>\n${hl(py)}\n<span class="c">// FrankenSciPy</span>\n${hl(rs)}</pre></div></li>`,
          )
          .join("")}</ol>`,
      ),
  });

/* ---------- Fit ---------- */
/** Line icons for the two lists, in the stroke style of the shared set. */
const FIT_ICONS = {
  server: '<rect x="3" y="4" width="18" height="7" rx="2"/><rect x="3" y="13" width="18" height="7" rx="2"/><path d="M7 7.5h.01M7 16.5h.01M11 7.5h6M11 16.5h6"/>',
  receipt: '<path d="M6 3h12v18l-3-2-3 2-3-2-3 2z"/><path d="M9 8h6M9 12h6M9 16h3"/>',
  shield: '<path d="M12 3 4 6v6c0 4.5 3.4 8 8 9 4.6-1 8-4.5 8-9V6z"/><path d="m9 12 2 2 4-4"/>',
  equals: '<rect x="3" y="4" width="18" height="16" rx="3"/><path d="M8 10h8M8 14h8"/>',
  agent: '<rect x="5" y="7" width="14" height="11" rx="3"/><path d="M12 3v4M9.5 12h.01M14.5 12h.01M9 15h6"/>',
  notebook: '<path d="M6 3h12v18H6z"/><path d="M9 3v18M12 8h4M12 12h4"/>',
  plug: '<path d="M9 3v4M15 3v4M7 7h10v4a5 5 0 0 1-10 0zM12 16v5"/>',
  gauge: '<path d="M4 18a8 8 0 1 1 16 0"/><path d="m12 18 4-6"/>',
  chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
  warning: '<path d="M12 3 2 20h20z"/><path d="M12 10v4M12 17h.01"/>',
} as const;
const fitIcon = (name: keyof typeof FIT_ICONS) =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${FIT_ICONS[name]}</svg>`;

const reach: [keyof typeof FIT_ICONS, string][] = [
  ["server", "Rust services, no Python inside"],
  ["receipt", "Audits that name the algorithm"],
  ["shield", "No BLAS, LAPACK, Fortran or `unsafe`"],
  ["equals", "SciPy’s names, deterministic results"],
  ["agent", "Agents that log every decision"],
];
const elsewhere: [keyof typeof FIT_ICONS, string][] = [
  ["notebook", "Exploring data in a notebook"],
  ["plug", "Python callers: no binding yet"],
  ["gauge", "Peak speed on big dense matrices"],
  ["chip", "GPUs or clusters: single-machine CPU"],
  ["warning", `A 1.0 API, or the ${spell(missing)} missing names`],
];
const fitCol = (cls: string, head: string, mark: "check" | "cross", items: [keyof typeof FIT_ICONS, string][]) =>
  `<div class="fit-col ${cls} reveal"><h4><span class="fit-mark" aria-hidden="true">${icon(mark)}</span>${head}</h4><ul>${items
    .map(([ic, text]) => `<li><span class="fit-ic">${fitIcon(ic)}</span><p>${copy(text)}</p></li>`)
    .join("")}</ul></div>`;

const fit = () =>
  section({
    id: "fit",
    layout: "split",
    eyebrow: "Honest scope",
    title: "When it fits, and *when it doesn’t*.",
    kicker: "Built for Rust programs that need SciPy’s numerics.",
    more: ["Scope, in the README", `${readmeUrl.replace("#readme", "")}#when-to-reach-for-frankenscipy-and-when-not-to`],
    body: `<div class="fit">${fitCol("yes", "Reach for it", "check", reach)}${fitCol("no", "Look elsewhere", "cross", elsewhere)}</div><p class="fit-more">Check a name in the <a class="txt" href="#lookup">lookup</a>, the <a class="txt" href="#board">scoreboard’s losses</a> and the <a class="txt" href="${blob("README.md")}#limitations">README’s limitations</a>.</p>`,
  });

export const renderStart = () => chapterOpen(start) + install() + migrate() + fit() + chapterClose;
