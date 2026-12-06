import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { census, grouped } from "../data";
import { tile, type TileSpec } from "../figures/_surface-rosetta";
import { byCrate, mosaic, mosaicHeight, type Symbols } from "../figures/_surface-symbols";
import { blob, escape } from "../layout";
import { chapterClose, chapterOpen, copy, deep, embed, figure, hold, section, spell, type Chapter } from "../parts";

/* ---------- Recorded data, read at build time ---------- */
const dataDir = resolve(import.meta.dir, "../../static/data");
const symbols = JSON.parse(readFileSync(join(dataDir, "surface-symbols.json"), "utf8")) as Symbols;
const rosettaRec = JSON.parse(readFileSync(join(dataDir, "surface-rosetta.json"), "utf8")) as {
  examples: Record<string, { inputs: Record<string, unknown>; outputs: { name: string; values: number[]; count?: boolean }[] }>;
};
const t = symbols.total;
const applicable = t.scipy - t.na;
const missingCount = applicable - t.real;
const missing = symbols.rows.filter((r) => r[2] === "m");
/** What the few names without a Rust item are: today, all Python exception and warning classes. */
const missingKind = missing.every((r) => /(?:Error|Warning)$/.test(r[1])) ? "exception and warning classes" : "names without a Rust item";
/** SciPy modules where every name the census counts as applicable has a Rust implementation. */
const completeModules = symbols.modules.filter((_, i) => !missing.some((r) => r[0] === i)).length;
// The census file in the repository can trail the tree by a few newly compared names.
if (symbols.total.real !== census.total.real || symbols.total.scipy !== census.total.scipy) {
  throw Error("static/data/surface-symbols.json disagrees with docs/planning/symbol_census.json; run `bash tools/record.sh surface-symbols`");
}

export const surface: Chapter = {
  id: "surface",
  number: "01",
  label: "The surface",
  short: "Coverage",
  colour: "#6f9ce8",
  title: `${spell(census.modules.length, true)} SciPy modules, *one Cargo workspace*.`,
  thesis: `SciPy’s names, defaults and edge cases, carried into Rust, so code ports one call at a time. A census regenerated against SciPy ${census.scipy} tracks every public name.`,
  sections: [
    ["map", "The module map"],
    ["lookup", "Look up a function"],
    ["rosetta", "Same call, side by side"],
  ],
  facts: [
    [grouped(t.real), `of SciPy’s ${grouped(applicable)} public names have a real Rust implementation`, "map"],
    [grouped(t.compared), "compared against a live SciPy in a diff test", "lookup"],
    [String(census.modules.length), `SciPy modules, across ${new Set(symbols.modules.map((m) => m.crate)).size} fsci crates`, "map"],
    [`${completeModules} of ${symbols.modules.length}`, "SciPy modules implemented name for name", "map"],
  ],
  blurb: `${grouped(t.real)} of the ${grouped(applicable)} public functions and classes in SciPy ${census.scipy} have a real Rust implementation in FrankenSciPy. Look any of them up.`,
  card: {
    headline: "Every SciPy name, *one square each*.",
  },
};

/* ---------- map ---------- */
function mapFigure() {
  const counts = { c: t.compared, r: t.real - t.compared, m: missingCount, n: t.na };
  const KEY = { c: "compared live against SciPy", r: "more implemented in Rust", m: missingKind, n: "not applicable to Rust" };
  const key = (["c", "r", "m", "n"] as const)
    .map((k) => `<li><button type="button" class="${k}" data-st="${k}" aria-pressed="false" disabled><i aria-hidden="true"></i><b class="num">${grouped(counts[k])}</b><span>${KEY[k]}</span></button></li>`)
    .join("");
  const chips = ["solve_ivp", "minimize", "ttest_ind", "hyp2f1", "KDTree", "linprog"];
  // Drawn here at the desktop width; the script draws it again at the width it is shown, and until
  // then the map keeps the height it will have there.
  const m = mosaic(symbols, 1275);
  hold({ fig: "surface-map", box: ".cv-chart", drawing: ".cv-svg", height: (w) => mosaicHeight(symbols, Math.max(280, w)) });
  const drift =
    t.compared !== census.committedCompared
      ? ` The committed census file counts ${grouped(census.committedCompared)} compared; tests that landed after it was regenerated bring this tree to ${grouped(t.compared)}, the number used here.`
      : "";
  return figure({
    name: "surface-map",
    todo: "Search a name, or point at a square",
    kind: "repo",
    source: ["census", "scipy"],
    note: `One square per name in SciPy ${census.scipy}’s \`__all__\`, censused at commit ${symbols.commit}.`,
    body: `<div class="cvmap">
<div class="cv-find" id="lookup"><label class="lk-field"><span class="sr">Find a SciPy function or class</span><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/></svg><input type="search" data-q placeholder="solve_ivp, welch, ttest_ind…" autocomplete="off" spellcheck="false" enterkeyhint="search" disabled></label>
<div class="presets lk-chips" role="group" aria-label="Examples">${chips.map((q) => `<button type="button" class="tag" data-chip="${q}" disabled>${q}</button>`).join("")}</div></div>
<div class="cv-results" data-results aria-live="polite" hidden></div>
<div class="cv-chart" data-chart><svg class="cv-svg" viewBox="0 0 ${m.width} ${m.height}" role="img" aria-label="${grouped(t.scipy)} squares, one per public SciPy name, in ${byCrate(symbols).length} tiles, one per fsci crate: ${grouped(counts.c)} compared against SciPy, ${grouped(counts.r)} more implemented in Rust, ${counts.m} ${missingKind}, ${counts.n} not applicable.">${m.svg}</svg><p class="cv-tip" data-tip hidden></p><div class="cv-card" data-card hidden></div></div>
<ul class="cv-key" aria-label="Show on the map">${key}</ul>
${deep(
  "How the census counts",
  `<p>Each tile is an fsci crate with its compared count; its squares fill from the left, compared first.</p><p>Names come from each module’s <code>__all__</code>, counted once in the module that owns them, as <a class="txt" href="${blob("scripts/symbol_census.py")}">scripts/symbol_census.py</a> counts them. A name is compared when a diff test’s inline SciPy script calls it and the same file calls the Rust item. The count is conservative: a test that reaches SciPy through <code>getattr</code> goes uncounted.${drift}</p><p>The ${spell(missing.length)} names without a Rust item are ${missingKind}, each with the census’s note:</p><ul class="cv-missing">${missing.map((r) => `<li><code>${escape(symbols.modules[r[0]]!.module)}.<b>${escape(r[1])}</b></code> ${escape(r[5])}</li>`).join("")}</ul>`,
)}</div>`,
  });
}

/* ---------- rosetta ---------- */
interface Example {
  id: string;
  label: string;
  module: string;
  /** The SciPy call, without the package: what the tile names. */
  call: string;
  py: string;
  rs: string;
  crate: string;
  /** One sentence on what to expect, shown under the code. */
  note?: string;
  /** Recorded outputs left off the tile: run bookkeeping, such as an optimizer's step counts. */
  hide?: string[];
  /** Outputs held to the repository diff test's absolute tolerance rather than to digits. */
  tol?: Record<string, { abs: number; label: string }>;
}
const examples: Example[] = [
  {
    id: "solve",
    label: "Linear system",
    module: "scipy.linalg",
    call: "linalg.solve",
    crate: "fsci-linalg",
    py: `from scipy import linalg\n\nx = linalg.solve(a, b)`,
    rs: `use fsci_linalg::{solve, SolveOptions};\n\nlet x = solve(&a, &b, SolveOptions::default())?.x;`,
    note: "The result also carries a CASP certificate; [chapter 03](#casp) opens it.",
  },
  {
    id: "welch",
    label: "Welch’s t-test",
    module: "scipy.stats",
    call: "stats.ttest_ind",
    crate: "fsci-stats",
    py: `from scipy import stats\n\nr = stats.ttest_ind(a, b, equal_var=False)\nr.statistic, r.pvalue, r.df`,
    rs: `use fsci_stats::ttest_ind_welch;\n\nlet r = ttest_ind_welch(&a, &b);\n(r.statistic, r.pvalue, r.df)`,
    note: "SciPy’s `equal_var=False` becomes its own function, `ttest_ind_welch`.",
  },
  {
    id: "bfgs",
    label: "BFGS",
    module: "scipy.optimize",
    call: "optimize.minimize",
    crate: "fsci-opt",
    py: `from scipy import optimize\n\nr = optimize.minimize(optimize.rosen, [-1.2, 1.0],\n                      method="BFGS")\nr.x, r.fun`,
    rs: `use fsci_opt::{minimize, rosen, MinimizeOptions, OptimizeMethod};\n\nlet r = minimize(rosen, &[-1.2, 1.0], MinimizeOptions {\n    method: Some(OptimizeMethod::Bfgs),\n    ..Default::default()\n})?;\n(r.x, r.fun)`,
    note: `Both runs finish within 10⁻⁵ of Rosenbrock’s minimum at (1, 1). With a finite-difference gradient SciPy’s own path shifts with its BLAS kernel, so [diff_opt_bfgs.rs](${blob("crates/fsci-conformance/tests/diff_opt_bfgs.rs")}) holds this kind of run to 10⁻⁵ in x and 10⁻⁹ in f.`,
    hide: ["nit", "nfev"],
    tol: { x: { abs: 1e-5, label: "10⁻⁵" }, fun: { abs: 1e-9, label: "10⁻⁹" } },
  },
  {
    id: "quad",
    label: "Integral",
    module: "scipy.integrate",
    call: "integrate.quad",
    crate: "fsci-integrate",
    py: `import math\nfrom scipy import integrate\n\nvalue, abserr, info = integrate.quad(\n    lambda t: 1 / math.sqrt(t), 0, 1, full_output=1)\nvalue, info["neval"]`,
    rs: `use fsci_integrate::{quad, QuadOptions};\n\nlet r = quad(|t: f64| 1.0 / t.sqrt(), 0.0, 1.0,\n             QuadOptions::default())?;\n(r.integral, r.neval)`,
    note: "The integrand is infinite at 0, and `neval` counts the evaluations each side spends on it.",
    hide: ["abserr"],
  },
  {
    id: "rfft",
    label: "Real FFT",
    module: "scipy.fft",
    call: "fft.rfft",
    crate: "fsci-fft",
    py: `from scipy import fft\n\nspectrum = fft.rfft(x)\nspectrum.real, spectrum.imag`,
    rs: `use fsci_fft::{rfft, FftOptions};\n\n// Vec<(re, im)>\nlet spectrum = rfft(&x, &FftOptions::default())?;`,
    note: "fsci returns the spectrum as `(re, im)` pairs where SciPy returns a complex array.",
  },
  {
    id: "filtfilt",
    label: "Zero-phase filter",
    module: "scipy.signal",
    call: "signal.filtfilt",
    crate: "fsci-signal",
    py: `from scipy import signal\n\nb, a = signal.butter(4, 0.2)\ny = signal.filtfilt(b, a, x)`,
    rs: `use fsci_signal::{butter, filtfilt, FilterType};\n\nlet ba = butter(4, &[0.2], FilterType::Lowpass)?;\nlet y = filtfilt(&ba.b, &ba.a, &x)?;`,
  },
  {
    id: "spline",
    label: "Cubic spline",
    module: "scipy.interpolate",
    call: "interpolate.CubicSpline",
    crate: "fsci-interpolate",
    py: `from scipy import interpolate\n\ns = interpolate.CubicSpline(x, y)\ns(xq)`,
    rs: `use fsci_interpolate::{CubicSpline, SplineBc};\n\nlet s = CubicSpline::new(&x, &y, SplineBc::NotAKnot)?;\nlet v: Vec<f64> = xq.iter().map(|&t| s.eval(t)).collect();`,
    note: "SciPy defaults to not-a-knot ends and fsci to natural ones, so a port names the condition.",
  },
  {
    id: "ellipk",
    label: "Elliptic K",
    module: "scipy.special",
    call: "special.ellipk",
    crate: "fsci-special",
    py: `from scipy import special\n\nspecial.ellipk(m)`,
    rs: `use fsci_runtime::RuntimeMode;\nuse fsci_special::{ellipk, SpecialTensor};\n\nellipk(&SpecialTensor::RealVec(m), RuntimeMode::Strict)?`,
  },
];

/** A little highlighting for the two languages: comments, strings, numbers and keywords. */
const KEYWORDS = /^(?:let|mut|use|fn|Some|None|Ok|Err|from|import|lambda|as|for|in|true|false|f64|Vec)$/;
function hl(code: string) {
  const out: string[] = [];
  const re = /(\/\/[^\n]*|#[^\n]*|"(?:[^"\\]|\\.)*"|\b\d[\d_.]*(?:e[-+]?\d+)?\b|\b[A-Za-z_]\w*\b|\s+|.)/g;
  for (const [tok] of code.matchAll(re)) {
    const e = escape(tok);
    if (tok.startsWith("//") || tok.startsWith("#")) out.push(`<span class="c">${e}</span>`);
    else if (tok.startsWith('"')) out.push(`<span class="s">${e}</span>`);
    else if (/^\d/.test(tok)) out.push(`<span class="n">${e}</span>`);
    else if (KEYWORDS.test(tok)) out.push(`<span class="k">${e}</span>`);
    else out.push(e);
  }
  return out.join("");
}

/** The inputs a reader can inspect, as short JSON. */
function inputs(id: string) {
  const ins = rosettaRec.examples[id]!.inputs;
  return Object.entries(ins)
    .map(([k, v]) => `<b>${escape(k)}</b> = ${escape(JSON.stringify(v).replace(/,/g, ", "))}`)
    .join("<br>");
}

function rosettaFigure() {
  for (const e of examples) if (!rosettaRec.examples[e.id]) throw Error(`surface-rosetta.json has no example ${e.id}`);
  const specs: TileSpec[] = examples.map((e) => {
    const outs = rosettaRec.examples[e.id]!.outputs;
    for (const name of [...(e.hide ?? []), ...Object.keys(e.tol ?? {})])
      if (!outs.some((o) => o.name === name)) throw Error(`surface-rosetta.json’s ${e.id} has no output ${name}`);
    return {
      call: e.call,
      outs: outs.flatMap((o, k) => (e.hide?.includes(o.name) ? [] : [{ name: o.name, k, n: o.values.length, count: o.count, tol: e.tol?.[o.name] }])),
    };
  });
  const values = specs.reduce((n, s) => n + s.outs.reduce((k, o) => k + o.n, 0), 0);
  const tall = Math.max(...specs.map((s) => tile(s, 300, null).height));
  // The script draws each tile as tall as the tallest in its row of the board, at the tiles' width:
  // four to a row from 1100px, two below. Each tile keeps that height until then.
  for (const [cols, media] of [
    [4, "(min-width: 1100px)"],
    [2, "(max-width: 1099px)"],
  ] as const)
    examples.forEach((e, i) => {
      const row = specs.slice(i - (i % cols), i - (i % cols) + cols);
      hold({
        fig: "surface-rosetta",
        box: `#ro-tab-${e.id}`,
        drawing: ".ro-svg",
        media,
        height: (w) => Math.max(...row.map((s) => tile(s, Math.max(140, w), null).height)),
      });
    });
  return figure({
    name: "surface-rosetta",
    todo: "A square per returned value. Pick a call to see both programs",
    kind: "live",
    source: ["scipy"],
    note: `Inputs and answers recorded with SciPy ${census.scipy} and NumPy ${census.numpy}.`,
    more: ["What the digits mean", "Fifteen digits means the largest difference is under 10⁻¹⁵ of the output’s largest value."],
    body: `<div class="ro">
<ul class="legend ro-key" aria-label="Square colours"><li class="k-u0">Same bits as SciPy</li><li class="k-u4">14 digits or more</li><li class="k-u256">Within the test’s tolerance</li><li class="k-umore" hidden>Further apart</li></ul>
<div class="ro-board" role="tablist" aria-label="${examples.length} SciPy calls, ${values} values">${examples
      .map((e, i) => {
        const t = tile(specs[i]!, 300, null);
        return `<button type="button" role="tab" class="ro-tile" id="ro-tab-${e.id}" data-ex="${e.id}" aria-selected="${i === 0}" aria-controls="ro-panel" tabindex="${i === 0 ? 0 : -1}"><svg class="ro-svg" viewBox="0 0 300 ${tall}" role="img" aria-label="${escape(e.label)}, ${escape(e.call)}">${t.svg}</svg></button>`;
      })
      .join("")}</div>
<div class="ro-panel" id="ro-panel" role="tabpanel" aria-labelledby="ro-tab-${examples[0]!.id}">
${examples
  .map(
    (e, i) =>
      `<div class="ro-code" data-code="${e.id}"${i ? " hidden" : ""}><div><p class="lang py"><i></i>SciPy</p><pre class="code" tabindex="0">${hl(e.py)}</pre></div><div><p class="lang rs"><i></i>Rust · ${escape(e.crate)}</p><pre class="code" tabindex="0">${hl(e.rs)}</pre></div><details class="ro-in"><summary>${e.note ? "Porting note and inputs" : "The inputs both sides used"}</summary>${e.note ? `<p class="ro-note">${copy(e.note)}</p>` : ""}<p class="num">${inputs(e.id)}</p></details></div>`,
  )
  .join("")}
</div>${embed(
      "surface-rosetta",
      examples.map(({ id, crate, label }, i) => ({ id, crate, label, spec: specs[i] })),
    )}</div>`,
  });
}

export const renderSurface = () =>
  chapterOpen(surface) +
  section({
    id: "map",
    eyebrow: "The module map",
    title: "Every public name in SciPy, *one square each*.",
    kicker: `${grouped(t.scipy)} squares, grouped by the crate that implements them. Search for the calls you use: each answer names the Rust item and the tests that compare it.`,
    more: ["The census data", blob("docs/planning/symbol_census.json")],
    body: mapFigure(),
  }) +
  section({
    id: "rosetta",
    eyebrow: "Same call, side by side",
    title: "Port one call, *check one answer*.",
    kicker: `${spell(examples.length, true)} everyday calls from ${spell(new Set(examples.map((e) => e.module)).size)} SciPy modules, run in this tab on SciPy’s recorded inputs, every returned value checked digit by digit.`,
    body: rosettaFigure(),
  }) +
  chapterClose;
