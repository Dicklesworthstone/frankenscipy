import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { facts, grouped, repoRoot } from "../data";
import { blob, escape, repo } from "../layout";
import { viridis } from "../figures/lib";
import { diffFrame, diffVerdict, flow, gauntletFrame, histogram, lanes, ledger, SOME_DIFFERENCE, type Claim as Bar, type Lane, type Step } from "../figures/_proof-draw";
import { backing, chapterClose, chapterOpen, copy, deep, embed, figure, hold, icon, later, range, section, seg, spell, type Chapter } from "../parts";

/* ---------- Facts read from the repository ---------- */
const testsDir = join(repoRoot, "crates/fsci-conformance/tests");
const diffNames = readdirSync(testsDir).filter((f) => f.startsWith("diff_") && f.endsWith(".rs"));
/** Diff files whose inline oracle imports SciPy; the rest check NumPy, a closed form or an identity. */
export const scipyFiles = diffNames.filter((f) => /^\s*(?:from scipy\b|import scipy\b)/m.test(readFileSync(join(testsDir, f), "utf8"))).length;

const tolerance = JSON.parse(readFileSync(join(repoRoot, "crates/fsci-conformance/fixtures/tolerance_baseline.json"), "utf8")) as Record<
  string,
  Record<string, number>
>;
const tolValues = Object.values(tolerance).flatMap((t) => Object.values(t));

/** An exponent as superscript digits: -8 → "⁻⁸". */
const sup = (e: number) => String(e).replace("-", "⁻").replace(/\d/g, (k) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(k)]!);
/** 5e-8 as "5 × 10⁻⁸", 1e-10 as "10⁻¹⁰". */
const sci = (v: number) => {
  const e = Math.floor(Math.log10(v) + 1e-12);
  const m = Number((v / 10 ** e).toPrecision(3));
  return m === 1 ? `10${sup(e)}` : `${m} × 10${sup(e)}`;
};

/* ---------- The example test, read at build time ---------- */
const TEST = "crates/fsci-conformance/tests/diff_special_scaled_bessel.rs";
const src = readFileSync(join(repoRoot, TEST), "utf8").split("\n");
function find(re: RegExp, from = 0) {
  const i = src.findIndex((l, k) => k >= from && re.test(l));
  if (i < 0) throw Error(`${TEST} no longer has a line matching ${re}; update src/chapters/proof.ts`);
  return i;
}
interface Excerpt {
  /** 1-based first line, for the link. */
  line: number;
  code: string;
}
/** Lines [a, b] (0-based, inclusive) of each range, each range dedented on its own, joined by "…". */
function excerpt(...ranges: [number, number][]): Excerpt {
  const code = ranges
    .map(([a, b]) => {
      const part = src.slice(a, b + 1);
      const indent = Math.min(...part.filter((l) => l.trim()).map((l) => l.match(/^ */)![0].length));
      return part.map((l) => l.slice(indent)).join("\n");
    })
    .join("\n…\n");
  return { line: ranges[0]![0] + 1, code };
}
const casesAt = find(/let cases: &\[/);
const scriptAt = find(/let script = r#"/);
const spawnAt = find(/scipy_oracle_command\(\)/);
const requireAt = find(/if std::env::var\(REQUIRE_SCIPY_ENV\)\.is_ok\(\)/, spawnAt);
const evalAt = find(/let output = match case\.function/);
const tolAt = find(/^const SCALED_BESSEL_TOL: f64 = /);
const scaleAt = find(/let scale = expected\.abs\(\)/);
const ledgerAt = find(/CompareLedger::new\(/);
const finishAt = find(/ledger\.finish\(/);
const TOL = Number(src[tolAt]!.match(/=\s*([\d.e+-]+);/)![1]);
const caseLines = src.slice(casesAt, find(/^\s*\];/, casesAt)).filter((l) => /^\s*\("/.test(l));
const caseIds = caseLines.map((l) => l.match(/\("(\w+)"/)![1]!);

const excerpts = {
  cases: excerpt([casesAt, find(/^\s*\];/, casesAt)]),
  oracle: excerpt([spawnAt, spawnAt], [requireAt, requireAt + 1], [scriptAt + 1, find(/^"#;/, scriptAt) - 1]),
  fsci: excerpt([evalAt, find(/^\s*\.map_err/, evalAt)]),
  compare: excerpt([tolAt, tolAt], [scaleAt, find(/ledger\.compared\(arm/, scaleAt)]),
  ledger: excerpt([ledgerAt, ledgerAt], [finishAt, finishAt]),
};

/** A little highlighting for Rust and Python excerpts: comments, strings, numbers, keywords. */
const KEYWORDS = /^(?:let|mut|match|if|else|for|in|return|const|fn|use|Some|None|Ok|Err|import|from|def|print|as|Box|true|false)$/;
function hl(code: string) {
  const out: string[] = [];
  const re = /(\/\/[^\n]*|#[^\n!\[]*$|"(?:[^"\\]|\\.)*"|\b\d[\d_.]*(?:e[-+]?\d+)?\b|\b[A-Za-z_]\w*\b|\s+|.)/gm;
  for (const [tok] of code.matchAll(re)) {
    const t = escape(tok);
    if (tok.startsWith("//") || (tok.startsWith("#") && !tok.startsWith("#["))) out.push(`<span class="c">${t}</span>`);
    else if (tok.startsWith('"')) out.push(`<span class="s">${t}</span>`);
    else if (/^\d/.test(tok)) out.push(`<span class="n">${t}</span>`);
    else if (KEYWORDS.test(tok)) out.push(`<span class="k">${t}</span>`);
    else out.push(t);
  }
  return out.join("");
}

/* ---------- Chapter ---------- */
export const proof: Chapter = {
  id: "proof",
  number: "02",
  label: "Checked against SciPy",
  short: "Proof",
  colour: "#3cc4d2",
  title: "Tested against SciPy, *case by case*.",
  thesis: `${grouped(scipyFiles)} test files hand their cases to a real SciPy 1.17.1 and hold FrankenSciPy to a named tolerance. CI fails a test that cannot reach SciPy, and any loosened tolerance.`,
  sections: [
    ["diff", "How a differential test works"],
    ["gauntlet", "Run a comparison here"],
    ["exact", "Where the match is exact"],
    ["ratchet", "Tolerances only tighten"],
  ],
  facts: [
    [grouped(facts.diffFiles), "differential test files", "diff"],
    [grouped(scipyFiles), "of them start a live SciPy", "diff"],
    [grouped(facts.toleranceContracts), "named tolerances that can only tighten", "ratchet"],
    ["111 / 111", "SciPy MAT test files read equal to the bit", "exact"],
  ],
  blurb: `${grouped(scipyFiles)} differential test files run FrankenSciPy and a live SciPy 1.17.1 on the same inputs and compare the answers under named tolerances that CI will not let anyone loosen.`,
  card: {
    headline: "Tested against SciPy, *case by case*.",
  },
};

/* ---------- diff: one test, start to finish ---------- */
const fnCount = new Set(caseLines.map((l) => l.match(/\("\w+",\s*"(\w+)"/)?.[1])).size;
const steps: (Step & { id: keyof typeof excerpts })[] = [
  { id: "cases", who: "Rust", what: `${caseIds.length} cases`, line: `${fnCount} functions, sent as JSON` },
  { id: "oracle", who: "SciPy 1.17.1", what: "answers in Python", line: "in CI, no SciPy fails the test" },
  { id: "fsci", who: "FrankenSciPy", what: "answers in Rust", line: "fsci-special, Strict mode" },
  { id: "compare", who: "Each pair", what: `≤ ${sci(TOL)}`, line: "of max(|SciPy|, 1); NaN fails" },
  { id: "ledger", who: "CompareLedger", what: "finish()", line: "fails unless every case ran" },
];

/** The test's ledger arms, one per function in the order the cases name them, with each one's case count. */
const arms = new Map<string, number>();
for (const l of caseLines) {
  const fn = l.match(/\("\w+",\s*"(\w+)"/)![1]!;
  arms.set(fn, (arms.get(fn) ?? 0) + 1);
}

const diffFigure = () => {
  const f = flow(steps, 1275, 0);
  // The steps and the chart at the width they will be drawn, and the ledger's line, written in the
  // form a run writes it and kept unseen until then, so the run moves nothing below it.
  hold({ fig: "proof-diff", box: ".df", drawing: ".df-flow", height: (w) => flow(steps, Math.max(280, w), 0).height });
  hold({ fig: "proof-diff", box: ".df-run", drawing: ".df-chart", height: (w) => diffFrame(w, caseIds.length).H });
  const fewest = Math.min(...arms.values());
  return figure({
    name: "proof-diff",
    todo: "Pick a step to read its code, then run the eight cases here",
    kind: "live",
    source: ["special", "scipy"],
    note: `Code read from [${TEST.split("/").pop()}](${blob(TEST)}) at build time; SciPy’s answers recorded with 1.17.1.`,
    body: `<div class="df">
<svg class="df-flow" viewBox="0 0 1275 ${f.height}" role="tablist" aria-label="The five steps of the test">${f.svg}</svg>
<div class="df-split">
<div class="df-panels" id="df-panel" role="tabpanel" aria-label="The step’s code">${steps
      .map((s, i) => {
        const ex = excerpts[s.id];
        return `<section class="df-panel${i === 0 ? " on" : ""}" data-panel="${i}" aria-label="Step ${i + 1}: ${escape(s.who)}, ${escape(s.what)}"><pre class="code df-code" tabindex="0"><code>${hl(ex.code)}</code></pre><a class="df-src num" href="${blob(TEST, ex.line)}">${escape(TEST.split("/").pop()!)}:${ex.line}${icon("out")}</a></section>`;
      })
      .join("")}</div>
<div class="df-run">
<div class="df-runhead"><button type="button" class="btn go sm" data-run>${icon("play")}Run the eight cases</button><p class="df-verdict" data-verdict aria-live="polite">${later("SciPy’s answers are recorded.", diffVerdict(true, caseIds.length, caseIds.length, SOME_DIFFERENCE))}</p></div>
<svg class="df-chart" data-chart viewBox="0 0 600 ${caseIds.length * 26 + 52}" role="img" aria-label="Each case’s difference from SciPy against the tolerance, after a run"></svg>
<p class="df-ledger num" data-ledger data-pending aria-live="polite">${[...arms].map(([fn, n]) => `<span>${fn} <b>${n}/${n}</b></span>`).join("")}<span class="ok-text">finish(${fewest}) passes</span></p>
${deep(
  "The eight answers",
  `<table class="df-table"><thead><tr><th scope="col">Case</th><th scope="col">SciPy 1.17.1</th><th scope="col">FrankenSciPy</th></tr></thead><tbody>${caseIds.map((id) => `<tr data-case="${id}"><th scope="row" class="num">${id}</th><td class="num" data-s>–</td><td class="num" data-f>–</td></tr>`).join("")}</tbody></table>`,
)}
</div></div>
${embed("proof-diff", { tol: TOL, steps: steps.map(({ who, what, line }) => ({ who, what, line })), cases: caseIds })}</div>`,
  });
};

/* ---------- gauntlet ---------- */
const gauntletRows = (
  JSON.parse(readFileSync(join(import.meta.dir, "../../static/data/proof-gauntlet.json"), "utf8")) as { rows: { py: string; rs: string; dom: string }[] }
).rows;
const GT_ROWS = gauntletRows.length;
const gauntletFigure = () => {
  hold({ fig: "proof-gauntlet", box: ".gt", drawing: ".gt-svg", height: (w) => gauntletFrame(w, GT_ROWS).H });
  return figure({
    name: "proof-gauntlet",
    todo: "Each strip is one function on 300 inputs, coloured by distance from SciPy",
    kind: "live",
    source: ["special", "stats", "scipy"],
    note: `SciPy 1.17.1’s answers on the same ${grouped(GT_ROWS * 300)} inputs, recorded at build time.`,
    more: [
      "How to read it",
      "An ulp is one step between neighbouring doubles, so 0 ulp means the same 64 bits. “15 digits” beside a strip means each of its values is within 10⁻¹⁵ of SciPy’s, relative. One pass is timed over many repeats inside the engine, since a browser’s clock is too coarse for a single one.",
    ],
    body: `<div class="gt">
<div class="gt-head"><div class="gt-sum" aria-live="polite"><div class="gt-big"><b data-sum="close">–</b><span>of <span data-sum="total">4,800</span> values within 10⁻¹⁴ of SciPy’s, relative</span></div><dl class="gt-reads"><div><dt>Within 4 ulp</dt><dd class="num" data-sum="le4">–</dd></div><div><dt>Same 64 bits</dt><dd class="num" data-sum="same">–</dd></div><div><dt>One pass</dt><dd class="num" data-sum="ms">–</dd></div></dl></div>
<button type="button" class="btn sm" data-run disabled>${icon("redo")}Run again</button></div>
<ul class="legend gt-key" aria-label="Strip colours"><li class="k-u0">Same bits</li><li class="k-u4">1 to 4 ulp</li><li class="k-u256">5 to 256 ulp</li><li class="k-umore" hidden>More</li><li class="gt-axis">each strip: 300 inputs, low to high</li></ul>
<svg class="gt-svg" data-rows viewBox="0 0 1275 ${GT_ROWS * 30 - 10}" role="img" aria-label="Sixteen strips, one per function, each with a cell per input coloured by its distance from SciPy"></svg>
${deep("The sixteen grids, and their Rust names", `<table class="gt-table"><thead><tr><th scope="col">SciPy</th><th scope="col">Rust</th><th scope="col">Inputs</th></tr></thead><tbody>${gauntletRows.map((r) => `<tr><th scope="row"><code>${escape(r.py)}</code></th><td><code>${escape(r.rs)}</code></td><td>${escape(r.dom)}</td></tr>`).join("")}</tbody></table>`)}
</div>`,
  });
};

/* ---------- exact ---------- */
interface Claim {
  text: string;
  backed: { asserted?: string; measured?: string };
  links: [string, string][];
  /** The claim as the chart draws it. */
  bar: Bar;
}
const commit = (sha: string) => `${repo}/commit/${sha}`;
const test = (file: string) => blob(`crates/fsci-conformance/tests/${file}`);
const claims: Claim[] = [
  {
    text: "Every file in the corpus, under seven loadmat option sets. Floats are compared as hex bit patterns, and a built-in control shows that a one-bit change, a signed zero, a dtype change or a renamed variable would be caught. The 8 files SciPy rejects are rejected with the same error class.",
    backed: { asserted: "every value equal to the bit" },
    bar: { title: "loadmat on SciPy’s MAT corpus", cells: { a: 111 }, label: "111 / 111 files, to the bit" },
    links: [
      ["diff_io_loadmat_corpus.rs", test("diff_io_loadmat_corpus.rs")],
      ["6fb6f9afe", commit("6fb6f9afe")],
    ],
  },
  {
    text: "Four linkage methods, six sizes from 2 to 60 points and seventeen option sets. Coordinates, leaf order, labels and colours must all be equal.",
    backed: { asserted: "every field exactly equal" },
    bar: { title: "dendrogram’s tree layouts", cells: { a: 408 }, label: "408 / 408 layouts equal" },
    links: [
      ["diff_cluster_dendrogram.rs", test("diff_cluster_dendrogram.rs")],
      ["637985850", commit("637985850")],
    ],
  },
  {
    text: "Sparse matrices where dgebal isolates eigenvalues by permutation. Permutations and power-of-two scalings are exact, so the balanced matrix, scaling and permutation are compared for equality.",
    backed: { asserted: "exact equality" },
    bar: { title: "matrix_balance finds LAPACK’s permutation", cells: { a: 400 }, label: "400 / 400 matrices equal" },
    links: [["diff_linalg_matrix_balance_permutation.rs", test("diff_linalg_matrix_balance_permutation.rs")]],
  },
  {
    text: "fsci ports the C translation of ODEPACK that SciPy runs. On Robertson, van der Pol, HIRES, Arenstorf, the Oregonator and more, the test requires SciPy’s step and evaluation counts and its switches between Adams and BDF. On the pinned host every step row and every odeint row also came out bit-identical.",
    backed: { asserted: "step counts, evaluations, LU count and switch history equal", measured: "values bit-identical, logged" },
    bar: { title: "LSODA takes SciPy’s steps and switches", cells: { a: 18 }, marks: 15, label: "18 / 18 runs, same counts", side: "15 / 15 step runs bit-identical" },
    links: [
      ["diff_integrate_lsoda.rs", test("diff_integrate_lsoda.rs")],
      ["89d2b1600", commit("89d2b1600")],
    ],
  },
  {
    text: "trust-ncg, trust-krylov, dogleg and trust-exact took SciPy’s exact iteration, function, gradient and Hessian counts on all 30 cases. The test itself asserts the answers and an iteration count within 30%.",
    backed: { measured: "exact counts, logged" },
    bar: { title: "Trust-region iteration counts", cells: { m: 30 }, label: "30 / 30 exact counts" },
    links: [["diff_opt_trust_region_family.rs", test("diff_opt_trust_region_family.rs")]],
  },
  {
    text: "A transcription of PRIMA, which SciPy runs, that evaluates NumPy’s linear algebra in OpenBLAS’s order. 24 cases end with the same bits for x and f and the same number of evaluations as SciPy.",
    backed: { measured: "bit-identical cases, logged" },
    bar: { title: "COBYLA reproduces SciPy’s iterates", cells: { m: 24 }, label: "24 cases end on SciPy’s exact bits" },
    links: [
      ["diff_opt_cobyla_minimize.rs", test("diff_opt_cobyla_minimize.rs")],
      ["9ec3a5475", commit("9ec3a5475")],
    ],
  },
  {
    text: "SciPy’s collocation method, transcribed: on nine boundary-value problems it took SciPy’s iteration count and node count and produced the same mesh. One problem’s exact path, 7 iterations and 233 nodes, is asserted in the crate’s own tests.",
    backed: { asserted: "one exact path", measured: "same mesh on all nine" },
    bar: { title: "solve_bvp’s final mesh", cells: { a: 1, m: 8 }, label: "9 / 9 same mesh", side: "one path asserted exactly" },
    links: [
      ["diff_integrate_solve_bvp_collocation.rs", test("diff_integrate_solve_bvp_collocation.rs")],
      ["46c6065df", commit("46c6065df")],
    ],
  },
  {
    text: "Complex solve, LU, QR, Hessenberg, Schur, eig and SVD follow the LAPACK routines SciPy calls, so eigenvalues come back in SciPy’s order. The test holds factors to 10⁻¹² and spectra to 10⁻¹⁰; the largest error measured was 6.8 × 10⁻¹⁵.",
    backed: { measured: "largest relative error" },
    bar: { title: "Complex LAPACK factorizations", cells: { a: 198 }, label: "198 / 198 within 10⁻¹²", side: "measured: 6.8 × 10⁻¹⁵ at most" },
    links: [
      ["diff_linalg_complex_core.rs", test("diff_linalg_complex_core.rs")],
      ["7ec9bee19", commit("7ec9bee19")],
    ],
  },
  {
    text: "diff, tilbert, hilbert, cs_diff, shift and the rest of scipy.fftpack’s pseudo-differential operators. The test holds them to 10⁻¹³ relative to the signal; the largest error measured was 7.8 × 10⁻¹⁶.",
    backed: { measured: "largest relative error" },
    bar: { title: "fftpack’s pseudo-differential operators", cells: { a: 300 }, label: "300 / 300 within 10⁻¹³", side: "measured: 7.8 × 10⁻¹⁶ at most" },
    links: [
      ["diff_fft_fftpack_pseudo_diffs.rs", test("diff_fft_fftpack_pseudo_diffs.rs")],
      ["a2ada4878", commit("a2ada4878")],
    ],
  },
];

const exactFigure = () => {
  const bars = claims.map((c) => c.bar);
  const l = ledger(bars, 720);
  hold({ fig: "proof-exact", box: ".ex", drawing: ".ex-svg", height: (w) => ledger(bars, Math.max(260, w)).height });
  return figure({
    name: "proof-exact",
    todo: "One cell per case, coloured by how the test backs it",
    kind: "repo",
    note: "Measured results logged with SciPy 1.17.1; every claim links its test and commit.",
    body: `<div class="ex">
<ul class="legend ex-key" aria-label="Cell colours"><li class="k-ok">Asserted by the test</li><li class="k-meas">Measured and logged</li><li class="ex-under">Underline: also measured</li></ul>
<svg class="ex-svg" data-chart viewBox="0 0 720 ${l.height}" role="img" aria-label="${escape(bars.map((b) => `${b.title}: ${b.label}${b.side ? `; ${b.side}` : ""}`).join(". "))}.">${l.svg}</svg>
${deep(
  "What each test checks",
  `<p>Asserted: the test fails if the property stops holding. Measured: the test asserts a looser tolerance and logs the exact result.</p><dl class="ex-how">${claims
    .map(
      (c) =>
        `<div><dt>${escape(c.bar.title)} ${c.backed.asserted ? backing("asserted") : ""}${c.backed.measured ? backing("measured") : ""}</dt><dd><p>${copy(c.text)}</p><p class="ex-links">${c.links.map(([label, href]) => `<a class="num" href="${href}">${escape(label)}${icon("out")}</a>`).join("")}</p></dd></div>`,
    )
    .join("")}</dl>`,
)}
${embed("proof-exact", bars)}</div>`,
  });
};

/* ---------- ratchet ---------- */
/** The contracts by decade, and each decade's colour: viridis from teal (loosest) to yellow (tightest). */
const decades = (() => {
  const counts = new Map<number, number>();
  for (const v of tolValues) {
    const d = Math.floor(Math.log10(v) + 1e-12);
    counts.set(d, (counts.get(d) ?? 0) + 1);
  }
  const lo = Math.min(...counts.keys());
  const hi = Math.max(...counts.keys());
  const rows: [number, number][] = [];
  for (let d = lo; d <= hi; d++) rows.push([d, counts.get(d) ?? 0]);
  return { rows, colours: rows.map(([d]) => viridis(0.42 + (0.58 * (hi - d)) / (hi - lo))), lo, hi };
})();
const tallest = decades.rows.reduce((a, b) => (b[1] > a[1] ? b : a));
const median = [...tolValues].sort((a, b) => a - b)[Math.floor(tolValues.length / 2)]!;
/** The tolerances the worked example offers: whole decades, a few values people type, and the baseline itself. */
const choices = [...new Set([1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 2e-8, TOL, 1e-7, 2e-7, 1e-6, 1e-5, 1e-4])].sort((a, b) => a - b);
const baseIndex = choices.indexOf(TOL);

const ratchetFigure = () => {
  const mark = Math.floor(Math.log10(TOL) + 1e-12);
  const h = histogram(decades.rows, decades.colours, 700, mark, "SCALED_BESSEL_TOL");
  hold({
    fig: "proof-ratchet",
    box: ".rt-hist",
    drawing: ".rt-svg",
    height: (w) => histogram(decades.rows, decades.colours, Math.max(260, w), mark, "SCALED_BESSEL_TOL").height,
  });
  return figure({
    name: "proof-ratchet",
    todo: "Move one tolerance and read the lint",
    kind: "example",
    source: ["repo"],
    note: `The baseline at this build, median ${sci(median)}; the terminal prints [tolerance_lint](${blob("crates/fsci-conformance/src/bin/tolerance_lint.rs")})’s lines.`,
    body: `<div class="rt">
<div class="rt-hist"><p class="micro">${grouped(tolValues.length)} contracts by decade, tighter to the left</p><svg class="rt-svg" data-hist viewBox="0 0 700 ${h.height}" role="img" aria-label="Histogram of the ${grouped(tolValues.length)} tolerance contracts by decade, from 10 to the ${decades.lo} to 10 to the ${decades.hi}. The tallest bar, ${tallest[1]} contracts, is the decade from 10 to the ${tallest[0]}.">${h.svg}</svg></div>
<div class="rt-sim">
<pre class="code rt-const" tabindex="0"><code><span class="c">// diff_special_scaled_bessel.rs, baseline ${TOL.toExponential()}</span>
<span class="k">const</span> SCALED_BESSEL_TOL: f64 = <span class="n" data-tol>5.0e-8</span>;</code></pre>
${range("tol", "SCALED_BESSEL_TOL", 0, choices.length - 1, 1, baseIndex, TOL.toExponential())}
${seg(
  "cmd",
  "Command",
  [
    ["lint", "tolerance_lint"],
    ["write", "tolerance_lint --write-baseline"],
  ],
  "lint",
)}
<pre class="rt-term" data-term aria-live="polite"></pre>
</div>
<div class="rt-deep">${deep(
  "What the baseline holds",
  `<p>Every named tolerance in a diff file is a contract, pinned at its value in <code>fixtures/tolerance_baseline.json</code>. ${grouped(tolValues.filter((v) => v >= 1e-15 && v < 1e-6).length)} of the ${grouped(tolValues.length)} sit between 10⁻¹⁵ and 10⁻⁶; the few at 0.1 and above are ratios, iteration slack or statistical bounds, such as <code>NIT_REL_TOL = 0.3</code>.</p>`,
)}</div>
${embed("proof-ratchet", { base: TOL, choices, file: "diff_special_scaled_bessel.rs", name: "SCALED_BESSEL_TOL", decades: decades.rows, colours: decades.colours })}</div>`,
  });
};

/** The CI job that proves a missing SciPy fails the oracle lane, read from ci.yml at build time. */
function controlFigure() {
  const ci = readFileSync(join(repoRoot, ".github/workflows/ci.yml"), "utf8").split("\n");
  const a = ci.findIndex((l) => /if python -c "import scipy"/.test(l));
  const b = ci.findIndex((l, i) => i > a && /echo "control ok/.test(l));
  if (a < 0 || b < 0) throw Error("ci.yml no longer has the G3 control job's script; update src/chapters/proof.ts");
  const lines = ci.slice(a, b + 1).filter((l) => !/^\s*#/.test(l));
  const indent = Math.min(...lines.filter((l) => l.trim()).map((l) => l.match(/^ */)![0].length));
  const code = lines.map((l) => l.slice(indent)).join("\n");
  const canary = code.match(/--test (\w+)/)?.[1];
  if (!canary) throw Error("ci.yml's control job no longer names the test it runs; update src/chapters/proof.ts");
  const all: Lane[] = [
    {
      name: "Its G3 shard",
      sub: "SciPy 1.17.1, oracle required",
      steps: [
        [`run ${canary}`, ""],
        ["SciPy answers", ""],
        ["test passes", "pass"],
      ],
    },
    {
      name: "The control job",
      sub: "no SciPy, oracle still required",
      steps: [
        [`run ${canary}`, ""],
        ["oracle cannot start", ""],
        ["test fails", "fail"],
        ["job passes", "pass"],
      ],
    },
  ];
  const l = lanes(all, 1275);
  hold({ fig: "proof-control", box: ".ctl", drawing: ".ctl-svg", height: (w) => lanes(all, Math.max(260, w)).height });
  return figure({
    name: "proof-control",
    todo: "The same oracle test, with SciPy and without",
    kind: "repo",
    note: `Nightly job “G3 control: no SciPy must fail” in [ci.yml](${blob(".github/workflows/ci.yml", a + 1)}).`,
    body: `<div class="ctl">
<svg class="ctl-svg" data-lanes viewBox="0 0 1275 ${l.height}" role="img" aria-label="With SciPy installed, ${escape(canary)} runs, SciPy answers and the test passes. In the control job without SciPy, the oracle cannot start, the test fails, and so the job passes.">${l.svg}</svg>
${deep("The job’s script, from ci.yml", `<pre class="code"><code>${escape(code)}</code></pre>`)}${embed("proof-control", all)}</div>`,
  });
}

export const renderProof = () =>
  chapterOpen(proof) +
  section({
    id: "diff",
    eyebrow: "One test, start to finish",
    title: `${spell(caseIds.length, true)} cases, *two libraries, one verdict*.`,
    kicker: "One Rust file sends the same cases to both libraries and holds each pair to a named tolerance. This one checks scaled Bessel functions.",
    more: ["Read the whole test", blob(TEST)],
    body: diffFigure(),
  }) +
  section({
    id: "gauntlet",
    eyebrow: "Live, in this tab",
    title: "Sixteen functions, *4,800 values*.",
    kicker: "Fourteen special functions and two distributions, run here on SciPy 1.17.1’s recorded inputs. Most values come back with SciPy’s exact bits.",
    body: gauntletFigure(),
  }) +
  section({
    id: "exact",
    eyebrow: "Bit for bit",
    title: "To the last bit, *to the last step*.",
    kicker: "Seven ports reproduce SciPy to the last bit or the last evaluation, case by case. Two more land within 10⁻¹⁴ of its answers.",
    layout: "split",
    body: exactFigure(),
  }) +
  section({
    id: "ratchet",
    eyebrow: "The tolerance ratchet",
    title: "Tolerances can only *tighten*.",
    kicker: `${grouped(facts.toleranceContracts)} tolerances in ${grouped(facts.toleranceFiles)} diff files are pinned in a baseline. Loosen one and gate G9 fails the build.`,
    more: ["tolerance_lint.rs", blob("crates/fsci-conformance/src/bin/tolerance_lint.rs")],
    body: ratchetFigure() + controlFigure(),
  }) +
  chapterClose;
