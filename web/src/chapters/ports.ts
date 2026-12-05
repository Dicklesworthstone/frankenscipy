import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { repoRoot } from "../data";
import { blob, escape, repo } from "../layout";
import { chapterClose, chapterOpen, copy, deep, embed, figure, hold, icon, later, laterItems, range, section, seg, type Chapter } from "../parts";
import { drawLineage, LANG_COLOUR, type LinPort } from "../figures/_ports-lineage";
import { lsodaPlot, quadPlot, type Verdict } from "../figures/_ports-common";
import { fromRecord, fromReply, lsodaReads, lsodaVerdicts } from "../figures/ports-lsoda";
import { liveOf, optimizeReads, optimizeVerdicts } from "../figures/ports-optimize";
import { quadReads, quadVerdicts, toRun } from "../figures/ports-quad";
import { exact } from "../figures/lib";

/* ---------- Facts read when the page is built ---------- */
const dataDir = resolve(import.meta.dir, "../../static/data");
const recording = (name: string) => JSON.parse(readFileSync(join(dataDir, `${name}.json`), "utf8"));
const native = recording("ports-native");
const scipyLsoda = recording("ports-lsoda");
const scipyMin = recording("ports-minimize");
const scipyQuad = recording("ports-quad");
const steps: number[] = native.lsoda.hu.map(Number).filter((h: number) => h > 0);
const tswList: number[] = native.lsoda.tsw.map(Number);
const switchAt = tswList.find((t) => t > 0) ?? NaN;
const outputs = scipyLsoda.t.length - 1;

/** Equal as stored: JSON numbers parse to the same doubles, so this compares bits (and -0 against 0). */
const same = (a: unknown, b: unknown): boolean =>
  Array.isArray(a) && Array.isArray(b) ? a.length === b.length && a.every((v, i) => same(v, b[i])) : Object.is(a, b);

/* LSODA: the outputs where it used SciPy's method, and how far the step counts equal SciPy's. */
const methodSame = (scipyLsoda.mused as number[]).filter((m, i) => m === native.lsoda.mused[i]).length;
const firstSplit = (scipyLsoda.nst as number[]).findIndex((n, i) => n !== native.lsoda.nst[i]);

/*
 * What the live figures write once the engine answers, written here unseen so their read-outs and
 * chips keep that room (parts.ts `later`). The native run stands in for this tab's: the figures show
 * the two carry the same bits. An engine call's time varies; a time of one digit stands in for it.
 */
const SOME_MS = 1;
const LSODA_AT = 60;
const lsodaNative = fromReply(native.lsoda);
const lsodaScipy = fromRecord(scipyLsoda);
const lsodaRead = lsodaReads(lsodaNative, lsodaScipy, scipyLsoda.t, LSODA_AT);
const lsodaChips = lsodaVerdicts(lsodaNative, lsodaScipy, lsodaNative, outputs, native.lsoda.rhs_calls, SOME_MS);
const OPT_METHOD = "nelder-mead";
const OPT_START = [-1.2, 1];
const optLive = liveOf(native.minimize[OPT_METHOD]);
const optRead = optimizeReads(optLive, scipyMin.runs[OPT_METHOD], OPT_START);
const optChips = optimizeVerdicts(optLive, scipyMin.runs[OPT_METHOD], native.minimize[OPT_METHOD].path, SOME_MS);
const QUAD_FIRST = "inv_sqrt";
const quadNative = toRun(native.quad[QUAD_FIRST]);
const quadScipy = toRun(scipyQuad.cases[QUAD_FIRST]);
const quadRead = quadReads(quadNative, quadScipy);
const quadChips = quadVerdicts(quadNative, quadScipy, quadNative, SOME_MS);
/** A read-out cell: its label, and the value the figure writes, unseen until then. */
const readCell = (key: string, label: string, value: string) => `<div><dt>${label}</dt><dd data-r="${key}">${later("–", value)}</dd></div>`;
const chips = (running: string, v: Verdict[]) => laterItems(["wait", running], v.map((c) => [c.tone, c.html]));

/* Minimizers: methods whose whole path (every iterate after the start) carries SciPy's bits. */
const METHOD_NAMES: Record<string, string> = {
  "nelder-mead": "Nelder–Mead",
  powell: "Powell",
  cg: "CG",
  bfgs: "BFGS",
  "l-bfgs-b": "L-BFGS-B",
  tnc: "TNC",
  slsqp: "SLSQP",
  cobyla: "COBYLA",
};
const exactPaths = Object.entries(scipyMin.runs as Record<string, { path: number[][]; nfev: number }>).filter(([m, r]) =>
  same(r.path, native.minimize[m]?.path),
);
const exactIterates = exactPaths.reduce((n, [, r]) => n + r.path.length - 1, 0);

/* QUADPACK: integrands whose panels, panel order, evaluation and panel counts are SciPy's exactly. */
const quadCases = Object.entries(scipyQuad.cases as Record<string, Record<string, unknown>>);
const quadExact = quadCases.filter(([k, c]) =>
  (["alist", "blist", "iord", "neval", "last"] as const).every((f) => same(c[f], native.quad[k][f])),
).length;

/** Superscript powers of ten: 1.2e-5 as "10⁻⁵". */
const power = (v: number) => {
  const e = Math.round(Math.log10(v));
  return `10${String(e).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(d)]!)}`;
};

/** The 1-based line of the first match in a repository file, so links survive edits elsewhere. */
function lineOf(path: string, re: RegExp) {
  const i = readFileSync(join(repoRoot, path), "utf8")
    .split("\n")
    .findIndex((l) => re.test(l));
  if (i < 0) throw Error(`${path} no longer has a line matching ${re}; update src/chapters/ports.ts`);
  return i + 1;
}
const test = (file: string) => `crates/fsci-conformance/tests/${file}`;
const commit = (sha: string) => `${repo}/commit/${sha}`;

/* ---------- The ports, for the map and the opener ---------- */
type Kind = "port" | "same" | "own";
const KIND: Record<Kind, string> = { port: "Ported routine by routine", same: "Same algorithm", own: "Own algorithm, same contract" };
/** What SciPy 1.17.1's own extension modules are written in, read from the wheel: no module links a Fortran runtime. */
type Lang = "C" | "C++" | "Python" | "LAPACK";
const LANG_NOTE: Record<Lang, string> = {
  C: "SciPy 1.17.1 runs this as compiled C",
  "C++": "SciPy 1.17.1 runs this as compiled C++",
  Python: "SciPy 1.17.1 runs this as Python over NumPy",
  LAPACK: "SciPy 1.17.1 calls these LAPACK routines through its f2py wrappers",
};
interface Port {
  name: string;
  does: string;
  kind: Kind;
  lang: Lang;
  /** What SciPy runs, in a sentence. */
  origin: string;
  /** The Rust file, with a line to open at. */
  file: string;
  line?: number;
  test: string;
  asserted?: string;
  measured?: string;
}

const PORTS: Port[] = [
  {
    name: "LSODA",
    does: "Adams and BDF in one ODE solver, switching when the problem turns stiff",
    kind: "port",
    lang: "C",
    origin: "SciPy’s `lsoda.c`, a C translation of ODEPACK’s DLSODA (Hindmarsh, with Petzold’s method switching).",
    file: "crates/fsci-integrate/src/lsoda.rs",
    test: "diff_integrate_lsoda.rs",
    asserted: "Step counts, evaluation counts and switch history equal to SciPy’s.",
    measured: `Every row bit-identical on the pinned x86-64 host ([89d2b1600](${commit("89d2b1600")})).`,
  },
  {
    name: "QUADPACK",
    does: "Adaptive quadrature: QAGS, QAGI, QAGP and the weighted QAW routines",
    kind: "port",
    lang: "C",
    origin: "QUADPACK (Piessens, de Doncker-Kapenga, Überhuber and Kahaner, 1983), as `scipy.integrate.quad` builds it.",
    file: "crates/fsci-integrate/src/quadpack.rs",
    test: "diff_integrate_quad_quadpack.rs",
    asserted: "SciPy’s `ier`, and the value to QUADPACK’s own accuracy request.",
    measured: `53 cases matched value, error, evaluation count and panel count exactly when the port landed ([46c6065df](${commit("46c6065df")})).`,
  },
  {
    name: "COBYLA",
    does: "Derivative-free minimization with constraints, by linear approximation",
    kind: "port",
    lang: "Python",
    origin: "Powell’s COBYLA as SciPy runs it: `scipy._lib.pyprima`, the Python translation of Zaikun Zhang’s PRIMA.",
    file: "crates/fsci-opt/src/cobyla.rs",
    test: "diff_opt_cobyla_minimize.rs",
    asserted: "SciPy’s status, success flag and message.",
    measured: `24 of 25 cases bit-identical in x and f, in OpenBLAS’s SkylakeX evaluation order ([9ec3a5475](${commit("9ec3a5475")})).`,
  },
  {
    name: "SLSQP",
    does: "Sequential least squares with equality and inequality constraints",
    kind: "port",
    lang: "C",
    origin: "Kraft’s SLSQP (1988), from SciPy’s C translation in `__slsqp.c` and `__nnls.c`.",
    file: "crates/fsci-opt/src/slsqp.rs",
    test: "diff_opt_slsqp_constrained.rs",
    asserted: "SciPy’s exit message; x within 10⁻⁶ on Hock–Schittkowski problems 6, 7, 21, 35, 71 and 76.",
    measured: `The same final iteration count as SciPy on 15 of 16 cases ([569367b2c](${commit("569367b2c")})).`,
  },
  {
    name: "trust-constr",
    does: "Byrd–Omojokun SQP for equalities, a trust-region interior point for the rest",
    kind: "port",
    lang: "Python",
    origin: "SciPy’s `_trustregion_constr` package, with its projections and memoized function wrappers.",
    file: "crates/fsci-opt/src/trust_constr.rs",
    test: "diff_opt_trust_constr_constrained.rs",
    asserted: "Status and message; x to 10⁻⁵, f to 10⁻⁷, Lagrange multipliers to 10⁻⁴.",
  },
  {
    name: "Trust-region Newton",
    does: "trust-ncg, dogleg, trust-exact and trust-krylov: four subproblem solvers, one driver",
    kind: "port",
    lang: "Python",
    origin: "SciPy’s `_minimize_trust_region` with CG–Steihaug, dogleg, Moré–Sorensen and GLTR subproblems.",
    file: "crates/fsci-opt/src/trust_region.rs",
    test: "diff_opt_trust_region_family.rs",
    asserted: "SciPy’s status; x and f to tolerance; iteration count within 30%.",
    measured: "All 30 cases matched SciPy’s exact iteration, function, gradient and Hessian counts.",
  },
  {
    name: "Radau IIA and BDF",
    does: "The implicit `solve_ivp` methods for stiff problems",
    kind: "port",
    lang: "Python",
    origin: "SciPy’s `_ivp/radau.py` and `_ivp/bdf.py`, step for step.",
    file: "crates/fsci-integrate/src/radau.rs",
    test: "diff_integrate_solve_ivp_stiff.rs",
    asserted: "y within one unit of SciPy’s error scale; evaluation and step counts within 1%.",
    measured: "15 of 16 finite-difference rows reproduce SciPy’s counts exactly.",
  },
  {
    name: "DOP853",
    does: "The explicit eighth-order Runge–Kutta method, with dense output",
    kind: "port",
    lang: "Python",
    origin: "SciPy’s `_ivp/rk.py`, with Hairer’s coefficients and its blended E5/E3 error norm.",
    file: "crates/fsci-integrate/src/rk.rs",
    test: "diff_integrate_dop853.rs",
    asserted: "y within one unit of SciPy’s error scale wherever SciPy’s own answer is reproducible at that scale.",
  },
  {
    name: "solve_bvp",
    does: "Boundary-value problems by collocation with mesh refinement",
    kind: "port",
    lang: "Python",
    origin: "Kierzenka and Shampine’s algorithm, transcribed from SciPy’s `_bvp.py`.",
    file: "crates/fsci-integrate/src/collocation.rs",
    test: "diff_integrate_solve_bvp_collocation.rs",
    asserted: "SciPy’s status; one boundary-layer problem pinned at SciPy’s 7 iterations and 233 nodes.",
    measured: `The same iterations, node count and mesh on 9 problems ([46c6065df](${commit("46c6065df")})).`,
  },
  {
    name: "Complex LAPACK",
    does: "LU, QR, Hessenberg, Schur and eigenvectors of complex matrices",
    kind: "port",
    lang: "LAPACK",
    origin: "The LAPACK routines SciPy calls: zgetf2, zgeqr2 and zung2r, zgebal, zgehd2 and zunghr, zlahqr, ztrevc3.",
    file: "crates/fsci-linalg/src/complex.rs",
    test: "diff_linalg_complex_core.rs",
    asserted: "Factors entry by entry to 10⁻¹², with SciPy’s pivots, signs and eigenvalue order.",
    measured: `198 cases within 6.8 × 10⁻¹⁵ ([7ec9bee19](${commit("7ec9bee19")})).`,
  },
  {
    name: "Jonker–Volgenant",
    does: "`linear_sum_assignment`: the cheapest one-to-one assignment",
    kind: "same",
    lang: "C++",
    origin: "The shortest augmenting path method SciPy uses, including rectangular cost matrices.",
    file: "crates/fsci-opt/src/lib.rs",
    line: lineOf("crates/fsci-opt/src/lib.rs", /^pub fn linear_sum_assignment\(/),
    test: "diff_opt_linear_sum_assignment.rs",
    asserted: "The optimal total cost, to 10⁻¹², on square and rectangular cost matrices.",
  },
  {
    name: "eigsh and eigs",
    does: "A few eigenvalues of a large sparse matrix",
    kind: "own",
    lang: "C",
    origin: "SciPy calls ARPACK’s implicitly restarted Lanczos and Arnoldi; FrankenSciPy restarts with thick-restart Lanczos and Krylov–Schur.",
    file: "crates/fsci-sparse/src/linalg.rs",
    line: lineOf("crates/fsci-sparse/src/linalg.rs", /^pub fn eigsh\(/),
    test: "diff_sparse_eigs_eigsh_arpack_parity.rs",
    asserted: "Eigenvalues, residuals and convergence status against ARPACK’s, for every `which`, shift-invert and a mass matrix.",
  },
  {
    name: "linprog",
    does: "Linear programs with HiGHS’s result shape: slacks, residuals and marginals",
    kind: "own",
    lang: "C++",
    origin: "SciPy calls HiGHS; FrankenSciPy has its own bounded revised simplex and a Mehrotra interior point with crossover.",
    file: "crates/fsci-opt/src/linprog.rs",
    test: "diff_opt_linprog_highs.rs",
    asserted: "Status and message for each of SciPy’s three HiGHS methods.",
    measured: "All 102 compared outcomes passed when it landed.",
  },
];
const ported = PORTS.filter((p) => p.kind === "port").length;
/** What SciPy runs, in a word or a file name, for the left side of the lineage graph. */
const SHORT: Record<string, string> = {
  LSODA: "lsoda.c",
  QUADPACK: "QUADPACK",
  COBYLA: "pyprima",
  SLSQP: "__slsqp.c",
  "trust-constr": "_trustregion_constr",
  "Trust-region Newton": "_trustregion*.py",
  "Radau IIA and BDF": "_ivp/radau.py, bdf.py",
  DOP853: "_ivp/rk.py",
  solve_bvp: "_bvp.py",
  "Complex LAPACK": "zgetf2 … ztrevc3",
  "Jonker–Volgenant": "rectangular_lsap",
  "eigsh and eigs": "ARPACK",
  linprog: "HiGHS",
};

export const ports: Chapter = {
  id: "ports",
  number: "04",
  label: "The algorithms",
  short: "Algorithms",
  colour: "#63d97e",
  title: "SciPy’s own algorithms, *ported routine by routine*.",
  thesis:
    "Where SciPy runs a classic code, FrankenSciPy ports that code: LSODA, QUADPACK, COBYLA, SLSQP, complex LAPACK and more. The tests compare step counts, evaluation counts and iterates with SciPy’s as well as the answers.",
  facts: [
    [`${methodSame} of ${outputs}`, "LSODA outputs where it picks SciPy’s method, Adams or BDF", "lsoda"],
    [`${exactIterates} of ${exactIterates}`, `${exactPaths.map(([m]) => METHOD_NAMES[m]).join(" and ")} iterates with SciPy’s exact bits`, "optimize"],
    [`${quadExact} of ${quadCases.length}`, "integrals split into SciPy’s exact panels, in SciPy’s order", "quad"],
    [String(ported), "classic SciPy codes ported routine by routine, each with its own test", "lineage"],
  ],
  sections: [
    ["lsoda", "Stiff, then not"],
    ["optimize", "Follow a minimizer"],
    ["quad", "Adaptive quadrature"],
    ["lineage", "Where each port comes from"],
  ],
  blurb:
    "FrankenSciPy ports the codes SciPy runs, LSODA, QUADPACK, COBYLA, SLSQP and LAPACK’s complex routines, and compares their step counts, evaluation counts and iterates with SciPy’s.",
  card: {
    headline: "SciPy’s algorithms, *step for step*.",
  },
};

/* ---------- lsoda ---------- */
const lsoda = () =>
  section({
    id: "lsoda",
    eyebrow: "ODEPACK’s LSODA",
    title: "One solver that *notices the stiffness*.",
    kicker: `Robertson’s kinetics, the standard stiff test. LSODA starts on Adams steps of ${power(steps[0]!)} s, detects stiffness at ${switchAt.toPrecision(2)} s, switches to BDF and stretches its steps to ${power(Math.max(...steps))} s.`,
    more: ["lsoda.rs in fsci-integrate", blob("crates/fsci-integrate/src/lsoda.rs")],
    layout: "split",
    body:
      figure({
        name: "ports-lsoda",
        todo: `Drag along the run to read any of its ${outputs} outputs`,
        kind: "live",
        source: ["integrate", "scipy", "native"],
        body: `<div class="ls">
<ul class="legend ls-legend" aria-hidden="true"><li class="k-a">A</li><li class="k-b">B × 10⁴</li><li class="k-c">C</li><li class="k-adams">Adams</li><li class="k-bdf">BDF</li><li class="k-ring">SciPy’s steps</li></ul>
<div class="ls-plot" data-plot tabindex="0" aria-label="Robertson’s species, LSODA’s method and its step size against log time. Use the slider or the arrow keys to move along the run."><svg data-svg aria-hidden="true"></svg><p class="ls-tip num" data-tip hidden></p></div>
<div class="ls-strip">${range("at", "Output", 1, outputs, 1, LSODA_AT, String(LSODA_AT))}
<dl class="ls-read" data-read>${readCell("t", "t", lsodaRead.t)}${readCell("method", "Method, order", lsodaRead.method)}${readCell("hu", "Step", lsodaRead.hu)}${readCell("nst", "Steps", lsodaRead.nst)}${readCell("nfe", "RHS calls", lsodaRead.nfe)}${readCell("nje", "Jacobians", lsodaRead.nje)}</dl></div>
<ul class="ls-verdicts" data-verdicts aria-live="polite">${chips("Running fsci-integrate…", lsodaChips)}</ul>
</div>`,
      }) +
      deep(
        "The run, and what the test asserts",
        `<p>Both sides run <code>odeint(robertson, [1, 0, 0], t, full_output=True)</code> at odeint’s defaults, with ${outputs} times spaced evenly in log t. SciPy’s side was recorded with SciPy 1.17.1’s arm64 macOS wheel.</p><p>The repository’s test, <a class="txt" href="${blob(test("diff_integrate_lsoda.rs"))}"><code>diff_integrate_lsoda.rs</code></a>, fails unless step counts, evaluation counts and switch history equal SciPy’s, and on its pinned x86-64 Linux host every row was also measured bit-identical (<a class="txt" href="${commit("89d2b1600")}">89d2b1600</a>).</p><p>Against the arm64 macOS wheel recorded here, LSODA picks SciPy’s method at ${methodSame === outputs ? `all ${outputs}` : `${methodSame} of ${outputs}`} outputs${firstSplit < 0 ? ", with SciPy’s step counts at every one" : `, and its step counts equal SciPy’s through the first ${firstSplit} outputs`}. The read-outs put SciPy’s numbers beside this tab’s at each output.</p>`,
      ),
  });

/* ---------- optimize ---------- */
const METHODS: [string, string][] = Object.entries(METHOD_NAMES);
const optimize = () =>
  section({
    id: "optimize",
    eyebrow: "Minimizers",
    title: "Follow a minimizer *iterate by iterate*.",
    kicker: "Rosenbrock’s curved valley is the standard minimizer test. Pick a method; FrankenSciPy runs it here, over SciPy’s recorded path.",
    more: ["minimize.rs in fsci-opt", blob("crates/fsci-opt/src/minimize.rs", lineOf("crates/fsci-opt/src/minimize.rs", /^pub fn minimize<F>/))],
    layout: "split",
    body:
      figure({
        name: "ports-optimize",
        todo: "Pick a method; click the map to start elsewhere",
        kind: "live",
        source: ["opt", "scipy", "native"],
        body: `<div class="po">
<div class="po-map" data-map tabindex="0" role="application" aria-label="Contour map of Rosenbrock’s function from x = −2 to 2 and y = −1 to 3. Click to start the minimizer at that point; arrow keys move the start."><canvas data-canvas aria-hidden="true"></canvas><svg data-svg aria-hidden="true"></svg></div>
<div class="po-side">
<p class="micro">Method</p>${seg("method", "Minimization method", METHODS, "nelder-mead")}
<div class="po-key"><span class="k-path">fsci-opt, this tab</span><span class="k-scipy">SciPy 1.17.1</span><span class="k-eval">evaluations</span></div>
<dl class="po-read" data-read><div><dt>Start</dt><dd data-r="x0">${optRead.x0}</dd></div>${readCell("nit", "Iterations", optRead.nit)}${readCell("nfev", "Evaluations", optRead.nfev)}${readCell("x", "Ends at", optRead.x)}${readCell("fun", "f there", optRead.fun)}</dl>
<p class="po-msg" data-msg>${later("", optRead.msg)}</p>
<ul class="ls-verdicts" data-verdicts aria-live="polite">${chips("Running fsci-opt…", optChips)}</ul>
<button type="button" class="btn sm" data-reset hidden>${icon("redo")}Back to (−1.2, 1)</button>
</div></div>`,
      }) +
      deep(
        "The function both sides minimize",
        "<p>Both sides minimize <code>100·(t·t) + u·u</code>, with t = y − x² and u = 1 − x, using finite-difference gradients at SciPy’s default steps. Written out the same way on both sides, every evaluation rounds identically, so the paths can be compared bit for bit. SciPy’s paths come from <code>minimize(..., callback=...)</code>, recorded from (−1.2, 1) with SciPy 1.17.1. The map’s contours are drawn by this page.</p>",
      ),
  });

/* ---------- quad ---------- */
/** Each integrand, and its exact integral over [0, 1], worked by hand, for the reader. */
const INTEGRANDS: [id: string, label: string, formula: string, exact: number][] = [
  ["inv_sqrt", "1/√x", "1/√x", 2],
  ["peak", "A sharp peak", "1/((x − 0.3)² + 10⁻⁴)", 100 * (Math.atan(70) + Math.atan(30))],
  ["kink", "A kink", "√|x − 1/3|", (2 / 3) * ((1 / 3) ** 1.5 + (2 / 3) ** 1.5)],
];
/** The line above the plot, as the figure writes it for an integrand; the first is in the page from the start. */
const formulaLine = ([, , formula, value]: (typeof INTEGRANDS)[number]) => `f(x) = <b>${escape(formula)}</b> on [0, 1] · exact <b>${exact(value)}</b>`;
const quad = () =>
  section({
    id: "quad",
    eyebrow: "QUADPACK",
    title: "Split the panel *with the largest error*.",
    kicker: "QAGS integrates each panel with a 21-point Gauss–Kronrod rule, bisects the one with the largest error and extrapolates the sums.",
    more: ["quadpack.rs in fsci-integrate", blob("crates/fsci-integrate/src/quadpack.rs")],
    layout: "split",
    body:
      figure({
        name: "ports-quad",
        todo: "Pick an integrand; point at a panel or its bar",
        kind: "live",
        source: ["integrate", "scipy", "native"],
        body: `<div class="pq">
<div class="pq-top">${seg(
          "integrand",
          "Integrand",
          INTEGRANDS.map(([id, label]) => [id, label]),
          "inv_sqrt",
        )}<p class="pq-formula" data-formula>${formulaLine(INTEGRANDS[0]!)}</p></div>
<div class="pq-plot" data-plot><svg data-svg role="img" aria-label="The integrand over 0 to 1 with QUADPACK’s panels shaded by their error estimates, and below it the panels ranked by error"></svg><p class="ls-tip num" data-tip hidden></p></div>
<dl class="ls-read pq-read" data-read>${readCell("value", "Integral", quadRead.value)}${readCell("abserr", "Error estimate", quadRead.abserr)}${readCell("neval", "Evaluations", quadRead.neval)}${readCell("last", "Panels", quadRead.last)}</dl>
<ul class="ls-verdicts" data-verdicts aria-live="polite">${chips("Running fsci-integrate…", quadChips)}</ul>
<details class="deep pq-deep"><summary>Every panel, exactly</summary><div class="pq-table-wrap"><table class="data pq-table"><caption class="sr">QUADPACK’s panels, largest error first</caption><thead><tr><th scope="col">Rank</th><th scope="col">Panel</th><th scope="col">Integral over it</th><th scope="col">Error estimate</th><th scope="col">vs SciPy</th></tr></thead><tbody data-rows></tbody></table></div></details>
</div>${embed(
          "ports-integrands",
          INTEGRANDS.map(([id, label, formula, value]) => ({ id, label, formula, exact: value })),
        )}`,
      }) +
      deep(
        "Why the bits match, and why the total error is so small",
        "<p>The integrands use only arithmetic and square roots, which IEEE 754 rounds exactly, so Rust and Python evaluate the same bits at the same points. SciPy’s side is <code>quad(f, 0, 1, full_output=1)</code> at its defaults, recorded with SciPy 1.17.1.</p><p>QAGS extrapolates the sequence of panel sums with Wynn’s epsilon algorithm, and the extrapolated value is more accurate than any of its panels. That is why 1/√x, infinite at 0, converges after six panels, and why the reported error can be far smaller than the panels’ sum.</p>",
      ),
  });

/* ---------- lineage: the port map, drawn ---------- */
const linPorts: LinPort[] = PORTS.map((p) => ({
  name: p.name,
  short: SHORT[p.name] ?? p.name,
  lang: p.lang,
  kind: p.kind,
  crate: p.file.split("/")[1]!,
  file: p.file.split("/").pop()!,
  asserted: Boolean(p.asserted),
  measured: Boolean(p.measured),
}));

/** One port's evidence: what SciPy runs, the Rust, the test, and what is asserted or measured. */
const evidence = (p: Port) =>
  `<dl><div><dt>SciPy runs</dt><dd>${copy(p.origin)} <span class="pl-lang" style="--l:${LANG_COLOUR[p.lang]}" title="${escape(LANG_NOTE[p.lang])}">${p.lang}</span></dd></div><div><dt>Rust</dt><dd><a class="txt" href="${blob(p.file, p.line)}"><code>${escape(p.file.replace("crates/", ""))}</code></a></dd></div><div><dt>Test</dt><dd><a class="txt" href="${blob(test(p.test))}"><code>${escape(p.test)}</code></a></dd></div>${p.asserted ? `<div><dt><i class="pl-ka" aria-hidden="true"></i>Asserted</dt><dd>${copy(p.asserted)}</dd></div>` : ""}${p.measured ? `<div><dt><i class="pl-km" aria-hidden="true"></i>Measured</dt><dd>${copy(p.measured)}</dd></div>` : ""}</dl>`;
const card = (p: Port) => `<p class="pl-title"><b>${escape(p.name)}</b><span class="pl-kind ${p.kind}">${KIND[p.kind]}</span></p><p class="pl-does">${copy(p.does)}</p>${evidence(p)}`;

const lineage = () => {
  const drawn = drawLineage(linPorts, 900, 0);
  const count = (k: Kind) => PORTS.filter((p) => p.kind === k).length;
  return section({
    id: "lineage",
    eyebrow: "Provenance",
    title: "Where each *port comes from*.",
    kicker: "SciPy’s core is decades-tuned code whose edge cases users rely on. FrankenSciPy ports that code routine by routine, and where it brings an algorithm of its own, it keeps SciPy’s contract.",
    more: ["The full recipes table in the README", `${repo}#numerical-recipes-whats-inside-each-kernel`],
    body: figure({
      name: "ports-lineage",
      todo: "Point at a port to read its evidence",
      kind: "repo",
      source: ["repo"],
      note: "Asserted: the test fails without it. Measured: logged when the work landed. Languages are what SciPy 1.17.1’s wheel builds each module from; none links a Fortran runtime.",
      body: `<div class="pl">
<div class="pl-graph" data-graph tabindex="0" role="group" aria-label="${PORTS.length} SciPy algorithms, grouped by the language SciPy runs them in, each joined to the FrankenSciPy file that replaces it. Arrow keys move between ports; the card beside the graph describes the lit one."><svg viewBox="0 0 ${drawn.width} ${drawn.height}" aria-hidden="true">${drawn.svg}</svg></div>
<div class="pl-card" data-card aria-live="polite">${card(PORTS[0]!)}</div>
</div>
<ul class="legend pl-legend"><li class="k-port" title="Ported routine by routine">ported · ${count("port")}</li><li class="k-same" title="The same algorithm as SciPy’s, written anew">same algorithm · ${count("same")}</li><li class="k-own" title="Its own algorithm, with SciPy’s contract">own algorithm · ${count("own")}</li><li class="k-a" title="The test fails without it">asserted · ${PORTS.filter((p) => p.asserted).length}</li><li class="k-m" title="Measured and logged when the work landed">measured · ${PORTS.filter((p) => p.measured).length}</li></ul>
${embed("ports-lineage", { ports: linPorts, cards: PORTS.map(card) })}`,
    }) +
      deep(
        "Every port, its test and its evidence",
        `<ol class="pl-all">${PORTS.map((p) => `<li><p class="pl-title"><b>${escape(p.name)}</b><span class="pl-kind ${p.kind}">${KIND[p.kind]}</span></p>${evidence(p)}</li>`).join("")}</ol>`,
      ),
  });
};

export const renderPorts = () => {
  // The plots keep the height they are drawn at; the lineage graph's height depends only on its rows.
  hold({ fig: "ports-lsoda", box: ".ls-plot", drawing: "svg", height: (w) => lsodaPlot(Math.max(300, w)) });
  hold({ fig: "ports-quad", box: ".pq-plot", drawing: "svg", height: (w) => quadPlot(Math.max(300, w)).h });
  hold({ fig: "ports-lineage", box: ".pl-graph", drawing: "svg", height: () => drawLineage(linPorts, 900, 0).height });
  return chapterOpen(ports) + lsoda() + optimize() + quad() + lineage() + chapterClose;
};
