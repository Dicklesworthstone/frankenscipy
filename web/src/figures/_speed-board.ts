/**
 * The performance scoreboard's rows, read against the repository when the site is built.
 *
 * Each row quotes a same-run measurement from the project's own ledgers: FrankenSciPy and SciPy
 * 1.17.1 timed in one invocation on one machine. `needle` is text that appears exactly once in the
 * cited document (or in the cited commit's message); the build finds its line and links to it, and
 * stops if the text has moved or gone, so a link can never point at the wrong measurement.
 *
 * Left out on purpose: rows from fsci-stats, signal, cluster, interpolate, io and fft that
 * docs/perf_ledger_cc.md marks UNVERIFIED-AT-HEAD and that were not re-measured afterwards, and
 * root_many (5.2x), whose SciPy A/A null failed its own gate.
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { repoRoot } from "../data";
import { blob, repo } from "../layout";

const LEDGER = "docs/perf_ledger_cc.md";
const NEGATIVE = "docs/NEGATIVE_EVIDENCE.md";

export type Group = "batched" | "structure" | "sparse" | "iterative" | "dense";
export const GROUPS: Record<Group, string> = {
  batched: "Batched API",
  structure: "Structure",
  sparse: "Sparse direct",
  iterative: "Iterative",
  dense: "Dense",
};

interface Spec {
  id: string;
  group: Group;
  /** What was timed, in a few words. */
  label: string;
  /** The row's name inside the chart, short enough for a phone. */
  short: string;
  /** The workload's size. */
  size: string;
  /** SciPy time ÷ FrankenSciPy time: above 1 means FrankenSciPy finished first. */
  ratio: number;
  /** Bootstrap-median 95% interval, where the ledger gives one. */
  ci?: [number, number];
  date: string;
  /** What each side ran and under what conditions. */
  setup: string;
  /** The honest reading of the row. */
  reading: string;
  src: { doc: string; needle: string } | { commit: string; needle: string };
}

export interface Row extends Spec {
  href: string;
  where: string;
}

const specs: Spec[] = [
  {
    id: "curve-fit-many",
    group: "batched",
    label: "curve_fit_many",
    short: "curve_fit_many",
    size: "2,000 exponential-decay fits",
    ratio: 145.1035,
    ci: [135.727, 150.8282],
    date: "2026-09-10",
    setup:
      "One call fits all 2,000 traces. SciPy ran five public routes to the same answers and the fastest, a joint sparse least-squares solve over the whole study, is the one compared: 633.3 ms against 4.38 ms. 32 pinned cores.",
    reading: "A batched API SciPy does not have. Each row of the batch is bit-identical to a single `curve_fit` call.",
    src: { doc: LEDGER, needle: "SciPy / FrankenSciPy = 145.1035x" },
  },
  {
    id: "minimize-many",
    group: "batched",
    label: "minimize_many",
    short: "minimize_many",
    size: "BFGS from 128 starts",
    ratio: 101.5899,
    ci: [98.7033, 103.2111],
    date: "2026-09-10",
    setup:
      "Against SciPy's BFGS with the exact analytic gradient, the fastest of four public routes: 748.8 ms against 7.35 ms. 32 pinned cores.",
    reading: "Multistart is common in global optimization; SciPy runs the starts one at a time.",
    src: { doc: LEDGER, needle: "SciPy / FrankenSciPy = 101.5899x" },
  },
  {
    id: "spsolve-periodic",
    group: "sparse",
    label: "spsolve",
    short: "spsolve, periodic",
    size: "periodic 9×11×13 grid, 32 solves",
    ratio: 84.155362,
    ci: [83.491034, 84.62894],
    date: "2026-08-19",
    setup: "Against `scipy.sparse.linalg.spsolve`, one thread each: 6.08 ms against 510.1 ms.",
    reading: "The same public call was 124.7× slower before its periodic structure was recognized.",
    src: { doc: NEGATIVE, needle: "Competitive ratio: live SciPy / candidate = 84.155362x" },
  },
  {
    id: "bdf-diagonal",
    group: "structure",
    label: "solve_ivp, BDF",
    short: "BDF, diagonal",
    size: "n = 512, diagonal Jacobian",
    ratio: 38.8,
    ci: [37.23, 40.24],
    date: "2026-07-28",
    setup: "Against `solve_ivp(method='BDF')` at the same tolerances: 13.6 ms against 522.2 ms.",
    reading: "The win comes from noticing the Jacobian is diagonal. SciPy runs a dense LU on every refresh.",
    src: { doc: LEDGER, needle: "| `diagonal` | exactly diagonal |" },
  },
  {
    id: "bdf-tridiagonal",
    group: "structure",
    label: "solve_ivp, BDF",
    short: "BDF, tridiagonal",
    size: "n = 512, tridiagonal Jacobian",
    ratio: 11.91,
    ci: [11.67, 12.18],
    date: "2026-07-28",
    setup: "Same harness and size, a tridiagonal Jacobian solved through the banded path: 43.1 ms against 514.9 ms.",
    reading: "Less structure, smaller win. The dense row further down is the same experiment with none.",
    src: { doc: LEDGER, needle: "| `coupled` | tridiagonal |" },
  },
  {
    id: "tplquad-many",
    group: "batched",
    label: "tplquad_many",
    short: "tplquad_many",
    size: "100 triple integrals",
    ratio: 7.0804,
    ci: [6.2836, 7.2863],
    date: "2026-09-10",
    setup: "Against vectorized `cubature` on a persistent 32-worker process pool, SciPy's fastest public route: 14.24 ms against 2.03 ms.",
    reading: "Batched quadrature over a parameter sweep.",
    src: { doc: LEDGER, needle: "SciPy / FrankenSciPy = 7.0804x" },
  },
  {
    id: "quad-many",
    group: "batched",
    label: "quad_many",
    short: "quad_many",
    size: "2,048 integrals",
    ratio: 5.7842,
    ci: [5.6509, 5.9408],
    date: "2026-09-10",
    setup: "Against `quad` on a persistent 32-worker process pool: 7.64 ms against 1.32 ms.",
    reading: "A damped frequency-response study, one integral per parameter set.",
    src: { doc: LEDGER, needle: "SciPy / FrankenSciPy = 5.7842x" },
  },
  {
    id: "normality-many",
    group: "batched",
    label: "normaltest, jarque_bera, shapiro",
    short: "normality tests",
    size: "2,048 channels × 4,096 samples",
    ratio: 4.9144,
    ci: [4.8922, 4.9233],
    date: "2026-09-10",
    setup: "Batched normality screening against a persistent 32-worker process pool: 83.8 ms against 17.0 ms.",
    reading: "Re-measured in September after the ledger retired the earlier 74–2,267× claims.",
    src: { doc: LEDGER, needle: "SciPy / FrankenSciPy = 4.9144x" },
  },
  {
    id: "gmres-1024",
    group: "iterative",
    label: "gmres",
    short: "gmres n=1,024",
    size: "n = 1,024",
    ratio: 4.885,
    ci: [4.8701, 4.8941],
    date: "2026-07-29",
    setup: "Nonsymmetric convection-diffusion, `rtol = 1e-5`. Both sides did the same 127 inner iterations: 2.36 ms against 11.55 ms.",
    reading: "Same algorithm, same iteration count; the difference is per-iteration cost.",
    src: { doc: NEGATIVE, needle: "| 32 / 1,024 / 4,992 | 2.364355 ms" },
  },
  {
    id: "dblquad-many",
    group: "batched",
    label: "dblquad_many",
    short: "dblquad_many",
    size: "128 double integrals",
    ratio: 3.4674,
    ci: [3.4202, 3.6181],
    date: "2026-09-10",
    setup: "Against vectorized `cubature` on a 32-worker process pool: 4.19 ms against 1.20 ms.",
    reading: "Just above the project's 3× bar for calling a win durable.",
    src: { doc: LEDGER, needle: "SciPy / FrankenSciPy = 3.4674x" },
  },
  {
    id: "newton-many",
    group: "batched",
    label: "newton_many",
    short: "newton_many",
    size: "65,536 implied volatilities",
    ratio: 1.9911,
    ci: [1.9692, 2.0386],
    date: "2026-09-10",
    setup: "Against array `newton` on a 32-worker process pool: 13.07 ms against 6.56 ms.",
    reading: "Faster, but under the 3× bar, so the ledger does not call it a durable win.",
    src: { doc: LEDGER, needle: "SciPy / FrankenSciPy = 1.9911x" },
  },
  {
    id: "gmres-4096",
    group: "iterative",
    label: "gmres",
    short: "gmres n=4,096",
    size: "n = 4,096",
    ratio: 1.5725,
    ci: [1.5677, 1.5906],
    date: "2026-07-29",
    setup: "The same problem on a larger grid, 163 inner iterations each: 13.90 ms against 20.79 ms.",
    reading: "The lead shrinks as the problem grows.",
    src: { doc: NEGATIVE, needle: "| 64 / 4,096 / 20,224 | 13.900668 ms" },
  },
  {
    id: "gmres-9216",
    group: "iterative",
    label: "gmres",
    short: "gmres n=9,216",
    size: "n = 9,216",
    ratio: 0.9397,
    ci: [0.9376, 0.9406],
    date: "2026-07-29",
    setup: "Larger still, 227 inner iterations each: 38.33 ms against 36.06 ms.",
    reading: "Here SciPy is ahead, by 6%.",
    src: { doc: NEGATIVE, needle: "| 96 / 9,216 / 45,696 | 38.326807 ms" },
  },
  {
    id: "cholesky-832",
    group: "dense",
    label: "cholesky",
    short: "cholesky n=832",
    size: "n = 832",
    ratio: 0.621,
    date: "2026-08-19",
    setup: "A = MMᵀ + nI, FrankenSciPy on all 64 threads against SciPy's threaded LAPACK.",
    reading: "One cell of a measured loss band from n ≈ 576 to 1,280. FrankenSciPy wins again at n = 2,048.",
    src: { doc: NEGATIVE, needle: "| 832 | 0.955 | **0.621** |" },
  },
  {
    id: "bdf-dense",
    group: "dense",
    label: "solve_ivp, BDF",
    short: "BDF, dense",
    size: "n = 512, dense Jacobian",
    ratio: 0.4725,
    ci: [0.464, 0.479],
    date: "2026-07-28",
    setup: "The BDF experiment above with no exploitable structure: 1,086.7 ms against 513.5 ms. 129 LU factorizations against LAPACK's `dgetrf`, and 1.9× as many right-hand-side evaluations.",
    reading: "On a dense stiff problem FrankenSciPy is 2.1× slower. Its BDF wins only where structure lets it.",
    src: { doc: LEDGER, needle: "| `dense` | dense" },
  },
  {
    id: "splu-solve",
    group: "sparse",
    label: "splu, solve stage",
    short: "splu solve",
    size: "n = 16,384, 16 right-hand sides",
    ratio: 0.4421,
    ci: [0.4355, 0.4492],
    date: "2026-08-30",
    setup: "Convection-diffusion against SuperLU, one thread each, default settings: 52.0 ms for the 16 solves.",
    reading: "Declaring the 16 solves up front makes the solve stage 1.61× faster than SuperLU, at a cost of 1.29× on the factorization.",
    src: { doc: NEGATIVE, needle: "| solve, 16 RHS | **0.4421x**" },
  },
  {
    id: "eigh-768",
    group: "dense",
    label: "eigh",
    short: "eigh n=768",
    size: "n = 768",
    ratio: 0.2757,
    date: "2026-08-27",
    setup: "Dense symmetric eigendecomposition against SciPy with one BLAS thread: 3.63× slower.",
    reading: "The worst dense cell. 61.5% of the time is the eigenvector back-transform; a blocked rewrite of it was measured slower and rejected.",
    src: { commit: "932bd498a", needle: "3.627x" },
  },
  {
    id: "coo-add",
    group: "sparse",
    label: "COO addition",
    short: "COO addition",
    size: "28,672², two 1-million-entry operands",
    ratio: 12.002205 / 192.499982,
    date: "2026-08-02",
    setup: "192.5 ms against SciPy's 12.0 ms.",
    reading: "The shipped path is still the slow one: a faster merge reached only 0.49× of SciPy and was reverted (see below).",
    src: { doc: LEDGER, needle: "`192.499982/193.248050/193.525816 ms`" },
  },
];

const docs = new Map<string, string[]>();
function lineOf(doc: string, needle: string) {
  if (!docs.has(doc)) docs.set(doc, readFileSync(join(repoRoot, doc), "utf8").split("\n"));
  const lines = docs.get(doc)!;
  const hits = lines.flatMap((l, i) => (l.includes(needle) ? [i + 1] : []));
  if (hits.length !== 1) throw Error(`${doc}: expected "${needle}" once, found it ${hits.length} times`);
  return hits[0]!;
}
function commitSays(commit: string, needle: string) {
  const r = Bun.spawnSync(["git", "-C", repoRoot, "log", "-1", "--format=%B", commit]);
  const text = r.stdout.toString();
  if (r.exitCode !== 0 || !text.includes(needle)) throw Error(`commit ${commit} does not say "${needle}"`);
}

/** The rows, best ratio first, each with a link to the line that records it. */
export const rows: Row[] = specs
  .map((s): Row => {
    if ("doc" in s.src) {
      const line = lineOf(s.src.doc, s.src.needle);
      return { ...s, href: blob(s.src.doc, line), where: `${s.src.doc.replace("docs/", "")}, line ${line.toLocaleString("en-US")}` };
    }
    commitSays(s.src.commit, s.src.needle);
    return { ...s, href: `${repo}/commit/${s.src.commit}`, where: `commit ${s.src.commit}` };
  })
  .sort((a, b) => b.ratio - a.ratio);

/** Where the two worked examples of the optimization loop are recorded. */
export const loopSources = {
  kept: { href: blob(NEGATIVE, lineOf(NEGATIVE, "Competitive ratio: live SciPy / candidate = 84.155362x")), where: "NEGATIVE_EVIDENCE.md" },
  keptParity: blob(NEGATIVE, lineOf(NEGATIVE, "candidate_hits=32  control_hits=0")),
  keptBefore: blob(NEGATIVE, lineOf(NEGATIVE, "124.677x SLOWER than live SciPy")),
  reverted: { href: blob(LEDGER, lineOf(LEDGER, "reduced the literal old")), where: "perf_ledger_cc.md" },
  revertedTimes: blob(LEDGER, lineOf(LEDGER, "`24.602341/24.941090/25.112901 ms`")),
};

/** 145.1 as "145×", 0.47 as "2.1×": the factor by which the faster side won. */
export { factor } from "./_speed-draw";
