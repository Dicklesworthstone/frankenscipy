import { readFileSync } from "node:fs";
import { join } from "node:path";
import { crateList, facts, repoRoot } from "../data";
import { blob, escape, repo } from "../layout";
import { chapterClose, chapterOpen, copy, deep, embed, figure, hold, icon, later, section, seg, toggle, type Chapter } from "../parts";
import { auditHeight } from "../figures/safety-audit";
import { bitsHeight, bitsLines, bitsTexts } from "../figures/safety-bits";
import { engineHeight } from "../figures/safety-engine";
import { modesFrame } from "../figures/safety-modes";

/* ---------- Facts read from the repository when the page is built ---------- */
const source = (path: string) => readFileSync(join(repoRoot, path), "utf8");
const lineOf = (path: string, re: RegExp) => {
  const i = source(path).split("\n").findIndex((l) => re.test(l));
  if (i < 0) throw Error(`${path} no longer has a line matching ${re}; update src/chapters/safety.ts`);
  return i + 1;
};

/** Crates whose lib.rs forbids unsafe code and whose manifest inherits the workspace lint that forbids it too. */
const forbidding = crateList.filter(
  (c) =>
    /^#!\[forbid\(unsafe_code\)\]/m.test(source(`crates/${c.name}/src/lib.rs`)) &&
    /\[lints\][^[]*workspace\s*=\s*true/.test(source(`crates/${c.name}/Cargo.toml`)),
).length;
if (!/\[workspace\.lints\.rust\][^[]*unsafe_code\s*=\s*"forbid"/.test(source("Cargo.toml")))
  throw Error("the workspace no longer forbids unsafe code; update src/chapters/safety.ts");

/** Packages in the lockfile named like the BLAS and LAPACK families the fsci-linalg test refuses. */
const blasPackages = [...source("Cargo.lock").matchAll(/^name = "([^"]+)"/gm)]
  .map((m) => m[1]!)
  .filter((n) => /blas|lapack|mkl|openblas|netlib/i.test(n)).length;

const maxDim = Number(source("crates/fsci-runtime/src/mode.rs").match(/pub const HARDENED_MAX_DIM: usize = ([\d_]+);/)?.[1]?.replaceAll("_", ""));
const rcondFloor = Number(source("crates/fsci-linalg/src/lib.rs").match(/const HARDENED_RCOND_THRESHOLD: f64 = ([\d.e+-]+);/)?.[1]);
if (!Number.isFinite(maxDim) || !Number.isFinite(rcondFloor)) throw Error("the hardened limits moved; update src/chapters/safety.ts");

const BLAS_FILE = "crates/fsci-linalg/src/lib.rs";
const blasLine = lineOf(BLAS_FILE, /fn no_native_blas_lapack_or_mkl_in_the_resolved_graph/);
const AUDIT_TEST = "crates/fsci-conformance/tests/audit_failclosed_property.rs";
const FINGERPRINT_FILE = "crates/fsci-runtime/src/evidence.rs";
const fingerprintLine = lineOf(FINGERPRINT_FILE, /^pub struct Fingerprinter/);
const MATH_FILE = "crates/fsci-runtime/src/deterministic_math.rs";
const exp10 = (v: number) => `10${String(Math.round(Math.log10(v))).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(d)]!)}`;
const grouped = (n: number) => n.toLocaleString("en-US");

/* The cross-platform battery, as the recorder ran it natively and as WebAssembly (tools/rec_safety.py). */
const native = JSON.parse(readFileSync(join(import.meta.dir, "../../static/data/safety-native.json"), "utf8"));
type BatteryRow = { id: string; values: unknown[]; digest: string | null };
const wasmRows = new Map<string, BatteryRow>((native.wasm?.rows ?? []).map((r: BatteryRow) => [r.id, r]));
if (!wasmRows.size) throw Error("static/data/safety-native.json has no WebAssembly rows; run `bash tools/record.sh safety-native`");
/* The solves: the rows that carry a portfolio digest. Their every value and their digests must agree. */
let decisionValues = 0;
let decisionSame = 0;
for (const r of (native.rows as BatteryRow[]).filter((r) => r.digest)) {
  const w = wasmRows.get(r.id);
  if (!w || w.digest !== r.digest) throw Error(`the ${r.id} solve's digest differs between builds; update src/chapters/safety.ts`);
  r.values.forEach((v, i) => {
    decisionValues++;
    if (Object.is(v, w.values[i])) decisionSame++;
  });
}
if (!decisionValues) throw Error("static/data/safety-native.json has no solve rows; run `bash tools/record.sh safety-native`");
/* LSODA's row holds the final y, then the step and evaluation counts. */
const lsodaNative = (native.rows as BatteryRow[]).find((r) => r.id === "lsoda")!.values as number[];
const lsodaWasm = wasmRows.get("lsoda")!.values as number[];
const [lsodaSteps, lsodaEvals] = lsodaNative.slice(3);
if (lsodaSteps !== lsodaWasm[3] || lsodaEvals !== lsodaWasm[4]) throw Error("LSODA's counts differ between builds; update the bits copy in src/chapters/safety.ts");
const lsodaGap = Math.max(...lsodaNative.slice(0, 3).map((v, i) => Math.abs(v - lsodaWasm[i]!)));
const arch = String(native.engine.target).replace("arm64-darwin", "arm64 macOS");

export const safety: Chapter = {
  id: "safety",
  number: "05",
  label: "Safe to embed",
  short: "Safety",
  colour: "#a6dd3c",
  title: "Safe Rust from the API *down to the kernels*.",
  thesis: `All ${facts.crates} crates forbid unsafe code, nothing links BLAS or LAPACK, and \`cargo build\` is the whole build, so the same crates run in a server, a CLI or this tab. Bad input gets a typed error and an audit event.`,
  facts: [
    [`${forbidding} of ${facts.crates}`, "crates forbid unsafe code at the crate root", "engine"],
    [String(blasPackages), "BLAS or LAPACK packages in the dependency graph", "engine"],
    [String(facts.auditedApis), "audited APIs, each error recorded as one fail-closed event", "audit"],
    [`${decisionSame} of ${decisionValues}`, `solve values and decisions bit-identical in WebAssembly and natively on ${arch}`, "bits"],
  ],
  sections: [
    ["modes", "Strict or hardened"],
    ["audit", "An audit trail per call"],
    ["bits", "The same decisions everywhere"],
    ["engine", "This page’s engine"],
  ],
  blurb: `FrankenSciPy forbids unsafe code in all ${facts.crates} crates, links no BLAS or LAPACK, builds with Cargo alone, and records an audit event for every input its audited routines reject.`,
  card: {
    headline: "Bad input gets *a typed error*.",
  },
};

/* ---------- modes ---------- */
/** The inputs the engine sends, in its order, with the glyph each is drawn as. */
const CASES: [id: string, label: string, detail: string][] = [
  ["nan", "A NaN in the matrix", "3×3, one entry NaN"],
  ["rect", "A 10×11 matrix", "solve needs a square one"],
  ["hilbert", "Hilbert 12×12", "rcond ≈ 7 × 10⁻¹⁸"],
  ["rhs", "b of the wrong length", "4×4 matrix, 3 values in b"],
  ["ragged", "Ragged rows", "3, 2 and 3 entries"],
];

const modes = () =>
  section({
    id: "modes",
    eyebrow: "Two modes, one API",
    title: "Strict for parity, *hardened for services*.",
    kicker:
      "Every mode-aware routine takes a `RuntimeMode`. Strict behaves as SciPy does; Hardened keeps the same signatures and adds guards a service wants. Neither mode silently repairs your input.",
    more: ["Mode handling in solve_with_audit", blob("crates/fsci-linalg/src/lib.rs", lineOf("crates/fsci-linalg/src/lib.rs", /^pub fn solve_with_audit\(/))],
    layout: "split",
    body: figure({
      name: "safety-modes",
      todo: "Point at a verdict; toggle check_finite",
      kind: "live",
      source: ["linalg", "runtime"],
      // The grid's height is held exactly; the summary line above it grows on a phone with words
      // only the engine can give, so the body keeps its measured height there (390px) instead.
      room: [751.5, 0, 0],
      note: `[${AUDIT_TEST.split("/").pop()}](${blob(AUDIT_TEST)}) asserts that all ${facts.auditedApis} audited APIs record each error as one fail-closed event, the call’s last.`,
      body: `<div class="sfm">
<div class="sfm-bar">${toggle("unchecked", "check_finite = false")}<p class="sfm-sum" data-sum aria-live="polite">Running fsci-linalg…</p></div>
<div class="sfm-plot" data-plot tabindex="0" role="group" aria-label="Each input through solve_with_audit in Strict and Hardened mode. Arrow keys move between verdicts."><svg data-svg aria-hidden="true"></svg><p class="sf-tip" data-tip aria-live="polite" hidden></p></div>
</div>${embed("safety-modes", {
        cases: CASES.map(([id, label, detail]) => ({ id, label, detail })),
        told: { label: `A ${grouped(maxDim + 1)}-row matrix`, detail: "described, not run", maxDim: grouped(maxDim) },
        rcond: exp10(rcondFloor),
      })}`,
    }),
  });

/* ---------- audit ---------- */
const audit = () =>
  section({
    id: "audit",
    eyebrow: "The audit ledger",
    title: "An audit trail *per call*.",
    kicker:
      "The `_with_audit` entry points log every decision and refusal to a ledger the caller owns, each event keyed by a BLAKE3 fingerprint of every input bit.",
    more: ["Fingerprinter in fsci-runtime", blob(FINGERPRINT_FILE, fingerprintLine)],
    body: figure({
      name: "safety-audit",
      todo: "Flip one bit of A[0][2] and watch the fingerprints",
      kind: "live",
      source: ["linalg", "special", "fft", "runtime"],
      // As above: the solution and the note under the drawing wrap onto more lines on a phone.
      room: [1012.3, 0, 0],
      body: `<div class="sfa">
<div class="sfa-bar"><p class="micro">A[0][2]</p>${seg(
        "cell",
        "Value of A[0][2]",
        [
          ["0", "0.0"],
          ["-0", "−0.0"],
          ["tiny", "0.0 + 1 ulp"],
        ],
        "-0",
      )}<p class="sfa-x num" data-x>…</p></div>
<div class="sfa-plot" data-plot><svg data-svg role="img" aria-label="The system A·x = b, the 64 bits of A[0][2], the solve’s fingerprint as two 8 by 8 grids of hex digits, and the ledger’s four events"></svg><p class="sf-tip" data-tip hidden></p></div>
<p class="sfa-diff" data-diff aria-live="polite"></p>
<details class="deep sfa-deep"><summary>The ledger as serde writes it, timed by your browser’s clock</summary><ol class="sfa-lines" data-lines></ol></details>
</div>`,
    }),
  });

/* ---------- bits ---------- */
/* What the figure writes over and under its grid once the engine answers, from the recorded
   WebAssembly run of the same battery: written here unseen so both lines keep their room. */
const bitsSaid = bitsTexts(bitsLines(native.wasm.rows, native), native.wasm.rows, native);
const bits = () =>
  section({
    id: "bits",
    eyebrow: "Across platforms",
    title: "The same decisions *on every platform*.",
    kicker:
      "A last-bit difference matters when it tips a decision, so the solver’s decision path uses its own exp and log10, built from +, −, × and ÷.",
    more: ["The fix, in the changelog", blob("CHANGELOG.md", lineOf("CHANGELOG.md", /Platform-identical solves/))],
    body:
      figure({
        name: "safety-bits",
        todo: "Point at a value to compare it with the build machine’s",
        kind: "live",
        source: ["linalg", "special", "stats", "integrate", "fft", "native"],
        body: `<div class="sfb">
<div class="sfb-top"><p class="sfb-head" data-head aria-live="polite">${later("Running the battery…", bitsSaid.head)}</p><ul class="legend sfb-legend" aria-hidden="true"><li class="k-same">same bits</li><li class="k-diff">close, not bit-equal</li></ul></div>
<div class="sfb-plot" data-plot tabindex="0" role="group" aria-label="Every value of the battery, this tab against the build machine. Arrow keys move between values."><svg data-svg aria-hidden="true"></svg><p class="sf-tip" data-tip aria-live="polite" hidden></p></div>
${bitsSaid.digest ? `<p class="sfb-digest" data-digest>${later("", bitsSaid.digest)}</p>` : `<p class="sfb-digest" data-digest hidden></p>`}
</div>`,
      }) +
      deep(
        "Where the other side ran, and how the decision path stays the same",
        `<p>The build machine ran the same engine source compiled natively for ${escape(arch)} (commit ${escape(native.engine.commit)}); WebAssembly arithmetic is the same on every CPU.</p><p>exp and log10 come from <a class="txt" href="${blob(MATH_FILE)}">the runtime’s own FDLIBM and musl ports</a>, so they return the same bits on every platform. For matrices up to 4×4, rcond is computed with one-sided Jacobi rather than an SVD that calls the platform’s math library. In the battery, both solves, their decisions and their digests come out bit for bit the same in both builds.</p><p>Outside the decision path, LSODA’s <code>powf</code> and the FFT’s <code>sin</code> and <code>cos</code> come from each platform’s math library, and the results stay far inside the tolerances: LSODA takes the same ${lsodaSteps} steps and ${lsodaEvals} evaluations in both builds, with final states within ${lsodaGap.toExponential(1).replace("e-", " × 10⁻").replace(/(\d+)$/, (d) => d.replace(/\d/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(c)]!))} of each other, against its default <code>rtol</code> of 10⁻³ and <code>atol</code> of 10⁻⁶.</p>`,
      ),
  });

/* ---------- engine ---------- */
const tiles: [icon: "lock" | "proof" | "gauge" | "terminal", stat: string, text: string, href: string][] = [
  ["lock", `${forbidding}/${facts.crates}`, "crates forbid unsafe code; so does this engine", blob("Cargo.toml", lineOf("Cargo.toml", /^\[workspace\.lints\.rust\]/))],
  ["proof", String(blasPackages), "BLAS or LAPACK packages in `Cargo.lock`, enforced by a test", blob(BLAS_FILE, blasLine)],
  ["gauge", "0", "async runtimes: `cargo tree -i tokio` is empty", `${repo}#3-no-tokio`],
  ["terminal", "1", "build tool: `cargo build`, here for wasm32", blob("web/engine/build.sh")],
];

/** One live number in the strip: what it is, and how the browser measured it. */
const cell = (name: string, label: string, how: string) =>
  `<div data-read="${name}" title="${escape(how)}"><dt>${escape(label)}</dt><dd><b>…</b></dd></div>`;

const engine = () =>
  section({
    id: "engine",
    eyebrow: "What runs this page",
    title: "The engine *in this tab*.",
    kicker: `Every live figure calls fsci-web, ten FrankenSciPy crates compiled for wasm32-wasip1 behind [a small WASI shim](${blob("web/src/client/wasi.ts")}). It never touches the network.`,
    more: ["The engine’s source", blob("web/engine/src/main.rs")],
    body: figure({
      name: "safety-engine",
      todo: "Each call this page makes runs through here; the numbers are your browser’s",
      kind: "live",
      source: ["runtime"],
      body: `<div class="sfe">
<div class="sfe-plot" data-plot><svg data-svg role="img" aria-label="A figure on this page sends one JSON request through the WASI shim to fsci-web.wasm, which holds ten FrankenSciPy crates, and reads one JSON reply"></svg></div>
<dl class="sfe-strip num">${cell("size", "Delivered", "The engine’s size on the wire, from the browser’s Resource Timing entry")}${cell("decoded", "Unpacked", "WebAssembly bytes after decompression, from Resource Timing")}${cell("load", "Compiled", "From the first fetch to a compiled module, once per page")}${cell("calls", "Calls", "Engine calls this page has made so far")}${cell("ms", "Inside the engine", "Each call timed from the program’s start to its exit, summed")}${cell("commit", "Built from", "The commit and target the engine reports")}</dl>
<ul class="sfe-tiles">${tiles
        .map(
          ([ic, stat, text, href]) =>
            `<li><a href="${href}"><span class="sfe-icon">${icon(ic)}</span><b class="num">${escape(stat)}</b><span class="sfe-line">${copy(text)}</span></a></li>`,
        )
        .join("")}</ul>
</div>`,
    }),
  });

/** The events the audit figure's first solve logs, and the crates the engine reports (it draws ten at most). */
const AUDIT_EVENTS = 4;
const ENGINE_CRATES = 10;

export const renderSafety = () => {
  // Each drawing keeps the height its figure draws it at: the verdict grid has a row per input and
  // the told row, the battery's grid a row per recorded WebAssembly row.
  const battery = [...wasmRows.values()].map((r): [string, number] => [r.id, r.values.length]);
  hold({ fig: "safety-modes", box: ".sfm-plot", drawing: "svg", height: (w) => modesFrame(w, CASES.length + 1).H });
  hold({ fig: "safety-audit", box: ".sfa-plot", drawing: "svg", height: (w) => auditHeight(w, AUDIT_EVENTS) });
  hold({ fig: "safety-bits", box: ".sfb-plot", drawing: "svg", height: (w) => bitsHeight(w, battery) });
  hold({ fig: "safety-engine", box: ".sfe-plot", drawing: "svg", height: (w) => engineHeight(w, ENGINE_CRATES) });
  return chapterOpen(safety) + modes() + audit() + bits() + engine() + chapterClose;
};
