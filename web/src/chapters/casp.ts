import { readFileSync } from "node:fs";
import { join } from "node:path";
import { grouped, repoRoot } from "../data";
import { ACTION, ACTIONS, replayFrame } from "../figures/_casp-common";
import { blob, escape } from "../layout";
import { chapterClose, chapterOpen, deep, embed, figure, hold, range, section, seg, spell, type Chapter } from "../parts";

/* ---------- Facts read from the repository when the page is built ---------- */

const linalg = readFileSync(join(repoRoot, "crates/fsci-linalg/src/lib.rs"), "utf8");
const constant = (name: string) => {
  const m = linalg.match(new RegExp(`const ${name}: f64 = ([0-9.e+-]+);`));
  if (!m) throw Error(`fsci-linalg no longer defines ${name}`);
  return Number(m[1]);
};
/** The backward error an attempt must reach (ATTEMPT_BACKWARD_ERROR_TOL is defined as this). */
const acceptTol = constant("POLICY_FULL_VALIDATION_BACKWARD_ERROR_THRESHOLD");
/** Hardened mode refuses a matrix whose rcond estimate is below this. */
const hardenedRcond = constant("HARDENED_RCOND_THRESHOLD");

const calibration = JSON.parse(readFileSync(join(repoRoot, "artifacts/casp-calibration-solver.json"), "utf8"));
/** The matrices CASP's loss table was calibrated on, also counted in the page's closing section. */
export const corpus: number = calibration.matrices;
const sizes: number[] = calibration.sizes;
const families = new Set<string>((calibration.cells as { family: string }[]).map((c) => c.family.replace(/\(.*$/, "").trim()));
const cost: number[] = calibration.cost;
const calActions: string[] = calibration.actions;
const states: string[] = calibration.states;
if (calActions.join() !== ACTIONS.join()) throw Error("the calibration report lists other actions than the page draws");
const svdCost = cost[calActions.indexOf("SVDFallback")]!;

const replayTest = readFileSync(join(repoRoot, "crates/fsci-conformance/tests/e2e_casp_replay.rs"), "utf8");
const replayCases = Number(replayTest.match(/const CASES: usize = ([\d_]+);/)?.[1]?.replaceAll("_", "") ?? NaN);
if (!Number.isFinite(replayCases)) throw Error("e2e_casp_replay.rs no longer declares CASES");

const exp = (v: number) => {
  const e = Math.round(Math.log10(v));
  return `10${String(e).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(d)]!)}`;
};

export const casp: Chapter = {
  id: "casp",
  number: "03",
  label: "Condition-aware solving",
  short: "CASP",
  colour: "#2fd0a4",
  title: "Every solve *shows its work*.",
  thesis:
    "Every dense `solve` returns a certificate from CASP, the Condition-Aware Solver Portfolio: the conditioning it measured, the algorithm it chose and why, and a digest that replays the decision bit for bit.",
  sections: [
    ["anatomy", "Anatomy of a certificate"],
    ["decide", "Watch it decide"],
    ["landscape", "The decision surface"],
    ["learn", "It learns from every outcome"],
    ["replay", "Replay a decision"],
  ],
  facts: [
    [String(calActions.length), "solver actions priced on every solve", "landscape"],
    [String(states.length), "condition states in the posterior", "anatomy"],
    [grouped(corpus), "calibration matrices behind the loss table", "landscape"],
    [grouped(replayCases), "solves replayed bit for bit by one test", "replay"],
  ],
  blurb:
    "Every dense solve in FrankenSciPy returns a certificate: the conditioning evidence, the posterior, the expected loss of each algorithm, the choice, and a digest that replays the decision bit for bit.",
  card: {
    headline: "Every solve *shows its work*.",
  },
};

const FAMILIES: [string, string][] = [
  ["randsvd", "randsvd"],
  ["random", "Random"],
  ["hilbert", "Hilbert"],
  ["wilkinson", "Wilkinson"],
  ["triangular", "Triangular"],
  ["diagonal", "Diagonal"],
  ["singular", "Near-singular"],
];

/** What the figures are told about the thresholds they draw. */
const limits = { acceptTol, hardenedRcond };

/** The numbered fields of the anatomy, in the order the certificate serializes them. */
const FIELDS: [title: string, line: string][] = [
  ["What answered", "The action that produced x, the one tried first, and whether it fell back."],
  ["rcond estimate", "How close to singular. Rounding error can grow by up to 1/rcond."],
  ["Structure", "Found exactly, in SciPy’s order. It decides which fast path is a candidate."],
  ["Posterior", `Belief over the ${states.length} condition states, from rcond and any outcomes recorded.`],
  ["Expected loss", "Each candidate’s cost plus its expected recovery cost, in units of one LU."],
  ["Accuracy", `Backward error, checked against ${exp(acceptTol)}, and a bound on the forward error.`],
  ["state_digest", "BLAKE3 of the portfolio state that decided. A replay must start from it."],
];

const anatomy = () =>
  section({
    id: "anatomy",
    eyebrow: "Anatomy of a certificate",
    title: "Seven fields carry *the whole decision*.",
    kicker: "A real `SolveCertificate` from a solve that runs in this tab. Pick a matrix and every value changes.",
    body:
      figure({
        name: "casp-anatomy",
        todo: "Point at a field, or pick another matrix",
        kind: "live",
        source: ["linalg", "runtime"],
        room: [1257, 820, 612],
        body: `<div class="ca"><div class="ca-bar">${seg(
          "matrix",
          "Matrix",
          [
            ["hilbert", "Hilbert, n = 10"],
            ["wilkinson", "Wilkinson, n = 64"],
            ["randsvd", "randsvd, κ = 10¹⁰"],
          ],
          "hilbert",
        )}<p class="ca-say" data-say aria-live="polite"></p></div>
<div class="ca-stage" data-stage><svg class="ca-svg" data-svg role="img" aria-label="The SolveCertificate, with its seven fields marked"></svg><p class="noscript">Starting fsci-linalg…</p></div></div>${embed("casp-limits", limits)}`,
      }) +
      deep(
        "What each field records",
        `<ol class="ca-fields">${FIELDS.map(([t, l]) => `<li><b>${escape(t)}</b> ${escape(l)}</li>`).join("")}</ol><p>The JSON is the certificate fsci-linalg returned, as serde_json writes it, with arrays folded onto one line and long lines wrapped to fit. Every solve from a fresh portfolio shows the same <code>state_digest</code>, because each decides from the same state.</p>`,
      ),
  });

const decide = () =>
  section({
    id: "decide",
    eyebrow: "One solve, start to finish",
    title: "Conditioning decides *which algorithm is safe*.",
    kicker: `CASP reads rcond and structure, prices ${spell(calActions.length)} algorithms, runs one, and falls back the moment its backward error misses ${exp(acceptTol)}.`,
    more: ["solve_with_casp in fsci-linalg", blob("crates/fsci-linalg/src/lib.rs")],
    body: figure({
      name: "casp-decide",
      todo: "Pick a matrix and watch the portfolio choose",
      kind: "live",
      source: ["linalg", "runtime"],
      room: [1081, 815, 613],
      body: `<div class="cd-bar">${seg("family", "Matrix family", FAMILIES, "randsvd")}<div class="cd-sl">${range("n", "Size n", 2, 64, 1, 24, "24")}<div class="cd-k" data-kappa-wrap>${range("kappa", "Condition κ", 0, 16, 0.5, 10, "10¹⁰")}</div></div>${seg(
        "mode",
        "Runtime mode",
        [
          ["strict", "Strict"],
          ["hardened", "Hardened"],
        ],
        "strict",
      )}</div>
<div class="cd-try"><span class="micro">Try</span><div class="presets cd-presets"><button type="button" class="tag" data-preset="wilkinson" aria-pressed="false">QR takes over from LU</button><button type="button" class="tag" data-preset="hilbert" aria-pressed="false">Cholesky on Hilbert</button><button type="button" class="tag" data-preset="diagonal" aria-pressed="false">Diagonal hands off to LU</button><button type="button" class="tag" data-preset="refuse" aria-pressed="false">Hardened refuses</button></div></div>
<div class="cd">
<div class="cd-heat"><div class="cd-canvas"><canvas data-heat role="img" aria-label="Heatmap of the matrix, colored by log10 of each entry's magnitude"></canvas></div><div class="cd-heatside"><div class="cd-scale"><span data-lo>–</span><i></i><span data-hi>–</span></div><p class="cd-note" data-note></p></div></div>
<div class="cd-main" data-main><p class="noscript">Starting fsci-linalg…</p></div>
</div><p class="cd-sr" data-sr aria-live="polite"></p>${embed("casp-limits", limits)}`,
    }),
  });

/**
 * The heights casp-landscape.ts and casp-learn.ts draw their charts at, whatever the width
 * (POST_BOT + 48 and BOT + 40 there): the charts keep them until they are drawn.
 */
const LANDSCAPE_H = 382;
const LEARN_H = 276;

const landscape = () =>
  section({
    id: "landscape",
    layout: "split",
    eyebrow: "The decision surface",
    title: `Losses measured on *${corpus} matrices*.`,
    kicker: "Each action is priced at its cost plus the expected cost of recovery. On a general matrix a fresh portfolio picks LU, as SciPy’s gesv does.",
    more: ["The calibration report", blob("artifacts/casp-calibration-solver.json")],
    body:
      figure({
        name: "casp-landscape",
        todo: "Pick a structure, then move along rcond",
        kind: "live",
        source: ["runtime"],
        body: `<div class="cl"><div class="cl-bar">${seg(
          "structure",
          "Structure",
          [
            ["general", "General"],
            ["symmetric", "Symmetric"],
            ["triangular", "Triangular"],
            ["diagonal", "Diagonal"],
          ],
          "diagonal",
        )}</div><div class="cl-plot"><svg class="chart cl-chart" viewBox="0 0 960 ${LANDSCAPE_H}" role="img" aria-label="Expected loss of each solver action against log10 rcond, with the action picked and the condition-state posterior beneath"></svg></div><p class="cd-sr" data-read aria-live="polite"></p></div>`,
        note: "One engine call: a fresh portfolio’s choice at 321 values of rcond.",
        more: [
          "How the loss table was measured",
          `\`casp_calibrate\` ran every action on ${corpus} seeded matrices at n = ${sizes.join(", ")}, in ${families.size} families from Higham’s randsvd to Hilbert, Kahan and Wilkinson’s pivot-growth matrix. An action fails a matrix where the portfolio would fall back: an error, a non-finite answer, or a backward error above ${exp(acceptTol)}. Each failure is priced at the cheapest action that recovered that matrix.\n\nCost per solve, in LU solves: ${calActions.map((a, i) => `${ACTION[a as keyof typeof ACTION].short} ${cost[i]}`).join(", ")}. At ${svdCost} LU solves, the SVD is the last resort. Only the actions a structure admits are candidates. The generated constants live in \`calibrated_losses.rs\`, and a test holds them to the report.`,
        ],
      }),
  });

const learn = () =>
  section({
    id: "learn",
    layout: "split",
    eyebrow: "Feedback",
    title: "It learns *from every outcome*.",
    kicker: "Outcomes, tallied by decade of rcond, update the calibrated failure rate. At 10⁻³, two LU misses rank QR first; four passes put LU back.",
    body: figure({
      name: "casp-learn",
      todo: "Record outcomes and watch the ranking move",
      kind: "live",
      source: ["runtime"],
      note: "Each click replays every outcome into a fresh portfolio (Beta prior, four trials).",
      more: ["Where the ranking applies", "In Hardened mode the top-ranked action runs first. Strict mode keeps SciPy’s LU first, to match SciPy, and follows this ranking after it."],
      body: `<div class="lr"><div class="lr-bar"><button type="button" class="btn sm lr-miss" data-ev="inaccurate"><i aria-hidden="true">✕</i>LU missed</button><button type="button" class="btn sm lr-pass" data-ev="ok"><i aria-hidden="true">✓</i>LU passed</button><button type="button" class="btn sm" data-play aria-label="Play two misses, then four passes">Play <span class="lr-seq" aria-hidden="true"><i class="no">✕</i><i class="no">✕</i><i>✓</i><i>✓</i><i>✓</i><i>✓</i></span></button><button type="button" class="btn sm ghost" data-reset>Start over</button></div><div class="lr-plot"><svg class="chart lr-chart" viewBox="0 0 640 ${LEARN_H}" role="img" aria-label="Expected loss of LU and QR after each recorded outcome"></svg></div><p class="cd-sr" data-story aria-live="polite"></p></div>`,
    }),
  });

const replay = () =>
  section({
    id: "replay",
    layout: "split",
    eyebrow: "Reproducibility",
    title: "Replay any decision, *bit for bit*.",
    kicker: "A BLAKE3 digest pins the deciding state. `replay_decision` refuses any other, then rechecks choice, posterior and losses bit for bit.",
    more: ["The replay test", blob("crates/fsci-conformance/tests/e2e_casp_replay.rs")],
    body: figure({
      name: "casp-replay",
      todo: "Pick a matrix to replay its certificate",
      kind: "live",
      source: ["linalg", "runtime"],
      body: `<div class="rp"><div class="rp-bar">${seg(
        "matrix",
        "Matrix",
        [
          ["hilbert", "Hilbert, n = 8"],
          ["wilkinson", "Wilkinson, n = 64"],
          ["randsvd", "randsvd, κ = 10¹⁰"],
        ],
        "hilbert",
      )}</div><div class="rp-stage"><svg class="rp-svg" data-svg role="img" aria-label="The certificate replayed against four portfolios"></svg></div><details class="deep rp-words"><summary>The replays, in the engine’s words</summary><div class="deep-body"><p>One engine call solves, keeps the portfolio from just before, and replays four times. The conformance test does the same for ${grouped(replayCases)} solves through one portfolio that keeps learning.</p><ul data-words></ul></div></details></div>`,
    }),
  });

export const renderCasp = () => {
  // The anatomy and the decision draw what the engine answers, so their figures keep a fixed room
  // instead; these three draw at heights known here.
  hold({ fig: "casp-landscape", box: ".cl-plot", drawing: ".cl-chart", height: () => LANDSCAPE_H });
  hold({ fig: "casp-learn", box: ".lr-plot", drawing: ".lr-chart", height: () => LEARN_H });
  hold({ fig: "casp-replay", box: ".rp-stage", drawing: ".rp-svg", height: (w) => replayFrame(w).H });
  return chapterOpen(casp) + anatomy() + decide() + landscape() + learn() + replay() + chapterClose;
};
