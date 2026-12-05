import { drawBoard, drawLoop, factor, type LoopCase } from "../figures/_speed-draw";
import { GROUPS, loopSources, rows, type Row } from "../figures/_speed-board";
import { blob, escape } from "../layout";
import { chapterClose, chapterOpen, copy, deep, embed, figure, section, type Chapter } from "../parts";

const wins = rows.filter((r) => r.ratio >= 1);
const losses = rows.filter((r) => r.ratio < 1);
const worst = losses.at(-1)!;
const best = wins[0]!;

export const speed: Chapter = {
  id: "speed",
  number: "06",
  label: "Performance",
  short: "Speed",
  colour: "#d9e22f",
  title: "Faster in places, *slower in others*, all measured.",
  thesis:
    "FrankenSciPy and SciPy 1.17.1, timed in the same run. Batched calls and structured solves win by large factors; dense eigensolves, sparse LU and sparse addition still lose.",
  facts: [
    [String(wins.length), "rows FrankenSciPy wins", "board"],
    [String(losses.length), "rows SciPy wins", "board"],
    [factor(best.ratio), `faster: \`${best.label}\``, "board"],
    [factor(worst.ratio), `slower: \`${worst.label}\``, "board"],
  ],
  sections: [
    ["board", "The scoreboard"],
    ["loop", "How a speedup gets in"],
  ],
  blurb: `Same-run timings of FrankenSciPy against SciPy 1.17.1, wins and losses both: ${factor(best.ratio)} faster for batched curve fits, ${factor(worst.ratio)} slower for sparse addition.`,
  card: {
    figure: "speed-board",
    crop: ".sbc-chart",
    headline: "Faster in places, *slower in others*.",
    line: `Same-run ratios against SciPy 1.17.1, from ${factor(best.ratio)} faster for batched fits to ${factor(worst.ratio)} slower for sparse addition.`,
  },
};

/* ---------- The scoreboard ---------- */
/** 135.727 as "136", 4.8701 as "4.87": enough digits to tell an interval from its neighbour. */
const three = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2));

/** The one panel beside the chart: its top half sticks on a phone, its bottom half follows it. */
function panel(r: Row) {
  const win = r.ratio >= 1;
  const ci = r.ci ? (win ? r.ci : ([1 / r.ci[1], 1 / r.ci[0]] as const)) : undefined;
  const head = `<p class="sbc-k"><span class="sbc-grp" data-g="${r.group}">${GROUPS[r.group]}</span><span class="num">${r.date}</span></p><p class="sbc-what"><code>${escape(r.label)}</code><small>${escape(r.size)}</small></p><p class="sbc-big ${win ? "win" : "loss"}"><b class="num">${factor(r.ratio)}</b><span>${win ? "FrankenSciPy" : "SciPy"} faster</span></p>`;
  const body = `<p>${copy(r.setup)}</p><p class="sbc-read">${copy(r.reading)}</p><p class="sbc-src">${ci ? `<span class="num">95% interval ${three(ci[0])}–${three(ci[1])}×</span>` : ""}<a class="txt" href="${r.href}">${escape(r.where)}</a></p>`;
  return { head, body };
}

const boardRows = rows.map((r) => ({
  short: r.short,
  ratio: r.ratio,
  ci: r.ci,
  say: `${r.label}, ${r.size}: ${r.ratio >= 1 ? "FrankenSciPy" : "SciPy"} ${factor(r.ratio)} faster`,
  ...panel(r),
}));

function board() {
  const chart = drawBoard(boardRows, 880);
  const first = panel(rows[0]!);
  return section({
    id: "board",
    eyebrow: "Same-run ratios",
    title: "Wins and losses, *on one scale*.",
    kicker: `Batched calls and structure-aware solvers win by up to ${factor(best.ratio)}; plain dense and sparse linear algebra still loses.`,
    more: ["The performance ledger", blob("docs/perf_ledger_cc.md")],
    body:
      figure({
        name: "speed-board",
        todo: "Pick a row to see what was timed and where it is recorded",
        kind: "repo",
        source: ["repo"],
        room: [820, 760, 640],
        note: `Bars are SciPy’s time over FrankenSciPy’s on a log scale; whiskers show the bootstrap 95% interval where the ledger gives one. The dashed line is the ledger’s 3× bar for a durable win. Rows span different days and machines, so compare direction and rough size.`,
        body: `<div class="sbc"><div class="sbc-chart"><svg class="sbc-svg" viewBox="0 0 ${chart.width} ${chart.height}" role="listbox" aria-label="${rows.length} same-run rows, from FrankenSciPy ${factor(best.ratio)} faster to SciPy ${factor(worst.ratio)} faster. Arrow keys move between rows.">${chart.svg.replace('aria-selected="false" tabindex="-1"', 'aria-selected="true" tabindex="0"')}</svg></div><aside class="sbc-panel" aria-label="The selected row"><div class="sbc-head">${first.head}</div><div class="sbc-body">${first.body}</div></aside></div>
${embed("speed-board", boardRows)}`,
      }) +
      deep(
        "Which rows are here, and which are not",
        `<p>A row qualifies only if FrankenSciPy and SciPy 1.17.1 were timed in the same invocation on the same machine; beating FrankenSciPy’s own older code does not count. The ledger marks some older fsci-stats, signal, cluster, interpolate, io and fft rows as unverified at the current commit, and they are left out, as is <code>root_many</code>, whose SciPy timing failed its own noise check.</p><p>A single scoreboard re-measured at one commit is in progress, tracked as frankenscipy-sw4p0.2.</p>`,
      ),
  });
}

/* ---------- The loop ---------- */
interface Track extends LoopCase {
  verdict: string;
  what: string;
  caption: string;
  say: string;
  source: string;
  /** The ledger's own text for each step, for the disclosure. */
  full: string[];
}
const STEP_NAMES = ["Baseline", "Profile", "One lever", "Prove", "Re-measure", "Decide"];
const tracks: Track[] = [
  {
    id: "kept",
    kept: true,
    verdict: "Kept",
    what: "Periodic sparse solve",
    before: 1 / 124.677,
    after: 84.155362,
    from: ["124.7×", "slower"],
    to: ["84.2×", "faster"],
    tokens: ["", "LU", "FFT", "32/32", "", "Keep"],
    tones: ["bad", "", "", "ok", "good", "good"],
    caption: "All 32 calls took the new route: 6.08 ms against SciPy’s 510.1 ms.",
    say: "Kept: from 124.7 times slower than SciPy to 84.2 times faster, across parity.",
    source: loopSources.kept.href,
    full: [
      "Public `spsolve` on a shifted periodic cuboid, one factor and solve per right-hand side: 124.7× slower than SciPy in the 2026-08-01 profile.",
      "The one-shot call took the general sparse factorization every time. The crate already had a recognizer for periodic grids and a Fourier plan; this path never used them.",
      "Reuse the periodic recognizer and Fourier plan inside `spsolve`, falling back to LU when the true residual is too large.",
      "The new route fired on 32 of 32 calls. Largest relative residual 2.1 × 10⁻¹², against SciPy’s 1.5 × 10⁻¹²; no component disagreed.",
      "6.08 ms against SciPy’s 510.1 ms on 2026-08-19: 84.2× faster. The 67.6× over the old code is recorded separately, as maintenance.",
      "Kept: the route ships, and the row joins the scoreboard above.",
    ],
  },
  {
    id: "reverted",
    kept: false,
    verdict: "Reverted",
    what: "Sparse addition",
    before: 12.0 / 192.5,
    after: 0.487824,
    from: ["16×", "slower"],
    to: ["2.05×", "slower"],
    tokens: ["", "tree", "1 pass", "exact", "", "Revert"],
    tones: ["bad", "", "", "ok", "bad", "bad"],
    caption: "7.8× faster than the old code, bit for bit the same, and still slower than SciPy.",
    say: "Reverted: from 16 times slower than SciPy to 2.05 times slower, short of parity.",
    source: loopSources.reverted.href,
    full: [
      "Adding two 1-million-entry COO matrices, 28,672 square: 192.5 ms, against SciPy’s 12.0 ms.",
      "The public addition cloned both operands and merged their entries through an ordered tree.",
      "Merge the two sorted operands in one linear pass instead of through the tree.",
      "The candidate, the old path and SciPy produced the same sparse matrix, every pointer, index and float bit for bit.",
      "24.6 ms: 7.8× faster than the old code, and still 2.05× slower than SciPy’s 12.0 ms. The gate requires beating SciPy.",
      "Reverted: the code is restored byte for byte in a new commit, so the attempt stays in the history and the result stays in the ledger.",
    ],
  },
];

function track(t: Track) {
  const d = drawLoop(t, 560);
  return `<div class="lp-case ${t.id}"><p class="lp-head"><span class="status ${t.kept ? "asserted" : "red"}">${t.verdict}</span><b>${escape(t.what)}</b><a class="txt" href="${t.source}">ledger</a></p><svg class="lp-svg" data-case="${t.id}" viewBox="0 0 ${d.width} ${d.height}" role="img" aria-label="${escape(t.say)}">${d.svg}</svg><p class="lp-cap">${copy(t.caption)}</p></div>`;
}

const loop = () =>
  section({
    id: "loop",
    eyebrow: "The optimization loop",
    title: "A speedup counts when it *beats SciPy*.",
    kicker: "Every claimed speedup runs the same six steps, and only beating SciPy in the same run counts.",
    more: ["The negative-evidence log", blob("docs/NEGATIVE_EVIDENCE.md")],
    body:
      figure({
        name: "speed-loop",
        todo: "Follow two real changes through the same six steps",
        kind: "example",
        source: ["repo"],
        room: [820, 800, 440],
        note: `Kept: [NEGATIVE_EVIDENCE.md](${loopSources.kept.href}), the loss profiled 2026-08-01 and the win measured 2026-08-19. Reverted: [perf_ledger_cc.md](${loopSources.reverted.href}), 2026-08-02.`,
        body: `<div class="lp">${tracks.map(track).join("")}</div>
${embed(
  "speed-loop",
  tracks.map(({ id, kept, before, after, from, to, tokens, tones }) => ({ id, kept, before, after, from, to, tokens, tones })),
)}`,
      }) +
      deep(
        "Every step as the ledger records it",
        `<div class="lt-full">${tracks
          .map(
            (t) =>
              `<div><p class="micro">${t.verdict} · ${escape(t.what)}</p><ol>${t.full.map((f, i) => `<li><b>${STEP_NAMES[i]}.</b> ${copy(f)}</li>`).join("")}</ol></div>`,
          )
          .join("")}</div><p>The decision is taken on the bootstrap-median interval, which must clear twice the noise of timing each side against itself. The kept change’s parity is in the [same entry](${loopSources.keptParity}), and the loss it closed [here](${loopSources.keptBefore}); the reverted change’s timings are [here](${loopSources.revertedTimes}).</p>`.replace(/\[(.+?)\]\((.+?)\)/g, '<a class="txt" href="$2">$1</a>'),
      ),
  });

export const renderSpeed = () => chapterOpen(speed) + board() + loop() + chapterClose;
