import { drawBoard, drawLoop, factor, type LoopCase } from "../figures/_speed-draw";
import { GROUPS, loopSources, rows, type Row } from "../figures/_speed-board";
import { blob, escape } from "../layout";
import { chapterClose, chapterOpen, copy, deep, embed, figure, hold, section, spell, type Chapter } from "../parts";

const find = (id: string) => {
  const r = rows.find((r) => r.id === id);
  if (!r) throw Error(`speed: no scoreboard row ${id}`);
  return r;
};
const best = rows[0]!;
const multistart = find("minimize-many");
const periodic = find("spsolve-periodic");
/** The ledger's bar for calling a win durable. */
const DURABLE = 3;
const durable = rows.filter((r) => r.ratio >= DURABLE).length;

export const speed: Chapter = {
  id: "speed",
  number: "06",
  label: "Performance",
  short: "Speed",
  colour: "#d9e22f",
  title: `Up to ${factor(best.ratio)} faster, *measured in the same run*.`,
  thesis: `FrankenSciPy and SciPy 1.17.1, timed in one invocation on one machine. Batched calls SciPy has no counterpart for, and solvers that spot structure in the problem, finish first by up to ${factor(best.ratio)}, and every number links to the ledger line that records it.`,
  facts: [
    [factor(best.ratio), `faster: \`${best.label}\`, ${best.size}`, "board"],
    [factor(multistart.ratio), `faster: \`${multistart.label}\`, ${multistart.size}`, "board"],
    [factor(periodic.ratio), "faster periodic `spsolve`, after one change", "loop"],
    [`${durable} of ${rows.length}`, `wins clear the ledger’s ${DURABLE}× bar for a durable win`, "board"],
  ],
  sections: [
    ["board", "The scoreboard"],
    ["loop", "How a speedup gets in"],
  ],
  blurb: `Same-run timings of FrankenSciPy against SciPy 1.17.1: ${factor(best.ratio)} faster for batched curve fits, ${factor(multistart.ratio)} for multistart BFGS, ${factor(periodic.ratio)} for periodic sparse solves.`,
  card: {
    headline: `Up to *${factor(best.ratio)} faster*, in the same run.`,
  },
};

/* ---------- The scoreboard ---------- */
/** 135.727 as "136", 4.8701 as "4.87": enough digits to tell an interval from its neighbour. */
const three = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2));

/** The one panel beside the chart: its top half sticks on a phone, its bottom half follows it. */
function panel(r: Row) {
  const head = `<p class="sbc-k"><span class="sbc-grp" data-g="${r.group}">${GROUPS[r.group]}</span><span class="num">${r.date}</span></p><p class="sbc-what"><code>${escape(r.label)}</code><small>${escape(r.size)}</small></p><p class="sbc-big win"><b class="num">${factor(r.ratio)}</b><span>faster than SciPy</span></p>`;
  const body = `<p>${copy(r.setup)}</p><p class="sbc-read">${copy(r.reading)}</p><p class="sbc-src">${r.ci ? `<span class="num">95% interval ${three(r.ci[0])}–${three(r.ci[1])}×</span>` : ""}<a class="txt" href="${r.href}">${escape(r.where)}</a></p>`;
  return { head, body };
}

const boardRows = rows.map((r) => ({
  short: r.short,
  ratio: r.ratio,
  ci: r.ci,
  say: `${r.label}, ${r.size}: ${factor(r.ratio)} faster than SciPy 1.17.1, measured ${r.date}.`,
  ...panel(r),
}));

function board() {
  const chart = drawBoard(boardRows, 880);
  const first = panel(rows[0]!);
  return section({
    id: "board",
    eyebrow: "Same-run ratios",
    title: `${spell(rows.length, true)} wins, *on one scale*.`,
    kicker: `Batched calls and structure-aware solvers lead the board. ${spell(durable, true)} of the ${spell(rows.length)} clear the ledger’s ${DURABLE}× bar for a durable win.`,
    more: ["The performance ledger", blob("docs/perf_ledger_cc.md")],
    body:
      figure({
        name: "speed-board",
        todo: "Pick a row to see what was timed and where it is recorded",
        kind: "repo",
        source: ["repo"],
        note: `Bars are SciPy’s time over FrankenSciPy’s on a log scale; whiskers show the bootstrap 95% interval where the ledger gives one. The dashed line is the ledger’s ${DURABLE}× bar for a durable win. Both sides of each row ran in the same invocation, on the same machine.`,
        body: `<div class="sbc"><div class="sbc-chart"><svg class="sbc-svg" viewBox="0 0 ${chart.width} ${chart.height}" role="listbox" aria-label="${rows.length} same-run wins over SciPy 1.17.1, from ${factor(best.ratio)} to ${factor(rows.at(-1)!.ratio)} faster. Arrow keys move between rows.">${chart.svg.replace('aria-selected="false" tabindex="-1"', 'aria-selected="true" tabindex="0"')}</svg></div><aside class="sbc-panel" aria-label="The selected row"><div class="sbc-head">${first.head}</div><div class="sbc-body">${first.body}</div></aside></div>
${embed("speed-board", boardRows)}`,
      }) +
      deep(
        "How a row gets on the board",
        `<p>FrankenSciPy and SciPy 1.17.1 timed in the same invocation on the same machine, with a bootstrap interval where the ledger gives one. Beating FrankenSciPy’s own older code does not count, and rows the ledger has not re-verified at the current commit stay off the board. Every row links to the line that records it.</p>`,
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
    after: periodic.ratio,
    from: ["124.7×", "slower"],
    to: ["84.2×", "faster"],
    tokens: ["", "LU", "FFT", "32/32", "", "Keep"],
    tones: ["bad", "", "", "ok", "good", "good"],
    caption: "All 32 calls took the new route: 6.08 ms against SciPy’s 510.1 ms, with answers matching SciPy’s.",
    say: "Kept: one change took spsolve on periodic grids from 124.7 times slower than SciPy to 84.2 times faster.",
    source: loopSources.kept,
    full: [
      "Public `spsolve` on a shifted periodic cuboid, one factor and solve per right-hand side: 124.7× slower than SciPy in the 2026-08-01 profile.",
      "The one-shot call took the general sparse factorization every time. The crate already had a recognizer for periodic grids and a Fourier plan; this path never used them.",
      "Reuse the periodic recognizer and Fourier plan inside `spsolve`, falling back to LU when the true residual is too large.",
      "The new route fired on 32 of 32 calls. Largest relative residual 2.1 × 10⁻¹², against SciPy’s 1.5 × 10⁻¹²; no component disagreed.",
      "6.08 ms against SciPy’s 510.1 ms on 2026-08-19: 84.2× faster, and 67.6× faster than the old code.",
      "Kept: the route ships, and the row joins the scoreboard above.",
    ],
  },
];

function track(t: Track) {
  const d = drawLoop(t, 560);
  return `<div class="lp-case ${t.id}"><p class="lp-head"><span class="status asserted">${t.verdict}</span><b>${escape(t.what)}</b><a class="txt" href="${t.source}">ledger</a></p><svg class="lp-svg" data-case="${t.id}" viewBox="0 0 ${d.width} ${d.height}" role="img" aria-label="${escape(t.say)}">${d.svg}</svg><p class="lp-cap">${copy(t.caption)}</p></div>`;
}

const loop = () =>
  section({
    id: "loop",
    layout: "split",
    eyebrow: "The optimization loop",
    title: "From 124.7× slower to *84.2× faster*.",
    kicker: "Every speedup runs the same six steps: baseline, profile, one lever, proof that the answers match, a same-run re-measure against SciPy, and the decision.",
    more: ["The optimization log", blob("docs/NEGATIVE_EVIDENCE.md")],
    body:
      figure({
        name: "speed-loop",
        todo: "Follow one change through the six steps",
        kind: "example",
        source: ["repo"],
        note: `Profiled 2026-08-01, re-measured 2026-08-19: [the ledger entry](${loopSources.kept}).`,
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
          .join("")}</div><p>The decision is taken on the bootstrap-median interval, which must clear twice the noise of timing each side against itself. The parity check is in the [same entry](${loopSources.keptParity}), and the starting profile [here](${loopSources.keptBefore}).</p>`.replace(/\[(.+?)\]\((.+?)\)/g, '<a class="txt" href="$2">$1</a>'),
      ),
  });

export const renderSpeed = () => {
  // The scoreboard and each change's path keep the height they are drawn at. A change is drawn as
  // wide as its card's clientWidth, padding (2rem) included, and shown inside the padding.
  hold({ fig: "speed-board", box: ".sbc-chart", drawing: ".sbc-svg", height: (w) => drawBoard(boardRows, w).height });
  for (const t of tracks) hold({ fig: "speed-loop", box: `.lp-case.${t.id}`, drawing: ".lp-svg", pad: 32, height: (w) => drawLoop(t, w).height });
  return chapterOpen(speed) + board() + loop() + chapterClose;
};
