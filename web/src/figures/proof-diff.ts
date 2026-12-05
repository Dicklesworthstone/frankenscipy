/**
 * One real differential test, stepped through and then run: the eight cases of
 * diff_special_scaled_bessel.rs, SciPy's answers as recorded, FrankenSciPy's computed here, each
 * pair held to the test's own tolerance rule, `|fsci − SciPy| <= TOL · max(|SciPy|, 1)`.
 */
import { recorded } from "../client/data";
import { call, decode } from "../client/engine";
import { $, $$, embedded, exact, later, reduced, sci } from "./lib";
import { diffFrame, diffVerdict, flow, SOME_DIFFERENCE, type Step } from "./_proof-draw";

interface Case {
  case_id: string;
  function: string;
  order: number;
  z_re: number;
  z_im: number;
  re: number;
  im: number;
}
interface Result {
  id: string;
  rel: number;
  pass: boolean;
  error?: string;
}

/** The chart's scale: log10 of the difference over the scale, from 10^-20 to 10^-4. */
const LO = -20;
const HI = -4;
const complex = (re: number, im: number) => (im === 0 ? exact(re) : `${exact(re)} ${im < 0 ? "−" : "+"} ${exact(Math.abs(im))}i`);
const sup = (e: number) => String(e).replace("-", "⁻").replace(/\d/g, (k) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(k)]!);

export default async function mount(root: HTMLElement) {
  const { tol, steps, cases } = embedded<{ tol: number; steps: Step[]; cases: string[] }>(root, "proof-diff");
  const flowSvg = $<SVGSVGElement>(root, ".df-flow");
  const panels = $$(root, ".df-panel");
  const chart = $<SVGSVGElement>(root, "[data-chart]");
  const runButton = $<HTMLButtonElement>(root, "[data-run]");
  const verdict = $(root, "[data-verdict]");
  const ledger = $(root, "[data-ledger]");
  let on = 0;
  let results: Result[] = [];

  /**
   * The figure's width and its two drawings' widths, read together before either is written, so
   * that writing one does not make the next read lay the page out again. Both drawings are columns
   * of the figure, so their widths change only when the figure's does, and then the resize
   * observer reads them again and draws both; a step or a case drawn meanwhile uses them as read.
   */
  let width = 0;
  let flowWidth = 0;
  let chartWidth = 0;
  function measure() {
    width = Math.round(root.clientWidth);
    flowWidth = Math.max(280, Math.round(flowSvg.parentElement!.clientWidth));
    chartWidth = chart.parentElement!.clientWidth;
  }

  /* ---------- The five steps ---------- */
  function drawFlow() {
    const w = flowWidth;
    const f = flow(steps, w, on);
    const focused = flowSvg.contains(document.activeElement);
    flowSvg.setAttribute("viewBox", `0 0 ${w} ${f.height}`);
    flowSvg.innerHTML = f.svg;
    if (focused) flowSvg.querySelector<SVGGElement>(`[data-step="${on}"]`)?.focus();
  }
  const show = (i: number) => {
    on = i;
    panels.forEach((p, k) => p.classList.toggle("on", k === i));
    drawFlow();
  };
  root.classList.add("stepped");
  flowSvg.addEventListener("click", (e) => {
    const g = (e.target as Element).closest<SVGGElement>("[data-step]");
    if (g) show(Number(g.dataset.step));
  });
  flowSvg.addEventListener("keydown", (e) => {
    const d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
    if (d) {
      e.preventDefault();
      show((on + d + steps.length) % steps.length);
    } else if (e.key === "Home" || e.key === "End") {
      e.preventDefault();
      show(e.key === "Home" ? 0 : steps.length - 1);
    } else if (e.key === "Enter" || e.key === " ") {
      const g = (e.target as Element).closest<SVGGElement>("[data-step]");
      if (g) {
        e.preventDefault();
        show(Number(g.dataset.step));
      }
    }
  });

  /* ---------- The eight cases, against the tolerance ---------- */
  function drawChart(lit = results.length) {
    const { W, narrow, L, R, top, rowH, H } = diffFrame(chartWidth, cases.length);
    const x = (v: number) => L + ((W - L - R) * (Math.min(HI, Math.max(LO, Math.log10(v))) - LO)) / (HI - LO);
    const xt = x(tol);
    let g = `<rect class="df-fail" x="${xt}" y="${top - 8}" width="${W - R - xt}" height="${cases.length * rowH + 6}"/>`;
    for (let e = LO; e <= HI; e += 4) {
      const anchor = narrow && e === LO ? "start" : narrow && e === HI ? "end" : "middle";
      g += `<line class="grid" x1="${x(10 ** e)}" x2="${x(10 ** e)}" y1="${top - 8}" y2="${H - 26}"/><text class="df-ax" x="${x(10 ** e)}" y="${H - 10}" text-anchor="${anchor}">10${sup(e)}</text>`;
    }
    g += `<line class="df-tolline" x1="${xt}" x2="${xt}" y1="${top - 14}" y2="${H - 26}"/><text class="df-tolt" x="${xt - 6}" y="${top - 16}" text-anchor="end">tolerance ${sci(tol)}</text>`;
    cases.forEach((id, i) => {
      const y = top + i * rowH + (narrow ? 22 : 10);
      g += narrow
        ? `<text class="df-id" x="${L}" y="${y - 14}">${id}</text><line class="df-track" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/>`
        : `<text class="df-id" x="${L - 12}" y="${y + 4}" text-anchor="end">${id}</text><line class="df-track" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/>`;
      const r = results[i];
      if (!r || i >= lit) return;
      if (r.error !== undefined) {
        g += `<text class="df-err" x="${W - R}" y="${y + 4}" text-anchor="end">error</text>`;
        return;
      }
      const cx = r.rel === 0 ? L + 5 : x(r.rel);
      const label = r.rel === 0 ? "same bits" : sci(r.rel);
      const right = cx < W * 0.62;
      g += `<circle class="df-dot ${r.pass ? "ok" : "bad"}" cx="${cx}" cy="${y}" r="5.5"/><text class="df-v" x="${cx + (right ? 10 : -10)}" y="${y + 4}" text-anchor="${right ? "start" : "end"}">${label}</text>`;
    });
    chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
    chart.innerHTML = g;
  }

  /* ---------- SciPy's side, recorded ---------- */
  const rec = await recorded<{ cases: Case[] }>("proof-diff");
  const rows = new Map($$(root, "tr[data-case]").map((r) => [r.dataset.case!, r]));
  for (const c of rec.cases) {
    const row = rows.get(c.case_id);
    if (row) $(row, "[data-s]").textContent = complex(c.re, c.im);
  }

  /* ---------- FrankenSciPy's side, live ---------- */
  const wait = (ms: number) => new Promise((r) => setTimeout(r, reduced ? 0 : ms));
  // From 1000px the step's code sits beside the run (02-proof.css); below that it sits above it.
  const beside = matchMedia("(min-width: 1000px)");
  /**
   * Runs the eight cases, stepping the code through the steps they reach as they go. The run that
   * starts by itself steps only where the code sits beside it: in one column each step changes the
   * height of the code above the chart, which would move everything below under a reader who may be
   * scrolling past. A run the reader starts always steps.
   */
  async function run(byItself = false) {
    const step = (i: number) => {
      if (!byItself || beside.matches) show(i);
    };
    runButton.disabled = true;
    // The ledger keeps its line, unseen, while the cases run, so nothing below it moves when it is written.
    ledger.dataset.pending = "";
    // A run again clears the chart; the first run finds it clear already, as the mount drew it.
    if (results.length) {
      results = [];
      drawChart();
    }
    step(2);
    // The verdict keeps the room of the one the run will write, so the line does not grow when it does.
    const running = "Running fsci-special on the eight cases…";
    verdict.innerHTML = later(running, diffVerdict(true, cases.length, cases.length, SOME_DIFFERENCE));
    const reply = await call("proof.scaled_bessel", {
      cases: rec.cases.map(({ function: f, order, z_re, z_im }) => ({ function: f, order, z_re, z_im })),
    });
    if (!reply.ok) {
      verdict.textContent = `fsci-special did not answer: ${reply.error}`;
      runButton.disabled = false;
      return;
    }
    step(3);
    // One ledger arm per function, as the test declares them.
    const arms = new Map<string, { compared: number; failed: number; cases: number }>();
    let worst = 0;
    let passed = 0;
    for (const [k, c] of rec.cases.entries()) {
      const arm = arms.get(c.function) ?? { compared: 0, failed: 0, cases: 0 };
      arm.cases++;
      arms.set(c.function, arm);
      const v = reply.values[k] as { re?: unknown; im?: unknown; error?: string };
      const row = rows.get(c.case_id);
      if (v.error !== undefined) {
        results.push({ id: c.case_id, rel: Infinity, pass: false, error: v.error });
        if (row) $(row, "[data-f]").textContent = `error: ${v.error}`;
        arm.failed++;
        continue;
      }
      const re = decode(v.re);
      const im = decode(v.im);
      // The test's rule: scale = max(|expected|, 1); pass = |actual − expected| <= TOL·scale (NaN fails).
      const scale = Math.max(Math.hypot(c.re, c.im), 1);
      const diff = Math.hypot(re - c.re, im - c.im);
      const pass = diff <= tol * scale;
      arm.compared++;
      if (!pass) arm.failed++;
      else passed++;
      worst = Math.max(worst, diff / scale);
      results.push({ id: c.case_id, rel: diff / scale, pass });
      if (row) $(row, "[data-f]").textContent = complex(re, im);
    }
    const min = Math.min(...[...arms.values()].map((a) => a.cases));
    const ok = [...arms.values()].every((a) => a.compared >= min && a.failed === 0);
    const said = diffVerdict(ok, passed, rec.cases.length, sci(worst));
    // Now the run knows its own verdict, the unseen room takes its exact words.
    const room = verdict.querySelector(".later");
    if (room) room.innerHTML = said;
    for (let i = 1; i <= results.length; i++) {
      drawChart(i);
      await wait(110);
    }
    step(4);
    ledger.innerHTML =
      [...arms.entries()].map(([name, a]) => `<span>${name} <b>${a.compared}/${a.cases}</b></span>`).join("") +
      `<span class="${ok ? "ok-text" : "no-text"}">finish(${min}) ${ok ? "passes" : "fails"}</span>`;
    delete ledger.dataset.pending;
    verdict.innerHTML = said;
    runButton.disabled = false;
    runButton.lastChild!.textContent = "Run again";
  }
  runButton.addEventListener("click", () => void run());

  // The observer's first report finds the width the mount drew at, and draws nothing.
  new ResizeObserver(() => {
    if (!flowSvg.isConnected) return;
    if (Math.round(root.clientWidth) === width) return;
    measure();
    drawFlow();
    drawChart();
  }).observe(root);
  measure();
  drawFlow();
  drawChart();
  // Runs once by itself when the run's chart comes well into view, as the battery below does.
  const watch = new IntersectionObserver(
    (entries) => {
      if (!entries.some((e) => e.isIntersecting)) return;
      watch.disconnect();
      if (!runButton.disabled && !results.length) void run(true);
    },
    { rootMargin: "0px 0px -25% 0px", threshold: 0 },
  );
  watch.observe(chart);
}
