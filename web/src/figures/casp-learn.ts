/**
 * The portfolio learning from LU's outcomes at one rcond: every change replays the whole list of
 * recorded outcomes into a fresh SolverPortfolio (fsci-runtime) and reads its ranking after each.
 * The chart carries the readouts: the current choice, the tally, and where the ranking flips.
 */
import { call, decode, decodeAll } from "../client/engine";
import { $, $$, failed, reduced } from "./lib";
import { ACTION, type Action } from "./_casp-common";

type Ev = "inaccurate" | "ok";
interface Step {
  chosen: Action;
  lu: number;
  qr: number;
  failures: number;
  trials: number;
}

const EXAMPLE: Ev[] = ["inaccurate", "inaccurate", "ok", "ok", "ok", "ok"];
const RCOND = 1e-3;
/** Drawn in CSS pixels at the width it is shown, so its text keeps its size on a phone. */
let W = 640;
let L = 44;
const TOP = 52;
/** At most this many outcomes, so each keeps a mark of its own on a phone. */
const MOST = 24;
const BOT = 236;
const YMIN = 0.8;
const YMAX = 3.6;
const COUNT = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
const count = (k: number) => COUNT[k] ?? String(k);

export default async function mount(root: HTMLElement) {
  const svg = $<SVGSVGElement>(root, "svg");
  const plot = svg.parentElement as HTMLElement;
  const story = $(root, "[data-story]");
  const buttons = $$<HTMLButtonElement>(root, ".lr-bar button");
  let events: Ev[] = [...EXAMPLE];
  let token = 0;
  let playing = 0;
  let touched = false;

  async function run() {
    const mine = ++token;
    const reply = await call("casp.learn", { rcond: RCOND, events });
    if (mine !== token) return;
    // Only the chart gives way to the message, so the buttons stay to try again.
    if (!reply.ok) return failed(plot, reply.error);
    if (!svg.isConnected) plot.replaceChildren(svg);
    const steps: Step[] = (reply.steps as any[]).map((s) => {
      const l = decodeAll(s.losses);
      return { chosen: s.chosen, lu: l[0]!, qr: l[1]!, failures: decode(s.lu_failures), trials: decode(s.lu_trials) };
    });
    draw(steps);
  }

  /** When QR first takes over, and when LU comes back, read from the steps. */
  function flips(steps: Step[]) {
    const away = steps.findIndex((s) => s.chosen !== "DirectLU");
    const back = away < 0 ? -1 : steps.findIndex((s, i) => i > away && s.chosen === "DirectLU");
    return { away, back };
  }

  function tell(steps: Step[]) {
    const { away, back } = flips(steps);
    if (!events.length) return "No outcomes recorded: the calibrated losses alone rank LU first, as on every general matrix.";
    if (away < 0) return `LU is still ranked first after ${events.length} recorded outcome${events.length === 1 ? "" : "s"}.`;
    const misses = events.slice(0, away).filter((e) => e !== "ok").length;
    let text = `After ${count(misses)} miss${misses === 1 ? "" : "es"}, QR’s expected loss (${steps[away]!.qr.toFixed(3)}) drops below LU’s (${steps[away]!.lu.toFixed(3)}) and QR is ranked first.`;
    if (back > 0) {
      const passes = events.slice(away, back).filter((e) => e === "ok").length;
      text += ` LU takes first place back after ${count(passes)} more pass${passes === 1 ? "" : "es"}.`;
    }
    return text;
  }

  let last: Step[] = [];
  /** The plot's width when the chart was last drawn, as the resize observer reads it. */
  let lastWidth = 0;
  function draw(steps: Step[]) {
    last = steps;
    const shown = plot.clientWidth;
    lastWidth = Math.round(shown);
    W = Math.max(280, Math.round(shown || 640));
    const narrow = W < 480;
    L = narrow ? 32 : 44;
    svg.setAttribute("viewBox", `0 0 ${W} ${BOT + 40}`);
    const end = steps.at(-1)!;
    const value = (v: number) => (v >= 10 ? v.toFixed(1) : v.toFixed(2));
    // The right margin holds the two lines' names and values, however wide those get.
    const R = Math.max(58, 16 + 7.4 * Math.max(`LU ${value(end.lu)}`.length, `QR ${value(end.qr)}`.length));
    const n = Math.max(8, steps.length - 1);
    const x = (i: number) => L + ((W - L - R) * i) / n;
    const step = x(1) - x(0);
    const y = (v: number) => BOT - ((BOT - TOP) * (Math.min(YMAX, Math.max(YMIN, v)) - YMIN)) / (YMAX - YMIN);
    let g = "";
    for (let v = 1; v <= 3.5; v += 0.5) g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/>${v % 1 ? "" : `<text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`}`;
    // The choice after each event, as a tinted column behind the lines.
    steps.forEach((s, i) => {
      const a = i === 0 ? x(0) - (x(1) - x(0)) / 2 : (x(i - 1) + x(i)) / 2;
      const b = i === steps.length - 1 ? x(i) + (x(1) - x(0)) / 2 : (x(i) + x(i + 1)) / 2;
      g += `<rect x="${Math.max(L, a).toFixed(1)}" y="${TOP - 8}" width="${(b - Math.max(L, a)).toFixed(1)}" height="${BOT - TOP + 8}" fill="${ACTION[s.chosen].colour}" opacity="0.09"/>`;
    });
    // Each recorded outcome along the foot; with many on a narrow chart, the marks shrink to fit.
    const rr = Math.min(10, step / 2 - 0.5);
    events.forEach((e, k) => {
      const ok = e === "ok";
      const glyph = rr >= 6 ? `<text class="ev" y="4" text-anchor="middle" style="fill:${ok ? "#5fd38d" : "#ff6b81"}">${ok ? "✓" : "✕"}</text>` : "";
      g += `<g transform="translate(${x(k + 1)} ${BOT + 22})"><circle r="${rr.toFixed(1)}" fill="${ok ? "rgb(95 211 141 / 0.16)" : "rgb(255 107 129 / 0.16)"}"${glyph ? "" : ` stroke="${ok ? "#5fd38d" : "#ff6b81"}"`}/>${glyph}</g>`;
    });
    // "fresh" sits under the first column, or ends there when the outcomes crowd it.
    g += `<text x="${(rr >= 9 ? x(0) : x(0) + 4).toFixed(1)}" y="${BOT + 26}" text-anchor="${rr >= 9 ? "middle" : "end"}">fresh</text>`;
    // Where the ranking flips, flagged above the plot; the second flag's name moves clear of the first's.
    const { away, back } = flips(steps);
    let taken = -Infinity;
    const flag = (i: number, text: string, colour: string) => {
      const fx = x(i);
      const tw = text.length * 6.6;
      const left = Math.min(W - 2 - tw, Math.max(L, fx - tw / 2, taken + 10));
      taken = left + tw;
      return `<line class="flag" x1="${fx}" x2="${fx}" y1="${TOP - 8}" y2="${BOT}" stroke="${colour}"/><text class="flagt" x="${left.toFixed(1)}" y="${TOP - 14}" style="fill:${colour}">${text}</text>`;
    };
    if (away > 0) g += flag(away, "QR first", ACTION.PivotedQR.colour);
    if (back > 0) g += flag(back, "LU back", ACTION.DirectLU.colour);
    // The two lines, each named at its end; the dots shrink when the steps crowd.
    const k = Math.min(1, step / 18);
    for (const [key, a] of [["qr", "PivotedQR"], ["lu", "DirectLU"]] as const) {
      const c = ACTION[a].colour;
      const pts = steps.map((s, i) => `${x(i).toFixed(1)} ${y(s[key]).toFixed(1)}`);
      g += `<path class="ln" stroke="${c}" d="M${pts.join("L")}"/>`;
      g += steps.map((s, i) => `<circle cx="${x(i).toFixed(1)}" cy="${y(s[key]).toFixed(1)}" r="${Math.max(2, (s.chosen === a ? 5.5 : 3.5) * k).toFixed(1)}" fill="${s.chosen === a ? c : "#05080c"}" stroke="${c}" stroke-width="${k < 0.6 ? 1.5 : 2}"/>`).join("");
      const above = key === "lu" ? end.lu > end.qr : end.qr >= end.lu;
      g += `<text class="ptxt" x="${(x(steps.length - 1) + 10).toFixed(1)}" y="${y(end[key]) + (above ? -6 : 14)}" style="fill:${c}">${ACTION[a].short} ${value(end[key])}</text>`;
    }
    // The readouts, in the chart's top band: the tally on the left, the choice on the right.
    const c = ACTION[end.chosen];
    g += `<text class="tally" x="${L}" y="16">LU at 10⁻³ <tspan class="no-f">${end.failures} ✕</tspan>  <tspan class="ok-f">${end.trials - end.failures} ✓</tspan></text>`;
    g += `<text class="now" x="${W - 2}" y="17" text-anchor="end"><tspan class="nowl">${narrow ? "picks " : "next pick "}</tspan><tspan style="fill:${c.colour}">${c.short}</tspan></text>`;
    if (!narrow) g += `<text x="${L - 34}" y="${(TOP + BOT) / 2}" transform="rotate(-90 ${L - 34} ${(TOP + BOT) / 2})" text-anchor="middle">expected loss</text>`;
    svg.innerHTML = g;
    const said = tell(steps);
    svg.setAttribute("aria-label", `Expected loss of LU and QR at rcond 10^-3 over ${events.length} recorded outcomes; the portfolio now ranks ${c.short} first. ${said}`);
    if (touched) story.textContent = said;
  }

  function stop() {
    clearTimeout(playing);
    playing = 0;
  }
  for (const b of buttons) {
    b.addEventListener("click", () => {
      touched = true;
      if (b.dataset.ev) {
        stop();
        if (events.length >= MOST) return;
        events.push(b.dataset.ev as Ev);
      } else if ("reset" in b.dataset) {
        stop();
        events = [];
      } else if ("play" in b.dataset) {
        stop();
        if (reduced) {
          events = [...EXAMPLE];
        } else {
          events = [];
          let k = 0;
          const next = () => {
            if (k >= EXAMPLE.length) return void (playing = 0);
            events.push(EXAMPLE[k++]!);
            void run();
            playing = window.setTimeout(next, 750);
          };
          playing = window.setTimeout(next, 350);
        }
      }
      void run();
    });
  }
  // The first report finds the width the first run drew at.
  new ResizeObserver(() => {
    // After a failed load the plot holds the message, and the chart is gone.
    if (!svg.isConnected) return;
    if (!last.length || Math.round(plot.clientWidth) === lastWidth) return;
    draw(last);
  }).observe(plot);
  await run();
}
