/**
 * The decision surface of a fresh SolverPortfolio: the expected loss of each candidate action
 * against log10(rcond), the action it picks, and the posterior over condition states beneath,
 * from one engine call per structure. Lines and states are labelled where they are drawn.
 */
import { call, decodeAll } from "../client/engine";
import { $, failed, seg } from "./lib";
import { ACTION, ACTIONS, CENTRES, STATES, candidates, power, sup, type Action } from "./_casp-common";

interface Surface {
  logs: number[];
  posterior: number[][];
  losses: number[][];
  chosen: Action[];
}

/** The chart is drawn in CSS pixels at the width it is shown, so its text keeps its size on a phone. */
let W = 960;
let L = 56;
let R = 22;
const LOSS_TOP = 30;
const LOSS_BOT = 214;
const RIB_TOP = 224;
const RIB_H = 20;
const POST_TOP = 268;
const POST_BOT = 334;
const YMAX = 12;
const XMIN = -1;
const XMAX = -17;

const x = (lg: number) => L + ((W - L - R) * (lg - XMIN)) / (XMAX - XMIN);
const yl = (loss: number) => LOSS_BOT - ((LOSS_BOT - LOSS_TOP) * Math.min(loss, YMAX)) / YMAX;
const yp = (p: number) => POST_BOT - (POST_BOT - POST_TOP) * p;
const STRUCTURE: Record<string, string> = { general: "General", symmetric: "Symmetric", triangular: "Triangular", diagonal: "Diagonal" };
/** Dark text on the two light state colours, white on the two dark ones. */
const ON_STATE = ["#10140a", "#0b1a0f", "#fff", "#fff"];

/** A label on a dark chip, so lines and bands behind it do not run through the text. */
function chip(cx: number, cy: number, text: string, anchor: "start" | "end" | "middle", cls: string, per: number, colour?: string) {
  const w = text.length * per + 12;
  const x0 = anchor === "start" ? cx - 6 : anchor === "end" ? cx - w + 6 : cx - w / 2;
  return `<rect class="chip" x="${x0.toFixed(1)}" y="${(cy - 12.5).toFixed(1)}" width="${w.toFixed(1)}" height="17" rx="4"/><text class="${cls}" x="${cx.toFixed(1)}" y="${cy.toFixed(1)}" text-anchor="${anchor}"${colour ? ` style="fill:${colour}"` : ""}>${text}</text>`;
}

/** Spreads labels wanted at `ys` so no two are closer than `gap`, keeping their order. */
function spread(ys: number[], gap: number, lo: number, hi: number) {
  const order = ys.map((y, i) => [y, i] as const).sort((a, b) => a[0] - b[0]);
  const out = new Array<number>(ys.length);
  let prev = -Infinity;
  for (const [y, i] of order) {
    prev = Math.max(y, prev + gap, lo);
    out[i] = prev;
  }
  // Pushed past the bottom: shift the whole run back up.
  const over = Math.max(0, ...out) - hi;
  return over > 0 ? out.map((y) => y - over) : out;
}

export default async function mount(root: HTMLElement) {
  const svg = $<SVGSVGElement>(root, "svg");
  const plot = svg.parentElement as HTMLElement;
  const read = $(root, "[data-read]");
  const cache = new Map<string, Surface>();
  let current: { s: Surface; structure: string } | null = null;
  let at = -1;
  // The sample whose crosshair is drawn and announced, or -1 after a redraw or an unannounced one:
  // a pointer that stays on it has nothing new to draw.
  let said = -1;
  let token = 0;
  /**
   * The plot's width, rounded, when the chart was last drawn. The chart is a function of the
   * structure shown and this width, so the resize observer's report of the same width (the first
   * one comes just after the first drawing) draws nothing new and is skipped.
   */
  let lastWidth = 0;

  async function load(structure: string) {
    // A reply for a structure the reader has since moved past is dropped.
    const mine = ++token;
    if (!cache.has(structure)) {
      const reply = await call("casp.landscape", { structure, points: 321 });
      if (mine !== token) return;
      if (!reply.ok) {
        current = null;
        return failed(plot, reply.error);
      }
      cache.set(structure, {
        logs: decodeAll(reply.log10_rcond),
        posterior: (reply.posterior as unknown[][]).map((r) => decodeAll(r)),
        losses: (reply.losses as unknown[][]).map((r) => decodeAll(r)),
        chosen: reply.chosen,
      });
    }
    current = { s: cache.get(structure)!, structure: STRUCTURE[structure]! };
    // After a failed call the plot held only the message; a later answer puts the chart back.
    if (!svg.isConnected) plot.replaceChildren(svg);
    draw();
    point(at < 0 ? Math.round(current.s.logs.length * 0.38) : at);
  }

  function draw() {
    if (!current || !svg.isConnected) return;
    const { s, structure } = current;
    const cand = candidates(structure);
    const shown = plot.clientWidth;
    lastWidth = Math.round(shown);
    W = Math.max(300, Math.round(shown || 960));
    const narrow = W < 620;
    L = narrow ? 30 : 56;
    R = narrow ? 22 : 86;
    svg.setAttribute("viewBox", `0 0 ${W} ${POST_BOT + 48}`);
    let g = "";
    // Grid and axes.
    for (let v = 0; v <= YMAX; v += narrow ? 4 : 2)
      g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${yl(v)}" y2="${yl(v)}"/><text x="${L - 8}" y="${yl(v) + 4}" text-anchor="end">${v}</text>`;
    for (let e = -1; e >= -17; e -= narrow ? 4 : 2)
      g += `<line class="grid" x1="${x(e)}" x2="${x(e)}" y1="${LOSS_TOP}" y2="${POST_BOT}"/><text x="${x(e)}" y="${POST_BOT + 20}" text-anchor="middle">10${sup(e)}</text>`;
    if (!narrow) g += `<text x="${L - 40}" y="${(LOSS_TOP + LOSS_BOT) / 2}" transform="rotate(-90 ${L - 40} ${(LOSS_TOP + LOSS_BOT) / 2})" text-anchor="middle">expected loss, one LU = 1</text>`;
    g += `<text x="${W - R}" y="${POST_BOT + 42}" text-anchor="end">${narrow ? "rcond, worse to the right →" : "rcond estimate, worse conditioned to the right →"}</text>`;
    // The posterior, stacked, each state named where it peaks.
    const n = s.logs.length;
    let below = new Array(n).fill(0);
    STATES.forEach((st, k) => {
      const top = below.map((b, i) => b + s.posterior[i]![k]!);
      const up = s.logs.map((lg, i) => `${x(lg).toFixed(1)} ${yp(top[i]!).toFixed(1)}`);
      const down = s.logs.map((lg, i) => `${x(lg).toFixed(1)} ${yp(below[i]!).toFixed(1)}`).reverse();
      g += `<path class="band" fill="${st.colour}" opacity="0.8" d="M${up.join("L")}L${down.join("L")}Z"/>`;
      below = top;
    });
    // Each state named where it peaks; the two end states from the chart's edges inward.
    const roomy = W >= 760;
    STATES.forEach((st, k) => {
      const [bx, anchor] = k === 0 ? [L + 8, "start"] : k === 3 ? [W - R - 8, "end"] : [x(CENTRES[k]!), "middle"];
      g += `<text class="bandt" x="${bx}" y="${(POST_TOP + POST_BOT) / 2 + 4}" text-anchor="${anchor}" style="fill:${ON_STATE[k]}">${roomy ? st.name : narrow && k === 3 ? "Near-sing." : st.short}</text>`;
    });
    g += `<text class="ptxt" x="${L}" y="${POST_TOP - 8}">Posterior over condition states</text>`;
    // The chosen action, as a ribbon.
    let runStart = 0;
    for (let i = 1; i <= n; i++) {
      if (i < n && s.chosen[i] === s.chosen[runStart]) continue;
      const a = s.chosen[runStart]!;
      const x0 = x(s.logs[runStart]!);
      const x1 = i < n ? (x(s.logs[i - 1]!) + x(s.logs[i]!)) / 2 : x(s.logs[n - 1]!);
      const xa = runStart > 0 ? (x(s.logs[runStart - 1]!) + x0) / 2 : x0;
      g += `<rect x="${xa.toFixed(1)}" y="${RIB_TOP}" width="${(x1 - xa).toFixed(1)}" height="${RIB_H}" rx="4" fill="${ACTION[a].colour}"/>`;
      if (x1 - xa > 90) g += `<text x="${((xa + x1) / 2).toFixed(1)}" y="${RIB_TOP + 14}" text-anchor="middle" class="rib">picks ${ACTION[a].short}</text>`;
      runStart = i;
    }
    // Where the choice changes.
    for (let i = 1; i < n; i++) {
      if (s.chosen[i] === s.chosen[i - 1]) continue;
      const lg = (s.logs[i - 1]! + s.logs[i]!) / 2;
      // Labelled on whichever side of the line has room.
      const left = x(lg) > W * 0.62;
      g += `<line class="swl" x1="${x(lg)}" x2="${x(lg)}" y1="${LOSS_TOP - 6}" y2="${RIB_TOP + RIB_H}"/>`;
      g += chip(x(lg) + (left ? -10 : 10), LOSS_TOP + (narrow ? 30 : 10), `${ACTION[s.chosen[i - 1]!].short} → ${ACTION[s.chosen[i]!].short}${narrow ? "" : " at rcond"} ≈ ${power(10 ** lg, 2)}`, left ? "end" : "start", "swt", 6.6);
    }
    // Loss lines, each named at its left end; the SVD sits far above the scale.
    let svdMin = Infinity;
    let svdMax = -Infinity;
    const named: [Action, number][] = [];
    for (const a of cand) {
      const k = ACTIONS.indexOf(a);
      if (a === "SVDFallback") {
        for (const l of s.losses) {
          svdMin = Math.min(svdMin, l[k]!);
          svdMax = Math.max(svdMax, l[k]!);
        }
        continue;
      }
      const pts = s.logs.map((lg, i) => `${x(lg).toFixed(1)} ${yl(s.losses[i]![k]!).toFixed(1)}`);
      g += `<path class="ln" stroke="${ACTION[a].colour}" d="M${pts.join("L")}"/>`;
      named.push([a, narrow ? yl(s.losses[0]![k]!) - 7 : yl(s.losses[n - 1]![k]!) + 4]);
    }
    // Named past the right end where there is a margin for it; on a phone, on chips at the left.
    const ys = spread(
      named.map(([, y]) => y),
      narrow ? 19 : 15,
      LOSS_TOP + (narrow ? 22 : 4),
      LOSS_BOT + (narrow ? -4 : 4),
    );
    named.forEach(([a], i) => {
      g += narrow ? chip(L + 10, ys[i]!, ACTION[a].short, "start", "lname", 7.6, ACTION[a].colour) : `<text class="lname" x="${W - R + 10}" y="${ys[i]!.toFixed(1)}" style="fill:${ACTION[a].colour}">${ACTION[a].short}</text>`;
    });
    g += `<line x1="${L}" x2="${W - R}" y1="${LOSS_TOP - 14}" y2="${LOSS_TOP - 14}" stroke="${ACTION.SVDFallback.colour}" stroke-dasharray="6 5" stroke-width="2"/><text class="off" x="${W - R}" y="${LOSS_TOP - 20}" text-anchor="end">SVD: ${svdMin.toFixed(1)} to ${svdMax.toFixed(1)}, off the scale ↑</text>`;
    g += `<g data-cross></g><rect data-hit x="${L}" y="${LOSS_TOP - 20}" width="${W - L - R}" height="${POST_BOT - LOSS_TOP + 20}" fill="transparent"/>`;
    svg.innerHTML = g;
    said = -1;
    svg.querySelector("[data-hit]")!.addEventListener("pointermove", (e) => {
      if (!current) return;
      const box = svg.getBoundingClientRect();
      const vx = (((e as PointerEvent).clientX - box.left) / box.width) * W;
      const lg = XMIN + ((vx - L) / (W - L - R)) * (XMAX - XMIN);
      const i = Math.max(0, Math.min(current.s.logs.length - 1, Math.round(((lg - XMIN) / (XMAX - XMIN)) * (current.s.logs.length - 1))));
      if (i !== said) point(i, true);
    });
  }

  /** The crosshair: each line's value beside its dot, the rcond on top, the posterior's split below. */
  function point(i: number, announce = false) {
    if (!current || !svg.isConnected) return;
    const { s, structure } = current;
    at = Math.max(0, Math.min(s.logs.length - 1, i));
    const lg = s.logs[at]!;
    const cx = x(lg);
    const flip = cx > W - 150;
    const cand = candidates(structure).filter((a) => a !== "SVDFallback");
    const cross = svg.querySelector("[data-cross]")!;
    const dots = cand.map((a) => [a, s.losses[at]![ACTIONS.indexOf(a)]!] as const);
    const ys = spread(
      dots.map(([, l]) => yl(l) + 4),
      18,
      LOSS_TOP + 10,
      LOSS_BOT + 4,
    );
    const post = s.posterior[at]!.map((p, k) => (p > 0.0005 ? `${STATES[k]!.short} ${(p * 100).toFixed(0)}%` : "")).filter(Boolean).join(" · ");
    const pick = s.chosen[at]!;
    const side = flip ? "end" : "start";
    cross.innerHTML =
      `<line class="cross" x1="${cx}" x2="${cx}" y1="${LOSS_TOP - 6}" y2="${POST_BOT + 6}"/>` +
      dots.map(([a, l]) => `<circle class="dot" cx="${cx}" cy="${yl(l)}" r="${a === pick ? 6 : 4.5}" fill="${ACTION[a].colour}"/>`).join("") +
      dots.map(([a, l], k) => chip(cx + (flip ? -12 : 12), ys[k]!, `${ACTION[a].short} ${l.toFixed(2)}`, side, `cval${a === pick ? " pick" : ""}`, 7, ACTION[a].colour)).join("") +
      chip(cx + (flip ? -10 : 10), POST_TOP + 15, post, side, "cval post", 6.3) +
      chip(Math.max(L + 40, Math.min(W - R - 40, cx)), POST_BOT + 20, `rcond ${power(10 ** lg, 2)}`, "middle", "cval axis", 6.9);
    if (announce) read.textContent = `rcond ${power(10 ** lg, 2)}: picks ${ACTION[pick].short}. ${dots.map(([a, l]) => `${ACTION[a].short} ${l.toFixed(3)}`).join(", ")}. ${post}.`;
    said = announce ? at : -1;
  }

  svg.setAttribute("tabindex", "0");
  svg.addEventListener("keydown", (e) => {
    if (!current) return;
    const step = e.shiftKey ? 20 : 4;
    if (e.key === "ArrowRight") point(at + step, true);
    else if (e.key === "ArrowLeft") point(at - step, true);
    else return;
    e.preventDefault();
  });

  seg(root, "structure", (v) => void load(v));
  new ResizeObserver(() => {
    // After a failed load the chart's container holds the message, and the chart is gone.
    if (!svg.isConnected) return;
    const w = Math.round(plot.clientWidth);
    if (!current || w === lastWidth) return;
    lastWidth = w;
    draw();
    point(at);
  }).observe(plot);
  await load("diagonal");
}
