/**
 * A minimizer on Rosenbrock's valley, run here by fsci-opt with its iterates and evaluation points,
 * over SciPy 1.17.1's recorded path from the textbook start and the native build's.
 */
import { call } from "../client/engine";
import { recorded } from "../client/data";
import { $, $$, failed, fit, sci, seg, sig, viridis } from "./lib";
import { floats, n, sameBits, verdicts, versus, type Verdict } from "./_ports-common";
import { escape } from "./_ports-escape";

interface Result {
  x: number[];
  fun: number;
  success: boolean;
  message: string;
  nit: number;
  nfev: number;
  path: number[][];
}
const X0: [number, number] = [-1.2, 1];
const DOMAIN = { x0: -2, x1: 2, y0: -1, y1: 3 };
const V = 400;

/** The function both sides minimize, with the same operations as engine/src/ports.rs. */
const rosen = (x: number, y: number) => {
  const t1 = y - x * x;
  const t2 = 1 - x;
  return 100 * (t1 * t1) + t2 * t2;
};
const vx = (x: number) => ((x - DOMAIN.x0) / (DOMAIN.x1 - DOMAIN.x0)) * V;
const vy = (y: number) => ((DOMAIN.y1 - y) / (DOMAIN.y1 - DOMAIN.y0)) * V;
const pair = (p: number[]) => `(${sig(p[0]!, 3)}, ${sig(p[1]!, 3)})`;
const pts = (path: number[][]) => path.map((p) => `${vx(p[0]!).toFixed(2)},${vy(p[1]!).toFixed(2)}`).join(" ");

/** A run as the engine replies with it, or as the native recording holds it, with its numbers decoded. */
export const liveOf = (reply: any) => ({
  ...reply,
  x: Array.from(floats(reply.x)),
  fun: Number(reply.fun),
  path: (reply.path as unknown[][]).map((p) => Array.from(floats(p))),
  evals: ((reply.evals ?? []) as unknown[][]).map((p) => Array.from(floats(p))),
}) as Result & { evals: number[][]; evals_total: number };
type Live = ReturnType<typeof liveOf>;

/**
 * The read-outs and the solver's message for a run started at `start`, with SciPy's numbers beside
 * them when it started where SciPy's recorded run did. The build writes them for the first run,
 * unseen, so the side panel keeps their room.
 */
export function optimizeReads(live: Live, scipy: Result | undefined, start: number[]) {
  return {
    x0: pair(start),
    nit: n(live.nit) + (scipy && scipy.nit >= 0 ? versus(live.nit === scipy.nit, n(scipy.nit)) : ""),
    nfev: n(live.nfev) + (scipy ? versus(live.nfev === scipy.nfev, n(scipy.nfev)) : ""),
    x: `(${sig(live.x[0]!, 6)}, ${sig(live.x[1]!, 6)})`,
    fun: sci(live.fun, 3),
    msg: `<span>“${escape(live.message)}”</span>`,
  };
}

/**
 * What the run shares with SciPy's, as chips that each state one agreement. The paths are what
 * each library passed to `callback`, x0 first; a comparison that does not hold is left to the
 * read-outs, which put SciPy's numbers beside this tab's. Away from SciPy's start there is only
 * the run's own outcome. `nativePath` is the same method's path from the native build.
 */
export function optimizeVerdicts(live: Live, scipy: Result | undefined, nativePath: unknown[][], ms: number) {
  const v: Verdict[] = [];
  if (!scipy) v.push({ tone: "info", html: live.success ? `<b>Converged</b> in ${n(live.nit)} iterations` : `<b>Stopped</b> after ${n(live.nfev)} evaluations` });
  else {
    const same = sameBits(live.path.flat(), scipy.path.flat());
    const iterates = live.path.length - 1;
    const endSame = live.x.every((x, i) => Object.is(x, scipy.x[i]));
    if (same.all) v.push({ tone: "ok", html: `<b>Path</b> all ${n(iterates)} iterates carry SciPy’s exact bits` });
    else if (Math.floor(same.first / 2) >= 2) {
      const k = Math.floor(same.first / 2) - 1;
      v.push({ tone: "ok", html: `<b>Path</b> SciPy’s exact bits for the first ${k === 1 ? "iterate" : `${n(k)} iterates`}` });
    }
    const nitKnown = scipy.nit >= 0;
    if (live.nfev === scipy.nfev && (!nitKnown || live.nit === scipy.nit))
      v.push({ tone: "ok", html: `<b>Counts</b> SciPy’s: ${nitKnown ? `${n(live.nit)} iterations, ` : ""}${n(live.nfev)} evaluations` });
    if (endSame) v.push({ tone: "ok", html: "<b>End</b> SciPy’s exact point" });
    else if (live.success && scipy.success) {
      const d = Math.hypot(live.x[0]! - scipy.x[0]!, live.x[1]! - scipy.x[1]!);
      v.push({ tone: "ok", html: `<b>End</b> both converge, ${sci(d, 1)} apart` });
    } else if (!live.success && !scipy.success && live.message === scipy.message) {
      v.push({ tone: "ok", html: "<b>Stop</b> the same limit as SciPy" });
    }
    if (sameBits(live.path.flat(), floats(nativePath.flat())).all) v.push({ tone: "ok", html: "<b>Native arm64</b> the same path, bit for bit" });
  }
  v.push({ tone: "info", html: `${n(live.evals_total)} function calls in ${ms.toFixed(1)} ms` });
  return v;
}

export default async function mount(root: HTMLElement) {
  const map = $(root, "[data-map]");
  const canvas = $<HTMLCanvasElement>(root, "[data-canvas]");
  const svg = $<SVGSVGElement>(root, "[data-svg]");
  const list = $(root, "[data-verdicts]");
  const msg = $(root, "[data-msg]");
  const reset = $<HTMLButtonElement>(root, "[data-reset]");
  const reads = Object.fromEntries($$(root, "[data-r]").map((d) => [d.dataset.r!, d]));

  const [rec, nat] = await Promise.all([recorded<{ runs: Record<string, Result> }>("ports-minimize"), recorded<any>("ports-native")]);

  /* ---------- The map: log10(1 + f) in bands, darkened so the paths stand out ---------- */
  const BAND = 0.25;
  const TOP = Math.log10(1 + rosen(-2, -1));
  const shade = (band: number) => {
    const m = viridis(Math.min(1, (band * BAND) / TOP)).match(/\d+/g)!.map(Number);
    return m.map((c) => Math.round(c * 0.5 + 6));
  };
  fit(canvas, () => {
    const ctx = canvas.getContext("2d")!;
    const W = canvas.width;
    const H = canvas.height;
    const img = ctx.createImageData(W, H);
    // Half a million pixels on a phone: the pixel array, each column's x and each band's colour are
    // looked up once, outside the loops, and every pixel gets the same arithmetic as before.
    const data = img.data;
    const bands = new Int16Array(W * H);
    const xs = new Float64Array(W);
    for (let i = 0; i < W; i++) xs[i] = DOMAIN.x0 + ((i + 0.5) / W) * (DOMAIN.x1 - DOMAIN.x0);
    for (let j = 0; j < H; j++) {
      const y = DOMAIN.y1 - ((j + 0.5) / H) * (DOMAIN.y1 - DOMAIN.y0);
      const row = j * W;
      for (let i = 0; i < W; i++) bands[row + i] = Math.floor(Math.log10(1 + rosen(xs[i]!, y)) / BAND);
    }
    // Bands are small whole numbers (0 to 13 on this domain), so an array indexed by band holds the colours.
    const shades: number[][] = [];
    for (let j = 0; j < H; j++) {
      const row = j * W;
      for (let i = 0; i < W; i++) {
        const p = row + i;
        const b = bands[p]!;
        const c = (shades[b] ??= shade(b));
        // A contour wherever the band changes from the pixel to its right or below.
        const edge = (i + 1 < W && bands[p + 1] !== b) || (j + 1 < H && bands[p + W] !== b);
        const k = p * 4;
        const lift = edge ? 34 : 0;
        data[k] = c[0]! + lift;
        data[k + 1] = c[1]! + lift;
        data[k + 2] = c[2]! + lift;
        data[k + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  });
  svg.setAttribute("viewBox", `0 0 ${V} ${V}`);

  /* ---------- Running ---------- */
  let method = "nelder-mead";
  let start: [number, number] = [...X0];
  let busy = false;
  let queued = false;
  // A drag asks for a run from the next animation frame; `again` marks a frame that found a run
  // still going, so the next frame after that run ends starts one from the newest start.
  let frame = 0;
  let again = false;
  const atDefault = () => start[0] === X0[0] && start[1] === X0[1];

  function draw(live: Result & { evals: number[][] }) {
    const scipy = atDefault() ? rec.runs[method] : undefined;
    const parts = [
      `<defs><clipPath id="po-clip"><rect width="${V}" height="${V}"/></clipPath></defs><g clip-path="url(#po-clip)">`,
      `<g class="po-min"><circle cx="${vx(1)}" cy="${vy(1)}" r="5"/><text x="${vx(1) + 9}" y="${vy(1) + 4}">(1, 1)</text></g>`,
      `<g class="po-evals">${live.evals.map((p) => `<circle cx="${vx(p[0]!).toFixed(1)}" cy="${vy(p[1]!).toFixed(1)}" r="1.3"/>`).join("")}</g>`,
    ];
    if (scipy) {
      parts.push(`<polyline class="po-scipy" points="${pts(scipy.path)}"/>`);
      parts.push(`<g class="po-scipy-dots">${scipy.path.map((p) => `<circle cx="${vx(p[0]!).toFixed(2)}" cy="${vy(p[1]!).toFixed(2)}" r="3.4"/>`).join("")}</g>`);
    }
    parts.push(`<polyline class="po-path" points="${pts(live.path)}"/>`);
    parts.push(`<g class="po-dots">${live.path.map((p) => `<circle cx="${vx(p[0]!).toFixed(2)}" cy="${vy(p[1]!).toFixed(2)}" r="2"/>`).join("")}</g>`);
    const end = live.path.at(-1)!;
    parts.push(`<circle class="po-start" cx="${vx(start[0])}" cy="${vy(start[1])}" r="7"/><circle class="po-end" cx="${vx(end[0]!)}" cy="${vy(end[1]!)}" r="4"/></g>`);
    svg.innerHTML = parts.join("");
  }

  function report(live: Live, ms: number) {
    const scipy = atDefault() ? rec.runs[method] : undefined;
    const r = optimizeReads(live, scipy, start);
    reads.x0!.textContent = r.x0;
    reads.nit!.innerHTML = r.nit;
    reads.nfev!.innerHTML = r.nfev;
    reads.x!.textContent = r.x;
    reads.fun!.textContent = r.fun;
    msg.innerHTML = r.msg;
    reset.hidden = atDefault();
    verdicts(list, optimizeVerdicts(live, scipy, nat.minimize[method].path, ms));
  }

  async function run() {
    if (busy) {
      queued = true;
      return;
    }
    busy = true;
    const reply = await call("ports.minimize", { method, x0: start });
    busy = false;
    if (!reply.ok) {
      list.innerHTML = "";
      failed(list, `fsci-opt did not answer: ${reply.error}`);
    } else {
      const live = liveOf(reply);
      draw(live);
      report(live, reply.ms);
      map.dataset.live = "";
    }
    if (queued) {
      queued = false;
      again = false;
      void run();
    } else if (again) {
      again = false;
      soon();
    }
  }
  /**
   * Runs from the next animation frame. A drag can move the start many times while one run goes
   * on; this keeps a single run in flight and starts the next one a frame after the last ends, so
   * the map redraws at most once a frame and the newest start is always the one that runs.
   */
  function soon() {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      if (busy) again = true;
      else void run();
    });
  }

  seg(root, "method", (m) => {
    method = m;
    void run();
  });
  reset.addEventListener("click", () => {
    start = [...X0];
    void run();
  });

  /*
   * Pointing. A mouse or a pen drags the start from the moment it goes down. A finger is left to
   * the browser for vertical scrolling (`touch-action: pan-y` in 04-ports.css), so a swipe over the
   * map scrolls the page instead of re-running the minimizer under it. A tap sets the start, and a
   * drag that begins sideways, which the browser leaves to the page, moves it as a mouse does. On a
   * touch screen the browser applies the same rule to a pen, so a pen stroke that begins up or
   * down may scroll the page after setting the start where the pen touched.
   */
  const SLOP = 10;
  // The map's rectangle is read at every event, not kept for a whole drag: the figure slides in
  // when it is revealed, which moves the map without any scroll or resize to say so.
  const place = (event: PointerEvent) => {
    const box = map.getBoundingClientRect();
    const fx = (event.clientX - box.left) / box.width;
    const fy = (event.clientY - box.top) / box.height;
    if (fx < 0 || fx > 1 || fy < 0 || fy > 1) return false;
    const round = (v: number) => Math.round(v * 100) / 100;
    start = [round(DOMAIN.x0 + fx * (DOMAIN.x1 - DOMAIN.x0)), round(DOMAIN.y1 - fy * (DOMAIN.y1 - DOMAIN.y0))];
    return true;
  };
  const end = () => {
    dragging = false;
    finger = null;
  };
  let dragging = false;
  // A finger that is down and not yet known to be a tap or a sideways drag.
  let finger: { id: number; x: number; y: number } | null = null;
  map.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "touch") {
      if (e.isPrimary) finger = { id: e.pointerId, x: e.clientX, y: e.clientY };
      return;
    }
    dragging = true;
    map.setPointerCapture(e.pointerId);
    if (place(e)) void run();
  });
  map.addEventListener("pointermove", (e) => {
    if (!dragging && finger?.id === e.pointerId) {
      const dx = Math.abs(e.clientX - finger.x);
      if (dx <= SLOP || dx <= Math.abs(e.clientY - finger.y)) return;
      dragging = true;
    }
    if (dragging && place(e)) soon();
  });
  map.addEventListener("pointerup", (e) => {
    const tap = !dragging && finger?.id === e.pointerId && Math.hypot(e.clientX - finger.x, e.clientY - finger.y) <= SLOP;
    end();
    if (tap && place(e)) void run();
  });
  // The browser took the touch for a scroll or a pinch: the start stays where it was.
  map.addEventListener("pointercancel", end);
  map.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 0.5 : 0.1;
    const keys: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] };
    const d = keys[e.key];
    if (!d) return;
    e.preventDefault();
    const clamp = (v: number, lo: number, hi: number) => Math.round(Math.min(hi, Math.max(lo, v)) * 100) / 100;
    start = [clamp(start[0] + d[0], DOMAIN.x0, DOMAIN.x1), clamp(start[1] + d[1], DOMAIN.y0, DOMAIN.y1)];
    void run();
  });

  await run();
}
