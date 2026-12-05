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
const HYPOT = new Set(["slsqp", "cobyla"]);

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
    const bands = new Int16Array(W * H);
    for (let j = 0; j < H; j++) {
      const y = DOMAIN.y1 - ((j + 0.5) / H) * (DOMAIN.y1 - DOMAIN.y0);
      for (let i = 0; i < W; i++) {
        const x = DOMAIN.x0 + ((i + 0.5) / W) * (DOMAIN.x1 - DOMAIN.x0);
        bands[j * W + i] = Math.floor(Math.log10(1 + rosen(x, y)) / BAND);
      }
    }
    const cache = new Map<number, number[]>();
    for (let j = 0; j < H; j++) {
      for (let i = 0; i < W; i++) {
        const b = bands[j * W + i]!;
        if (!cache.has(b)) cache.set(b, shade(b));
        const c = cache.get(b)!;
        // A contour wherever the band changes from the pixel to its right or below.
        const edge = (i + 1 < W && bands[j * W + i + 1] !== b) || (j + 1 < H && bands[(j + 1) * W + i] !== b);
        const k = (j * W + i) * 4;
        const lift = edge ? 34 : 0;
        img.data[k] = c[0]! + lift;
        img.data[k + 1] = c[1]! + lift;
        img.data[k + 2] = c[2]! + lift;
        img.data[k + 3] = 255;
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

  /** What the two callbacks saw. The paths are what each library passed to `callback`, x0 first. */
  function pathVerdict(live: Result, scipy: Result): Verdict {
    const same = sameBits(live.path.flat(), scipy.path.flat());
    const calls = live.path.length - 1;
    const theirs = scipy.path.length - 1;
    if (same.all) return { tone: "ok", html: `<b>Path</b> all ${n(calls)} iterates SciPy’s bits`, detail: `All ${n(calls)} iterates the callback saw carry exactly SciPy’s bits.` };
    if (method === "powell" && live.nfev === scipy.nfev && live.x.every((v, i) => v === scipy.x[i])) {
      return {
        tone: "info",
        html: "<b>Path</b> callbacks see different points",
        detail:
          "SciPy calls Powell’s callback after the sweep of line searches, before the extrapolation step; fsci-opt calls it at the start of the next iteration. The final point and both counts carry SciPy’s exact values.",
      };
    }
    let gap = 0;
    for (let i = 0; i < Math.min(live.path.length, scipy.path.length); i++) {
      gap = Math.max(gap, Math.hypot(live.path[i]![0]! - scipy.path[i]![0]!, live.path[i]![1]! - scipy.path[i]![1]!));
    }
    const k = Math.floor(same.first / 2);
    const lead =
      k <= 1
        ? "The first step already differs in the last digits"
        : k === 2
          ? "The first iterate carries exactly SciPy’s bits"
          : `The first ${n(k - 1)} iterates carry exactly SciPy’s bits`;
    const count = calls === theirs ? `${n(calls)} iterates, as in SciPy. ` : `SciPy’s callback ran ${n(theirs)} times and this one ${n(calls)}. `;
    const diverged = live.nit !== scipy.nit && scipy.nit >= 0;
    const ending = live.success && scipy.success ? "before both reach the minimum" : "by the time both stop";
    return {
      tone: diverged ? "warn" : "info",
      html: diverged ? "<b>Path</b> differs from the first step" : `<b>Path</b> ${k <= 1 ? "parts in the last digits" : `SciPy’s bits for ${n(k - 1)} iterate${k === 2 ? "" : "s"}`}, then within ${sci(gap, 1)}`,
      detail: diverged ? `${count}The routes differ from the first step.` : `${count}${lead}; after that rounding moves the two apart, by at most ${sci(gap)}, ${ending}.`,
    };
  }

  function report(live: Result & { evals_total: number }, ms: number) {
    const scipy = atDefault() ? rec.runs[method] : undefined;
    reads.x0!.textContent = pair(start);
    reads.nit!.innerHTML = n(live.nit) + (scipy && scipy.nit >= 0 ? versus(live.nit === scipy.nit, n(scipy.nit)) : "");
    reads.nfev!.innerHTML = n(live.nfev) + (scipy ? versus(live.nfev === scipy.nfev, n(scipy.nfev)) : "");
    reads.x!.textContent = `(${sig(live.x[0]!, 6)}, ${sig(live.x[1]!, 6)})`;
    reads.fun!.textContent = sci(live.fun, 3);
    msg.innerHTML =
      `<span>“${escape(live.message)}”</span>` +
      (scipy && scipy.message !== live.message ? `<span class="diff">SciPy: “${escape(scipy.message)}”</span>` : "");
    reset.hidden = atDefault();

    const v: Verdict[] = [];
    if (!scipy) {
      v.push({ tone: "info", html: "No SciPy run from here", detail: `SciPy was recorded from (−1.2, 1) only, so there is nothing to compare from ${pair(start)}.` });
      v.push({ tone: live.success ? "ok" : "warn", html: live.success ? `Converged in ${n(live.nit)} iterations` : `Stopped after ${n(live.nfev)} evaluations`, detail: live.success ? undefined : "Stopped without converging." });
    } else {
      v.push(pathVerdict(live, scipy));
      const nitKnown = scipy.nit >= 0;
      const countsSame = live.nfev === scipy.nfev && (!nitKnown || live.nit === scipy.nit);
      v.push(
        countsSame
          ? { tone: "ok", html: "<b>Counts</b> SciPy’s", detail: `${nitKnown ? `${n(live.nit)} iterations and ` : ""}${n(live.nfev)} function evaluations, as in SciPy.` }
          : { tone: "warn", html: "<b>Counts</b> differ", detail: `${n(live.nit)} iterations and ${n(live.nfev)} evaluations, against SciPy’s ${nitKnown ? `${n(scipy.nit)} and ` : ""}${n(scipy.nfev)}.` },
      );
      const d = Math.hypot(live.x[0]! - scipy.x[0]!, live.x[1]! - scipy.x[1]!);
      v.push({ tone: d === 0 ? "ok" : "info", html: d === 0 ? "<b>End</b> SciPy’s exact point" : `<b>End</b> ${sci(d)} from SciPy’s` });
      const nv = nat.minimize[method];
      const ns = sameBits(live.path.flat(), floats((nv.path as unknown[][]).flat()));
      v.push(
        ns.all
          ? { tone: "ok", html: "<b>Native arm64</b> same path", detail: "The same path, bit for bit, as this code compiled for an arm64 Mac." }
          : {
              tone: "warn",
              html: `<b>Native arm64</b> parts at iterate ${Math.max(0, Math.floor(ns.first / 2))}`,
              detail: HYPOT.has(method) ? "This method calls hypot, which C libraries need not round correctly, and the two builds take it from different libraries." : undefined,
            },
      );
    }
    v.push({ tone: "info", html: `${ms.toFixed(1)} ms here`, detail: `${n(live.evals_total)} calls to the function.` });
    verdicts(list, v);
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
      const live = {
        ...(reply as any),
        x: Array.from(floats(reply.x)),
        fun: Number(reply.fun),
        path: (reply.path as unknown[][]).map((p) => Array.from(floats(p))),
        evals: (reply.evals as unknown[][]).map((p) => Array.from(floats(p))),
      };
      draw(live);
      report(live, reply.ms);
      map.dataset.live = "";
    }
    if (queued) {
      queued = false;
      void run();
    }
  }

  seg(root, "method", (m) => {
    method = m;
    void run();
  });
  reset.addEventListener("click", () => {
    start = [...X0];
    void run();
  });
  const moveTo = (event: PointerEvent) => {
    const box = map.getBoundingClientRect();
    const fx = (event.clientX - box.left) / box.width;
    const fy = (event.clientY - box.top) / box.height;
    if (fx < 0 || fx > 1 || fy < 0 || fy > 1) return;
    const round = (v: number) => Math.round(v * 100) / 100;
    start = [round(DOMAIN.x0 + fx * (DOMAIN.x1 - DOMAIN.x0)), round(DOMAIN.y1 - fy * (DOMAIN.y1 - DOMAIN.y0))];
    void run();
  };
  let dragging = false;
  map.addEventListener("pointerdown", (e) => {
    dragging = true;
    map.setPointerCapture(e.pointerId);
    moveTo(e);
  });
  map.addEventListener("pointermove", (e) => dragging && moveTo(e));
  map.addEventListener("pointerup", () => (dragging = false));
  map.addEventListener("pointercancel", () => (dragging = false));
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
