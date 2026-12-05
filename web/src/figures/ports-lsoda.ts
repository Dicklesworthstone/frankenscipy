/**
 * LSODA on Robertson's kinetics, computed here by fsci-integrate's odeint_full_output and compared,
 * output by output, with SciPy 1.17.1's odeint(full_output=True) and with the same engine compiled
 * natively, both recorded when the page was built.
 */
import { call } from "../client/engine";
import { recorded } from "../client/data";
import { $, $$, doubles, failed, range, sci, sig, ulps } from "./lib";
import { firstDiff, floats, n, pow10, sameBits, verdicts, versus, type Verdict } from "./_ports-common";

interface Rec {
  t: number[];
  y: string;
  hu: string;
  tcur: string;
  tsw: string;
  nst: number[];
  nfe: number[];
  nje: number[];
  nqu: number[];
  mused: number[];
  rhs_calls: number;
}
interface Run {
  /** Rows of (A, B, C), flattened: y[3k + c] at output k (k = 0 is the initial state). */
  y: Float64Array;
  hu: Float64Array;
  tcur: Float64Array;
  tsw: Float64Array;
  nst: number[];
  nfe: number[];
  nje: number[];
  nqu: number[];
  mused: number[];
}
/** odeint's default tolerances, which the run uses. */
const ATOL = 1.49012e-8;
const X_LO = -5;
const X_HI = 11;
const H_LO = -6;
const H_HI = 11;
const COLORS = { a: "#6f9ce8", b: "#2fd0a4", c: "#c8e04a", adams: "#3cc4d2", bdf: "#a6dd3c" };
const SVGNS = "http://www.w3.org/2000/svg";

const fromReply = (r: any): Run => ({
  y: floats((r.y as unknown[][]).flat()),
  hu: floats(r.hu),
  tcur: floats(r.tcur),
  tsw: floats(r.tsw),
  nst: r.nst,
  nfe: r.nfe,
  nje: r.nje,
  nqu: r.nqu,
  mused: r.mused,
});

export default async function mount(root: HTMLElement) {
  const plot = $(root, "[data-plot]");
  const svg = $<SVGSVGElement>(root, "[data-svg]");
  const tip = $(root, "[data-tip]");
  const list = $(root, "[data-verdicts]");
  const reads = Object.fromEntries($$(root, "[data-r]").map((d) => [d.dataset.r!, d]));

  const [rec, nat] = await Promise.all([recorded<Rec>("ports-lsoda"), recorded<any>("ports-native")]);
  const t = rec.t;
  const outputs = t.length - 1;
  const scipy: Run = {
    y: doubles(rec.y),
    hu: doubles(rec.hu),
    tcur: doubles(rec.tcur),
    tsw: doubles(rec.tsw),
    nst: rec.nst,
    nfe: rec.nfe,
    nje: rec.nje,
    nqu: rec.nqu,
    mused: rec.mused,
  };
  const native = fromReply(nat.lsoda);
  const reply = await call("ports.lsoda", { t });
  if (!reply.ok) {
    failed(plot, `fsci-integrate did not answer: ${reply.error}`);
    list.innerHTML = "";
    return;
  }
  const live = fromReply(reply);

  /* ---------- Drawing ---------- */
  let at = 60;
  let geom = { w: 0, h: 0, x: (_k: number) => 0 };
  const lx = (v: number) => Math.log10(v);

  function draw() {
    const w = Math.max(300, plot.clientWidth);
    const h = w < 600 ? 330 : 410;
    const L = 46;
    const R = 12;
    const T = 12;
    const B = 26;
    const hA = (h - T - B) * 0.56;
    const bandY = T + hA + 10;
    const bandH = 13;
    const hTop = bandY + bandH + 12;
    const hBottom = h - B;
    const x = (v: number) => L + ((v - X_LO) / (X_HI - X_LO)) * (w - L - R);
    const ya = (v: number) => T + hA - v * hA;
    const yh = (v: number) => hBottom - ((v - H_LO) / (H_HI - H_LO)) * (hBottom - hTop);
    const xk = (k: number) => x(lx(t[k]!));
    geom = { w, h, x: xk };
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("width", String(w));
    svg.setAttribute("height", String(h));

    const parts: string[] = [];
    // Grid and axes.
    for (let e = X_LO; e <= X_HI; e += 2) {
      const gx = x(e);
      parts.push(`<line class="g" x1="${gx}" x2="${gx}" y1="${T}" y2="${hBottom}"/>`);
      const last = e === X_HI;
      if (w >= 520 || (e + 5) % 4 === 0)
        parts.push(`<text class="ax${last ? " lbl" : ""}" x="${last ? w - R : gx}" y="${h - 8}" text-anchor="${last ? "end" : "middle"}">${pow10(e)}${last ? " s" : ""}</text>`);
    }
    for (const v of [0, 0.5, 1]) parts.push(`<line class="g" x1="${L}" x2="${w - R}" y1="${ya(v)}" y2="${ya(v)}"/><text class="ax" x="${L - 7}" y="${ya(v) + 4}" text-anchor="end">${v}</text>`);
    for (const e of [-5, 0, 5, 10]) parts.push(`<line class="g" x1="${L}" x2="${w - R}" y1="${yh(e)}" y2="${yh(e)}"/><text class="ax" x="${L - 7}" y="${yh(e) + 4}" text-anchor="end">${pow10(e)}</text>`);
    parts.push(`<text class="ax lbl" x="${L + 6}" y="${hTop + 12}">step size, s</text>`);

    // The method band: one cell per output, Adams or BDF.
    for (let k = 1; k <= outputs; k++) {
      const a = k === 1 ? x(X_LO) : (xk(k - 1) + xk(k)) / 2;
      const b = k === outputs ? x(X_HI) : (xk(k) + xk(k + 1)) / 2;
      const m = live.mused[k - 1];
      parts.push(`<rect class="band" x="${a}" y="${bandY}" width="${Math.max(0, b - a) + 0.4}" height="${bandH}" fill="${m === 2 ? COLORS.bdf : m === 1 ? COLORS.adams : "transparent"}"/>`);
    }
    const sw = live.mused.indexOf(2);
    if (sw > 0) {
      const tsw = live.tsw[sw]!;
      const sx = x(lx(tsw));
      parts.push(`<line class="sw" x1="${sx}" x2="${sx}" y1="${T}" y2="${hBottom}"/>`);
      const label = `BDF from t = ${sig(tsw, 2)} s`;
      const right = sx < w * 0.6;
      // Halfway down the species panel, where only A (at the top) and C (at the bottom) pass early on.
      parts.push(`<text class="swl" x="${sx + (right ? 6 : -6)}" y="${T + hA * 0.5}" text-anchor="${right ? "start" : "end"}">${label}</text>`);
      const ax = (x(X_LO) + sx) / 2;
      parts.push(`<text class="bandl" x="${ax}" y="${bandY + 10}" text-anchor="middle">Adams</text><text class="bandl" x="${(sx + x(X_HI)) / 2}" y="${bandY + 10}" text-anchor="middle">BDF</text>`);
    }

    // The species: A, B × 10⁴ and C.
    const series = (c: number, scale: number, color: string) => {
      let d = "";
      for (let k = 1; k <= outputs; k++) d += `${k > 1 ? "L" : "M"}${xk(k).toFixed(1)} ${ya(live.y[3 * k + c]! * scale).toFixed(1)}`;
      return `<path class="sp" stroke="${color}" d="${d}"/>`;
    };
    parts.push(series(0, 1, COLORS.a), series(1, 1e4, COLORS.b), series(2, 1, COLORS.c));

    // Step sizes: SciPy's as rings beneath, this tab's as dots.
    let dh = "";
    for (let k = 1; k <= outputs; k++) {
      const hu = live.hu[k - 1]!;
      if (hu > 0) dh += `${dh ? "L" : "M"}${xk(k).toFixed(1)} ${yh(lx(hu)).toFixed(1)}`;
    }
    parts.push(`<path class="hl" d="${dh}"/>`);
    for (let k = 1; k <= outputs; k++) {
      const s = scipy.hu[k - 1]!;
      const f = live.hu[k - 1]!;
      if (s > 0) parts.push(`<circle class="hs" cx="${xk(k).toFixed(1)}" cy="${yh(lx(s)).toFixed(1)}" r="3.2"/>`);
      if (f > 0) parts.push(`<circle class="hf" cx="${xk(k).toFixed(1)}" cy="${yh(lx(f)).toFixed(1)}" r="1.6"/>`);
    }
    // The cursor.
    parts.push(`<g class="cur" data-cur><line x1="0" x2="0" y1="${T}" y2="${hBottom}"/>${[0, 1, 2].map((c) => `<circle r="4" data-dot="${c}" fill="${[COLORS.a, COLORS.b, COLORS.c][c]}"/>`).join("")}<circle r="4" data-dot="h" class="hc"/></g>`);
    svg.innerHTML = parts.join("");
    place();

    function place() {
      const g = svg.querySelector<SVGGElement>("[data-cur]")!;
      const cx = xk(at);
      g.querySelector("line")!.setAttribute("x1", String(cx));
      g.querySelector("line")!.setAttribute("x2", String(cx));
      [0, 1, 2].forEach((c) => {
        const dot = g.querySelector(`[data-dot="${c}"]`)!;
        dot.setAttribute("cx", String(cx));
        dot.setAttribute("cy", String(ya(live.y[3 * at + c]! * (c === 1 ? 1e4 : 1))));
      });
      const hd = g.querySelector('[data-dot="h"]')!;
      hd.setAttribute("cx", String(cx));
      hd.setAttribute("cy", String(yh(lx(live.hu[at - 1]!))));
    }
    placeCursor = place;
  }
  let placeCursor = () => {};

  /* ---------- Reading one output ---------- */
  /** A time as the read-outs show it: plain below 10⁵ s, a power of ten above. */
  const when = (v: number) => (v < 1e5 ? sig(v, 4) : sci(v, 4));
  const method = (m: number, q: number) => (m === 2 ? `BDF ${q}` : m === 1 ? `Adams ${q}` : "–");
  function select(k: number) {
    at = Math.min(outputs, Math.max(1, Math.round(k)));
    const i = at - 1;
    reads.t!.innerHTML = `${when(t[at]!)} s`;
    reads.method!.innerHTML =
      method(live.mused[i]!, live.nqu[i]!) +
      versus(live.mused[i] === scipy.mused[i] && live.nqu[i] === scipy.nqu[i], method(scipy.mused[i]!, scipy.nqu[i]!));
    // Steps that differ only in their last bits print alike, so say how far apart they are instead.
    const du = ulps(live.hu[i]!, scipy.hu[i]!);
    let digits = 4;
    while (digits < 17 && sig(live.hu[i]!, digits) === sig(scipy.hu[i]!, digits)) digits++;
    reads.hu!.innerHTML =
      `${sci(live.hu[i]!, 3)} s` +
      (du === 0 ? versus(true, "") : `<small class="diff">${du < 1e6 ? `${n(du)} ulp from SciPy` : `SciPy ${sig(scipy.hu[i]!, digits)}, here ${sig(live.hu[i]!, digits)}`}</small>`);
    for (const key of ["nst", "nfe", "nje"] as const) {
      reads[key]!.innerHTML = n(live[key][i]!) + versus(live[key][i] === scipy[key][i], n(scipy[key][i]!));
    }
    placeCursor();
    tip.textContent = `t = ${when(t[at]!)} s · ${method(live.mused[i]!, live.nqu[i]!).replace(" ", ", order ")}`;
    tip.hidden = false;
    const cx = geom.x(at);
    tip.style.left = `${Math.min(Math.max(8, cx - tip.offsetWidth / 2), geom.w - tip.offsetWidth - 8)}px`;
    if (slider.value !== at) slider.set(at);
  }

  const slider = range(root, "at", (v) => String(v), (v) => select(v));
  const pick = (event: PointerEvent) => {
    const box = svg.getBoundingClientRect();
    const px = event.clientX - box.left;
    let best = 1;
    let bestD = Infinity;
    for (let k = 1; k <= outputs; k++) {
      const d = Math.abs(geom.x(k) - px);
      if (d < bestD) {
        bestD = d;
        best = k;
      }
    }
    select(best);
  };
  let dragging = false;
  plot.addEventListener("pointerdown", (e) => {
    dragging = true;
    plot.setPointerCapture(e.pointerId);
    pick(e);
  });
  plot.addEventListener("pointermove", (e) => {
    if (dragging || e.pointerType === "mouse") pick(e);
  });
  plot.addEventListener("pointerup", () => (dragging = false));
  plot.addEventListener("pointercancel", () => (dragging = false));
  plot.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 10 : 1;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") select(at + step);
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") select(at - step);
    else if (e.key === "Home") select(1);
    else if (e.key === "End") select(outputs);
    else return;
    e.preventDefault();
  });

  new ResizeObserver(() => {
    if (Math.abs(plot.clientWidth - geom.w) > 1) {
      draw();
      select(at);
    }
  }).observe(plot);
  draw();
  select(at);
  plot.dataset.live = "";

  /* ---------- What the comparisons found ---------- */
  const v: Verdict[] = [];
  const sw = live.mused.indexOf(2);
  const methodDiff = firstDiff(live.mused, scipy.mused);
  v.push(
    methodDiff < 0
      ? { tone: "ok", html: `<b>Method</b> SciPy’s at all ${n(outputs)}`, detail: `Adams for the first ${sw} outputs, then BDF, the same as SciPy at every output.` }
      : { tone: "warn", html: `<b>Method</b> parts at output ${methodDiff + 1}`, detail: `The same as SciPy until output ${methodDiff + 1}, then different.` },
  );
  const counts = [firstDiff(live.nst, scipy.nst), firstDiff(live.nfe, scipy.nfe), firstDiff(live.nje, scipy.nje)].filter((d) => d >= 0);
  const countDiff = counts.length ? Math.min(...counts) : -1;
  const last = outputs - 1;
  v.push(
    countDiff < 0
      ? { tone: "ok", html: `<b>Counts</b> SciPy’s at all ${n(outputs)}`, detail: "Steps, right-hand-side evaluations and Jacobians equal SciPy’s at every output." }
      : {
          tone: "warn",
          html: `<b>Counts</b> SciPy’s through output ${countDiff}`,
          detail: `Steps, evaluations and Jacobians equal SciPy’s through output ${countDiff} (t = ${sig(t[countDiff]!, 3)} s). After that the runs take different steps: ${n(live.nst[last]!)} steps and ${n(live.nfe[last]!)} evaluations in all, against SciPy’s ${n(scipy.nst[last]!)} and ${n(scipy.nfe[last]!)}.`,
        },
  );
  const ys = sameBits(live.y, scipy.y);
  let gap = 0;
  let gapAt = 0;
  for (let i = 0; i < live.y.length; i++) {
    const d = Math.abs(live.y[i]! - scipy.y[i]!);
    if (d > gap) {
      gap = d;
      gapAt = i;
    }
  }
  v.push(
    ys.all
      ? { tone: "ok", html: `<b>Values</b> all ${n(live.y.length)} SciPy’s bits` }
      : {
          tone: "info",
          html: `<b>Values</b> ${n(ys.same)} of ${n(live.y.length)} SciPy’s bits`,
          detail: `The largest difference in any species is ${sci(gap)}, in ${"ABC"[gapAt % 3]} at t = ${sci(t[Math.floor(gapAt / 3)]!)} s; the run’s tolerances are rtol = atol = ${sci(ATOL, 3)}.`,
        },
  );
  const nativeSame =
    sameBits(live.y, native.y).all &&
    sameBits(live.hu, native.hu).all &&
    sameBits(live.tcur, native.tcur).all &&
    sameBits(live.tsw, native.tsw).all &&
    ["nst", "nfe", "nje", "nqu", "mused"].every((key) => firstDiff(live[key as "nst"], native[key as "nst"]) < 0);
  v.push(
    nativeSame
      ? { tone: "ok", html: `<b>Native arm64</b> same bits`, detail: "This tab and the same code compiled for an arm64 Mac agree bit for bit, every value and every counter." }
      : { tone: "warn", html: `<b>Native arm64</b> differs`, detail: "This tab and the native arm64 build differ." },
  );
  v.push({ tone: "info", html: `${reply.ms.toFixed(1)} ms here`, detail: `${n(reply.rhs_calls)} calls to the right-hand side.` });
  verdicts(list, v);
}
