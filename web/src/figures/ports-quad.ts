/**
 * QUADPACK's QAGS on [0, 1], run here by fsci-integrate's quad_full_output, with its panels beside
 * SciPy 1.17.1's quad(full_output=1) and the native build's, both recorded when the page was built.
 */
import { call } from "../client/engine";
import { recorded } from "../client/data";
import { $, $$, embedded, exact, failed, sci, seg, ulps, viridis } from "./lib";
import { floats, n, pow10, sameBits, verdicts, versus, type Verdict } from "./_ports-common";
import { escape } from "./_ports-escape";

interface Integrand {
  id: string;
  label: string;
  formula: string;
  exact: string;
}
interface Run {
  value: number;
  abserr: number;
  neval: number;
  last: number;
  alist: number[];
  blist: number[];
  rlist: number[];
  elist: number[];
  iord: number[];
}
const EPS = 1.49e-8;
/** The integrands, as the engine and the recording write them, for drawing the curve only. */
const F: Record<string, (x: number) => number> = {
  inv_sqrt: (x) => 1 / Math.sqrt(x),
  peak: (x) => {
    const d = x - 0.3;
    return 1 / (d * d + 1e-4);
  },
  kink: (x) => Math.sqrt(Math.abs(x - 1 / 3)),
};
/** Exact integrals over [0, 1], worked by hand, for the reader. */
const EXACT: Record<string, number> = {
  inv_sqrt: 2,
  peak: 100 * (Math.atan(70) + Math.atan(30)),
  kink: (2 / 3) * ((1 / 3) ** 1.5 + (2 / 3) ** 1.5),
};
const YMAX: Record<string, number> = { inv_sqrt: 7, peak: 10500, kink: 0.9 };

const toRun = (r: any): Run => ({
  value: Number(r.value),
  abserr: Number(r.abserr),
  neval: r.neval,
  last: r.last,
  alist: Array.from(floats(r.alist)),
  blist: Array.from(floats(r.blist)),
  rlist: Array.from(floats(r.rlist)),
  elist: Array.from(floats(r.elist)),
  iord: r.iord,
});

export default async function mount(root: HTMLElement) {
  const integrands = embedded<Integrand[]>(root, "ports-integrands");
  const plot = $(root, "[data-plot]");
  const svg = $<SVGSVGElement>(root, "[data-svg]");
  const tip = $(root, "[data-tip]");
  const formula = $(root, "[data-formula]");
  const list = $(root, "[data-verdicts]");
  const rows = $(root, "[data-rows]");
  const reads = Object.fromEntries($$(root, "[data-r]").map((d) => [d.dataset.r!, d]));
  const [rec, nat] = await Promise.all([recorded<{ cases: Record<string, any> }>("ports-quad"), recorded<any>("ports-native")]);

  let id = "inv_sqrt";
  let live: Run | null = null;
  let scipyRun: Run | null = null;
  let token = 0;

  /** The integrand over its panels, and beneath it the same panels ranked by error, largest first. */
  function draw() {
    if (!live) return;
    const w = Math.max(300, plot.clientWidth);
    const ph = w < 600 ? 230 : 290;
    const RANK = w < 600 ? 92 : 104;
    const h = ph + RANK;
    const L = 10;
    const R = 10;
    const T = 10;
    const B = 24;
    const x = (v: number) => L + v * (w - L - R);
    const ymax = YMAX[id]!;
    const y = (v: number) => T + (1 - Math.min(v, ymax) / ymax) * (ph - T - B);
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("width", String(w));
    svg.setAttribute("height", String(h));
    const logs = live.elist.map((e) => Math.log10(Math.max(e, 1e-300)));
    const lo = Math.min(...logs);
    const hi = Math.max(...logs);
    const tone = (i: number) => (hi > lo ? (logs[i]! - lo) / (hi - lo) : 1);
    const parts: string[] = [];
    for (let i = 0; i < live.last; i++) {
      const a = x(live.alist[i]!);
      const b = x(live.blist[i]!);
      parts.push(
        `<rect class="pq-panel" data-i="${i}" x="${a.toFixed(2)}" y="${T}" width="${Math.max(1, b - a).toFixed(2)}" height="${ph - T - B}" fill="${viridis(0.28 + 0.72 * tone(i))}"/>`,
      );
    }
    let d = "";
    const f = F[id]!;
    for (let k = 0; k <= 600; k++) {
      const u = Math.max(1e-6, k / 600);
      d += `${k ? "L" : "M"}${x(u).toFixed(2)} ${y(f(u)).toFixed(2)}`;
    }
    parts.push(`<path class="pq-curve" d="${d}"/>`);
    for (const v of [0, 0.25, 0.5, 0.75, 1]) parts.push(`<text class="ax" x="${x(v)}" y="${ph - 7}" text-anchor="${v === 0 ? "start" : v === 1 ? "end" : "middle"}">${v}</text>`);

    // The ranking: one bar per panel, its height the log of its error estimate, with SciPy's verdict on top.
    const top = ph + 22;
    const base = h - 18;
    const slot = (w - L - R) / live.last;
    const bw = Math.min(slot * 0.62, 44);
    // Whole decades either side, so errors 10⁻¹⁵ apart still show as bars and not as slivers.
    const dlo = Math.floor(lo) - 1;
    const dhi = Math.ceil(hi);
    parts.push(
      `<line class="pq-base" x1="${L}" x2="${w - R}" y1="${base}" y2="${base}"/><text class="ax lbl" x="${L}" y="${ph + 8}">${w < 600 ? `error by rank, ${pow10(dlo)} to ${pow10(dhi)}, log` : `error estimate by rank, ${pow10(dlo)} to ${pow10(dhi)} on a log scale`} · ✓ SciPy’s bits</text>`,
    );
    live.iord.slice(0, live.last).forEach((i, rank) => {
      const cx = L + slot * (rank + 0.5);
      const bh = 4 + (base - top - 18) * ((logs[i]! - dlo) / (dhi - dlo));
      const same = scipyRun !== null && ulps(live!.rlist[i]!, scipyRun.rlist[i] ?? NaN) === 0 && ulps(live!.elist[i]!, scipyRun.elist[i] ?? NaN) === 0;
      parts.push(
        `<rect class="pq-bar" data-i="${i}" x="${(cx - bw / 2).toFixed(2)}" y="${(base - bh).toFixed(2)}" width="${bw.toFixed(2)}" height="${bh.toFixed(2)}" rx="3" fill="${viridis(0.28 + 0.72 * tone(i))}"/><text class="pq-vs ${same ? "same" : "diff"}" x="${cx.toFixed(1)}" y="${(base - bh - 5).toFixed(1)}" text-anchor="middle">${same ? "✓" : "≠"}</text><text class="ax" x="${cx.toFixed(1)}" y="${h - 5}" text-anchor="middle">${rank + 1}</text>`,
      );
    });
    svg.innerHTML = parts.join("");
  }

  function tableRows(run: Run, scipy: Run) {
    rows.innerHTML = run.iord
      .slice(0, run.last)
      .map((i, rank) => {
        const ur = ulps(run.rlist[i]!, scipy.rlist[i] ?? NaN);
        const ue = ulps(run.elist[i]!, scipy.elist[i] ?? NaN);
        const vs = ur === 0 && ue === 0 ? `<span class="same">same bits</span>` : `<span class="diff">${ur === 0 ? "integral same" : `integral ${n(ur)} ulp`}, ${ue === 0 ? "error same" : `error ${ur === 0 && ue > 1e6 ? sci(Math.abs(run.elist[i]! - scipy.elist[i]!)) + " apart" : `${n(ue)} ulp`}`}</span>`;
        return `<tr data-i="${i}"><td class="num">${rank + 1}</td><td class="num">[${exact(run.alist[i]!)}, ${exact(run.blist[i]!)}]</td><td class="num">${exact(run.rlist[i]!)}</td><td class="num">${sci(run.elist[i]!, 3)}</td><td>${vs}</td></tr>`;
      })
      .join("");
  }

  async function show(next: string) {
    id = next;
    const mine = ++token;
    const it = integrands.find((x) => x.id === id)!;
    const ex = EXACT[id]!;
    formula.innerHTML = `f(x) = <b>${escape(it.formula)}</b> on [0, 1] · exact <b title="${escape(it.exact)}">${exact(ex)}</b>`;
    const reply = await call("ports.quad", { integrand: id });
    if (mine !== token) return;
    if (!reply.ok) {
      failed(plot, `fsci-integrate did not answer: ${reply.error}`);
      return;
    }
    live = toRun(reply);
    const scipy = toRun(rec.cases[id]);
    scipyRun = scipy;
    const native = toRun(nat.quad[id]);
    draw();
    tableRows(live, scipy);
    reads.value!.innerHTML = exact(live.value) + versus(ulps(live.value, scipy.value) === 0, exact(scipy.value));
    reads.abserr!.innerHTML = sci(live.abserr, 3) + versus(ulps(live.abserr, scipy.abserr) === 0, sci(scipy.abserr, 3));
    reads.neval!.innerHTML = n(live.neval) + versus(live.neval === scipy.neval, n(scipy.neval));
    reads.last!.innerHTML = n(live.last) + versus(live.last === scipy.last, n(scipy.last));

    const v: Verdict[] = [];
    const ends = sameBits([...live.alist, ...live.blist], [...scipy.alist, ...scipy.blist]);
    const orderSame = live.iord.length === scipy.iord.length && live.iord.every((k, i) => k === scipy.iord[i]);
    v.push(
      ends.all && orderSame
        ? { tone: "ok", html: `<b>Panels</b> SciPy’s ${n(live.last)}, same order`, detail: `The same ${n(live.last)} panels as SciPy, every endpoint bit for bit, ranked by error in the same order.` }
        : { tone: "warn", html: `<b>Panels</b> ${n(live.last)} here, ${n(scipy.last)} in SciPy`, detail: ends.all ? "The same endpoints, ranked differently." : "Different endpoints." },
    );
    v.push(
      live.neval === scipy.neval
        ? { tone: "ok", html: `<b>Evaluations</b> SciPy’s ${n(live.neval)}` }
        : { tone: "warn", html: `<b>Evaluations</b> ${n(live.neval)} here, ${n(scipy.neval)} in SciPy` },
    );
    const uv = ulps(live.value, scipy.value);
    v.push(
      uv === 0
        ? { tone: "ok", html: `<b>Integral</b> SciPy’s bits`, detail: `Exactly SciPy’s bits, ${sci(Math.abs(live.value - ex))} from the exact value.` }
        : {
            tone: "info",
            html: `<b>Integral</b> ${n(uv)} ulp from SciPy’s`,
            detail: `${sci(Math.abs(live.value - scipy.value))} apart; both are within ${sci(Math.max(Math.abs(live.value - ex), Math.abs(scipy.value - ex)))} of the exact value.`,
          },
    );
    const asked = Math.max(EPS, EPS * Math.abs(live.value));
    v.push(
      ulps(live.abserr, scipy.abserr) === 0
        ? { tone: "ok", html: `<b>Error estimate</b> SciPy’s`, detail: `Exactly SciPy’s, against a request of ${sci(asked)}.` }
        : {
            tone: "info",
            html: `<b>Error estimate</b> ${Math.max(live.abserr, scipy.abserr) < asked ? `differs, both under ${sci(asked, 1)}` : "differs"}`,
            detail: `${sci(live.abserr)} here, ${sci(scipy.abserr)} in SciPy, against a request of ${sci(asked)}. The extrapolation’s estimate moves with the last digits of the panel sums.`,
          },
    );
    const nativeSame =
      sameBits(
        [live.value, live.abserr, ...live.alist, ...live.blist, ...live.rlist, ...live.elist],
        [native.value, native.abserr, ...native.alist, ...native.blist, ...native.rlist, ...native.elist],
      ).all && live.neval === native.neval;
    v.push(
      nativeSame
        ? { tone: "ok", html: "<b>Native arm64</b> same bits", detail: "The same bits as this code compiled for an arm64 Mac." }
        : { tone: "warn", html: "<b>Native arm64</b> differs", detail: "This tab and the arm64 build differ." },
    );
    v.push({ tone: "info", html: `${reply.ms.toFixed(2)} ms here` });
    verdicts(list, v);
    plot.dataset.live = "";
  }

  /* ---------- Reading a panel ---------- */
  const highlight = (i: number | null) => {
    for (const r of $$<SVGRectElement>(svg, ".pq-panel, .pq-bar")) r.classList.toggle("hot", Number(r.dataset.i) === i);
    for (const r of $$(rows, "tr")) r.classList.toggle("hot", Number(r.dataset.i) === i);
  };
  svg.addEventListener("pointermove", (event) => {
    const target = (event.target as Element).closest<SVGRectElement>(".pq-panel, .pq-bar");
    if (!target || !live) {
      highlight(null);
      tip.hidden = true;
      return;
    }
    const i = Number(target.dataset.i);
    highlight(i);
    const rank = live.iord.indexOf(i) + 1;
    tip.innerHTML = `<b>[${exact(live.alist[i]!)}, ${exact(live.blist[i]!)}]</b><br><span>integral</span> ${exact(live.rlist[i]!)}<br><span>error</span> ${sci(live.elist[i]!, 3)}<br><span>rank</span> ${rank} of ${live.last}`;
    tip.hidden = false;
    const box = plot.getBoundingClientRect();
    const tx = event.clientX - box.left;
    tip.style.left = `${Math.min(Math.max(8, tx + 14), box.width - tip.offsetWidth - 8)}px`;
    tip.style.top = `${Math.max(8, event.clientY - box.top - tip.offsetHeight - 12)}px`;
  });
  svg.addEventListener("pointerleave", () => {
    highlight(null);
    tip.hidden = true;
  });
  rows.addEventListener("pointerover", (event) => {
    const tr = (event.target as Element).closest<HTMLTableRowElement>("tr");
    highlight(tr ? Number(tr.dataset.i) : null);
  });
  rows.addEventListener("pointerleave", () => highlight(null));

  seg(root, "integrand", (next) => void show(next));
  let width = 0;
  new ResizeObserver(() => {
    if (Math.abs(plot.clientWidth - width) > 1) {
      width = plot.clientWidth;
      draw();
    }
  }).observe(plot);
  await show(id);
}
