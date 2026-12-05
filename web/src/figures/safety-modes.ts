/**
 * Bad inputs through solve_with_audit in Strict and Hardened mode, drawn as a matrix of verdicts:
 * each input as a small glyph of its shape, each call as a refused, warned or solved mark with its
 * error type and reason code. The full message is in a tip on hover or keyboard focus.
 */
import { call, decode } from "../client/engine";
import { $, clamp, embedded, failed, sci, toggle, viridis } from "./lib";

interface Outcome {
  mode: string;
  ok: boolean;
  events: string[];
  fail_closed: string[];
  error?: string;
  message?: string;
  action?: string;
  backward_error?: unknown;
  warning?: { kind: string; rcond: unknown } | null;
}
interface Case {
  id: string;
  strict: Outcome;
  hardened: Outcome;
}
interface Meta {
  cases: { id: string; label: string; detail: string }[];
  told: { label: string; detail: string; maxDim: string };
  rcond: string;
}
type Kind = "no" | "warn" | "ok";
interface Verdict {
  kind: Kind;
  type: string;
  code: string;
  msg: string;
}
interface Hit {
  x: number;
  y: number;
  w: number;
  h: number;
  row: number;
  mode: 0 | 1;
}

const MODES = ["Strict", "Hardened"] as const;

/**
 * The verdict grid's frame at the width it is shown, for `rows` inputs: on a phone each input's
 * name sits above its two verdicts. The build reads the height from here too, to keep the room.
 */
export function modesFrame(clientWidth: number, rows: number) {
  const W = Math.max(280, Math.round(clientWidth));
  const wide = W >= 560;
  const HEAD = wide ? 46 : 30;
  const ROW = wide ? 60 : 92;
  return { W, wide, HEAD, ROW, H: HEAD + ROW * rows + 2 };
}

const esc = (s: string) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

function verdict(o: Outcome): Verdict {
  if (!o.ok) return { kind: "no", type: o.error ?? "Error", code: o.fail_closed.join(" ") || "refused", msg: o.message ?? "" };
  if (o.warning?.kind === "IllConditioned") {
    const rcond = decode(o.warning.rcond);
    return {
      kind: "warn",
      type: "IllConditioned",
      code: `solved · rcond ${sci(rcond, 1)}`,
      msg: `Solved by ${o.action}, with an IllConditioned warning: rcond ${sci(rcond)}, backward error ${sci(decode(o.backward_error))}.`,
    };
  }
  return { kind: "ok", type: o.action ?? "Solved", code: "solved", msg: `Solved by ${o.action}.` };
}

/** Each input drawn as its shape, in an s × s box at (x, y). */
function glyph(id: string, x: number, y: number, s: number) {
  const dim = "rgb(190 210 230 / 0.26)";
  const bad = "var(--refuse)";
  let g = "";
  const box = (cx: number, cy: number, w: number, h: number, fill: string, extra = "") =>
    (g += `<rect x="${cx.toFixed(1)}" y="${cy.toFixed(1)}" width="${Math.max(0.6, w).toFixed(1)}" height="${Math.max(0.6, h).toFixed(1)}" rx="${w > 5 ? 1.5 : 0.4}" fill="${fill}"${extra}/>`);
  if (id === "nan") {
    const c = s / 3;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) box(x + j * c, y + i * c, c - 2, c - 2, i === 1 && j === 2 ? bad : dim);
  } else if (id === "rect") {
    const c = s / 11;
    for (let i = 0; i < 10; i++) for (let j = 0; j < 11; j++) box(x + j * c, y + c / 2 + i * c, c - 0.8, c - 0.8, j === 10 ? bad : dim);
  } else if (id === "hilbert") {
    const c = s / 12;
    for (let i = 0; i < 12; i++) for (let j = 0; j < 12; j++) box(x + j * c, y + i * c, c + 0.2, c + 0.2, viridis(1 - Math.log(i + j + 1) / Math.log(23)));
  } else if (id === "rhs") {
    const c = s / 5;
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) box(x + j * c, y + c / 2 + i * c, c - 1.6, c - 1.6, dim);
    for (let i = 0; i < 4; i++)
      box(x + 4.25 * c, y + c / 2 + i * c, c - 1.6, c - 1.6, i < 3 ? "rgb(190 210 230 / 0.5)" : "none", i < 3 ? "" : ` stroke="${bad}" stroke-dasharray="2 1.5" stroke-width="1"`);
  } else if (id === "ragged") {
    const c = s / 3;
    [3, 2, 3].forEach((n, i) => {
      for (let j = 0; j < 3; j++) box(x + j * c, y + i * c, c - 2, c - 2, j < n ? dim : "none", j < n ? "" : ` stroke="${bad}" stroke-dasharray="2 1.5" stroke-width="1"`);
    });
  } else {
    // A matrix far taller than the cap: a narrow column of rows running off the box.
    const w = s * 0.42;
    for (let i = 0; i < 14; i++) box(x + (s - w) / 2, y + i * (s / 14), w, s / 14 - 1, dim);
    g += `<rect x="${(x + (s - w) / 2 - 2).toFixed(1)}" y="${(y - 2).toFixed(1)}" width="${(w + 4).toFixed(1)}" height="${s + 4}" rx="2" fill="none" stroke="${bad}" stroke-dasharray="3 2"/>`;
  }
  return g;
}

/** A verdict mark: a ring with a cross, a bang or a tick. */
function mark(kind: Kind, cx: number, cy: number, r: number) {
  const k = kind === "no" ? "var(--refuse)" : kind === "warn" ? "var(--warn)" : "var(--ok)";
  const u = r * 0.42;
  const inner =
    kind === "no"
      ? `M${cx - u} ${cy - u}L${cx + u} ${cy + u}M${cx + u} ${cy - u}L${cx - u} ${cy + u}`
      : kind === "warn"
        ? `M${cx} ${cy - u * 1.2}V${cy + u * 0.25}M${cx} ${cy + u * 1.05}v0.01`
        : `M${cx - u * 1.1} ${cy + u * 0.05}L${cx - u * 0.25} ${cy + u * 0.85}L${cx + u * 1.15} ${cy - u * 0.8}`;
  return `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${k}" fill-opacity="0.14" stroke="${k}" stroke-width="1.5"/><path d="${inner}" stroke="${k}" stroke-width="${r > 10 ? 2.2 : 1.8}" stroke-linecap="round" fill="none"/>`;
}

export default async function mount(root: HTMLElement) {
  const meta = embedded<Meta>(root, "safety-modes");
  const sum = $(root, "[data-sum]");
  const plot = $(root, "[data-plot]");
  const svg = $<SVGSVGElement>(root, "[data-svg]");
  const tip = $(root, "[data-tip]");
  const labels = [...meta.cases.map((c) => [c.id, c.label, c.detail]), ["told", meta.told.label, meta.told.detail]];
  const told: [Verdict, Verdict] = [
    { kind: "ok", type: "No cap", code: "no size limit", msg: "Strict mode sets no size limit: resource budgets are the caller’s." },
    { kind: "no", type: "ResourceExhausted", code: "resource_exhausted", msg: `Hardened mode refuses more than ${meta.told.maxDim} rows or columns before it reads a value.` },
  ];
  let grid: [Verdict, Verdict][] = [];
  let parted: boolean[] = [];
  let hits: Hit[] = [];
  let sel = -1;
  let width = 0;
  let token = 0;

  function draw() {
    if (!grid.length) return;
    const { W, wide, HEAD, ROW, H } = modesFrame(plot.clientWidth, labels.length);
    width = W;
    const S = wide ? 34 : 26;
    const ci = wide ? clamp(Math.round(W * 0.36), 190, 300) : 0;
    const colW = (W - ci) / 2;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("width", String(W));
    svg.setAttribute("height", String(H));
    hits = [];
    let g = "";
    MODES.forEach((m, k) => {
      const x = ci + k * colW + (wide ? 16 : 6);
      g += `<text class="hd" x="${x}" y="${wide ? 20 : 18}">${m.toUpperCase()}</text>`;
      if (wide) g += `<text class="sub" x="${x}" y="38">${k ? `+ rcond &lt; ${meta.rcond}, &gt; ${meta.told.maxDim} rows` : "as SciPy"}</text>`;
    });
    labels.forEach(([id, label, detail], r) => {
      const y = HEAD + r * ROW;
      const isTold = id === "told";
      g += `<line class="rule" x1="0" x2="${W}" y1="${y}" y2="${y}"/>`;
      const cellTop = wide ? y : y + 42;
      const cellH = wide ? ROW : ROW - 44;
      if (parted[r] || isTold) g += `<rect class="part" x="${ci + colW}" y="${cellTop + 4}" width="${colW}" height="${cellH - 8}" rx="8"/>`;
      if (wide) {
        g += glyph(id!, 6, y + (ROW - S) / 2, S);
        g += `<text class="lb" x="${S + 22}" y="${y + ROW / 2 - 3}">${esc(label!)}</text><text class="dt${isTold ? " told" : ""}" x="${S + 22}" y="${y + ROW / 2 + 14}">${esc(detail!)}</text>`;
      } else {
        g += glyph(id!, 4, y + 9, S);
        g += `<text class="lb" x="${S + 14}" y="${y + 21}">${esc(label!)}</text><text class="dt${isTold ? " told" : ""}" x="${S + 14}" y="${y + 36}">${esc(detail!)}</text>`;
      }
      const pair = isTold ? told : grid[r]!;
      pair.forEach((v, k) => {
        const x0 = ci + k * colW;
        const cy = cellTop + cellH / 2;
        const rr = wide ? 12 : 9;
        const tx = x0 + (wide ? 16 : 6) + rr * 2 + (wide ? 10 : 7);
        // On a phone the cell is too narrow for "solved ·"; the mark and the tip say it.
        const code = wide ? v.code : v.code.replace(/^solved · /, "");
        g += `<g class="cell" data-row="${r}" data-mode="${k}">${mark(v.kind, x0 + (wide ? 16 : 6) + rr, cy, rr)}<text class="ty" x="${tx}" y="${cy - (wide ? 3 : 2)}">${esc(v.type)}</text><text class="cd ${v.kind}" x="${tx}" y="${cy + (wide ? 14 : 12)}">${esc(code)}</text></g>`;
        hits.push({ x: x0, y: cellTop, w: colW, h: cellH, row: r, mode: k as 0 | 1 });
      });
      if (parted[r]) {
        const bx = ci + colW;
        const cy = cellTop + cellH / 2;
        g += `<circle class="neq" cx="${bx}" cy="${cy}" r="${wide ? 10 : 8}"/><text class="neqt" x="${bx}" y="${cy + 4}" text-anchor="middle">≠</text>`;
      }
      if (isTold) g += `<rect class="toldbox" x="1" y="${y + 3}" width="${W - 2}" height="${ROW - 5}" rx="10"/>`;
    });
    g += `<rect class="sel" data-sel x="0" y="0" width="0" height="0" rx="9" visibility="hidden"/>`;
    svg.innerHTML = g;
    if (sel >= 0) show(sel);
  }

  function verdictAt(h: Hit) {
    return labels[h.row]![0] === "told" ? told[h.mode] : grid[h.row]![h.mode];
  }

  function show(i: number) {
    const h = hits[i];
    if (!h) return hide();
    sel = i;
    const v = verdictAt(h)!;
    const box = svg.querySelector<SVGRectElement>("[data-sel]")!;
    box.setAttribute("x", String(h.x + 2));
    box.setAttribute("y", String(h.y + 3));
    box.setAttribute("width", String(h.w - 4));
    box.setAttribute("height", String(h.h - 6));
    box.setAttribute("visibility", "visible");
    tip.innerHTML = `<b>${MODES[h.mode]} · ${esc(labels[h.row]![1]!)}</b><code>${esc(v.type)}</code>${v.msg ? `<span>“${esc(v.msg)}”</span>` : ""}`;
    tip.hidden = false;
    const tw = tip.offsetWidth;
    const th = tip.offsetHeight;
    tip.style.left = `${clamp(h.x + h.w / 2 - tw / 2, 4, width - tw - 4)}px`;
    const below = h.y + h.h + 4;
    tip.style.top = `${below + th > svg.clientHeight ? Math.max(4, h.y - th - 4) : below}px`;
  }
  function hide() {
    sel = -1;
    tip.hidden = true;
    svg.querySelector("[data-sel]")?.setAttribute("visibility", "hidden");
  }

  // A pointer over a verdict shows its message; a tap does the same on a touch screen, where no
  // pointer hovers (the tap also focuses the plot, which keeps the tip open).
  const point = (e: PointerEvent) => {
    const b = svg.getBoundingClientRect();
    const px = e.clientX - b.left;
    const py = e.clientY - b.top;
    const i = hits.findIndex((h) => px >= h.x && px < h.x + h.w && py >= h.y && py < h.y + h.h);
    if (i < 0) {
      if (document.activeElement !== plot) hide();
    } else if (i !== sel) show(i);
  };
  plot.addEventListener("pointermove", point);
  plot.addEventListener("pointerdown", point);
  plot.addEventListener("pointerleave", () => {
    if (document.activeElement !== plot) hide();
  });
  plot.addEventListener("focus", () => show(sel < 0 ? hits.findIndex((h) => parted[h.row] && h.mode === 1) : sel));
  plot.addEventListener("blur", hide);
  plot.addEventListener("keydown", (e) => {
    if (!hits.length) return;
    const h = hits[Math.max(0, sel)]!;
    let row = h.row;
    let mode: number = h.mode;
    if (e.key === "ArrowDown") row = Math.min(labels.length - 1, row + 1);
    else if (e.key === "ArrowUp") row = Math.max(0, row - 1);
    else if (e.key === "ArrowRight") mode = 1;
    else if (e.key === "ArrowLeft") mode = 0;
    else if (e.key === "Escape") return hide();
    else return;
    e.preventDefault();
    show(hits.findIndex((x) => x.row === row && x.mode === mode));
  });

  async function run(unchecked: boolean) {
    const mine = ++token;
    root.dataset.busy = "";
    const reply = await call("safety.modes", { check_finite: !unchecked });
    if (mine !== token) return;
    delete root.dataset.busy;
    if (!reply.ok) return failed(sum, reply.error);
    const cases = reply.cases as Case[];
    let refused = 0;
    let once = true;
    for (const c of cases)
      for (const o of [c.strict, c.hardened]) {
        if (!o.ok) refused++;
        // An error is recorded as exactly one fail_closed, the call's last event; a success records none.
        const closes = o.events.filter((e) => e === "fail_closed").length;
        if (o.ok ? closes !== 0 : closes !== 1 || o.events.at(-1) !== "fail_closed") once = false;
      }
    grid = meta.cases.map((m) => {
      const c = cases.find((x) => x.id === m.id)!;
      return [verdict(c.strict), verdict(c.hardened)];
    });
    parted = grid.map(([s, h]) => s.kind !== h.kind || s.type !== h.type);
    const n = cases.length;
    const differ = parted.filter(Boolean).length;
    sum.innerHTML = `<b>${refused}</b> of ${2 * n} calls refused with a typed error${once ? `, each logged as one <code>fail_closed</code> event` : ""}${differ ? ` · Hardened stricter on <b>${differ}</b> of ${n}` : ""} · ${(reply.ms as number).toFixed(1)} ms`;
    // The whole matrix in words, for a screen reader; the tip reads out each verdict as the keys move.
    const says = (v: Verdict) => `${v.kind === "no" ? "refused" : v.kind === "warn" ? "solved with a warning" : "solved"}, ${v.type}`;
    plot.setAttribute(
      "aria-label",
      `Each input through solve_with_audit, Strict then Hardened. ${labels
        .map(([id, label], r) => {
          const pair = id === "told" ? told : grid[r]!;
          return `${label}: ${says(pair[0])}; ${says(pair[1])}.`;
        })
        .join(" ")} Arrow keys move between verdicts.`,
    );
    draw();
  }

  new ResizeObserver(() => {
    if (Math.abs(plot.clientWidth - width) > 1) draw();
  }).observe(plot);
  toggle(root, "unchecked", (on) => void run(on));
  await run(false);
}
