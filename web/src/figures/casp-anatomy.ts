/**
 * One real SolveCertificate, as serde_json wrote it, drawn as a single annotated graphic: numbered
 * markers on the JSON, and leader lines out to short labels that show each field's live value.
 * The solve runs in this tab (fsci-linalg, fsci-runtime).
 */
import { call, decode, decodeAll } from "../client/engine";
import { $, embedded, failed, seg } from "./lib";
import { ACTION, ACTIONS, STATES, candidates, esc, hexBars, power, stateStrip, type Action } from "./_casp-common";

const MATRICES: Record<string, { family: string; n: number; kappa?: number; say: string }> = {
  hilbert: { family: "hilbert", n: 10, say: "Symmetric and nearly singular: the fast path answers." },
  wilkinson: { family: "wilkinson", n: 64, say: "Well conditioned, yet LU misses the accuracy test: CASP catches it, and QR answers." },
  randsvd: { family: "randsvd", n: 24, kappa: 1e10, say: "Ill conditioned and general: LU answers on the first try." },
};

const TITLE = ["", "What answered", "rcond estimate", "Structure", "Posterior", "Expected loss", "Accuracy", "state_digest"];

/** Which numbered field a key of the certificate belongs to. */
function markOf(key: string, parent: string | null): number | undefined {
  if (parent === "accuracy") return 6;
  if (parent === "decision") return key === "state_digest" ? 7 : 1;
  return ({ action: 1, fallback_active: 1, rcond_estimate: 2, structural_evidence: 3, posterior: 4, expected_losses: 5, chosen_expected_loss: 5, accuracy: 6 } as Record<string, number>)[key];
}

type Cls = "k" | "s" | "n" | "b" | "p";
interface Line {
  body: string;
  depth: number;
  mark?: number;
}
interface Row {
  text: string;
  cls: Cls[];
  indent: number;
  mark?: number;
  badge: boolean;
}

/** serde_json's pretty text with each array of numbers or strings folded onto one line; values are left as written. */
function lines(text: string): Line[] {
  const folded = text.replace(/\[\n((?:\s*[^\n[\]{}]+,?\n)+)\s*\]/g, (_, body: string) => `[${body.split("\n").map((s) => s.trim()).filter(Boolean).join(" ")}]`);
  const out: Line[] = [];
  const parents: (string | null)[] = [null];
  for (const raw of folded.split("\n")) {
    const depth = (raw.match(/^ */)![0].length / 2) | 0;
    const body = raw.trim();
    const key = body.match(/^"([^"]+)":/)?.[1];
    const parent = parents[parents.length - 1] ?? null;
    let mark = key ? markOf(key, parent) : undefined;
    if (body.startsWith("}") && parent === "accuracy") mark = 6;
    out.push({ body, depth, mark });
    if (body.endsWith("{")) parents.push(key ?? null);
    if (body.startsWith("}")) parents.pop();
  }
  return out;
}

function classify(body: string): Cls[] {
  const cls: Cls[] = new Array(body.length).fill("p");
  for (const m of body.matchAll(/("(?:\\.|[^"\\])*")(\s*:)?|(-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|\b(true|false|null)\b/g)) {
    const c: Cls = m[1] ? (m[2] ? "k" : "s") : m[3] ? "n" : "b";
    cls.fill(c, m.index!, m.index! + (m[1] ? m[1].length : m[0].length));
  }
  return cls;
}

/** Breaks lines longer than the budget after a comma or a colon, or inside a long string, with a hanging indent. */
function wrap(all: Line[], budget: number): Row[] {
  const rows: Row[] = [];
  const seen = new Set<number>();
  for (const l of all) {
    const cls = classify(l.body);
    let start = 0;
    let indent = l.depth * 2;
    while (start < l.body.length) {
      const room = Math.max(14, budget - indent);
      let cut = l.body.length;
      if (cut - start > room) {
        cut = -1;
        for (let i = start + room; i > start + 6; i--) {
          if (l.body[i - 1] === " " && (l.body[i - 2] === "," || l.body[i - 2] === ":")) {
            cut = i;
            break;
          }
        }
        if (cut < 0) cut = start + room;
      }
      const badge = l.mark !== undefined && !seen.has(l.mark);
      if (l.mark !== undefined) seen.add(l.mark);
      rows.push({ text: l.body.slice(start, cut).trimEnd(), cls: cls.slice(start, cut), indent, mark: l.mark, badge });
      start = cut;
      indent = l.depth * 2 + 2;
    }
  }
  return rows;
}

function tspans(text: string, cls: Cls[]) {
  let out = "";
  for (let i = 0; i < text.length; ) {
    let j = i;
    while (j < text.length && cls[j] === cls[i]) j++;
    out += `<tspan class="${cls[i]}">${esc(text.slice(i, j))}</tspan>`;
    i = j;
  }
  return out;
}

interface Facts {
  n: number;
  action: Action;
  first: Action;
  chosen: Action;
  fallback: boolean;
  rcond: number;
  structure: string;
  posterior: number[];
  losses: number[];
  be: number;
  bound: number | null;
  digest: string;
}

const FAST_HOW: Record<string, string> = {
  Symmetric: "fast path: Cholesky, then LDLᵀ",
  Triangular: "fast path: one triangular solve",
  Diagonal: "fast path: divide by the diagonal",
};
const name = (a: Action) => ACTION[a].long.replace(/\s*\(.*\)$/, "");

export default async function mount(root: HTMLElement) {
  const { acceptTol } = embedded<{ acceptTol: number }>(root, "casp-limits");
  const stage = $(root, "[data-stage]");
  const svg = $<SVGSVGElement>(root, "[data-svg]");
  const say = $(root, "[data-say]");
  let token = 0;
  let current: { rows: Line[]; f: Facts } | null = null;

  async function run(which: string) {
    const mine = ++token;
    const m = MATRICES[which]!;
    say.textContent = m.say;
    stage.classList.add("busy");
    const reply = await call("casp.solve", { family: m.family, n: m.n, kappa: m.kappa ?? 1e8, seed: 7, mode: "strict" });
    if (mine !== token) return;
    stage.classList.remove("busy");
    if (!reply.ok || !reply.certificate || !reply.certificate_text) {
      current = null;
      return failed(stage, reply.error ?? "The solve returned no certificate.");
    }
    const c = reply.certificate;
    const acc = c.accuracy;
    current = {
      rows: lines(reply.certificate_text as string),
      f: {
        n: reply.n,
        action: c.action,
        first: (c.decision.first_attempt ?? c.action) as Action,
        chosen: c.decision.action,
        fallback: c.fallback_active,
        rcond: decode(c.rcond_estimate),
        structure: c.structural_evidence,
        posterior: decodeAll(c.posterior),
        losses: decodeAll(c.expected_losses),
        be: acc ? decode(acc.normwise_backward_error) : decode(reply.backward_error),
        bound: acc && acc.forward_error_bound != null ? decode(acc.forward_error_bound) : null,
        digest: c.decision.state_digest,
      },
    };
    stage.querySelector(".noscript")?.remove();
    // After a failed solve the stage held only the message; this answer puts the drawing back.
    if (!svg.isConnected) stage.replaceChildren(svg);
    draw();
  }

  /* ---------- The callouts: a title on a rule, then the field's value drawn small ---------- */
  const T = 22; // the title row
  function callout(k: number, f: Facts, x: number, y: number, w: number, side: "l" | "r" | "s") {
    const title = TITLE[k]!;
    const tw = 30 + title.length * 7.4;
    // The rule carries the leader into a left-hand label; a right-hand label's leader ends at its number.
    const rule = side === "l" ? `<line class="ca-rule" x1="${x + Math.min(tw, w)}" x2="${x + w}" y1="${y + 9}" y2="${y + 9}"/>` : "";
    let body = "";
    let h = T;
    // Stacked under the JSON on a phone, a field's headline value sits on its title row.
    const inline = side === "s";
    const dy = inline ? -18 : 0;
    const vx = inline ? x + w : x;
    const vy = inline ? y + 13 : y + T + 16;
    const anchor = inline ? ' text-anchor="end"' : "";
    const big = (text: string, cls = "", fill = "#fff") => `<text class="ca-big ${cls}${inline ? " inl" : ""}" x="${vx}" y="${vy}"${anchor} style="fill:${fill}">${text}</text>`;
    const small = (text: string, at: number) => `<text class="ca-small" x="${x}" y="${y + at}">${text}</text>`;
    if (k === 1) {
      body = f.fallback
        ? `<text class="ca-big${inline ? " inl" : ""}" x="${vx}" y="${vy}"${anchor}><tspan class="ca-struck" style="fill:${ACTION[f.first].colour}">${ACTION[f.first].short}</tspan><tspan class="no-f"> ✕ </tspan><tspan class="ca-arrow">→ </tspan><tspan style="fill:${ACTION[f.action].colour}">${ACTION[f.action].short}</tspan><tspan class="ok-f"> ✓</tspan></text>`
        : big(esc(name(f.action)), "", ACTION[f.action].colour);
      body += small(f.fallback ? `caught: ${ACTION[f.first].short} missed ${power(acceptTol)}, ${ACTION[f.action].short} re-solved` : "first attempt, no fallback", T + 36 + dy);
      h = T + 42 + dy;
    } else if (k === 2) {
      const lg = f.rcond > 0 ? Math.max(-18, Math.log10(f.rcond)) : -18;
      const lost = f.rcond > 0 ? Math.min(16, Math.max(0, Math.round(-Math.log10(f.rcond)))) : 16;
      const gx = (v: number) => x + (w * -v) / 18;
      body = big(power(f.rcond, 3), "tab") + stateStrip(x, y + T + 26 + dy, w, 6) + `<g class="ca-pin" transform="translate(${gx(lg).toFixed(1)} ${y + T + 29 + dy})"><line y1="-6" y2="6"/><circle r="3.5"/></g>`;
      body += small(`up to ${lost} of x’s 16 digits at risk`, T + 52 + dy);
      h = T + 58 + dy;
    } else if (k === 3) {
      body = big(esc(f.structure)) + small(FAST_HOW[f.structure] ?? "no fast path: LU, QR or the SVD", T + 36 + dy);
      h = T + 42 + dy;
    } else if (k === 4) {
      let at = x;
      let bar = "";
      const keys: string[] = [];
      f.posterior.forEach((p, i) => {
        if (p <= 0) return;
        const bw = p * w;
        bar += `<rect x="${at.toFixed(1)}" y="${y + T + 4}" width="${Math.max(1, bw - 1.5).toFixed(1)}" height="14" rx="2" fill="${STATES[i]!.colour}"/>`;
        const label = `${STATES[i]!.short} ${(p * 100).toFixed(p < 0.01 ? 1 : 0)}%`;
        if (bw > label.length * 6.6 + 8) bar += `<text class="ca-in" x="${(at + 5).toFixed(1)}" y="${y + T + 15}" style="fill:${i >= 2 ? "#fff" : "#10140a"}">${label}</text>`;
        else keys.push(label);
        at += bw;
      });
      body = bar + (keys.length ? small(keys.join(" · "), T + 34) : small("belief over the four condition states", T + 34));
      h = T + 40;
    } else if (k === 5) {
      const cand = candidates(f.structure);
      const max = Math.log10(1 + Math.max(...cand.map((a) => f.losses[ACTIONS.indexOf(a)]!)));
      const lw = 66;
      const vw = 38;
      cand.forEach((a, i) => {
        const l = f.losses[ACTIONS.indexOf(a)]!;
        const pick = a === f.chosen;
        // After a fallback, the action that answered is marked beside the one the portfolio chose.
        const answered = f.fallback && a === f.action;
        const yy = y + T + 4 + i * 16;
        const bw = Math.max(2, ((w - lw - vw - 8) * Math.log10(1 + l)) / max);
        body += `<g class="ca-lr${pick ? " pick" : answered ? " ans" : ""}"><text class="ca-small" x="${x}" y="${yy + 9}">${ACTION[a].short}${answered ? '<tspan class="ok-f"> ✓</tspan>' : ""}</text><rect x="${x + lw}" y="${yy + 1}" width="${bw.toFixed(1)}" height="9" rx="2" fill="${ACTION[a].colour}"/><text class="ca-small tab" x="${x + w}" y="${yy + 9}" text-anchor="end">${l >= 10 ? l.toFixed(1) : l.toFixed(2)}</text></g>`;
      });
      h = T + 4 + cand.length * 16;
    } else if (k === 6) {
      const gx = (v: number) => x + (w * Math.min(18, -v)) / 18;
      const lb = f.be > 0 ? Math.log10(f.be) : -18;
      const tol = Math.log10(acceptTol);
      const pass = f.be <= acceptTol;
      const ty = y + T + 26 + dy;
      body = big(power(f.be), "tab", pass ? "#5fd38d" : "#ff6b81") + (inline ? "" : `<text class="ca-small" x="${x + w}" y="${y + T + 15}" text-anchor="end">backward error</text>`);
      body += `<rect class="ca-track" x="${x}" y="${ty}" width="${w}" height="6" rx="3"/><rect x="${gx(tol).toFixed(1)}" y="${ty}" width="${(x + w - gx(tol)).toFixed(1)}" height="6" rx="3" fill="#5fd38d" opacity="0.3"/><line class="ca-tol" x1="${gx(tol).toFixed(1)}" x2="${gx(tol).toFixed(1)}" y1="${ty - 5}" y2="${ty + 11}"/><g class="ca-pin" transform="translate(${gx(lb).toFixed(1)} ${ty + 3})"><line y1="-6" y2="6"/><circle r="3.5"/></g>`;
      const forward = `forward ≤ ${f.bound === null ? "–" : power(f.bound)}`;
      body += small(`${inline ? "backward error " : ""}${pass ? "passes" : "misses"} ${power(acceptTol)} · ${forward}`, T + 52 + dy);
      h = T + 58 + dy;
    } else if (k === 7) {
      const d = f.digest.replace("blake3:", "");
      body = hexBars(d, x, y + T + 3, w, 20) + small(`${d.slice(0, 10)}…${d.slice(-8)} · fresh portfolio`, T + 38);
      h = T + 44;
    }
    const head = `<circle class="ca-badge" cx="${x + 9}" cy="${y + 9}" r="9"/><text class="ca-bn" x="${x + 9}" y="${y + 12.5}" text-anchor="middle">${k}</text><text class="ca-title" x="${x + 26}" y="${y + 13}">${esc(title)}</text>`;
    return { svg: `<g class="ca-co" data-n="${k}">${rule}${head}${body}</g>`, h };
  }

  /* ---------- The whole drawing, laid out for the width it is shown at ---------- */
  let measured = 0;
  function charWidth(fs: number) {
    if (!measured) {
      const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
      t.setAttribute("class", "ca-code");
      t.setAttribute("font-size", "20");
      t.textContent = "0".repeat(20);
      svg.append(t);
      measured = t.getComputedTextLength() / 400 || 0.6;
      t.remove();
    }
    return measured * fs;
  }

  function draw() {
    if (!current || !svg.isConnected) return;
    const { rows: all, f } = current;
    const W = Math.max(280, Math.round(stage.clientWidth));
    const mode = W >= 1040 ? "wide" : W >= 700 ? "side" : "stack";
    const fs = mode === "stack" ? 10.5 : 11.5;
    const lh = mode === "stack" ? 15 : 16.5;
    const chw = charWidth(fs);
    const cw = mode === "wide" ? Math.min(300, Math.round(W * 0.235)) : mode === "side" ? Math.min(270, Math.round(W * 0.34)) : W;
    const gap = mode === "stack" ? 0 : 54;
    const px = mode === "wide" ? cw + gap : 0;
    const pw = mode === "wide" ? W - 2 * (cw + gap) : mode === "side" ? W - cw - gap : W;
    const gl = mode === "side" ? 16 : 30;
    const gr = mode === "stack" ? 12 : 30;
    const rows = wrap(all, Math.floor((pw - gl - gr) / chw));
    const top = 38;
    const panelH = top + rows.length * lh + 10;
    const sideOf = (k: number): "l" | "r" | "s" => (mode === "stack" ? "s" : mode === "side" ? "r" : k % 2 ? "l" : "r");

    // The JSON, with a band behind every row of a field for pointing, and the markers in the gutters.
    let code = `<rect class="ca-panel" x="${px}" y="0" width="${pw}" height="${panelH}" rx="14"/><text class="ca-cap" x="${px + gl}" y="22">SolveCertificate <tspan class="ca-dim">${f.n} × ${f.n}</tspan></text>`;
    const markers: Record<number, { x: number; y: number }> = {};
    rows.forEach((r, i) => {
      const base = top + i * lh + fs;
      if (r.mark) code += `<rect class="ca-band" data-n="${r.mark}" x="${px + 4}" y="${base - fs - 2}" width="${pw - 8}" height="${lh}" rx="4"/>`;
      code += `<text class="ca-code" x="${(px + gl + r.indent * chw).toFixed(1)}" y="${base}" font-size="${fs}">${tspans(r.text, r.cls)}</text>`;
      if (r.badge && r.mark) {
        const s = sideOf(r.mark);
        const cx = s === "r" ? px + pw - gr / 2 : px + gl / 2 + 1;
        markers[r.mark] = { x: cx, y: base - fs * 0.34 };
      }
    });
    for (const [k, m] of Object.entries(markers)) code += `<g class="ca-mk" data-n="${k}"><circle cx="${m.x}" cy="${m.y.toFixed(1)}" r="7.5"/><text x="${m.x}" y="${(m.y + 3.4).toFixed(1)}" text-anchor="middle">${k}</text></g>`;

    // The labels, each placed near its marker without overlapping the one above.
    let labels = "";
    let leaders = "";
    let H = panelH;
    const place = (ks: number[], x: number, w: number, side: "l" | "r") => {
      let floor = 0;
      for (const k of ks.sort((a, b) => markers[a]!.y - markers[b]!.y)) {
        const m = markers[k]!;
        const want = Math.max(floor, m.y - 9);
        const c = callout(k, f, x, want, w, side);
        labels += c.svg;
        const ax = side === "l" ? x + w : x;
        const ay = want + 9;
        const mx = side === "l" ? m.x - 8 : m.x + 8;
        const mid = (ax + mx) / 2;
        leaders += `<path class="ca-lead" data-n="${k}" d="M${mx.toFixed(1)} ${m.y.toFixed(1)}C${mid.toFixed(1)} ${m.y.toFixed(1)} ${mid.toFixed(1)} ${ay.toFixed(1)} ${ax.toFixed(1)} ${ay.toFixed(1)}"/>`;
        floor = want + c.h + 18;
        H = Math.max(H, want + c.h + 4);
      }
    };
    const ks = Object.keys(markers).map(Number);
    if (mode === "wide") {
      place(ks.filter((k) => k % 2), 0, cw, "l");
      place(ks.filter((k) => !(k % 2)), W - cw, cw, "r");
    } else if (mode === "side") {
      place(ks, W - cw, cw, "r");
    } else {
      // Below the JSON, one under another; the numbers tie each to its marker.
      let y = panelH + 22;
      for (const k of ks.sort((a, b) => a - b)) {
        const c = callout(k, f, 2, y, W - 4, "s");
        labels += c.svg;
        y += c.h + 18;
      }
      H = y - 14;
    }
    svg.setAttribute("viewBox", `0 0 ${W} ${Math.ceil(H)}`);
    svg.setAttribute("width", String(W));
    svg.setAttribute("height", String(Math.ceil(H)));
    svg.innerHTML = leaders + code + labels;
    const post = f.posterior.map((p, i) => (p > 0 ? `${STATES[i]!.short} ${(p * 100).toFixed(0)}%` : "")).filter(Boolean).join(", ");
    svg.setAttribute(
      "aria-label",
      `The SolveCertificate of a ${f.n} by ${f.n} solve, with seven fields marked. Answered by ${name(f.action)}${f.fallback ? ` after ${ACTION[f.first].short} missed the accuracy test` : ""}; rcond ${f.rcond.toExponential(2)}; structure ${f.structure}; posterior ${post}; expected loss of the choice ${f.losses[ACTIONS.indexOf(f.chosen)]!.toFixed(2)}; backward error ${f.be.toExponential(1)}; state digest ${f.digest.slice(7, 17)}.`,
    );
  }

  /* ---------- Pointing at a field lights its rows, marker, leader and label ---------- */
  svg.addEventListener("pointerover", (e) => {
    const n = (e.target as Element).closest<SVGElement>("[data-n]")?.dataset.n;
    if (n) svg.dataset.on = n;
    else delete svg.dataset.on;
  });
  svg.addEventListener("pointerleave", () => delete svg.dataset.on);

  let lastWidth = 0;
  new ResizeObserver(() => {
    if (!svg.isConnected) return;
    const w = Math.round(stage.clientWidth);
    if (w === lastWidth) return;
    lastWidth = w;
    draw();
  }).observe(stage);
  void document.fonts?.ready.then(() => {
    measured = 0;
    draw();
  });

  seg(root, "matrix", (v) => void run(v));
  await run("hilbert");
}

