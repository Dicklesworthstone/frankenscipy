/**
 * One dense solve, start to finish: the matrix as a heatmap beside an instrument panel that reads
 * the solve's certificate (the evidence, the posterior, the expected loss of every action, the
 * attempts and the accuracy reached), all computed by fsci-linalg and fsci-runtime in this tab.
 */
import { call, decode, decodeAll } from "../client/engine";
import { $, $$, embedded, failed, fit, range, seg, viridis } from "./lib";
import { ACTION, ACTIONS, CENTRES, STATES, candidates, esc, highlight, power, stateStrip, sup, type Action } from "./_casp-common";

interface Limits {
  acceptTol: number;
  hardenedRcond: number;
}
interface Cert {
  action: Action;
  rcond_estimate: unknown;
  structural_evidence: string;
  posterior: unknown[];
  expected_losses: unknown[];
  chosen_expected_loss: unknown;
  fallback_active: boolean;
  decision: { action: Action; first_attempt: Action | null; scipy_route_first: boolean; state_digest: string };
  accuracy: {
    componentwise_backward_error: unknown;
    normwise_backward_error: unknown;
    forward_error_bound: unknown;
    forward_bound_method: string;
  } | null;
}

const PRESETS: Record<string, { family: string; n: number; kappa?: number; mode: string }> = {
  wilkinson: { family: "wilkinson", n: 64, mode: "strict" },
  hilbert: { family: "hilbert", n: 10, mode: "strict" },
  diagonal: { family: "diagonal", n: 16, kappa: 11.5, mode: "hardened" },
  refuse: { family: "singular", n: 16, mode: "hardened" },
};
const KAPPA_FAMILIES = new Set(["randsvd", "diagonal"]);
/** The rcond and backward-error scales run from 1 down to 1e-18. */
const LO = -18;
const INSTRUMENTS: [key: string, label: string][] = [
  ["evidence", "Evidence"],
  ["posterior", "Posterior"],
  ["loss", "Expected loss"],
  ["attempts", "Attempts"],
];
/** Dark text on the two light state colours, white on the two dark ones. */
const ON_STATE = ["#10140a", "#0b1a0f", "#fff", "#fff"];

export default async function mount(root: HTMLElement) {
  const limits = embedded<Limits>(root, "casp-limits");
  const main = $(root, "[data-main]");
  const sr = $(root, "[data-sr]");
  const canvas = $<HTMLCanvasElement>(root, "[data-heat]");
  const note = $(root, "[data-note]");
  const lo = $(root, "[data-lo]");
  const hi = $(root, "[data-hi]");
  const kappaWrap = $(root, "[data-kappa-wrap]");
  const state = { family: "randsvd", n: 24, kappa: 10, mode: "strict" };
  let matrix: number[][] = [];
  let last: any = null;
  /** The panel's width as the resize observer last read it; 0 until its first report. */
  let lastWidth = 0;
  let token = 0;
  let timer = 0;

  const presets = $$<HTMLButtonElement>(root, "[data-preset]");
  /** A preset stays lit only until a control moves away from it. */
  const unpress = () => {
    for (const o of presets) o.setAttribute("aria-pressed", "false");
  };
  const family = seg(root, "family", (v) => {
    state.family = v;
    unpress();
    schedule(0);
  });
  const mode = seg(root, "mode", (v) => {
    state.mode = v;
    unpress();
    schedule(0);
  });
  const n = range(root, "n", (v) => String(v), (v) => {
    state.n = v;
    unpress();
    schedule(140);
  });
  const kappa = range(root, "kappa", (v) => (v === 0 ? "1" : `10${sup(String(v).replace(/\.5$/, ""))}${String(v).endsWith(".5") ? "·⁵" : ""}`), (v) => {
    state.kappa = v;
    unpress();
    schedule(140);
  });
  for (const b of presets) {
    b.addEventListener("click", () => {
      const p = PRESETS[b.dataset.preset!]!;
      state.family = p.family;
      state.n = p.n;
      state.mode = p.mode;
      if (p.kappa !== undefined) state.kappa = p.kappa;
      family.set(p.family);
      mode.set(p.mode);
      n.set(p.n);
      kappa.set(state.kappa);
      for (const o of presets) o.setAttribute("aria-pressed", String(o === b));
      schedule(0);
    });
  }

  function schedule(ms: number) {
    kappaWrap.hidden = !KAPPA_FAMILIES.has(state.family);
    clearTimeout(timer);
    timer = window.setTimeout(() => void solve(), ms);
  }

  /* ---------- The heatmap ---------- */
  let heatSize = 0;
  fit(canvas, (w) => {
    heatSize = w;
    drawHeat();
  });
  function drawHeat() {
    if (!matrix.length || !heatSize) return;
    const size = matrix.length;
    const ctx = canvas.getContext("2d")!;
    const logs = matrix.flat().map((v) => (v === 0 ? NaN : Math.log10(Math.abs(v))));
    const finite = logs.filter(Number.isFinite);
    const min = Math.min(...finite);
    const max = Math.max(...finite);
    const img = ctx.createImageData(size, size);
    logs.forEach((l, i) => {
      const [r, g, b] = Number.isFinite(l)
        ? viridis(max > min ? (l - min) / (max - min) : 1)
            .match(/\d+/g)!
            .map(Number)
        : [9, 14, 21];
      img.data.set([r!, g!, b!, 255], i * 4);
    });
    // Drawn at the matrix's own size, then scaled up without smoothing, so each entry is a crisp square.
    const tmp = document.createElement("canvas");
    tmp.width = size;
    tmp.height = size;
    tmp.getContext("2d")!.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(tmp, 0, 0, canvas.width, canvas.height);
    lo.textContent = finite.length ? `10${sup(String(Math.floor(min)))}` : "–";
    hi.textContent = finite.length ? `10${sup(String(Math.ceil(max)))}` : "–";
  }

  /* ---------- One solve ---------- */
  async function solve() {
    const mine = ++token;
    main.classList.add("busy");
    const reply = await call("casp.solve", { family: state.family, n: state.n, kappa: 10 ** state.kappa, seed: 7, mode: state.mode });
    if (mine !== token) return;
    main.classList.remove("busy");
    if (!reply.ok) return failed(main, reply.error);
    last = reply;
    matrix = (reply.a as unknown[][]).map((r) => decodeAll(r));
    note.textContent = reply.note;
    drawHeat();
    canvas.setAttribute("aria-label", `Heatmap of the ${reply.n} by ${reply.n} matrix, colored by log10 of each entry's magnitude. ${reply.note}`);
    const cert = reply.certificate as Cert | undefined;
    main.innerHTML = cert ? solvedFrame(reply) : refusedFrame(reply);
    paint();
    sr.textContent = cert
      ? `rcond ${power(decode(cert.rcond_estimate))}, ${cert.structural_evidence.toLowerCase()}; the portfolio chose ${ACTION[cert.decision.action].short}${cert.fallback_active ? `, which missed the accuracy test; ${ACTION[cert.action].short} answered` : ` and it answered`}.`
      : `Refused: ${String(reply.error ?? "error").replace(/\s*\{.*$/, "")}.`;
  }

  /** The instrument panel as one drawing, which `paint` lays out for the width it is shown at. */
  function solvedFrame(reply: any) {
    return `<svg class="cd-svg cd-panel" data-panel role="img"></svg>
<details class="deep cd-cert"><summary>The certificate and audit event, as JSON</summary><div class="deep-body"><p>Each matrix is built in the engine from seed 7, with b = A·1, so the forward error is measured against the exact answer x = 1.</p><pre class="well">${highlight(reply.certificate_json)}</pre><p class="micro">Audit ledger</p><pre class="well">${(reply.audit as unknown[]).map((e) => highlight(e)).join("\n")}</pre></div></details>`;
  }

  /** Four instruments, two to a row where there is room, each in its own frame with a numbered title. */
  function panel(svg: SVGSVGElement, reply: any, cert: Cert) {
    // The panel's width as the resize observer last read it: a solve writes the panel's frame just
    // before this, and reading the width from the page would lay the page out again for it. The
    // frame does not change the panel's width, and any change of width reaches the observer, which
    // paints again before the page is drawn.
    const W = Math.max(260, lastWidth || Math.round(main.clientWidth));
    const cols = W >= 640 ? 2 : 1;
    const gap = cols > 1 ? 14 : 10;
    const cw = (W - gap * (cols - 1)) / cols;
    const pad = W < 400 ? 13 : 16;
    const head = 32;
    const iw = cw - 2 * pad;
    const route = !cert.decision.first_attempt ? "" : cert.decision.scipy_route_first ? "SciPy’s route first" : "its own choice first";
    const right: Record<string, string> = {
      evidence: `${cert.structural_evidence} · n = ${reply.n}`,
      posterior: "prior from rcond",
      loss: "one LU = 1",
      attempts: route,
    };
    const drawn = INSTRUMENTS.map(([k]) =>
      k === "evidence" ? evidence(iw, decode(cert.rcond_estimate), false) : k === "posterior" ? posterior(iw, decodeAll(cert.posterior)) : k === "loss" ? loss(iw, cert) : attempts(iw, reply, cert),
    );
    let g = "";
    let y = 0;
    for (let row = 0; row * cols < INSTRUMENTS.length; row++) {
      const ks = [...Array(cols).keys()].map((c) => row * cols + c).filter((i) => i < INSTRUMENTS.length);
      const th = pad + head + Math.max(...ks.map((i) => drawn[i]![0])) + pad;
      ks.forEach((i, c) => {
        const [key, label] = INSTRUMENTS[i]!;
        const x = c * (cw + gap);
        g += `<rect class="cd-frame" x="${x}" y="${y}" width="${cw.toFixed(1)}" height="${th}" rx="14"/>`;
        g += `<circle class="cd-no" cx="${x + pad + 10}" cy="${y + pad + 9}" r="10"/><text class="cd-nt" x="${x + pad + 10}" y="${y + pad + 13}" text-anchor="middle">${i + 1}</text><text class="cd-ht" x="${x + pad + 28}" y="${y + pad + 13}">${label}</text>`;
        if (right[key]) g += `<text class="cd-hr" x="${(x + cw - pad).toFixed(1)}" y="${y + pad + 13}" text-anchor="end">${esc(right[key]!)}</text>`;
        g += `<g transform="translate(${(x + pad).toFixed(1)} ${y + pad + head})">${drawn[i]![1]}</g>`;
      });
      y += th + gap;
    }
    const H = y - gap;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("width", String(W));
    svg.setAttribute("height", String(H));
    svg.setAttribute("aria-label", drawn.map((d) => d[2]).join(" "));
    svg.innerHTML = g;
  }

  function refusedFrame(reply: any) {
    const r = reply.rejected;
    const why = reply.error ? String(reply.error).replace(/\s*\{.*$/, "") : "Error";
    return `<div class="cd-refused"><p class="micro">Rejected before any factorization ran</p><p class="cd-big no-text">${esc(why)}</p>${
      r ? `<svg class="cd-svg" data-svg="evidence" role="img"></svg><p>Below ${power(decode(r.threshold))} an answer can lose every correct digit, so Hardened mode stops with a typed error and an audit event. Strict mode, like SciPy, solves and raises a warning.</p>` : `<p>fsci-linalg returned <code>${esc(String(reply.error))}</code>.</p>`
    }<details class="deep"><summary>The audit event it recorded</summary><div class="deep-body"><pre class="well">${(reply.audit as unknown[]).map((e) => highlight(e)).join("\n")}</pre></div></details></div>`;
  }

  function paint() {
    if (!last || !main.isConnected) return;
    const cert = last.certificate as Cert | undefined;
    const whole = main.querySelector<SVGSVGElement>("[data-panel]");
    if (whole && cert) return panel(whole, last, cert);
    // Refused: only the evidence, drawn at the width of the message around it.
    const svg = main.querySelector<SVGSVGElement>('[data-svg="evidence"]');
    if (!svg || !last.rejected) return;
    const w = Math.max(240, Math.round(svg.parentElement!.clientWidth - 2 * 21));
    const [h, body, label] = evidence(w, decode(last.rejected.rcond), true);
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("width", String(w));
    svg.setAttribute("height", String(h));
    svg.setAttribute("aria-label", label);
    svg.innerHTML = body;
  }

  /** 1 · Where the rcond estimate sits among the condition states and Hardened mode's threshold. */
  function evidence(w: number, rcond: number, refused: boolean): [number, string, string] {
    const narrow = w < 400;
    const x = (lg: number) => 6 + ((w - 12) * -lg) / -LO;
    const lg = rcond > 0 ? Math.max(LO, Math.log10(rcond)) : LO;
    const hard = Math.log10(limits.hardenedRcond);
    const px = x(lg);
    const value = `rcond ${power(rcond, 2)}`;
    const anchor = px < 70 ? "start" : px > w - 70 ? "end" : "middle";
    let g = `<text class="cd-pinv${refused ? " no" : ""}" x="${px.toFixed(1)}" y="13" text-anchor="${anchor}">${value}</text>`;
    // Each state named at its centre, unless the pin stands on the name.
    STATES.forEach((s, i) => {
      const text = narrow && i === 3 ? "Near-sing." : s.short;
      const tw = text.length * 6.6;
      const lx = i === 3 ? w - 6 : i === 0 ? 6 : x(CENTRES[i]!);
      const [a, b] = i === 3 ? [lx - tw, lx] : i === 0 ? [lx, lx + tw] : [lx - tw / 2, lx + tw / 2];
      if (px > a - 7 && px < b + 7) return;
      g += `<text class="cd-st" x="${lx}" y="34" text-anchor="${i === 3 ? "end" : i === 0 ? "start" : "middle"}">${text}</text>`;
    });
    g += stateStrip(6, 40, w - 12, 10);
    for (let e = 0; e >= LO; e -= 6) g += `<line class="cd-tk" x1="${x(e)}" x2="${x(e)}" y1="52" y2="56"/><text class="cd-tkl" x="${x(e)}" y="68" text-anchor="${e === 0 ? "start" : e === LO ? "end" : "middle"}">10${sup(e)}</text>`;
    g += `<line class="cd-hard" x1="${x(hard)}" x2="${x(hard)}" y1="36" y2="78"/><text class="cd-hardt" x="${x(hard) - 5}" y="84" text-anchor="end">Hardened refuses beyond →</text>`;
    g += `<g class="cd-pin${refused ? " no" : ""}" transform="translate(${px.toFixed(1)} 0)"><line y1="18" y2="54"/><circle cy="45" r="5.5"/></g>`;
    return [90, g, `rcond estimate ${power(rcond)} on a scale from 1 to 10^-18; Hardened mode refuses below ${power(limits.hardenedRcond)}.`];
  }

  /** 2 · The posterior over the four condition states, as one stacked bar. */
  function posterior(w: number, p: number[]): [number, string, string] {
    let at = 0;
    let g = `<rect class="cd-tr" x="0" y="0" width="${w}" height="30" rx="6"/>`;
    const pct = (v: number) => (v <= 0 ? "0%" : v < 0.001 ? "<0.1%" : `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`);
    p.forEach((v, i) => {
      if (v <= 0) return;
      const bw = v * w;
      g += `<rect x="${at.toFixed(1)}" y="0" width="${Math.max(1.5, bw - 2).toFixed(1)}" height="30" rx="6" fill="${STATES[i]!.colour}"/>`;
      const label = `${STATES[i]!.short} ${pct(v)}`;
      if (bw > label.length * 7.4 + 14) g += `<text class="cd-in" x="${(at + 10).toFixed(1)}" y="19.5" style="fill:${ON_STATE[i]}">${label}</text>`;
      at += bw;
    });
    // The key: every state with its share, the empty ones dimmed.
    const per = w < 480 ? 2 : 4;
    const kw = w / per;
    STATES.forEach((s, i) => {
      const kx = (i % per) * kw;
      const ky = 52 + Math.floor(i / per) * 19;
      g += `<g class="cd-key${p[i]! > 0 ? "" : " zero"}"><circle cx="${kx + 5}" cy="${ky - 4}" r="4.5" fill="${s.colour}"/><text x="${kx + 15}" y="${ky}">${s.short} <tspan class="cd-kv">${pct(p[i]!)}</tspan></text></g>`;
    });
    const said = p.map((v, i) => `${STATES[i]!.name} ${(v * 100).toFixed(1)}%`).join(", ");
    return [per === 2 ? 76 : 58, g, `Posterior: ${said}.`];
  }

  /** 3 · The expected loss of every action; the ones the structure rules out are marked. */
  function loss(w: number, cert: Cert): [number, string, string] {
    const losses = decodeAll(cert.expected_losses);
    const cand = new Set(candidates(cert.structural_evidence));
    const narrow = w < 400;
    const shown = ACTIONS.filter((a) => !narrow || cand.has(a));
    const lw = 78;
    const vw = 46;
    const bx = lw;
    const bmax = w - lw - vw - 8;
    const max = Math.log10(1 + 32);
    let g = "";
    shown.forEach((a, i) => {
      const y = 2 + i * 20;
      const on = cand.has(a);
      const l = losses[ACTIONS.indexOf(a)]!;
      const chosen = a === cert.decision.action;
      const answered = a === cert.action;
      const cls = `cd-lr${chosen ? " chosen" : ""}${on ? "" : " off"}`;
      g += `<g class="${cls}"><text class="cd-ln" x="0" y="${y + 12}"${on ? ` style="fill:${ACTION[a].colour}"` : ""}>${ACTION[a].short}</text>`;
      if (on) {
        const bw = Math.max(2, (bmax * Math.log10(1 + Math.max(0, l))) / max);
        g += `<rect class="cd-tr" x="${bx}" y="${y + 3}" width="${bmax}" height="11" rx="3"/><rect x="${bx}" y="${y + 3}" width="${bw.toFixed(1)}" height="11" rx="3" fill="${ACTION[a].colour}"/>`;
        const tag = chosen && answered ? "choice ✓" : chosen ? "choice" : answered ? "answered ✓" : "";
        if (tag) g += `<text class="cd-tag" x="${(bx + bw + 7).toFixed(1)}" y="${y + 12}">${tag}</text>`;
        g += `<text class="cd-v" x="${w}" y="${y + 12}" text-anchor="end">${l.toFixed(l >= 10 ? 1 : 2)}</text>`;
      } else {
        g += `<line class="cd-na" x1="${bx}" x2="${bx + bmax}" y1="${y + 8.5}" y2="${y + 8.5}"/><text class="cd-v" x="${w}" y="${y + 12}" text-anchor="end">n/a</text>`;
      }
      g += "</g>";
    });
    const said = [...cand].map((a) => `${ACTION[a].short} ${losses[ACTIONS.indexOf(a)]!.toFixed(2)}`).join(", ");
    return [shown.length * 20 + 2, g, `Expected loss in units of one LU solve: ${said}. The portfolio chose ${ACTION[cert.decision.action].short}.`];
  }

  /** 4 · The attempts in order, then each one's backward error against the accuracy test. */
  function attempts(w: number, reply: any, cert: Cert): [number, string, string] {
    const tried = [...((reply.attempts as { action: Action; trials: number; failures: number }[]) ?? [])];
    const first = cert.decision.first_attempt;
    const losses = decodeAll(cert.expected_losses);
    // The first attempt, then the others in the order a fresh portfolio re-ranks them.
    tried.sort((a, b) => (a.action === first ? -1 : b.action === first ? 1 : losses[ACTIONS.indexOf(a.action)]! - losses[ACTIONS.indexOf(b.action)]!));
    const acc = cert.accuracy;
    const be = acc ? decode(acc.normwise_backward_error) : decode(reply.backward_error);
    const luBe = reply.lu_backward_error != null ? decode(reply.lu_backward_error) : null;
    let g = "";
    // The chain of pills.
    let x = 0;
    tried.forEach((t, i) => {
      const ok = t.failures === 0;
      const text = `${ACTION[t.action].short} ${ok ? "✓" : "✕"}`;
      const pw = 22 + text.length * 8.2;
      if (i) {
        g += `<path class="cd-arrow" d="M${x - 22} 17h14m-5 -4 5 4 -5 4"/>`;
      }
      g += `<rect class="cd-pill ${ok ? "ok" : "no"}" x="${x}" y="3" width="${pw.toFixed(1)}" height="28" rx="14" stroke="${ACTION[t.action].colour}"/><text class="cd-pt" x="${(x + pw / 2).toFixed(1)}" y="21.5" text-anchor="middle"><tspan fill="${ACTION[t.action].colour}">${ACTION[t.action].short}</tspan><tspan class="${ok ? "ok-f" : "no-f"}"> ${ok ? "✓" : "✕"}</tspan></text>`;
      x += pw + 30;
    });
    // The accuracy scale: smaller is better, to the right; the test line splits pass from miss.
    const sx = (lg: number) => 6 + ((w - 12) * -Math.max(LO, Math.min(0, lg))) / -LO;
    const tol = Math.log10(limits.acceptTol);
    const y0 = 58;
    g += `<rect class="cd-tr" x="6" y="${y0}" width="${w - 12}" height="8" rx="4"/><rect x="${sx(tol)}" y="${y0}" width="${w - 6 - sx(tol)}" height="8" rx="4" fill="#5fd38d" opacity="0.28"/>`;
    g += `<line class="cd-tol" x1="${sx(tol)}" x2="${sx(tol)}" y1="${y0 - 8}" y2="${y0 + 16}"/><text class="cd-tkl" x="${sx(tol) + 5}" y="${y0 - 3}">accuracy test ${power(limits.acceptTol)}</text>`;
    const dots: [Action, number, boolean][] = [];
    if (cert.fallback_active && luBe !== null && (first ?? "DirectLU") === "DirectLU") dots.push(["DirectLU", luBe, false]);
    dots.push([cert.action, be, be <= limits.acceptTol]);
    for (const [a, v, ok] of dots) {
      const dx = sx(v > 0 ? Math.log10(v) : LO);
      const anchor = dx < 60 ? "start" : dx > w - 60 ? "end" : "middle";
      g += `<circle class="cd-dot" cx="${dx.toFixed(1)}" cy="${y0 + 4}" r="6" fill="${ACTION[a].colour}"/><text class="cd-dv ${ok ? "ok-f" : "no-f"}" x="${dx.toFixed(1)}" y="${y0 + 28}" text-anchor="${anchor}">${ACTION[a].short} ${power(v)}</text>`;
    }
    const fe = decode(reply.forward_error);
    const bound = acc && acc.forward_error_bound != null ? decode(acc.forward_error_bound) : null;
    const certified = bound === null ? "" : `certified ≤ ${power(bound)}`;
    g += `<text class="cd-cap" x="0" y="${y0 + 50}">forward error ${power(fe)}${certified ? `, ${certified}` : ""}</text>`;
    let h = y0 + 56;
    if (reply.warning) {
      g += `<text class="cd-cap warn" x="0" y="${h + 12}">LinAlgWarning: ${esc(String(reply.warning).replace(/\s*\{.*$/, ""))}</text>`;
      h += 18;
    }
    const said = tried.map((t) => `${ACTION[t.action].short} ${t.failures ? "missed" : "passed"}`).join(", then ");
    return [h, g, `Attempts: ${said}. Backward error ${power(be)} against the ${power(limits.acceptTol)} test.`];
  }

  new ResizeObserver(() => {
    // After a failed load the panel holds the message, and there is nothing to redraw.
    if (!main.isConnected) return;
    const w = Math.round(main.clientWidth);
    if (w === lastWidth) return;
    lastWidth = w;
    paint();
  }).observe(main);

  schedule(0);
}
