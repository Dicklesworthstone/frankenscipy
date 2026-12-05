/**
 * The audit ledger of a short session, and the solve's input fingerprint as one matrix entry
 * changes by a single bit: 0.0, −0.0, and the next double above zero. The entry is drawn as its
 * 64 bits, each fingerprint as an 8 × 8 grid of hex digits, and each ledger event with a small
 * picture of its own fingerprint.
 */
import { call, decode } from "../client/engine";
import { $, clamp, exact, failed, seg, ulps, viridis } from "./lib";

const A = [
  [4, 1, 0],
  [1, 3, 1],
  [0, 1, 2],
];
const B = [1, 2, 3];
/** What the page sends for A[0][2]. JSON has no −0, so it travels as the string the engine reads as −0.0. */
const CELL: Record<string, { send: number | string; value: number; shown: string }> = {
  "0": { send: 0, value: 0, shown: "0.0" },
  "-0": { send: "-0", value: -0, shown: "−0.0" },
  tiny: { send: 5e-324, value: 5e-324, shown: "5e−324" },
};
const CALLS: [name: string, text: string][] = [
  ["solve", "solve_with_audit(a, b, Strict)"],
  ["det", "det_with_audit(a, Strict)"],
  ["gamma", "gamma_with_audit(−2.0, Hardened)"],
  ["rfft", "rfft_with_audit([1, ∞, 0.5, −1])"],
];
const KIND: Record<string, string> = { casp_decision: "var(--chapter)", mode_decision: "var(--v-cyan)", fail_closed: "var(--refuse)" };

const esc = (s: string) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const hex = (fp: string) => fp.replace(/^blake3:/, "");

interface Event {
  input_fingerprint: string;
  action: { kind: string; action?: string; reason?: string; evidence?: { structural_evidence?: string } };
  outcome: string;
}
interface Run {
  key: string;
  fingerprint: string;
  x: number[];
  events: Event[];
  owner: number[];
}

/** The double's 64 bits, sign first. */
function bits(v: number) {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, v);
  let out = "";
  for (let i = 0; i < 8; i++) out += view.getUint8(i).toString(2).padStart(8, "0");
  return out;
}

/** What an event says in a few words. */
function said(e: Event) {
  const a = e.action;
  if (a.kind === "casp_decision") return String(a.action ?? "");
  if (a.kind === "fail_closed") return String(a.reason ?? "");
  return e.outcome;
}

/** One event as a JSON line, keys, strings and numbers set apart. */
function jsonLine(event: unknown) {
  return esc(JSON.stringify(event)).replace(/(&quot;)((?:[^&\\]|\\.|&(?!quot;))*?)\1(\s*:)?|(-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)/g, (m, _q, body, colon, n) => {
    if (n !== undefined) return `<span class="n">${m}</span>`;
    return colon ? `<span class="k">"${body}"</span>:` : `<span class="s">"${body}"</span>`;
  });
}

/**
 * The height draw() gives the drawing at the width it is shown, for a ledger of `events` events:
 * the system and its bits, the two fingerprints beside them or below on a phone, then the ledger,
 * beside the fingerprints from 1000px and below them under that. The build keeps this height for
 * the drawing until it is drawn.
 */
export function auditHeight(clientWidth: number, events: number) {
  const W = Math.max(280, Math.round(clientWidth));
  const layout = W >= 1000 ? "wide" : W >= 640 ? "mid" : "narrow";
  const aBottom = 34 + 3 * 30 + 30 + 54;
  const [c, gy] =
    layout === "wide"
      ? [clamp(Math.floor((W - 300 - 74 - 30 - 36 - 350) / 16), 18, 30), 34]
      : layout === "mid"
        ? [clamp(Math.floor((W - 300 - 60 - 24) / 16), 14, 28), 34]
        : [clamp(Math.floor((W - 18) / 16), 12, 26), aBottom + 50];
  const gBottom = gy + 8 * c;
  const ey = layout === "wide" ? 34 : Math.max(aBottom, gBottom + 34) + 40;
  const RH = layout === "narrow" ? 54 : 58;
  return Math.max(gBottom + 34, ey + events * RH, aBottom) + 4;
}

export default async function mount(root: HTMLElement) {
  const plot = $(root, "[data-plot]");
  const svg = $<SVGSVGElement>(root, "[data-svg]");
  const tip = $(root, "[data-tip]");
  const xEl = $(root, "[data-x]");
  const diffEl = $(root, "[data-diff]");
  const lines = $(root, "[data-lines]");
  let base: Run | null = null;
  let now: Run | null = null;
  let rows: { x: number; y: number; w: number; h: number; i: number }[] = [];
  let width = 0;
  let token = 0;

  async function fetchRun(key: string): Promise<Run | string> {
    const a = A.map((r) => [...r] as (number | string)[]);
    a[0]![2] = CELL[key]!.send;
    const reply = await call("safety.audit", { a, b: B });
    if (!reply.ok) return reply.error ?? "The engine did not answer.";
    return {
      key,
      fingerprint: reply.fingerprint,
      x: (reply.x as unknown[]).map(decode),
      events: reply.events as Event[],
      // Each event under the call that recorded it; per_call says how many each one added.
      owner: (reply.per_call as number[]).flatMap((n, c) => Array<number>(n).fill(c)),
    };
  }

  function draw() {
    if (!base || !now) return;
    const W = Math.max(280, Math.round(plot.clientWidth));
    width = W;
    const layout = W >= 1000 ? "wide" : W >= 640 ? "mid" : "narrow";
    const fpBase = hex(base.fingerprint);
    const fpNow = hex(now.fingerprint);
    const changed = [...fpNow].filter((c, i) => c !== fpBase[i]).length;
    let g = "";

    /* The system, and the edited entry as 64 bits. */
    const AW = layout === "narrow" ? W : 300;
    const cw = layout === "narrow" ? Math.min(52, (W - 70) / 4) : 52;
    const ch = 30;
    const mx = 14;
    const my = 34;
    g += `<text class="hd" x="0" y="14">THE SYSTEM A · x = b</text>`;
    g += `<path class="br" d="M${mx - 4} ${my}h-5v${3 * ch}h5M${mx + 3 * cw + 4} ${my}h5v${3 * ch}h-5"/>`;
    A.forEach((row, i) =>
      row.forEach((v, j) => {
        const cx = mx + j * cw + cw / 2;
        const cy = my + i * ch + ch / 2;
        if (i === 0 && j === 2) {
          g += `<rect class="hot" x="${cx - cw / 2 + 3}" y="${cy - ch / 2 + 3}" width="${cw - 6}" height="${ch - 6}" rx="6"/><text class="mv on" x="${cx}" y="${cy + 4.5}" text-anchor="middle">${CELL[now!.key]!.shown}</text>`;
        } else g += `<text class="mv" x="${cx}" y="${cy + 4.5}" text-anchor="middle">${v}</text>`;
      }),
    );
    const bx = mx + 3 * cw + 26;
    g += `<path class="br" d="M${bx - 4} ${my}h-5v${3 * ch}h5M${bx + 30} ${my}h5v${3 * ch}h-5"/>`;
    B.forEach((v, i) => (g += `<text class="mv" x="${bx + 13}" y="${my + i * ch + ch / 2 + 4.5}" text-anchor="middle">${v}</text>`));
    const by = my + 3 * ch + 30;
    const bits64 = bits(CELL[now.key]!.value);
    // Two rows of 32, sign first, coloured by the field each bit belongs to.
    const bw = AW / 32;
    g += `<text class="hd" x="0" y="${by - 10}">A[0][2] AS 64 BITS</text>`;
    for (let i = 0; i < 64; i++) {
      const on = bits64[i] === "1";
      const part = i === 0 ? "s" : i < 12 ? "e" : "m";
      g += `<rect class="bit ${part}${on ? " on" : ""}" x="${((i % 32) * bw).toFixed(2)}" y="${by + Math.floor(i / 32) * 16}" width="${(bw - 1.6).toFixed(2)}" height="13" rx="2"/>`;
    }
    [
      ["s", "sign"],
      ["e", "exponent"],
      ["m", "mantissa"],
    ].forEach(([k, label], i) => {
      const lx = i * 92;
      g += `<rect class="bit ${k}" x="${lx}" y="${by + 39}" width="9" height="9" rx="2"/><text class="bl" x="${lx + 14}" y="${by + 47}">${label}</text>`;
    });
    const setBits = [...bits64].filter((b) => b === "1").length;
    g += `<text class="bn" x="${AW}" y="${by - 10}" text-anchor="end">${setBits ? `${setBits} bit set` : "all 0"}</text>`;
    const aBottom = by + 54;

    /* The two fingerprints. */
    let c: number;
    let gx: number;
    let gy: number;
    if (layout === "wide") {
      c = clamp(Math.floor((W - 300 - 74 - 30 - 36 - 350) / 16), 18, 30);
      gx = 300 + 74;
      gy = 34;
    } else if (layout === "mid") {
      c = clamp(Math.floor((W - 300 - 60 - 24) / 16), 14, 28);
      gx = 300 + 60;
      gy = 34;
    } else {
      c = clamp(Math.floor((W - 18) / 16), 12, 26);
      gx = Math.round((W - (16 * c + 18)) / 2);
      gy = aBottom + 50;
    }
    const gap = layout === "narrow" ? 18 : 30;
    // The arrow from the entry into the hash.
    if (layout === "narrow") {
      g += `<path class="ar" d="M${W / 2} ${aBottom + 2}V${gy - 26}"/><path class="ah" d="M${W / 2 - 4} ${gy - 32}l4 6 4-6"/><text class="al" x="${W / 2 + 10}" y="${aBottom + 20}">BLAKE3</text>`;
    } else {
      const ay = gy + 4 * c;
      g += `<path class="ar" d="M${AW + 10} ${ay}H${gx - 12}"/><path class="ah" d="M${gx - 18} ${ay - 4}l6 4-6 4"/><text class="al" x="${(AW + gx) / 2 - 2}" y="${ay - 9}" text-anchor="middle">BLAKE3</text>`;
    }
    [
      [fpBase, "SOLVE WITH 0.0", false],
      [fpNow, "SOLVE NOW", true],
    ].forEach(([fp, label, isNow], k) => {
      const ox = gx + k * (8 * c + gap);
      g += `<text class="hd" x="${ox}" y="${gy - 10}">${label}</text>`;
      for (let i = 0; i < 64; i++) {
        const d = parseInt((fp as string)[i]!, 16);
        const diff = (fp as string)[i] !== (k ? fpBase : fpNow)[i];
        const x = ox + (i % 8) * c;
        const y = gy + Math.floor(i / 8) * c;
        g += `<rect class="hx${diff ? (isNow ? " lit" : " was") : ""}" x="${x + 1}" y="${y + 1}" width="${c - 2}" height="${c - 2}" rx="${c > 20 ? 4 : 3}" fill="${viridis(d / 15, diff && isNow ? 1 : 0.2)}"/><text class="hxt${diff && isNow ? (d >= 8 ? " lit" : " lit dark") : ""}" x="${x + c / 2}" y="${y + c / 2 + c * 0.17}" text-anchor="middle" style="font-size:${Math.round(c * 0.46)}px">${(fp as string)[i]}</text>`;
      }
    });
    const gBottom = gy + 8 * c;
    g += `<text class="cnt" x="${gx}" y="${gBottom + 26}"><tspan class="big">${changed}</tspan> of 64 hex digits changed</text>`;

    /* The ledger: each event, its call, what it recorded, and its own fingerprint. */
    let ex: number;
    let ey: number;
    let ew: number;
    if (layout === "wide") {
      ex = gx + 16 * c + gap + 36;
      ey = 34;
      ew = W - ex;
    } else {
      ex = 0;
      ey = Math.max(aBottom, gBottom + 34) + 40;
      ew = W;
    }
    const RH = layout === "narrow" ? 54 : 58;
    g += `<text class="hd" x="${ex}" y="${ey - 10}">A FRESH LEDGER · ${now.events.length} EVENTS</text>`;
    rows = [];
    now.events.forEach((e, i) => {
      const y = ey + i * RH;
      const call = CALLS[now!.owner[i]!] ?? ["", ""];
      const was = base!.events[i]?.input_fingerprint;
      const moved = was !== undefined && was !== e.input_fingerprint;
      const kind = e.action.kind;
      const ic = layout === "narrow" ? 3.4 : 4;
      const ix = ex + ew - 8 * ic - 2;
      g += `<g class="ev" data-ev="${i}"><rect class="evbg" x="${ex}" y="${y}" width="${ew}" height="${RH - 6}" rx="9"/>`;
      g += `<circle class="evn" cx="${ex + 15}" cy="${y + 17}" r="9"/><text class="evnt" x="${ex + 15}" y="${y + 21}" text-anchor="middle">${i + 1}</text>`;
      g += `<text class="evc" x="${ex + 32}" y="${y + 21}">${esc(call[1])}</text>`;
      const kw = kind.length * 6.2 + 14;
      g += `<rect class="kd" x="${ex + 32}" y="${y + 28}" width="${kw}" height="16" rx="5" style="--k:${KIND[kind] ?? "var(--faint)"}"/><text class="kdt" x="${ex + 39}" y="${y + 40}" style="fill:${KIND[kind] ?? "var(--faint)"}">${esc(kind)}</text>`;
      g += `<text class="evs" x="${ex + 32 + kw + 8}" y="${y + 40}">${esc(said(e))}</text>`;
      const fp = hex(e.input_fingerprint);
      for (let k = 0; k < 64; k++) {
        g += `<rect x="${(ix + (k % 8) * ic).toFixed(1)}" y="${(y + 6 + Math.floor(k / 8) * ic).toFixed(1)}" width="${ic - 0.5}" height="${ic - 0.5}" fill="${viridis(parseInt(fp[k]!, 16) / 15)}"/>`;
      }
      g += `<rect class="${moved ? "idm" : "ids"}" x="${ix - 2.5}" y="${y + 3.5}" width="${8 * ic + 4.5}" height="${8 * ic + 4.5}" rx="3"/>`;
      // On the second line, so a long call on the first never runs into it.
      g += `<text class="idl${moved ? " moved" : ""}" x="${ix - 9}" y="${y + 40}" text-anchor="end">${moved ? "NEW" : "SAME"}</text></g>`;
      rows.push({ x: ex, y, w: ew, h: RH - 6, i });
    });
    const H = Math.max(gBottom + 34, ey + now.events.length * RH, aBottom) + 4;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("width", String(W));
    svg.setAttribute("height", String(H));
    svg.innerHTML = g;
    svg.setAttribute(
      "aria-label",
      `A[0][2] is ${CELL[now.key]!.shown}. ${changed} of the 64 hex digits of the solve’s fingerprint differ from its fingerprint with 0.0. The ledger holds ${now.events.length} events: ${now.events.map((e, i) => `${CALLS[now!.owner[i]!]?.[0]}, ${e.action.kind}, ${said(e)}`).join("; ")}.`,
    );
  }

  /* An event's JSON line, on hover. */
  let tipHtml = "";
  plot.addEventListener("pointermove", (e) => {
    if (!now) return;
    const b = svg.getBoundingClientRect();
    const px = e.clientX - b.left;
    const py = e.clientY - b.top;
    const r = rows.find((h) => px >= h.x && px < h.x + h.w && py >= h.y && py < h.y + h.h);
    for (const el of svg.querySelectorAll(".ev")) el.classList.toggle("on", r !== undefined && el.getAttribute("data-ev") === String(r.i));
    if (!r) {
      tip.hidden = true;
      return;
    }
    // Rebuilt only when the event under the pointer changes, so moves within one row write nothing.
    const html = `<code>${jsonLine(now.events[r.i])}</code>`;
    if (html !== tipHtml) {
      tip.innerHTML = html;
      tipHtml = html;
    }
    tip.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = `${clamp(r.x + r.w - tw, 4, width - tw - 4)}px`;
    tip.style.top = `${r.y + r.h + 4}px`;
  });
  plot.addEventListener("pointerleave", () => {
    tip.hidden = true;
    for (const el of svg.querySelectorAll(".ev.on")) el.classList.remove("on");
  });

  // The 0.0 run every other is compared with, fetched once even if the first clicks overlap.
  let baseRun: Promise<Run | string> | null = null;
  async function run(key: string) {
    const mine = ++token;
    baseRun ??= fetchRun("0");
    const first = await baseRun;
    if (typeof first === "string") {
      baseRun = null;
      if (mine === token) failed(plot, first);
      return;
    }
    base = first;
    const got = key === "0" ? base : await fetchRun(key);
    if (mine !== token) return;
    if (typeof got === "string") return failed(plot, got);
    now = got;
    const sameX = now.x.every((v, i) => ulps(v, base!.x[i]!) === 0);
    xEl.innerHTML = `x = [${now.x.map((v) => exact(v)).join(", ")}]${key === "0" ? "" : sameX ? `<span class="ok-text">same bits</span>` : "<span>new input, new x</span>"}`;
    const moved = now.events.map((e, i) => e.input_fingerprint !== base!.events[i]?.input_fingerprint);
    const readers = CALLS.filter((_, c) => now!.owner.some((o, i) => o === c && moved[i])).map(([n]) => n);
    const solveRoute = (r: Run) => r.events.find((e) => e.action.kind === "casp_decision")?.action;
    const was = solveRoute(base);
    const is = solveRoute(now);
    diffEl.innerHTML =
      key === "0"
        ? "With 0.0 the two grids match."
        : `${sameX ? "x kept every bit" : is?.action !== was?.action ? `x moved: A is no longer exactly ${String(was?.evidence?.structural_evidence ?? "").toLowerCase()}, so CASP chose <code>${esc(String(is?.action))}</code> over <code>${esc(String(was?.action))}</code>` : "x moved"}. Only ${readers.map((r) => `<code>${r}</code>`).join(" and ")}, which read A, got new fingerprints.`;
    lines.innerHTML = now.events
      .map((e, i) => `<li><p class="sfa-call"><span class="num">${i + 1}</span>${esc(CALLS[now!.owner[i]!]?.[1] ?? "")}</p><code>${jsonLine(e)}</code></li>`)
      .join("");
    draw();
  }

  new ResizeObserver(() => {
    if (Math.abs(plot.clientWidth - width) > 1) draw();
  }).observe(plot);
  seg(root, "cell", (v) => void run(v));
  await run(root.querySelector<HTMLElement>('[data-seg="cell"] [aria-pressed="true"]')?.dataset.v ?? "-0");
}
