/**
 * One certificate replayed against four portfolios with fsci_linalg::replay_decision: the snapshot
 * taken just before the solve, the certificate with one posterior bit flipped, the snapshot after
 * one more recorded outcome, and the portfolio as the solve left it. Drawn as four tiles, each with
 * its state digest as a bar code beside the certificate's, so a match reads as the same picture.
 */
import { call, decode } from "../client/engine";
import { $, failed, reduced, seg } from "./lib";
import { ACTION, esc, hexBars, power, sameDigits, type Action } from "./_casp-common";

const MATRICES: Record<string, { family: string; n: number; kappa?: number }> = {
  hilbert: { family: "hilbert", n: 8 },
  wilkinson: { family: "wilkinson", n: 64 },
  randsvd: { family: "randsvd", n: 24, kappa: 1e10 },
};
const STATE = ["Well", "Moderate", "Ill", "Near-singular"];

interface Report {
  replayed: boolean;
  reason: string;
}

/** The engine's reason in a few words; the full sentence is in the fold below. */
function cause(r: Report) {
  if (r.replayed) return "same choice, posterior, losses";
  if (r.reason.startsWith("portfolio state digest")) return "refused: another state decided";
  if (r.reason.startsWith("posterior")) return "refused: posterior differs";
  if (r.reason.includes("expected loss")) return "refused: losses differ";
  return "refused";
}

export default async function mount(root: HTMLElement) {
  const svg = $<SVGSVGElement>(root, "[data-svg]");
  const stage = svg.parentElement as HTMLElement;
  const words = $(root, "[data-words]");
  let token = 0;
  let current: any = null;

  async function run(which: string) {
    const mine = ++token;
    const reply = await call("casp.replay", { ...MATRICES[which]!, seed: 7, mode: "strict" });
    if (mine !== token) return;
    if (!reply.ok) {
      current = null;
      return failed(stage, reply.error);
    }
    current = reply;
    // After a failed call the stage held only the message; this answer puts the drawing back.
    if (!svg.isConnected) stage.replaceChildren(svg);
    svg.classList.remove("run");
    draw();
    const r = reply.reports as Record<string, Report>;
    words.innerHTML = TILES.map(([k, title]) => `<li><b>${title}</b> <code>${esc(r[k]!.reason || "replayed")}</code></li>`).join("");
    if (reduced || visible) requestAnimationFrame(() => requestAnimationFrame(() => svg.classList.add("run")));
  }

  const TILES: [key: string, title: string][] = [
    ["honest", "Snapshot before the solve"],
    ["bit", "One posterior bit flipped"],
    ["outcome", "Snapshot + one LU pass"],
    ["after", "Portfolio after the solve"],
  ];

  function draw() {
    if (!current || !svg.isConnected) return;
    const reply = current;
    const W = Math.max(280, Math.round(stage.clientWidth));
    const c = reply.certificate;
    const action = c.action as Action;
    const digest = (c.decision.state_digest as string).replace("blake3:", "");
    const f = reply.flipped;
    const r = reply.reports as Record<string, Report>;
    const digests: Record<string, string> = {
      honest: reply.snapshot_digest,
      bit: reply.snapshot_digest,
      outcome: reply.nudged_digest,
      after: reply.after_digest,
    };

    // The certificate: its digest as the reference bar code.
    // On a narrow screen what answered moves under the heading instead of beside it.
    const two = W < 520;
    const off = two ? 18 : 0;
    let g = `<text class="rp-k" x="0" y="13">Certificate’s state_digest</text><text class="rp-meta" x="${two ? 0 : W}" y="${13 + off}"${two ? "" : ' text-anchor="end"'}>answered by <tspan style="fill:${ACTION[action].colour}">${ACTION[action].short}</tspan>, rcond ${power(decode(c.rcond_estimate), 2)}</text>`;
    g += hexBars(digest, 0, 22 + off, W, 30);
    g += `<text class="rp-hex" x="0" y="${70 + off}">${digest.slice(0, W < 420 ? 20 : 32)}…</text>`;

    // The four replays, two to a row where there is room.
    const cols = W >= 540 ? 2 : 1;
    const gap = 14;
    const tw = (W - gap * (cols - 1)) / cols;
    const top = 86 + off;
    // A row is taller only where it holds the flipped bit's pattern.
    const rows = Math.ceil(TILES.length / cols);
    const rowH = [...Array(rows).keys()].map((row) => (TILES.slice(row * cols, row * cols + cols).some(([k]) => k === "bit") ? 124 : 108));
    const rowY = rowH.map((_, row) => top + rowH.slice(0, row).reduce((a, h) => a + h + gap, 0));
    TILES.forEach(([key, title], i) => {
      const tx = (i % cols) * (tw + gap);
      const ty = rowY[Math.floor(i / cols)]!;
      const th = rowH[Math.floor(i / cols)]!;
      const ok = r[key]!.replayed;
      const d = digests[key]!.replace("blake3:", "");
      const same = sameDigits(d, digest);
      const pad = 16;
      let t = `<rect class="rp-tile ${ok ? "ok" : "no"}" x="${tx}" y="${ty}" width="${tw.toFixed(1)}" height="${th}" rx="14"/>`;
      t += `<circle class="rp-badge ${ok ? "ok" : "no"}" cx="${tx + pad + 13}" cy="${ty + pad + 13}" r="13"/><text class="rp-glyph" x="${tx + pad + 13}" y="${ty + pad + 18}" text-anchor="middle">${ok ? "✓" : "✕"}</text>`;
      t += `<text class="rp-title" x="${tx + pad + 36}" y="${ty + pad + 11}">${title}</text><text class="rp-sub ${ok ? "ok-f" : "no-f"}" x="${tx + pad + 36}" y="${ty + pad + 27}">${ok ? "Replayed, bit for bit" : cause(r[key]!)}</text>`;
      t += hexBars(d, tx + pad, ty + 56, tw - 2 * pad, 24, digest);
      const match = same === d.length;
      t += `<text class="rp-dg ${match ? "ok-f" : "no-f"}" x="${tx + pad}" y="${ty + 98}">${match ? "= certificate’s digest" : `≠ certificate’s: ${same} of ${d.length} digits agree`}</text>`;
      if (key === "bit") {
        // The flipped bit, as the last hex digit of the weight's bit pattern.
        const a = f.before_bits as string;
        const b = f.after_bits as string;
        const k = [...a].findIndex((ch, j) => ch !== b[j]);
        t += `<text class="rp-bits" x="${tx + pad}" y="${ty + 114}">${STATE[f.index]} weight 0x${a.slice(0, k)}<tspan class="hi">${a[k]}→${b[k]}</tspan>${a.slice(k + 1)}</text>`;
      }
      g += `<g class="rp-t" style="--d:${(i * 0.16).toFixed(2)}s">${t}</g>`;
    });
    const H = rowY.at(-1)! + rowH.at(-1)!;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("width", String(W));
    svg.setAttribute("height", String(H));
    svg.innerHTML = g;
    svg.setAttribute(
      "aria-label",
      `The certificate, answered by ${ACTION[action].short}, replayed against four portfolios. ${TILES.map(([k, title]) => `${title}: ${r[k]!.replayed ? "replayed" : "refused"}`).join("; ")}.`,
    );
  }

  // The tiles play in when the reader reaches them, not while the figure loads off screen.
  let visible = false;
  new IntersectionObserver(
    (entries) => {
      if (!entries.some((e) => e.isIntersecting)) return;
      visible = true;
      svg.classList.add("run");
    },
    { threshold: 0.2 },
  ).observe(svg);

  let lastWidth = 0;
  new ResizeObserver(() => {
    if (!svg.isConnected) return;
    const w = Math.round(stage.clientWidth);
    if (!current || w === lastWidth) return;
    lastWidth = w;
    draw();
  }).observe(stage);

  seg(root, "matrix", (v) => void run(v));
  await run("hilbert");
}
