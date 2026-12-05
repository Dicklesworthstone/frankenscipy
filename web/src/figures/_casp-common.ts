/** Names, colours and small drawings the CASP figures share, so an action or a state looks the same in all five. */
import { viridis } from "./lib";

export const ACTIONS = ["DirectLU", "PivotedQR", "SVDFallback", "DiagonalFastPath", "TriangularFastPath", "SymmetricFastPath"] as const;
export type Action = (typeof ACTIONS)[number];

export const ACTION: Record<Action, { short: string; long: string; colour: string }> = {
  DirectLU: { short: "LU", long: "LU with partial pivoting", colour: "#6f9ce8" },
  PivotedQR: { short: "QR", long: "QR", colour: "#2fd0a4" },
  SVDFallback: { short: "SVD", long: "SVD", colour: "#f0a45a" },
  DiagonalFastPath: { short: "Diagonal", long: "Diagonal fast path", colour: "#c8e04a" },
  TriangularFastPath: { short: "Triangular", long: "Triangular fast path", colour: "#c8e04a" },
  SymmetricFastPath: { short: "Symmetric", long: "Symmetric fast path (Cholesky, then LDLᵀ)", colour: "#c8e04a" },
};

export const STATES = [
  { name: "Well conditioned", short: "Well", colour: "#fde725" },
  { name: "Moderate", short: "Moderate", colour: "#5ec962" },
  { name: "Ill conditioned", short: "Ill", colour: "#21918c" },
  { name: "Near singular", short: "Near-singular", colour: "#3b528b" },
] as const;

/**
 * Where fsci-runtime centres each state, in log10(rcond). Its prior is piecewise linear between
 * these, so a state carries the most weight within half the distance to its neighbours.
 */
export const CENTRES = [-2, -6, -11, -16] as const;

/** The fast path a structure admits, if any. */
export const FAST: Record<string, Action | null> = {
  General: null,
  Symmetric: "SymmetricFastPath",
  Triangular: "TriangularFastPath",
  Diagonal: "DiagonalFastPath",
};
export const candidates = (structure: string): Action[] => {
  const fast = FAST[structure];
  return fast ? ["DirectLU", "PivotedQR", "SVDFallback", fast] : ["DirectLU", "PivotedQR", "SVDFallback"];
};

export const esc = (s: string) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
/** Pretty JSON with keys, strings, numbers and literals marked for the `.well` colours. */
export function highlight(value: unknown) {
  return esc(JSON.stringify(value, null, 2)).replace(
    /("(?:\\.|[^"\\])*")(\s*:)?|\b(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b|\b(true|false|null)\b/g,
    (m, str, colon, n, lit) => {
      if (str) return colon ? `<span class="k">${str}</span>${colon}` : `<span class="s">${str}</span>`;
      if (n) return `<span class="n">${n}</span>`;
      if (lit) return `<span class="b">${lit}</span>`;
      return m;
    },
  );
}

export const sup = (e: number | string) => String(e).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(d)]!);

/** 1e-12 as "10⁻¹²"; other values as "3.5 × 10⁻¹⁴". */
export function power(v: number, digits = 2) {
  if (!Number.isFinite(v) || v <= 0) return v === 0 ? "0" : String(v);
  const e = Math.floor(Math.log10(v));
  const m = v / 10 ** e;
  if (Math.abs(m - 1) < 1e-9) return `10${sup(e)}`;
  if (e >= -2 && e <= 3) return Number(v.toPrecision(digits + 1)).toString();
  return `${m.toFixed(digits - 1)} × 10${sup(e)}`;
}

let gradients = 0;
/**
 * A strip of log10(rcond) from `hi` (left) to `lo` (right), coloured by the condition states as
 * the prior blends them: each state's colour at its centre, mixed linearly in between.
 */
export function stateStrip(x: number, y: number, w: number, h: number, hi = 0, lo = -18, opacity = 0.85) {
  const id = `cs${gradients++}`;
  const at = (c: number) => ((hi - c) / (hi - lo)).toFixed(4);
  const stops = CENTRES.map((c, i) => `<stop offset="${at(c)}" stop-color="${STATES[i]!.colour}"/>`).join("");
  return `<defs><linearGradient id="${id}" x1="0" x2="1" y1="0" y2="0">${stops}</linearGradient></defs><rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h}" rx="${Math.min(h / 2, 3)}" fill="url(#${id})" opacity="${opacity}"/>`;
}

/**
 * A hex digest as a bar code: one bar per hex digit, its height and colour set by the digit. With
 * `against`, a digit that differs from the other digest is drawn red and one that matches stays
 * in colour, so two equal digests read as the same picture.
 */
export function hexBars(hex: string, x: number, y: number, w: number, h: number, against?: string) {
  const d = hex.replace(/^blake3:/, "");
  const ref = against?.replace(/^blake3:/, "");
  const step = w / d.length;
  const bw = Math.max(1, step - (step > 5 ? 1.6 : step > 3 ? 0.9 : 0.4));
  let s = "";
  for (let i = 0; i < d.length; i++) {
    const v = parseInt(d[i]!, 16) / 15;
    const bh = h * (0.16 + 0.84 * v);
    const same = !ref || ref[i] === d[i];
    const fill = same ? viridis(0.2 + 0.8 * v) : "#ff6b81";
    s += `<rect x="${(x + i * step).toFixed(2)}" y="${(y + h - bh).toFixed(2)}" width="${bw.toFixed(2)}" height="${bh.toFixed(2)}" fill="${fill}"${same ? "" : ' class="hx-diff"'}/>`;
  }
  return s;
}

/** The four portfolios a certificate is replayed against, in the order the replay figure draws them. */
export const REPLAY_TILES: [key: string, title: string][] = [
  ["honest", "Snapshot before the solve"],
  ["bit", "One posterior bit flipped"],
  ["outcome", "Snapshot + one LU pass"],
  ["after", "Portfolio after the solve"],
];

/**
 * The replay drawing's frame at the width it is shown: the certificate's bar code, then its tiles,
 * two to a row where there is room. A row is taller only where it holds the flipped bit's tile,
 * which shows the bit's pattern. The build reads the height from here too, to keep the room.
 */
export function replayFrame(clientWidth: number) {
  const tiles = REPLAY_TILES.length;
  const bit = REPLAY_TILES.findIndex(([k]) => k === "bit");
  const W = Math.max(280, Math.round(clientWidth));
  // On a narrow screen what answered moves under the heading instead of beside it.
  const two = W < 520;
  const off = two ? 18 : 0;
  const cols = W >= 540 ? 2 : 1;
  const gap = 14;
  const tw = (W - gap * (cols - 1)) / cols;
  const top = 86 + off;
  const rows = Math.ceil(tiles / cols);
  const rowH = [...Array(rows).keys()].map((row) => (bit >= row * cols && bit < row * cols + cols ? 124 : 108));
  const rowY = rowH.map((_, row) => top + rowH.slice(0, row).reduce((a, h) => a + h + gap, 0));
  return { W, two, off, cols, gap, tw, rowH, rowY, H: rowY.at(-1)! + rowH.at(-1)! };
}

/** How many hex digits two digests share in place. */
export const sameDigits = (a: string, b: string) => {
  const x = a.replace(/^blake3:/, "");
  const y = b.replace(/^blake3:/, "");
  let k = 0;
  for (let i = 0; i < x.length; i++) if (x[i] === y[i]) k++;
  return k;
};
