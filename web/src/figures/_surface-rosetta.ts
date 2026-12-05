/**
 * The Rosetta board's tiles: one per everyday SciPy call, a square for every value it returns,
 * coloured by how far FrankenSciPy's answer is from SciPy's. Shared by the build, which draws the
 * tiles before any script runs, and by the figure, which draws them again with the live answers.
 */
import { esc } from "./_surface-symbols";

export interface TileOut {
  name: string;
  n: number;
  count?: boolean;
}
export interface TileSpec {
  call: string;
  outs: TileOut[];
}
/** Per output, per value: 0 same bits, 1 within 4 ulp, 2 within 256, 3 more, 4 one side exactly zero (|Δ| only), 5 a count that differs. */
export interface TileResult {
  buckets: number[][];
  /** Per output, what to write beside it; empty when every value has SciPy's bits. */
  notes: string[];
  summary: string;
}

export const BUCKETS = ["#fde725", "#5ec962", "#21918c", "#3b528b", "none", "#f6c453"];
/** The tile at a width, and its height; the height depends only on the outputs and the width. */
export function tile(spec: TileSpec, width: number, live: TileResult | null) {
  const wide = width >= 250;
  const P = wide ? 13 : 11; // square pitch
  const S = P - 2; // square size
  const pad = 12;
  const nameW = Math.max(...spec.outs.map((o) => o.name.length)) * 6.4 + 10;
  const noteW = wide ? 78 : 0;
  const x0 = pad + nameW;
  const cols = Math.max(4, Math.floor((width - x0 - pad - noteW + (P - S)) / P));
  // A wide tile carries its verdict under the title; a narrow one under its squares, on two lines.
  // A call too long for a narrow tile loses its module: "CubicSpline".
  const call = spec.call.length * 7.6 > width - 2 * pad ? spec.call.replace(/^.*\./, "") : spec.call;
  let g = `<text class="ro-t" x="${pad}" y="24">${esc(call)}</text>`;
  if (wide) g += `<text class="ro-s${live ? "" : " wait"}" x="${pad}" y="42">${esc(live ? live.summary : "running…")}</text>`;
  let y = wide ? 54 : 38;
  spec.outs.forEach((o, k) => {
    const lines = Math.ceil(o.n / cols);
    g += `<text class="ro-o" x="${pad}" y="${y + S / 2 + 4}">${esc(o.name)}</text>`;
    for (let i = 0; i < o.n; i++) {
      const b = live?.buckets[k]?.[i];
      const x = x0 + (i % cols) * P;
      const yy = y + Math.floor(i / cols) * P;
      const cls = b === undefined ? "wait" : b === 4 ? "zero" : "";
      g += `<rect class="${cls}" x="${x}" y="${yy}" width="${S}" height="${S}" rx="2"${b === undefined || b === 4 ? "" : ` fill="${BUCKETS[b]}"`}/>`;
    }
    const note = live?.notes[k];
    if (wide && note) g += `<text class="ro-n" x="${width - pad}" y="${y + S / 2 + 4}" text-anchor="end">${esc(note)}</text>`;
    y += Math.max(14, lines * P) + 6;
  });
  if (wide) return { svg: g, height: y + 6 };
  y += 11;
  const [a, b = ""] = (live ? live.summary : "running…").split(" · ");
  g += `<text class="ro-s${live ? "" : " wait"}" x="${pad}" y="${y}">${esc(a!)}</text><text class="ro-s" x="${pad}" y="${y + 15}">${esc(b)}</text>`;
  return { svg: g, height: y + 27 };
}
