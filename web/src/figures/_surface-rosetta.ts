/**
 * The Rosetta board's tiles: one per everyday SciPy call, a square for every value it returns,
 * coloured by how closely FrankenSciPy's answer agrees with SciPy's. Shared by the build, which
 * draws the tiles before any script runs, and by the figure, which draws them again with the live
 * answers.
 */
import { esc } from "./_surface-symbols";

export interface TileOut {
  name: string;
  /** Where the output sits in the recording and in the engine's reply. */
  k: number;
  n: number;
  count?: boolean;
  /**
   * For an answer that two correct runs reach by different paths (an optimizer's minimum): the
   * absolute tolerance the repository's diff test holds it to, and how to write it.
   */
  tol?: { abs: number; label: string };
}
export interface TileSpec {
  call: string;
  outs: TileOut[];
}
/** Per output, per value: 0 same bits, 1 within 10⁻¹⁴ of the output's largest value, 2 within the test's tolerance, 3 further apart. */
export interface TileResult {
  buckets: number[][];
  /** Per output, what to write beside it. */
  notes: string[];
  /** The verdict in two parts, set on one line in a wide tile and on two in a narrow one. */
  summary: [string, string];
}

export const BUCKETS = ["#fde725", "#5ec962", "#21918c", "#3b528b"];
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
  const [first, second] = live ? live.summary : (["running…", ""] as const);
  let g = `<text class="ro-t" x="${pad}" y="24">${esc(call)}</text>`;
  if (wide) g += `<text class="ro-s${live ? "" : " wait"}" x="${pad}" y="42">${esc(second ? `${first} ${second}` : first)}</text>`;
  let y = wide ? 54 : 38;
  spec.outs.forEach((o, k) => {
    const lines = Math.ceil(o.n / cols);
    g += `<text class="ro-o" x="${pad}" y="${y + S / 2 + 4}">${esc(o.name)}</text>`;
    for (let i = 0; i < o.n; i++) {
      const b = live?.buckets[k]?.[i];
      const x = x0 + (i % cols) * P;
      const yy = y + Math.floor(i / cols) * P;
      g += `<rect${b === undefined ? ' class="wait"' : ""} x="${x}" y="${yy}" width="${S}" height="${S}" rx="2"${b === undefined ? "" : ` fill="${BUCKETS[b]}"`}/>`;
    }
    const note = live?.notes[k];
    if (wide && note) g += `<text class="ro-n" x="${width - pad}" y="${y + S / 2 + 4}" text-anchor="end">${esc(note)}</text>`;
    y += Math.max(14, lines * P) + 6;
  });
  if (wide) return { svg: g, height: y + 6 };
  y += 11;
  g += `<text class="ro-s${live ? "" : " wait"}" x="${pad}" y="${y}">${esc(first)}</text><text class="ro-s" x="${pad}" y="${y + 15}">${esc(second)}</text>`;
  return { svg: g, height: y + 27 };
}
