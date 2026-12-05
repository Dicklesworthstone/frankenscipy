/** Pieces the algorithms chapter's figures share: verdict lists, log-scale ticks and comparisons of recorded runs. */
import { decode } from "../client/engine";
import { fmt, ulps } from "./lib";

export type Tone = "ok" | "info";
export interface Verdict {
  tone: Tone;
  /** Trusted HTML, a few words: the figures build it from numbers and their own text. */
  html: string;
}

/**
 * The comparisons as a row of chips, each a tone and a few words. Every word is on the chip, so
 * nothing depends on hovering.
 */
export function verdicts(list: HTMLElement, items: Verdict[]) {
  list.innerHTML = items.map((v) => `<li class="${v.tone}">${v.html}</li>`).join("");
}

/** Beside a read-out: a tick when SciPy's value is the same, SciPy's value beside it when it is not. */
export const versus = (same: boolean, theirs: string) =>
  same ? `<i class="vs" aria-label="the same as SciPy’s">✓</i>` : `<small class="ref">SciPy ${theirs}</small>`;

/**
 * The heights the LSODA and QUADPACK plots are drawn at, at the width they are shown: shorter on a
 * phone. The QUADPACK plot is the integrand above and its panels ranked by error below. The build
 * keeps the same heights for them until they are drawn.
 */
export const lsodaPlot = (w: number) => (w < 600 ? 330 : 410);
export const quadPlot = (w: number) => {
  const ph = w < 600 ? 230 : 290;
  return { ph, h: ph + (w < 600 ? 92 : 104) };
};

/** A whole number with grouping. */
export const n = (v: number) => fmt(v);

/** Superscript exponent: 10⁻⁵. */
export const pow10 = (e: number) => `10${String(e).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(d)]!)}`;

/** How many values of two arrays carry the same bits, and the first index that does not. */
export function sameBits(a: ArrayLike<number>, b: ArrayLike<number>) {
  let same = 0;
  let first = -1;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    if (ulps(a[i]!, b[i]!) === 0) same++;
    else if (first < 0) first = i;
  }
  if (a.length !== b.length && first < 0) first = len;
  return { same, first, all: a.length === b.length && same === len };
}

/** Index of the first unequal integer, or -1 if the arrays are equal. */
export function firstDiff(a: ArrayLike<number>, b: ArrayLike<number>) {
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) if (a[i] !== b[i]) return i;
  return a.length === b.length ? -1 : len;
}

/** Reply numbers (which may be "NaN"/"inf" strings) to a Float64Array. */
export const floats = (vs: unknown[]) => Float64Array.from(vs, decode);
