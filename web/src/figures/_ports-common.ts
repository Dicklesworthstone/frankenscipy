/** Pieces the algorithms chapter's figures share: verdict lists, log-scale ticks and comparisons of recorded runs. */
import { decode } from "../client/engine";
import { escape } from "./_ports-escape";
import { fmt, ulps } from "./lib";

export type Tone = "ok" | "warn" | "info" | "bad";
export interface Verdict {
  tone: Tone;
  /** Trusted HTML, a few words: the figures build it from numbers and their own text. */
  html: string;
  /** The whole finding in a sentence, shown on hover. Plain text. */
  detail?: string;
}

/** The comparisons as a row of chips: a tone, a few words, and the full sentence on hover. */
export function verdicts(list: HTMLElement, items: Verdict[]) {
  list.innerHTML = items.map((v) => `<li class="${v.tone}"${v.detail ? ` title="${escape(v.detail)}"` : ""}>${v.html}</li>`).join("");
}

/** Beside a read-out: a tick when SciPy's value is the same, SciPy's value when it is not. */
export const versus = (same: boolean, theirs: string) =>
  same ? `<i class="vs" title="The same as SciPy’s">✓</i>` : `<small class="diff">SciPy ${theirs}</small>`;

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

export { escape };
