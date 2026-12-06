/**
 * Tile 1 of the overview's live gallery, linear algebra: fsci-linalg's SVD of a 128×128 photograph
 * (SciPy's `ascent`), and the picture rebuilt from its k largest singular values as the slider
 * moves. The factorization is fsci-linalg's, run once in this tab on the gallery's engine; the
 * rebuild is the page's own arithmetic on its factors, a sum of k rank-one terms, so the slider
 * answers without another call. The singular values are compared with SciPy 1.17.1's `svdvals` of
 * the same matrix, recorded when the page was built (tools/rec_live_svd.py).
 */
import { call, decodeAll, warm } from "../client/engine";
import { doubles, fmt, viridis } from "./lib";
import { addRange, addToggle, bytes, digits, floats32, frames, recorded, STAGE, tile } from "./_live-common";

interface Rec {
  w: number;
  h: number;
  /** The rank the tile opens at, which its still shows. */
  k: number;
  /** The pixels row by row, one byte each, base64. */
  pixels: string;
  /** scipy.linalg.svdvals of the pixels as doubles, base64. */
  svdvals: string;
}

/**
 * Where things sit on the 400×300 stage, the same numbers as tools/rec_live_svd.py, which draws
 * the still: the picture's square (x, y, side), the column of singular values (x, y, w, h), and
 * the column's log scale, from 10^log[0] to 10^log[1]. 00c-live-svd.css places the canvas there.
 */
const IMG = { x: 14, y: 14, side: 272 };
const COL = { x: 300, y: 14, w: 86, h: 272 };
const LOG = [-1.5, 4.2] as const;
/** The highest rank the slider reaches, and so the factors the engine sends back. */
const KMAX = 64;
/** The most rank-one terms added or taken away in one frame, which keeps a frame short on a phone. */
const STEP = 16;
const NS = "http://www.w3.org/2000/svg";

/** A singular value's bar colour, along viridis from yellow at the largest; rec_live_svd.py colours the still alike. */
export const barColour = (i: number, n: number) => viridis(0.97 - (0.8 * i) / (n - 1));

const pct = (v: number) => (v >= 0.9995 ? "100%" : v < 0.1 ? `${fmt(100 * v, 1)}%` : `${fmt(100 * v, v < 0.995 && v > 0.9 ? 1 : 0)}%`);

export default async function mount(root: HTMLElement) {
  const t = tile(root, "fsci-linalg");
  // Nothing is fetched until the tile is about to be seen: the recording and the gallery's engine
  // then load side by side. The still holds the stage meanwhile.
  await t.near();
  warm("live");
  const rec = await recorded<Rec>("live-svd");
  const { w: W, h: H } = rec;
  const pixels = bytes(rec.pixels);
  const scipy = doubles(rec.svdvals);
  let k = rec.k;
  let original = false;

  /* ---------- The drawing: the picture on a canvas, the singular values in an SVG over the stage ---------- */
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  canvas.className = "lvs-img";
  const ctx = canvas.getContext("2d")!;
  const image = ctx.createImageData(W, H);
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${STAGE.w} ${STAGE.h}`);
  svg.setAttribute("class", "lvs-over");
  svg.setAttribute("aria-hidden", "true");
  const tag = document.createElement("p");
  tag.className = "lvs-tag";
  t.stage.append(canvas, svg, tag);

  /* ---------- The readout and the description ---------- */
  let svdMs = NaN;
  const energy = (s: ArrayLike<number>, n: number) => {
    let kept = 0;
    let all = 0;
    for (let i = 0; i < s.length; i++) {
      all += s[i]! * s[i]!;
      if (i < n) kept += s[i]! * s[i]!;
    }
    return kept / all;
  };
  const storage = (n: number) => (n * (W + H + 1)) / (W * H);
  function report(s: ArrayLike<number>) {
    const e = energy(s, k);
    t.readout([
      ["Energy", pct(e), `The share of the squared singular values, Σσ², that the first ${k} carry`],
      ["Storage", pct(storage(k)), `k(m + n + 1) numbers in place of the ${W} × ${H} pixels`],
      [`SVD ${H}×${W}`, Number.isNaN(svdMs) ? "–" : `${fmt(svdMs, 1)} ms`, `fsci-linalg’s svd of the ${H} × ${W} matrix of grey levels, timed inside the engine in this tab`],
    ]);
    t.describe(
      original
        ? `The original ${W} by ${H} photograph of people climbing stairs, beside its ${s.length} singular values on a log scale.`
        : `The photograph rebuilt from its ${k} largest singular values, ${pct(e)} of the energy in ${pct(storage(k))} of the numbers, beside all ${s.length} singular values on a log scale with the first ${k} lit.`,
    );
    tag.textContent = original ? "Original" : `Rank ${k}`;
  }

  /* ---------- The controls ---------- */
  // Until the engine answers, the readout is SciPy's recording and the still is its picture.
  let changed = () => report(scipy);
  addRange(t, {
    name: "rank",
    label: "Rank k",
    min: 1,
    max: KMAX,
    step: 1,
    value: k,
    shown: (v) => String(v),
    onInput: (v) => {
      k = v;
      changed();
    },
  });
  addToggle(t, "original", "Original", false, (on) => {
    original = on;
    changed();
  });
  report(scipy);

  const reply = await call("live.svd", { w: W, h: H, keep: KMAX, pixels: Array.from(pixels) });
  if (!reply.ok) return t.fail(`fsci-linalg did not answer: ${reply.error}`);
  const s = Float64Array.from(decodeAll(reply.s as unknown[]));
  const U = floats32(reply.u as string);
  const V = floats32(reply.vt as string);
  svdMs = Number(reply.svd_ms);

  /* ---------- The singular values: every bar in its colour, dimmed, and the first k lit over them ---------- */
  const step = COL.h / s.length;
  const len = (v: number) => Math.max(1, (COL.w * (Math.log10(Math.max(v, 10 ** LOG[0])) - LOG[0])) / (LOG[1] - LOG[0]));
  let bars = "";
  for (let i = 0; i < s.length; i++) {
    const y = (COL.y + i * step).toFixed(2);
    bars += `<path d="M${COL.x} ${y}h${len(s[i]!).toFixed(2)}v${(step * 0.62).toFixed(2)}H${COL.x}Z" fill="${barColour(i, s.length)}"/>`;
  }
  svg.innerHTML = `<defs><clipPath id="lvs-lit"><rect x="${COL.x - 8}" y="${COL.y}" width="${COL.w + 8}" height="0"/></clipPath></defs><g class="lvs-dim">${bars}</g><g clip-path="url(#lvs-lit)">${bars}</g><path class="lvs-mark" d=""/><text class="lvs-k" x="${COL.x + COL.w}" text-anchor="end"></text>`;
  const clip = svg.querySelector("clipPath rect")!;
  const mark = svg.querySelector(".lvs-mark")!;
  const label = svg.querySelector(".lvs-k")!;
  function spectrum() {
    const edge = COL.y + k * step - step * 0.14;
    clip.setAttribute("height", original ? "0" : (k * step).toFixed(2));
    mark.setAttribute("d", `M${COL.x - 6} ${edge.toFixed(2)}H${COL.x + COL.w}`);
    label.setAttribute("y", (edge + (k > 52 ? -5 : 13)).toFixed(2));
    label.textContent = `k = ${k}`;
    svg.classList.toggle("whole", original);
  }

  /* ---------- The picture: rank-one terms summed into `acc`, a few per frame ---------- */
  const acc = new Float64Array(W * H);
  let have = 0;
  /** Adds (or with sign −1 takes away) the j-th term, σⱼ uⱼ vⱼᵀ. */
  function term(j: number, sign: number) {
    const sj = sign * s[j]!;
    const uo = j * H;
    const vo = j * W;
    for (let i = 0; i < H; i++) {
      const a = sj * U[uo + i]!;
      const row = i * W;
      for (let x = 0; x < W; x++) acc[row + x]! += a * V[vo + x]!;
    }
  }
  function paint(src: ArrayLike<number>) {
    // The canvas clamps to 0…255 and rounds each value, as the still's np.rint and np.clip did.
    const d = image.data;
    for (let p = 0, q = 0; p < src.length; p++, q += 4) {
      const g = src[p]!;
      d[q] = g;
      d[q + 1] = g;
      d[q + 2] = g;
      d[q + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  }
  const redraw = frames(root, () => {
    let more = false;
    if (!original) {
      // Going down by more than the rank that remains is quicker from zero, and sheds rounding.
      if (k < have && have - k > k) {
        acc.fill(0);
        have = 0;
      }
      for (let n = 0; n < STEP && have !== k; n++) {
        if (have < k) term(have++, 1);
        else term(--have, -1);
      }
      more = have !== k;
    }
    paint(original ? pixels : acc);
    spectrum();
    return more;
  });
  changed = () => {
    report(s);
    redraw();
  };

  // The first picture is drawn whole, then the drawing takes the still's place.
  while (have < k) term(have++, 1);
  paint(acc);
  spectrum();
  report(s);
  t.live();
  t.agree(digits(s, scipy), "singular values");
}
