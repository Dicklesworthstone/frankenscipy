/**
 * Tile 7 of the overview's live gallery, signal processing and the FFT: two seconds of a chirp
 * sweeping from 20 to 200 Hz, buried under a 360 Hz whine two and a half times as loud and white
 * noise, and a Butterworth low-pass filter that digs it out. fsci-signal designs the filter in
 * second-order sections (`butter_sos`), runs it forward and backward (`sosfiltfilt`), and takes the
 * spectrogram of the input and of what comes out (`spectrogram`, its FFTs fsci-fft's); the slider
 * moves the cutoff and asks again. The spectrogram is drawn in colour where the filter keeps the
 * signal and in grey where it takes it away; below it, the noisy waveform faint and the filtered
 * one bright. The filtered samples and the input's spectrogram are compared with SciPy 1.17.1's
 * `sosfiltfilt` and `spectrogram` of the same 2,000 doubles, recorded when the page was built
 * (tools/rec_live_chirp.py), which also drew the still this tile opens on.
 */
import { call, warm } from "../client/engine";
import { agreement } from "./lib";
import { addRange, addToggle, bytes, floats32, frames, oneAtATime, recorded, STAGE, tile, type Digits } from "./_live-common";

interface Rec {
  fs: number;
  n: number;
  order: number;
  /** The cutoff (Hz) the tile opens at, which its still shows and SciPy's `y` was filtered at. */
  cutoff: number;
  nperseg: number;
  noverlap: number;
  /** The noisy signal, base64 of f64: what the page sends the engine. */
  x: string;
  /** The chirp alone, base64 of f32: what the signal-to-noise figure measures against. */
  clean: string;
  /** scipy.signal.sosfiltfilt of x through butter(order, cutoff, fs, output="sos"), base64 of f64. */
  y: string;
  /** scipy.signal.spectrogram of x, nt time slices of nf frequencies, base64 of f64. */
  nt: number;
  nf: number;
  sx: string;
}

/**
 * Where things sit on the 400×300 stage, the same numbers as tools/rec_live_chirp.py, which draws
 * the still: the spectrogram's panel and the waveform's lane (x, y, w, h), the waveform's units per
 * unit of amplitude, the spectrogram's colour scale in dB and the attenuation at which a cell is
 * drawn wholly as removed, and the envelope's columns. 00c-live-chirp.css places the canvas there.
 */
const SPEC = { x: 14, y: 14, w: 372, h: 136 };
const WAVE = { x: 14, y: 160, w: 372, h: 94 };
const AMP = 10.5;
const DB = [-44, -6] as const;
const GONE = 24;
const COLS = 372;
/** The signal and the spectrogram, as the recorder makes them: what the still and the reply's shapes assume. */
const FS = 1000;
const N = 2000;
const NPERSEG = 128;
const NOVERLAP = 96;
const NT = 59;
const NF = 65;
/** The slider's reach (Hz), and the cutoff it opens at, as the recording's `cutoff`. */
const LOW = 20;
const HIGH = 480;
const OPEN = 220;
const NS = "http://www.w3.org/2000/svg";

/** The samples both panels show, [A, B): one step around each spectrogram segment's centre (48 to 1,952). */
const STEP = NPERSEG - NOVERLAP;
const A = NPERSEG / 2 - STEP / 2;
const B = NPERSEG / 2 + (NT - 1) * STEP + STEP / 2;
/** The frequencies the spectrogram's rows cover: 0 to Nyquist and half a bin beyond each end. */
const F0 = -FS / NPERSEG / 2;
const F1 = FS / 2 + FS / NPERSEG / 2;
const yOf = (f: number) => SPEC.y + SPEC.h - (SPEC.h * (f - F0)) / (F1 - F0);

/** Viridis at lib.ts's eleven stops, as numbers for an ImageData; rec_live_chirp.py rounds alike. */
const STOPS = [
  [68, 1, 84],
  [72, 36, 117],
  [65, 68, 135],
  [53, 95, 141],
  [42, 120, 142],
  [33, 145, 140],
  [34, 168, 132],
  [68, 191, 112],
  [122, 209, 81],
  [189, 223, 38],
  [253, 231, 37],
] as const;

/** A power spectral density in dB, floored far below anything drawn. */
const dB = (p: number) => 10 * Math.log10(Math.max(p, 1e-30));
/** A level in dB on the colour scale, 0 to 1. */
const place = (db: number) => Math.min(1, Math.max(0, (db - DB[0]) / (DB[1] - DB[0])));

/**
 * One cell of the spectrogram into `px` at `q`, as rec_live_chirp.py `cell` colours it: the filtered
 * signal's power in viridis where the filter keeps it, fading to a cool grey of the input's power as
 * the filter takes it away (GONE dB or more is wholly grey). With the filter off, the input in viridis.
 */
function cell(px: Uint8ClampedArray, q: number, dbIn: number, dbOut: number, on: boolean) {
  const keep = on ? Math.min(1, Math.max(0, 1 - (dbIn - dbOut) / GONE)) : 1;
  const x = place(on ? dbOut : dbIn) * 10;
  const i = Math.min(9, Math.floor(x));
  const f = x - i;
  const a = STOPS[i]!;
  const b = STOPS[i + 1]!;
  const g = 14 + 112 * place(dbIn);
  px[q] = Math.round(keep * Math.round(a[0] + (b[0] - a[0]) * f) + (1 - keep) * g * 0.82);
  px[q + 1] = Math.round(keep * Math.round(a[1] + (b[1] - a[1]) * f) + (1 - keep) * g * 0.9);
  px[q + 2] = Math.round(keep * Math.round(a[2] + (b[2] - a[2]) * f) + (1 - keep) * g);
  px[q + 3] = 255;
}

/**
 * A waveform drawn as its envelope, one column per stage unit, as a closed path: the largest value
 * in each column left to right, then the smallest right to left (rec_live_chirp.py `envelope`).
 */
function envelope(v: ArrayLike<number>) {
  const mid = WAVE.y + WAVE.h / 2;
  const edge = (y: number) => Math.min(WAVE.y + WAVE.h, Math.max(WAVE.y, y));
  let top = "";
  const bottom: string[] = [];
  for (let c = 0; c < COLS; c++) {
    const lo = A + Math.floor((c * (B - A)) / COLS);
    const hi = Math.min(A + Math.floor(((c + 1) * (B - A)) / COLS) + 1, v.length);
    let most = -Infinity;
    let least = Infinity;
    for (let i = lo; i < hi; i++) {
      const s = v[i]!;
      if (s > most) most = s;
      if (s < least) least = s;
    }
    let up = edge(mid - AMP * most);
    let dn = edge(mid - AMP * least);
    if (dn - up < 0.8) {
      const m = (up + dn) / 2;
      up = m - 0.4;
      dn = m + 0.4;
    }
    // Tenths of a unit, as the still's paths have them; rounding by hand, since a thousand
    // toFixed calls are slow in the cold code of a tile's first frame on a phone.
    const x = WAVE.x + c + 0.5;
    top += `${c ? "L" : "M"}${x} ${Math.round(up * 10) / 10}`;
    bottom.push(`L${x} ${Math.round(dn * 10) / 10}`);
  }
  return `${top}${bottom.reverse().join("")}Z`;
}

/** Exact doubles from base64 (the engine's `b64_f64`, the recorder's `b64`). */
const f64 = (b64: string) => new Float64Array(bytes(b64).buffer);

/** A count with grouping commas, without toLocaleString's cost on a slow phone. */
const group = (n: number) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
/** Signed decibels with a true minus sign. */
const signed = (v: number) => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(1)} dB`;
const ms = (v: number) => (Number.isNaN(v) ? "–" : `${v.toFixed(v < 1 ? 2 : 1)} ms`);

/**
 * How several arrays agree with SciPy's, pooled into one chip: each array by `digits`' measure
 * (_live-common.ts; relative difference, floored at a thousandth of that array's largest value),
 * one array per `add`, so the work can be spread over frames. The median comes from a histogram
 * of hundredths of a digit rather than a sort, which is slow in a tile's cold first frames.
 */
function tally() {
  const hist = new Uint32Array(1601);
  let min = 16;
  let same = 0;
  let n = 0;
  let bad = false;
  return {
    add(live: ArrayLike<number>, scipy: ArrayLike<number>) {
      if (live.length !== scipy.length) bad = true;
      if (bad) return;
      let max = 0;
      for (let i = 0; i < scipy.length; i++) if (Number.isFinite(scipy[i]!)) max = Math.max(max, Math.abs(scipy[i]!));
      const floor = 1e-3 * max;
      for (let i = 0; i < scipy.length; i++) {
        const d = agreement(live[i]!, scipy[i]!, floor);
        hist[Math.min(1600, Math.floor(d * 100))]!++;
        if (d < min) min = d;
        if (Object.is(live[i], scipy[i])) same++;
      }
      n += scipy.length;
    },
    digits(): Digits {
      if (bad || !n) return { min: 0, median: 0, same: 0, n };
      let seen = 0;
      let bin = 0;
      while (bin < 1600 && (seen += hist[bin]!) <= n >> 1) bin++;
      return { min, median: bin / 100, same, n };
    },
  };
}

export default async function mount(root: HTMLElement) {
  const t = tile(root, "fsci-signal");

  /* ---------- The drawing: the spectrogram on a canvas, everything else in an SVG over the stage ---------- */
  // Made at mount, hidden behind the still until the first live frame is whole.
  const canvas = document.createElement("canvas");
  canvas.width = NT;
  canvas.height = NF;
  canvas.className = "lvc-spec";
  const ctx = canvas.getContext("2d")!;
  const image = ctx.createImageData(NT, NF);
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${STAGE.w} ${STAGE.h}`);
  svg.setAttribute("class", "lvc-over");
  svg.setAttribute("aria-hidden", "true");
  const R = SPEC.x + SPEC.w;
  const mid = WAVE.y + WAVE.h / 2;
  svg.innerHTML =
    `<defs><clipPath id="lvc-s"><rect x="${SPEC.x}" y="${SPEC.y}" width="${SPEC.w}" height="${SPEC.h}" rx="6"/></clipPath>` +
    `<clipPath id="lvc-w"><rect x="${WAVE.x}" y="${WAVE.y}" width="${WAVE.w}" height="${WAVE.h}" rx="6"/></clipPath></defs>` +
    [100, 200, 300, 400].map((f) => `<path class="lvc-grid" d="M${SPEC.x} ${yOf(f).toFixed(2)}H${R}"/>`).join("") +
    `<rect class="lvc-edge" x="${SPEC.x + 0.5}" y="${SPEC.y + 0.5}" width="${SPEC.w - 1}" height="${SPEC.h - 1}" rx="5.5"/>` +
    `<g class="lvc-filter"><rect class="lvc-stop" x="${SPEC.x}" y="${SPEC.y}" width="${SPEC.w}" height="0" clip-path="url(#lvc-s)"/><path class="lvc-cut" d=""/>` +
    `<text class="lvc-k lvc-fc" x="${R - 6}" text-anchor="end"></text></g>` +
    [100, 200, 300, 400].map((f) => `<text class="lvc-hz" x="${SPEC.x + 6}" y="${(yOf(f) - 3).toFixed(2)}">${f === 400 ? "400 Hz" : f}</text>`).join("") +
    `<rect x="${WAVE.x}" y="${WAVE.y}" width="${WAVE.w}" height="${WAVE.h}" rx="6" fill="rgba(0,0,0,0.3)"/>` +
    `<path class="lvc-grid lvc-mid" d="M${WAVE.x} ${mid}H${WAVE.x + WAVE.w}"/>` +
    `<path class="lvc-in" clip-path="url(#lvc-w)" d=""/><path class="lvc-out" clip-path="url(#lvc-w)" d=""/>` +
    `<rect class="lvc-edge" x="${WAVE.x + 0.5}" y="${WAVE.y + 0.5}" width="${WAVE.w - 1}" height="${WAVE.h - 1}" rx="5.5"/>` +
    `<text class="lvc-k lvc-key" x="${R - 7}" y="${WAVE.y + 13}" text-anchor="end"><tspan class="lvc-quiet">noisy</tspan><tspan class="lvc-lime" dx="9">filtered</tspan></text>`;
  const stop = svg.querySelector<SVGRectElement>(".lvc-stop")!;
  const cut = svg.querySelector<SVGPathElement>(".lvc-cut")!;
  const fcText = svg.querySelector<SVGTextElement>(".lvc-fc")!;
  const inPath = svg.querySelector<SVGPathElement>(".lvc-in")!;
  const outPath = svg.querySelector<SVGPathElement>(".lvc-out")!;
  const ticks = [...svg.querySelectorAll<SVGTextElement>(".lvc-hz")];
  // One positioned box of fixed size around the drawing, contained, so that what changes in it
  // as the cutoff moves is laid out on its own rather than with the page (00c-live-chirp.css).
  const box = document.createElement("div");
  box.className = "lvc-box";
  box.append(canvas, svg);
  t.stage.append(box);

  /* ---------- The controls ---------- */
  let cutoff = OPEN;
  let on = true;
  let moved = () => {};
  addRange(t, {
    name: "cutoff",
    label: "Cutoff",
    min: LOW,
    max: HIGH,
    step: 5,
    value: cutoff,
    shown: (v) => `${v} Hz`,
    onInput: (v) => {
      cutoff = v;
      if (!on) setFilter(true);
      moved();
    },
  });
  const filterState = addToggle(t, "filter", "Filter", true, (v) => {
    on = v;
    moved();
  });
  const filterButton = t.controls.querySelector<HTMLButtonElement>('[data-toggle="filter"]')!;
  const setFilter = (v: boolean) => {
    on = v;
    filterState.on = v;
    filterButton.setAttribute("aria-pressed", String(v));
  };

  // Nothing is fetched until the tile is about to be seen; the still holds the stage meanwhile.
  await t.near();
  warm("live");
  const rec = await recorded<Rec>("live-chirp");
  const x = f64(rec.x);
  const clean = floats32(rec.clean);
  const scipyY = f64(rec.y);
  const scipySx = f64(rec.sx);

  /* ---------- Signal to noise, measured against the chirp alone ---------- */
  let power = 0;
  for (let i = 0; i < clean.length; i++) power += clean[i]! * clean[i]!;
  const snr = (v: ArrayLike<number>) => {
    let e = 0;
    for (let i = 0; i < clean.length; i++) e += (v[i]! - clean[i]!) ** 2;
    return 10 * Math.log10(power / e);
  };
  const snrIn = snr(x);


  /* ---------- The readout and the description ---------- */
  let crateMs = NaN;
  let gain = snr(scipyY) - snrIn;
  /** The cutoff the drawn answer was filtered at. */
  let shownFc = OPEN;
  /** What the readout says now: it is rewritten when that changes, not on every move of the slider. */
  let said = "";
  function report() {
    const now = `${on} ${gain} ${crateMs} ${shownFc}`;
    if (now === said) return;
    said = now;
    t.readout([
      ["Butterworth", `order ${rec.order}`, `fsci-signal’s Butterworth low-pass of order ${rec.order}, in second-order sections, run forward and backward (sosfiltfilt) over ${group(N)} samples at ${group(FS)} Hz`],
      on
        ? ["SNR gain", signed(gain), `The chirp’s signal-to-noise ratio, from ${signed(snrIn)} in the noisy signal to ${signed(snrIn + gain)} after the filter, measured in this tab against the chirp alone`]
        : ["SNR", signed(snrIn), "The noisy signal’s ratio of the chirp’s power to the whine’s and the noise’s, with the filter off"],
      ["Filter+FFT", ms(crateMs), "fsci-signal’s butter, sosfiltfilt and spectrogram for this cutoff (its FFTs fsci-fft’s), timed inside the engine in this tab"],
    ]);
    t.describe(
      on
        ? `A spectrogram of two seconds of a chirp rising from 20 to 200 hertz under a steady 360 hertz whine and white noise, through a low-pass filter at ${shownFc} hertz: what the filter keeps in colour, what it removes in grey. Below, the noisy waveform faint and the filtered one bright; the filter raises the signal-to-noise ratio by ${gain.toFixed(1)} decibels.`
        : `The spectrogram of the noisy signal with the filter off: a chirp rising from 20 to 200 hertz, a bright 360 hertz whine and white noise. Below, its waveform, the chirp buried under the whine.`,
    );
  }
  moved = () => report();
  report();

  /* ---------- Drawing, the heavy parts one job a frame ---------- */
  // Work that would make a long frame on a phone waits in `jobs`, one job a frame: the noisy
  // waveform while the engine works; then, once it answers, the input's levels in dB, the
  // comparison with SciPy (three jobs), the spectrogram (two), and the filtered waveform with the
  // cutoff, which brings the tile live. After that, frames redraw what a reply or a control changed.
  const jobs: (() => void)[] = [];
  let ready = false;
  let fresh = false;
  let wave = false;
  let wasOn = on;
  let y = new Float64Array(0);
  let sy = new Float32Array(0);
  const dbIn = new Float64Array(NT * NF);
  /** Paints every cell of the spectrogram: the filtered signal's, or the input's with the filter off. */
  function paint(from = 0, to = NT) {
    const px = image.data;
    for (let j = from; j < to; j++)
      for (let k = 0; k < NF; k++) {
        const i = j * NF + k;
        cell(px, ((NF - 1 - k) * NT + j) * 4, dbIn[i]!, on ? dB(sy[i]!) : 0, on);
      }
    if (to === NT) ctx.putImageData(image, 0, 0);
  }
  /** The cutoff's line, its label and the stopband's shade, where the slider is now. */
  let edged = NaN;
  function edge() {
    if (cutoff === edged) return;
    edged = cutoff;
    const cy = yOf(cutoff);
    stop.setAttribute("height", Math.max(0, cy - SPEC.y).toFixed(2));
    cut.setAttribute("d", `M${SPEC.x} ${cy.toFixed(2)}H${SPEC.x + SPEC.w}`);
    fcText.textContent = `low-pass ${cutoff} Hz`;
    fcText.setAttribute("y", (cy < SPEC.y + 18 ? cy + 13 : cy - 5).toFixed(2));
    // A tick's label gives way where the cutoff's line would cross it.
    ticks.forEach((tick, i) => {
      const base = yOf(100 * (i + 1)) - 3;
      tick.classList.toggle("hid", cy > base - 10 && cy < base + 4);
    });
  }
  const redraw = frames(root, () => {
    const job = jobs.shift();
    if (job) {
      job();
      // Another job, or a reply or a toggle that came while these ran and still waits to be drawn.
      return jobs.length > 0 || (ready && (fresh || wave || wasOn !== on));
    }
    if (!ready) return;
    if (fresh || wasOn !== on) {
      paint();
      wasOn = on;
      svg.classList.toggle("off", !on);
      if (fresh) {
        // A reply's drawing over two frames: its spectrogram in this one, its waveform and the
        // readout in the next, so that neither frame runs long on a phone.
        fresh = false;
        wave = true;
        edge();
        return true;
      }
    }
    if (wave) {
      wave = false;
      outPath.setAttribute("d", envelope(y));
      report();
    }
    edge();
  });
  jobs.push(() => inPath.setAttribute("d", envelope(x)));
  redraw();

  /* ---------- The engine ---------- */
  const request = (fc: number, input: boolean) =>
    call("live.chirp", { x: rec.x, fs: rec.fs, cutoff: fc, order: rec.order, nperseg: NPERSEG, noverlap: NOVERLAP, input });
  const first = await request(OPEN, true);
  if (!first.ok) return t.fail(first.error);
  if (first.nt !== NT || first.nf !== NF) return t.fail(`The spectrogram came back ${first.nt} × ${first.nf}, not ${NT} × ${NF}.`);
  const sx = f64(first.sx as string);
  /** The answer at the opening cutoff, the one SciPy recorded, kept for the comparison. */
  const y0 = f64(first.y as string);
  y = y0;
  sy = floats32(first.sy as string);
  crateMs = Number(first.filter_ms) + Number(first.spec_ms);
  const agree = tally();
  jobs.push(
    () => {
      for (let i = 0; i < sx.length; i++) dbIn[i] = dB(sx[i]!);
    },
    () => agree.add(y0, scipyY),
    () => agree.add(sx, scipySx),
    () => {
      t.agree(agree.digits(), "filtered samples and spectrogram values");
      gain = snr(y) - snrIn;
      report();
    },
    // The first picture in two halves, while the code that paints it is still cold.
    () => paint(0, NT >> 1),
    () => paint(NT >> 1),
    () => {
      outPath.setAttribute("d", envelope(y));
      wasOn = on;
      svg.classList.toggle("off", !on);
      edge();
      ready = true;
      t.live();
    },
  );
  redraw();

  /* ---------- Moving the cutoff: one call in flight, the newest cutoff next ---------- */
  const ask = oneAtATime(async (fc: number) => {
    const reply = await request(fc, false);
    if (!reply.ok) return t.fail(reply.error);
    y = f64(reply.y as string);
    sy = floats32(reply.sy as string);
    crateMs = Number(reply.filter_ms) + Number(reply.spec_ms);
    gain = snr(y) - snrIn;
    shownFc = fc;
    fresh = true;
    redraw();
  });
  moved = () => {
    report();
    redraw();
    if (cutoff !== shownFc) ask(cutoff);
  };
  if (cutoff !== shownFc) ask(cutoff);
}
