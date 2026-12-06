/**
 * Tile 3 of the overview's live gallery, optimization: fsci-opt's `curve_fit` pulls a damped
 * oscillation, y = A·e^(−t/τ)·cos(ωt + φ) + c, out of 72 noisy samples. The samples are the true
 * curve plus NumPy's normal noise from a fixed seed at one of five levels, all recorded with
 * SciPy's own fit of each (tools/rec_live_fit.py); the reader steps through seeds and levels.
 * Each step is fitted again in this tab by Levenberg–Marquardt from the same starting guess, and
 * the fit walks the path the solver took, from the guess to the answer, through the points it
 * accepted on the way, with a thin line from each sample to it. Around the fit, its envelope
 * c ± |A|·e^(−t/τ), and its ±1σ band: the fitted curve's standard deviation, propagated from the
 * parameters' covariance through the model's gradient. The parameters are compared with SciPy
 * 1.17.1's `curve_fit` of the same sample, from the same guess, with the same tolerances.
 */
import { call, decodeAll, warm } from "../client/engine";
import { doubles, ease, viridis } from "./lib";
import { addRange, digits, frames, latest, recorded, reduced, STAGE, tile } from "./_live-common";

interface Rec {
  true: number[];
  p0: number[];
  levels: number[];
  seeds: number[];
  noise: number;
  seed: number;
  /** The times, the true curve at them, and one row of standard normals per seed, as doubles in base64. */
  t: string;
  truth: string;
  z: string;
  /** SciPy's parameters and their standard errors for each level (outer) and seed (inner), five each. */
  popt: string;
  perr: string;
}

/**
 * Where things sit on the 400×300 stage, the same numbers as tools/rec_live_fit.py, which draws
 * the still: the plot's frame, the time axis from t = 0 at X0 to t = 10 at X1, and the value axis
 * from Y_LO at YB up to Y_HI at YT. Below the frame the stage is left to the agreement chip.
 */
const FRAME = [14, 14, 386, 250] as const;
const X0 = 24;
const X1 = 376;
const YT = 24;
const YB = 240;
const Y_LO = -2.7;
const Y_HI = 3.6;
/**
 * The curves are drawn through CURVE points evenly spaced in t, the envelope through every ENV-th
 * of them; a sample is a dot of radius DOT.
 */
const CURVE = 241;
const ENV = 4;
const DOT = 2.4;
/** The noise levels and the number of seeds the recording holds, and the sample the tile opens at (rec_live_fit.py). */
const LEVELS = [0.1, 0.2, 0.35, 0.5, 0.65];
const SEEDS = 6;
const OPEN = { noise: 2, seed: 0 };
/**
 * The walk's timing, in ms: the samples move to a new draw in MOVE while the fit goes back to the
 * starting guess in BACK; a step of the solver then takes between STEP[0] and STEP[1], longer the
 * further the curve moves, and a step too small to see takes TICK, so the step count still ticks.
 */
const MOVE = 320;
const BACK = 240;
const STEP = [100, 200] as const;
const TICK = 45;
const NS = "http://www.w3.org/2000/svg";
/** The legend's name for the fit once it has landed. */
const KEY = "curve_fit ±1σ";

const X = (t: number) => X0 + ((X1 - X0) * t) / 10;
const Y = (y: number) => YB - ((YB - YT) * (y - Y_LO)) / (Y_HI - Y_LO);
const f2 = (v: number) => v.toFixed(2);
const easeInOut = (k: number) => (k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2);

/** y = A·e^(−t/τ)·cos(ωt + φ) + c, for p = [A, τ, ω, φ, c]. */
const model = (t: number, p: ArrayLike<number>) => p[0]! * Math.exp(-t / p[1]!) * Math.cos(p[2]! * t + p[3]!) + p[4]!;
/** The times the curves are drawn at, as np.linspace(0, 10, CURVE) has them. */
const TC = Float64Array.from({ length: CURVE }, (_, i) => i * (10 / (CURVE - 1)));

/** A curve through the CURVE times, as an SVG path. */
function curve(ys: ArrayLike<number>) {
  let d = "M";
  for (let i = 0; i < CURVE; i++) d += `${i ? "L" : ""}${f2(X(TC[i]!))} ${f2(Y(ys[i]!))}`;
  return d;
}
const along = (p: ArrayLike<number>) => TC.map((t) => model(t, p));

/** The envelope the fit decays inside, c ± |A|·e^(−t/τ), as a closed SVG path. */
function envelope(p: ArrayLike<number>) {
  const [A, tau, , , c] = p as [number, number, number, number, number];
  let up = "M";
  let down = "";
  for (let i = 0; i < CURVE; i += ENV) up += `${i ? "L" : ""}${f2(X(TC[i]!))} ${f2(Y(c + Math.abs(A) * Math.exp(-TC[i]! / tau)))}`;
  for (let i = CURVE - 1 - ((CURVE - 1) % ENV); i >= 0; i -= ENV) down += `L${f2(X(TC[i]!))} ${f2(Y(c - Math.abs(A) * Math.exp(-TC[i]! / tau)))}`;
  return `${up}${down}Z`;
}

/**
 * The ±1σ band: the fitted curve's standard deviation at each time, sqrt(g(t)ᵀ · pcov · g(t)),
 * where g is the model's gradient with respect to the parameters, as rec_live_fit.py draws it.
 */
function band(p: number[], pcov: number[][]) {
  const [A, tau, w, phi] = p as [number, number, number, number, number];
  const hi = new Float64Array(CURVE);
  const lo = new Float64Array(CURVE);
  const g = [0, 0, 0, 0, 1];
  for (let i = 0; i < CURVE; i++) {
    const t = TC[i]!;
    const e = Math.exp(-t / tau);
    const s = Math.sin(w * t + phi);
    const c = Math.cos(w * t + phi);
    g[0] = e * c;
    g[1] = (A * e * c * t) / (tau * tau);
    g[2] = -A * e * s * t;
    g[3] = -A * e * s;
    let v = 0;
    for (let j = 0; j < 5; j++) for (let k = 0; k < 5; k++) v += g[j]! * pcov[j]![k]! * g[k]!;
    const f = model(t, p);
    const sd = Math.sqrt(Math.max(0, v));
    hi[i] = f + sd;
    lo[i] = f - sd;
  }
  let back = "";
  for (let i = CURVE - 1; i >= 0; i--) back += `L${f2(X(TC[i]!))} ${f2(Y(lo[i]!))}`;
  return `${curve(hi)}${back}Z`;
}

/** A value and its standard error, the error to two significant digits and the value to the same place. */
function pm(v: number, e: number) {
  const d = Number.isFinite(e) && e > 0 ? Math.max(0, Math.min(6, 1 - Math.floor(Math.log10(e)))) : 3;
  const m = (x: number) => x.toFixed(d).replace("-", "−");
  return `${m(v)}<small class="lvf-pm"> ±${m(e)}</small>`;
}
const plain = (v: number, e: number) => pm(v, e).replace(/<[^>]+>/g, "").replace(" ±", " ± ");

export default async function mount(root: HTMLElement) {
  const t = tile(root, "fsci-opt");

  /* ---------- The drawing: one SVG over the stage, made at mount and hidden until live ---------- */
  // Every sample is one subpath of one path, and every residual one subpath of another, both
  // filled along viridis by a gradient across the time axis, so a frame sets three attributes.
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${STAGE.w} ${STAGE.h}`);
  svg.setAttribute("class", "lvf-over");
  svg.setAttribute("aria-hidden", "true");
  const [fx, fy, fx1, fy1] = FRAME;
  let stops = "";
  for (let j = 0; j <= 8; j++) stops += `<stop offset="${j / 8}" stop-color="${tone(j / 8)}"/>`;
  let ticks = "";
  for (let k = 0; k <= 10; k++) ticks += `M${f2(X(k))} ${fy1 - 1}v-5`;
  ticks += `M${fx + 1} ${f2(Y(0))}H${fx1 - 1}`;
  // The legend sits top right, where the oscillation has died down below it at every noise level.
  // While the fit walks, its line in the legend counts the solver's steps.
  svg.innerHTML =
    `<defs><linearGradient id="lvf-g" gradientUnits="userSpaceOnUse" x1="${X0}" y1="0" x2="${X1}" y2="0">${stops}</linearGradient>` +
    `<clipPath id="lvf-p"><rect x="${fx}" y="${fy}" width="${fx1 - fx}" height="${fy1 - fy}" rx="8"/></clipPath></defs>` +
    `<rect class="lvf-frame" x="${fx + 0.5}" y="${fy + 0.5}" width="${fx1 - fx - 1}" height="${fy1 - fy - 1}" rx="7.5"/>` +
    `<path class="lvf-axis" d="${ticks}"/>` +
    `<g clip-path="url(#lvf-p)"><path class="lvf-env" fill="url(#lvf-g)" stroke="url(#lvf-g)" d=""/><path class="lvf-band" d=""/><path class="lvf-true" d=""/><path class="lvf-sticks" stroke="url(#lvf-g)" d=""/>` +
    `<path class="lvf-dots" fill="url(#lvf-g)" d=""/><path class="lvf-fit" d=""/></g>` +
    `<g class="lvf-key"><path class="lvf-band" d="M352 27h22v8h-22z"/><path class="lvf-fit" d="M352 31h22"/><text class="lvf-k" x="345" y="35" text-anchor="end">${KEY}</text>` +
    `<path class="lvf-true" d="M352 47h22"/><text class="lvf-k" x="345" y="51" text-anchor="end">truth</text></g>`;
  const part = (s: string) => svg.querySelector(s)!;
  const bandEl = part(".lvf-band");
  const trueEl = part(".lvf-true");
  const sticksEl = part(".lvf-sticks");
  const dotsEl = part(".lvf-dots");
  const fitEl = part(".lvf-fit");
  const envEl = part(".lvf-env");
  const keyEl = part(".lvf-k");
  t.stage.append(svg);

  /* ---------- The controls: the noise level, and the next recorded draw of noise ---------- */
  let level = OPEN.noise;
  let seed = OPEN.seed;
  let changed = () => {};
  addRange(t, {
    name: "noise",
    label: "Noise σ",
    min: 0,
    max: LEVELS.length - 1,
    step: 1,
    value: level,
    shown: (v) => LEVELS[v]!.toFixed(2),
    onInput: (v) => {
      level = v;
      changed();
    },
  });
  t.controls.insertAdjacentHTML(
    "beforeend",
    `<button type="button" class="toggle lvf-new"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M13.2 8.6A5.3 5.3 0 1 1 11.6 4.3M12 1.8v2.9H9.1"/></svg>New sample</button>`,
  );
  const next = t.controls.lastElementChild as HTMLButtonElement;
  const sampleName = () => `Sample ${seed + 1} of ${SEEDS}`;
  next.title = `${sampleName()}. Draws the next of ${SEEDS} recorded samples of noise`;
  next.addEventListener("click", () => {
    seed = (seed + 1) % SEEDS;
    next.title = `${sampleName()}. Draws the next of ${SEEDS} recorded samples of noise`;
    changed();
  });

  // Nothing is fetched until the tile is about to be seen: the recording and the gallery's engine
  // then load side by side. The still holds the stage meanwhile.
  await t.near();
  warm("live");
  const rec = await recorded<Rec>("live-fit");
  const T = doubles(rec.t);
  const N = T.length;
  const truth = doubles(rec.truth);
  const Z = doubles(rec.z);
  const scipyP = doubles(rec.popt);
  const scipyE = doubles(rec.perr);
  const P0 = rec.p0;
  const TRUE = rec.true;
  const at = (a: Float64Array, l: number, s: number) => a.subarray((l * SEEDS + s) * 5, (l * SEEDS + s + 1) * 5);
  /** The sample at noise level l and seed s: truth + σ·z, rounded as NumPy rounds it in the recorder. */
  const sample = (l: number, s: number) => {
    const y = new Float64Array(N);
    const sigma = rec.levels[l]!;
    for (let i = 0; i < N; i++) y[i] = truth[i]! + sigma * Z[s * N + i]!;
    return y;
  };
  trueEl.setAttribute("d", curve(along(TRUE)));

  /* ---------- The readout and the description ---------- */
  let fitMs = NaN;
  let nfev = 0;
  let njev = 0;
  function report(p: ArrayLike<number>, e: ArrayLike<number>) {
    t.readout([
      [`τ · TRUE ${TRUE[1]}`, pm(p[1]!, e[1]!), `The decay time τ curve_fit recovered, ± one standard error from its covariance; the samples were drawn with τ = ${TRUE[1]}`],
      [`ω · TRUE ${TRUE[2]}`, pm(p[2]!, e[2]!), `The angular frequency ω curve_fit recovered, ± one standard error; the samples were drawn with ω = ${TRUE[2]}`],
      [
        nfev ? `LM ${nfev} EVALS` : "CURVE_FIT",
        Number.isNaN(fitMs) ? "–" : `${fitMs.toFixed(2)} ms`,
        nfev
          ? `fsci-opt’s curve_fit: Levenberg–Marquardt, ${nfev} evaluations of the model and ${njev} of its Jacobian, timed inside the engine in this tab`
          : "fsci-opt’s curve_fit, Levenberg–Marquardt, timed inside the engine in this tab once it answers",
      ],
    ]);
    const names = ["A", "τ", "ω", "φ", "c"];
    t.describe(
      `${N} noisy samples of a damped oscillation, noise σ = ${rec.levels[level]!.toFixed(2)}, sample ${seed + 1} of ${SEEDS}, with the true curve dashed and curve_fit’s fit in bold inside its ±1σ band and the decay envelope it found. Fitted ${names.map((n, j) => `${n} = ${plain(p[j]!, e[j]!)}`).join(", ")}; the truth is ${names.map((n, j) => `${n} = ${TRUE[j]}`).join(", ")}. A thin line joins each sample to the fit.`,
    );
  }
  report(at(scipyP, level, seed), at(scipyE, level, seed));

  /* ---------- What is drawn, and the walk from the guess to the fit ---------- */
  const shown = new Float64Array(N);
  const from = new Float64Array(N);
  const to = new Float64Array(N);
  let moveStart = -1;
  let fitP: number[] = [...P0];
  /** The parameters the fit passes through, the time each step takes, and when the walk began. */
  let nodes: number[][] = [];
  let durs: number[] = [];
  let walkStart = 0;
  /** How many of the walk's first steps lead back to the guess, and how many are the solver's. */
  let back = 0;
  let steps = 0;
  let waiting = false;
  let landing: (() => void) | null = null;
  /** The first answer's drawing, one part a frame, so that no frame on a slow phone runs long. */
  let first: (() => void)[] = [];
  let live = false;
  let key = KEY;
  /** The legend's name for the fit line, written only when it changes. */
  const name = (text: string) => {
    if (text !== key) keyEl.textContent = key = text;
  };

  /** The time one step of the walk takes: longer the further the curve moves on the stage. */
  function stepMs(a: number[], b: number[]) {
    let far = 0;
    for (let i = 0; i < CURVE; i += 8) far = Math.max(far, Math.abs(Y(model(TC[i]!, a)) - Y(model(TC[i]!, b))));
    return far < 0.4 ? TICK : Math.min(STEP[1], STEP[0] + 2.5 * far);
  }
  /** Sends the fit back from where it is to the starting guess, to wait there for the engine. */
  function goBack() {
    nodes = [fitP.slice(), P0];
    durs = [BACK];
    back = 1;
    steps = 0;
    walkStart = performance.now();
  }
  /** Walks on from the guess along the solver's path, path[0] being the guess. */
  function walkOn(path: number[][]) {
    if (!nodes.length || performance.now() - walkStart >= durs.reduce((a, b) => a + b, 0)) {
      nodes = [P0];
      durs = [];
      back = 0;
      walkStart = performance.now();
    }
    for (let i = 1; i < path.length; i++) {
      nodes.push(path[i]!);
      durs.push(stepMs(path[i - 1]!, path[i]!));
    }
    steps = path.length - 1;
  }
  function dots() {
    let d = "";
    for (let i = 0; i < N; i++) d += `M${f2(X(T[i]!) - DOT)} ${f2(Y(shown[i]!))}a${DOT} ${DOT} 0 1 0 ${2 * DOT} 0a${DOT} ${DOT} 0 1 0 -${2 * DOT} 0`;
    dotsEl.setAttribute("d", d);
  }
  /** The fit's line and its envelope, at the parameters fitP. */
  function line() {
    fitEl.setAttribute("d", curve(along(fitP)));
    envEl.setAttribute("d", envelope(fitP));
  }
  function sticks() {
    let d = "";
    for (let i = 0; i < N; i++) d += `M${f2(X(T[i]!))} ${f2(Y(shown[i]!))}V${f2(Y(model(T[i]!, fitP)))}`;
    sticksEl.setAttribute("d", d);
  }

  const redraw = frames(root, () => {
    const now = performance.now();
    if (first.length) {
      first.shift()!();
      return first.length > 0;
    }
    let more = false;
    let moved = false;
    if (moveStart >= 0) {
      const k = Math.min(1, (now - moveStart) / MOVE);
      const e = ease(k);
      for (let i = 0; i < N; i++) shown[i] = from[i]! + (to[i]! - from[i]!) * e;
      if (k < 1) more = true;
      else moveStart = -1;
      dots();
      moved = true;
    }
    if (nodes.length) {
      let left = now - walkStart;
      let s = 0;
      while (s < durs.length && left >= durs[s]!) left -= durs[s++]!;
      if (s < durs.length) {
        const a = nodes[s]!;
        const b = nodes[s + 1]!;
        const k = easeInOut(left / durs[s]!);
        fitP = a.map((v, j) => v + (b[j]! - v) * k);
        name(s < back ? "starting guess" : `LM step ${s - back + 1} of ${steps}`);
        more = true;
      } else {
        fitP = nodes[nodes.length - 1]!.slice();
        if (!waiting) nodes = [];
      }
      line();
      moved = true;
    }
    if (moved) sticks();
    if (!nodes.length && moveStart < 0 && landing) {
      landing();
      landing = null;
    }
    return more;
  });

  /* ---------- The engine ---------- */
  const fresh = latest();
  async function fit(l: number, s: number) {
    const y = sample(l, s);
    const reply = await fresh(call("live.fit", { t: Array.from(T), y: Array.from(y), p0: P0 }));
    if (!reply) return;
    if (!reply.ok) return t.fail(reply.error);
    const popt = decodeAll(reply.popt as unknown[]);
    const pcov = (reply.pcov as unknown[][]).map((r) => decodeAll(r));
    const path = (reply.path as unknown[][]).map((p) => decodeAll(p));
    const perr = pcov.map((r, j) => Math.sqrt(r[j]!));
    /** The numbers, once the fit stands on the answer. */
    const settle = () => {
      fitMs = Number(reply.fit_ms);
      nfev = Number(reply.nfev);
      njev = Number(reply.njev);
      name(KEY);
      svg.classList.remove("lvf-busy");
      report(popt, perr);
      t.agree(digits(popt, at(scipyP, l, s)), "parameters");
    };
    const land = () => {
      // A walk ends on the answer and has drawn it already; without one, the fit moves here.
      if (popt.some((v, j) => v !== fitP[j])) {
        fitP = popt.slice();
        line();
        sticks();
      }
      bandEl.setAttribute("d", band(popt, pcov));
      settle();
    };
    if (!live) {
      // The first answer is drawn as the still shows it, a part a frame, and then takes the
      // still's place: the samples now, the fit and its residuals, then its band, then the numbers.
      shown.set(y);
      dots();
      fitP = popt.slice();
      first = [
        () => {
          line();
          sticks();
        },
        () => bandEl.setAttribute("d", band(popt, pcov)),
        () => {
          settle();
          live = true;
          t.live();
        },
      ];
      redraw();
      return;
    }
    waiting = false;
    landing = land;
    if (reduced) nodes = [];
    else walkOn(path);
    redraw();
  }

  // A new sample: the dots move to it while the fit goes back to the starting guess, then the fit
  // walks the solver's path to its answer once the engine replies. The band waits for the answer.
  changed = () => {
    if (!live) {
      void fit(level, seed);
      return;
    }
    const y = sample(level, seed);
    svg.classList.add("lvf-busy");
    landing = null;
    if (reduced) {
      shown.set(y);
      dots();
      sticks();
    } else {
      from.set(shown);
      to.set(y);
      moveStart = performance.now();
      waiting = true;
      goBack();
    }
    redraw();
    void fit(level, seed);
  };
  void fit(level, seed);
}

/** The samples' colour along the time axis, from blue at t = 0 to yellow at t = 10, as rec_live_fit.py's gradient. */
const tone = (k: number) => viridis(0.3 + 0.68 * k);
