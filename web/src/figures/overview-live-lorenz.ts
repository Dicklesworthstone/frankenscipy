/**
 * Tile 4 of the overview's live gallery, ODEs: the Lorenz attractor, integrated by fsci-integrate's
 * `solve_ivp` with DOP853 twice, from two starts a billionth apart in x. The runs trace one path
 * (drawn white, where the two colours add) until chaos has grown the billionth to 1, near t = 20,
 * and then two: cyan and orange, on different wings. The drawing rocks slowly to show its depth,
 * two comets trace the runs in, and a sideways drag or the arrow keys turn it by hand. The slider sets ρ and solves
 * again: below ρ ≈ 24.74 the motion settles on a fixed point and the runs never part.
 *
 * The states up to t = 5 are compared with SciPy 1.17.1's `solve_ivp` on the same system, method,
 * tolerances and times, recorded when the page was built (tools/rec_live_lorenz.py). Later states
 * are not: chaos amplifies a difference in the last bit just as it does the billionth.
 */
import { call, decodeAll, warm } from "../client/engine";
import { doubles, ease, fit as fitCanvas, mix, sci } from "./lib";
import { addRange, digits, floats32, loop, oneAtATime, recorded, reduced, STAGE, tile } from "./_live-common";

interface Rec {
  rho: number;
  y0: number[];
  dx: number;
  t_end: number;
  rate: number;
  rtol: number;
  atol: number;
  /** The comparison window, t = 0 … keep, every `every`-th sample. */
  keep: number;
  every: number;
  /** x y z of run A, then of run B, at each compared time: SciPy's, as doubles, base64. */
  states: string;
  part: number | null;
  steps: [number, number];
  nfev: [number, number];
}

/**
 * The view, the same numbers as tools/rec_live_lorenz.py, which draws the still: turned THETA about
 * the z axis, tilted TILT toward the viewer, the eye PERSP times the attractor's radius from its
 * axis, and a scale that fits TURNS turns, every SUB-th sample (enough: the margin takes what
 * falls between), within HALF_W of the centre line across and SPAN_H down. The runs' colours,
 * their glow and core strokes, the ring.
 */
const THETA = -0.785;
const TILT = 0.2;
const PERSP = 5;
const TURNS = 12;
const SUB = 8;
const HALF_W = 184;
const SPAN_H = 272;
const COLOUR = ["rgb(80 200 255)", "rgb(255 150 70)"] as const;
const GLOW = [3.4, 0.14] as const;
const CORE = [0.9, 0.85] as const;
const RING = 4.5;
/** The labels on the canvas: the face's size, a pill's height and its padding, in stage units. */
const TEXT = 10;
const LINE = 15;
const PAD = 5;
/** ρ's range on the slider: settling below about 24.74, chaos above. */
const RHO_MIN = 14;
const RHO_MAX = 32;

/* The motion: the attractor rocks SWAY radians either side of where it rests (a hand's turn moves
   that), once every ROCK seconds, which shows its depth while keeping it clear of the two
   edge-on views, where the wings fold into a line; the comets cover PACE time units a second,
   with a tail TAIL long, and the whole drawing HOLDs between passes. Ahead of the comets the runs
   are drawn at DIM, reached over FADE seconds. */
const SWAY = 0.75;
const ROCK = 40;
const PACE = 2.5;
const TAIL = 1.2;
const HOLD = 2.4;
const FADE = 0.6;
const DIM = 0.3;
/** A comet's head: radius and strength of its halo, glow and core. */
const HEAD = [
  [9, 0.12],
  [4.6, 0.3],
  [2.4, 1],
] as const;

interface Run {
  rho: number;
  /** Samples: x y z at each time, for runs A and B. */
  a: Float32Array;
  b: Float32Array;
  /** log10 of the distance between the runs at each sample. */
  logd: Float32Array;
  part: number | null;
  steps: [number, number];
  nfev: [number, number];
  ms: number;
  /** Samples per run. */
  n: number;
}
interface View {
  zc: number;
  eye: number;
  s: number;
  cy: number;
}

const ct = Math.cos(TILT);
const st = Math.sin(TILT);

/** The view's constants from both runs' samples, as `fit` in tools/rec_live_lorenz.py. */
function fit(a: Float32Array, b: Float32Array, n: number): View {
  let zlo = Infinity;
  let zhi = -Infinity;
  let r = 0;
  for (const p of [a, b])
    for (let j = 0; j < 3 * n; j += 3) {
      zlo = Math.min(zlo, p[j + 2]!);
      zhi = Math.max(zhi, p[j + 2]!);
      // Not Math.hypot, which is several times slower; the radius only scales the view.
      r = Math.max(r, Math.sqrt(p[j]! * p[j]! + p[j + 1]! * p[j + 1]!));
    }
  const v: View = { zc: (zlo + zhi) / 2, eye: PERSP * r, s: 1, cy: 0 };
  let wide = 0;
  let top = -Infinity;
  let low = Infinity;
  for (let turn = 0; turn < TURNS; turn++) {
    const th = (2 * Math.PI * turn) / TURNS;
    const c = Math.cos(th);
    const s = Math.sin(th);
    // Every SUB-th row of the two runs stacked, A's then B's, as numpy's both[::SUB] takes them.
    for (let g = 0; g < 2 * n; g += SUB) {
      const p = g < n ? a : b;
      const j = 3 * (g < n ? g : g - n);
      const z = p[j + 2]! - v.zc;
      const across = p[j]! * c - p[j + 1]! * s;
      const deep = p[j]! * s + p[j + 1]! * c;
      const up = z * ct + deep * st;
      const k = v.eye / (v.eye + deep * ct - z * st);
      wide = Math.max(wide, Math.abs(k * across));
      top = Math.max(top, k * up);
      low = Math.min(low, k * up);
    }
  }
  v.s = Math.min(HALF_W / wide, SPAN_H / (top - low));
  v.cy = 150 + (v.s * (top + low)) / 2;
  return v;
}

/** Stage coordinates of samples x y z, into ox and oy, as `project` in tools/rec_live_lorenz.py. */
function project(p: ArrayLike<number>, n: number, th: number, v: View, ox: Float32Array, oy: Float32Array) {
  const c = Math.cos(th);
  const s = Math.sin(th);
  for (let i = 0, j = 0; i < n; i++, j += 3) {
    const z = p[j + 2]! - v.zc;
    const across = p[j]! * c - p[j + 1]! * s;
    const deep = p[j]! * s + p[j + 1]! * c;
    const k = (v.s * v.eye) / (v.eye + deep * ct - z * st);
    ox[i] = 200 + k * across;
    oy[i] = v.cy - k * (z * ct + deep * st);
  }
}

/** Samples i0 … i1 as one smooth path through their midpoints, as `smooth` in the recorder. */
function trace(path: Path2D, x: Float32Array, y: Float32Array, i0: number, i1: number) {
  path.moveTo(x[i0]!, y[i0]!);
  if (i1 - i0 >= 2) {
    path.lineTo((x[i0]! + x[i0 + 1]!) / 2, (y[i0]! + y[i0 + 1]!) / 2);
    for (let i = i0 + 1; i < i1; i++) path.quadraticCurveTo(x[i]!, y[i]!, (x[i]! + x[i + 1]!) / 2, (y[i]! + y[i + 1]!) / 2);
  }
  path.lineTo(x[i1]!, y[i1]!);
}

/** A count with grouping commas, without toLocaleString. */
const group = (n: number) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
/** A distance for the HUD: 4 × 10⁻⁶, 0.53, 18. */
/**
 * A distance from its log10, for the clock on the canvas: 4e-9, 0.53, 18. Plain digits and an e,
 * all in the mono face's own glyphs: a superscript would send the canvas looking for a fallback
 * face mid-animation, a long frame on a phone. The readout's prose writes 4 × 10⁻⁹ (`gapProse`).
 */
const gapText = (log: number) => {
  const v = 10 ** log;
  return v >= 9.95 ? v.toFixed(0) : v >= 0.0995 ? v.toPrecision(2) : v.toExponential(0);
};
const gapProse = (log: number) => {
  const v = 10 ** log;
  return v >= 0.0995 ? gapText(log) : sci(v, 1);
};
const tenTo = (e: number) => `10${String(e).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(d)]!)}`;

export default async function mount(root: HTMLElement) {
  const t = tile(root, "fsci-integrate");
  /* ---------- The drawing: one canvas, its two labels included ---------- */
  // The clock in the corner and the label by the ring change every frame, so they are drawn on the
  // canvas too: a frame then touches no element of the page, and costs the page no layout or paint.
  const canvas = document.createElement("canvas");
  canvas.className = "lvl-cv";
  canvas.setAttribute("aria-hidden", "true");
  const ctx = canvas.getContext("2d")!;
  t.stage.append(canvas);
  // The page's mono face and a generic one behind it: a short list, since a canvas resolves every
  // family named each time its font is set, and the page's own list names seven. Read when first
  // needed, in a frame going live, rather than at mount, where it would make the page recompute
  // its styles in the middle of a scroll.
  let font = "";
  // Whether the context holds the font: setting a canvas's size resets its state, the font with it.
  let fonted = false;
  let label = "";
  let labelW = 0;
  // The stage turns under a sideways drag or the arrow keys, so it takes focus and the keys.
  t.stage.classList.add("lvl-turn");
  t.stage.tabIndex = 0;
  t.stage.setAttribute("role", "application");

  let run: Run | null = null;
  let view: View | null = null;
  let px: Float32Array[] = [];
  let py: Float32Array[] = [];
  // The turn: where the attractor rests (a hand's turn moves it), and the seconds it has rocked.
  let rest = THETA;
  let rocked = 0;
  let theta = THETA;
  // The comets' pass: holding the whole drawing, or tracing up to time `tau`; `age` is the phase's.
  let tracing = false;
  let tau = 0;
  let age = 0;
  let shown = false;
  let warming = 0;
  let dragging = false;
  let kx = 1;
  let ky = 1;

  /* ---------- One frame ---------- */
  function paint() {
    if (!run || !view) return;
    const { n } = run;
    const span = (n - 1) / rate;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(kx, 0, 0, ky, 0, 0);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.globalCompositeOperation = "screen";
    project(run.a, n, theta, view, px[0]!, py[0]!);
    project(run.b, n, theta, view, px[1]!, py[1]!);
    // Up to the comets at full strength, ahead of them dimmed; the whole run while holding.
    const head = tracing ? Math.min(n - 1, Math.floor(tau * rate)) : n - 1;
    const ahead = tracing ? mix(1, DIM, ease(age / FADE)) : 1;
    for (let r = 0; r < 2; r++) {
      const x = px[r]!;
      const y = py[r]!;
      ctx.strokeStyle = COLOUR[r]!;
      const parts: [number, number, number][] = head > 0 ? [[0, head, 1]] : [];
      if (head < n - 1) parts.push([head, n - 1, ahead]);
      for (const [i0, i1, strength] of parts) {
        const path = new Path2D();
        trace(path, x, y, i0, i1);
        ctx.lineWidth = GLOW[0];
        ctx.globalAlpha = GLOW[1] * strength;
        ctx.stroke(path);
        ctx.lineWidth = CORE[0];
        ctx.globalAlpha = CORE[1] * strength;
        ctx.stroke(path);
      }
    }
    // The comets: a tail brightening to a head, at the time the pass has reached.
    if (tracing) {
      const f = Math.min(tau * rate, n - 1);
      const i = Math.floor(f);
      const frac = f - i;
      const tail = Math.round(TAIL * rate);
      for (let r = 0; r < 2; r++) {
        const x = px[r]!;
        const y = py[r]!;
        const hx = i < n - 1 ? mix(x[i]!, x[i + 1]!, frac) : x[i]!;
        const hy = i < n - 1 ? mix(y[i]!, y[i + 1]!, frac) : y[i]!;
        ctx.strokeStyle = COLOUR[r]!;
        ctx.fillStyle = COLOUR[r]!;
        // The tail in thirds, each brighter and wider toward the head.
        for (let k = 0; k < 3; k++) {
          const from = Math.max(0, i - Math.round((tail * (3 - k)) / 3));
          const to = k === 2 ? i : Math.max(0, i - Math.round((tail * (2 - k)) / 3));
          if (to <= from && k < 2) continue;
          ctx.lineWidth = 1.4 + 0.5 * k;
          ctx.globalAlpha = 0.3 + 0.35 * k;
          ctx.beginPath();
          ctx.moveTo(x[from]!, y[from]!);
          for (let j = from + 1; j <= to; j++) ctx.lineTo(x[j]!, y[j]!);
          if (k === 2) ctx.lineTo(hx, hy);
          ctx.stroke();
        }
        // The head: a halo, a glow, and a bright core.
        for (const [radius, alpha] of HEAD) {
          ctx.globalAlpha = alpha;
          ctx.beginPath();
          ctx.arc(hx, hy, radius, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }
    // The ring where the runs part, and its label.
    ctx.globalCompositeOperation = "source-over";
    ctx.globalAlpha = 1;
    if (run.part !== null) {
      const f = run.part * rate;
      const i = Math.min(Math.floor(f), n - 2);
      const p = run.a.subarray(3 * i, 3 * i + 6);
      ring[0] = mix(p[0]!, p[3]!, f - i);
      ring[1] = mix(p[1]!, p[4]!, f - i);
      ring[2] = mix(p[2]!, p[5]!, f - i);
      project(ring, 1, theta, view, rx, ry);
      ctx.beginPath();
      ctx.arc(rx[0]!, ry[0]!, RING, 0, 2 * Math.PI);
      ctx.strokeStyle = "rgb(3 6 10 / 0.75)";
      ctx.lineWidth = 3.2;
      ctx.stroke();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.2;
      ctx.stroke();
      // The label on the ring's outer side, unless it would run off the stage there.
      const x = rx[0]!;
      const w = labelW || (labelW = textWidth(label));
      const fitsRight = x + 8 + w <= STAGE.w - 8;
      const fitsLeft = x - 8 - w >= 8;
      const right = x >= STAGE.w / 2 ? fitsRight || !fitsLeft : !fitsLeft;
      badge(label, right ? x + 8 : x - 8 - w, ry[0]!, w);
    }
    // The clock in the corner: the pass's time and the gap between the runs then.
    const at = tracing ? Math.min(tau, span) : span;
    const g = Math.min(at * rate, n - 1);
    const gi = Math.min(Math.floor(g), n - 2);
    const clock = `t ${at.toFixed(1)} · gap ${gapText(mix(run.logd[gi]!, run.logd[gi + 1]!, g - gi))}`;
    badge(clock, 14 + PAD, 14 + LINE / 2, textWidth(clock));
  }
  /** Text's width in stage units, in the labels' face. */
  function textWidth(text: string) {
    if (!fonted) {
      font ||= `600 ${TEXT}px ${getComputedStyle(root).getPropertyValue("--mono").split(",")[0]!.trim() || "ui-monospace"}, monospace`;
      ctx.font = font;
      fonted = true;
    }
    return ctx.measureText(text).width;
  }
  /** White text of width w on a dark rounded pill, its left end at x and its middle at y. */
  function badge(text: string, x: number, y: number, w: number) {
    ctx.fillStyle = "rgb(5 8 12 / 0.8)";
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x - PAD, y - LINE / 2, w + 2 * PAD, LINE, 3);
    else ctx.rect(x - PAD, y - LINE / 2, w + 2 * PAD, LINE);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x, y + 0.5);
  }
  const ring = new Float32Array(3);
  const rx = new Float32Array(1);
  const ry = new Float32Array(1);
  let rate = 50;

  // Every frame while the tile is on screen and the page visible (lib.ts `loop`), once the drawing
  // is live and motion is welcome; a single frame otherwise, on a drag, a key or a new answer.
  const frames = loop(
    root,
    (dt) => {
      if (!run) return;
      // A new answer's view is fitted in a frame of its own, not in the task that received it.
      if (!view) {
        view = fit(run.a, run.b, run.n);
        frames.poke();
        return;
      }
      // Going live takes six frames, so that none is long on a phone. Each of the first five does
      // once, unseen while the still stands, a thing that is slow only the first time: the
      // projection's code; the path's; the canvas's first marks, which make its backing; its font;
      // the glyphs the labels use. The sixth draws the whole frame and shows it.
      if (!shown && warming < 5) {
        if (warming === 0) {
          project(run.a, run.n, theta, view, px[0]!, py[0]!);
          project(run.b, run.n, theta, view, px[1]!, py[1]!);
        } else if (warming === 1) {
          trace(new Path2D(), px[0]!, py[0]!, 0, run.n - 1);
        } else if (warming === 2) {
          ctx.setTransform(kx, 0, 0, ky, 0, 0);
          ctx.clearRect(0, 0, STAGE.w, STAGE.h);
          ctx.beginPath();
          ctx.arc(20, 20, 1, 0, 2 * Math.PI);
          ctx.stroke();
          ctx.fill();
        } else if (warming === 3) {
          textWidth(label || "t");
        } else {
          ctx.fillStyle = "#fff";
          ctx.fillText("parted at t = 0123456789. · gap e-", 0, 20);
          ctx.clearRect(0, 0, STAGE.w, STAGE.h);
        }
        warming++;
        frames.poke();
        return;
      }
      if (frames.running) {
        // A hand on the stage holds the rocking still, so that the turn follows the hand alone.
        if (!dragging) rocked += dt;
        age += dt;
        if (tracing) {
          tau += PACE * dt;
          if (tau >= (run.n - 1) / rate) {
            tracing = false;
            age = 0;
          }
        } else if (age >= HOLD) {
          tracing = true;
          tau = 0;
          age = 0;
        }
      }
      theta = rest + SWAY * Math.sin((2 * Math.PI * rocked) / ROCK);
      paint();
      if (!shown) {
        shown = true;
        t.live();
        if (!reduced) frames.running = true;
      }
    },
    false,
  );
  fitCanvas(canvas, () => {
    kx = canvas.width / STAGE.w;
    ky = canvas.height / STAGE.h;
    fonted = false;
    frames.poke();
  });
  // A canvas does not redraw itself when the page's mono face arrives: a standing drawing (reduced
  // motion) is drawn again then, so that its labels are in the page's face.
  void document.fonts?.ready.then(() => {
    fonted = false;
    labelW = 0;
    frames.poke();
  });

  /* ---------- Turning by hand ---------- */
  const SLOP = 8;
  let lastX = 0;
  let finger: { id: number; x: number; y: number } | null = null;
  const turnBy = (d: number) => {
    rest += d;
    frames.poke();
  };
  t.stage.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "touch") {
      if (e.isPrimary) finger = { id: e.pointerId, x: e.clientX, y: e.clientY };
      return;
    }
    dragging = true;
    lastX = e.clientX;
    t.stage.setPointerCapture(e.pointerId);
    t.stage.classList.add("lvl-held");
  });
  t.stage.addEventListener("pointermove", (e) => {
    if (!dragging && finger?.id === e.pointerId) {
      const dx = Math.abs(e.clientX - finger.x);
      if (dx <= SLOP || dx <= Math.abs(e.clientY - finger.y)) return;
      dragging = true;
      lastX = e.clientX;
    }
    if (!dragging) return;
    // A drag across the whole stage turns the attractor half way round.
    turnBy(((e.clientX - lastX) / Math.max(1, t.stage.clientWidth)) * Math.PI);
    lastX = e.clientX;
  });
  const end = () => {
    dragging = false;
    finger = null;
    t.stage.classList.remove("lvl-held");
  };
  t.stage.addEventListener("pointerup", end);
  t.stage.addEventListener("pointercancel", end);
  t.stage.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    turnBy((e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 0.6 : 0.15));
  });

  /* ---------- The control ---------- */
  let rho = 28;
  let solve: (v: number) => void = () => {};
  addRange(t, {
    name: "rho",
    label: "Rayleigh ρ",
    min: RHO_MIN,
    max: RHO_MAX,
    step: 0.5,
    value: rho,
    shown: (v) => v.toFixed(1),
    onInput: (v) => {
      rho = v;
      solve(v);
    },
  });

  await t.near();
  warm("live");
  const rec = await recorded<Rec>("live-lorenz");
  rate = rec.rate;
  const scipy = doubles(rec.states);
  const T = rec.t_end;
  const tol = `rtol ${tenTo(Math.round(Math.log10(rec.rtol)))}, atol ${tenTo(Math.round(Math.log10(rec.atol)))}`;
  const start = `(${rec.y0.map((v) => String(v).replace("-", "−")).join(", ")})`;

  /* ---------- The readout and the description ---------- */
  function report(r: { rho: number; part: number | null; steps: [number, number]; nfev: [number, number]; ms: number; end?: number }) {
    const same = r.rho === rec.rho && r.steps[0] === rec.steps[0] && r.steps[1] === rec.steps[1];
    const scipySteps = r.rho === rec.rho ? `; SciPy 1.17.1 took ${same ? "the same " : ""}${group(rec.steps[0])} and ${group(rec.steps[1])} steps` : "";
    t.readout([
      ["DOP853 steps", group(r.steps[0] + r.steps[1]), `Accepted DOP853 steps of the two runs to t = ${T}, ${group(r.steps[0])} and ${group(r.steps[1])}, at ${tol}, with ${group(r.nfev[0])} and ${group(r.nfev[1])} evaluations of the Lorenz system${scipySteps}`],
      [
        "Diverge at",
        r.part === null ? "never" : `t ≈ ${r.part.toFixed(1)}`,
        r.part === null
          ? `The runs stay within 1 of each other all the way to t = ${T}${r.end === undefined ? "" : `, and end ${gapProse(r.end)} apart`}`
          : `When the distance between the two runs, ${tenTo(Math.round(Math.log10(rec.dx)))} at the start, first reaches 1`,
      ],
      ["solve_ivp ×2", Number.isNaN(r.ms) ? "–" : `${r.ms.toFixed(1)} ms`, `fsci-integrate’s solve_ivp with DOP853, both runs to t = ${T} with ${group(T * rate + 1)} samples each, timed inside the engine in this tab`],
    ]);
    const turn = " Drag sideways or press the left and right arrow keys to turn it.";
    t.describe(
      r.part === null
        ? `The Lorenz system at ρ = ${r.rho.toFixed(1)}, in 3D: two runs of solve_ivp from ${start}, ${tenTo(Math.round(Math.log10(rec.dx)))} apart in x, spiral together onto one fixed point and never part.${turn}`
        : `The Lorenz attractor at ρ = ${r.rho.toFixed(1)}, a butterfly in 3D: two runs of solve_ivp from ${start}, ${tenTo(Math.round(Math.log10(rec.dx)))} apart in x, trace one white path until they part at t ≈ ${r.part.toFixed(1)}, marked by a ring, then a cyan and an orange path on different wings.${turn}`,
    );
  }
  report({ rho: rec.rho, part: rec.part, steps: rec.steps, nfev: rec.nfev, ms: NaN });

  /* ---------- Solving ---------- */
  const ask = (v: number, keep: number) =>
    call("live.lorenz", { rho: v, y0: rec.y0, dx: rec.dx, t_end: T, rate, keep, every: rec.every, rtol: rec.rtol, atol: rec.atol });
  /** A new answer in place: its samples, a view to fit next frame, and a pass that starts from the whole drawing. */
  function take(v: number, reply: Awaited<ReturnType<typeof call>>) {
    const n = T * rate + 1;
    run = {
      rho: v,
      a: floats32(reply.a as string),
      b: floats32(reply.b as string),
      logd: floats32(reply.logd as string),
      part: reply.part === null ? null : Number(reply.part),
      steps: reply.steps as [number, number],
      nfev: reply.nfev as [number, number],
      ms: Number(reply.solve_ms),
      n,
    };
    if (px.length === 0 || px[0]!.length !== n) {
      px = [new Float32Array(n), new Float32Array(n)];
      py = [new Float32Array(n), new Float32Array(n)];
    }
    view = null;
    const text = run.part === null ? "" : `parted at t = ${run.part.toFixed(1)}`;
    if (text !== label) labelW = 0;
    label = text;
    tracing = false;
    age = 0;
    report({ ...run, end: run.logd[n - 1] });
    frames.poke();
  }

  const first = await ask(rec.rho, rec.keep);
  if (!first.ok) {
    // Only the still: nothing to turn, so the stage is a picture again.
    t.stage.classList.remove("lvl-turn");
    t.stage.removeAttribute("tabindex");
    t.stage.setAttribute("role", "img");
    return t.fail(first.error);
  }
  take(rec.rho, first);
  t.agree(
    digits(decodeAll(first.states as unknown[]), scipy),
    `state coordinates of both runs at t = 0, 0.1, …, ${rec.keep} (ρ = ${rec.rho}, before chaos has magnified last-bit roundoff)`,
  );
  solve = oneAtATime(async (v: number) => {
    const reply = await ask(v, -1);
    if (!reply.ok) return t.fail(reply.error);
    take(v, reply);
  });
  if (rho !== rec.rho) solve(rho);
}
