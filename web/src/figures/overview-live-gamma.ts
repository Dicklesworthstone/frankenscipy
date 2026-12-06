/**
 * Tile 5 of the overview's live gallery, special functions: the complex Gamma function across a
 * 4:3 window of the plane, domain-coloured. fsci-special evaluates Γ(z), 1/Γ(z) or log Γ(z) at the
 * 30,000 cell centres of a 200 × 150 grid on the gallery's engine; the page paints each value w with
 * the hue of its phase, arg w, and bands of brightness that step at every factor of e in |w|. The
 * poles of Γ at 0, −1, −2, … show as points ringed by every hue, the zeros of 1/Γ the same, and the
 * branch cut of log Γ as a seam along the negative real axis.
 *
 * Pointing at the plane (or tapping it, or the arrow keys) moves a probe, and the engine answers
 * the function's exact value there. Every grid the engine draws also answers at 301 points SciPy
 * 1.17.1 answered when the page was built (tools/rec_live_gamma.py), and the chip compares them.
 */
import { call, decodeAll, warm } from "../client/engine";
import { doubles, fit, sig } from "./lib";
import { addSeg, bytes, digits, frames, latest, oneAtATime, recorded, STAGE, tile } from "./_live-common";

type Fn = "gamma" | "rgamma" | "loggamma";

interface Rec {
  grid: { w: number; h: number; x0: number; x1: number; y0: number; y1: number };
  /** Where the probe opens, [re, im]. */
  probe: [number, number];
  /** The compared points, [re, im, …] as doubles: a sample of the grid, then the probe's opening point. */
  at: string;
  /** SciPy's gamma, rgamma and loggamma at those points, [re, im, …] as doubles. */
  values: Record<Fn, string>;
  /** The colour wheel: 256 sRGB triples from arg w = 0 round the turn. */
  wheel: string;
}

/**
 * The grid and its window, and the painting, the same numbers as tools/rec_live_gamma.py, which
 * paints the still: bands of width S in ln|w|, darkened by DEPTH at the bottom of each, and the
 * picture dimmed by up to TREND where |w| is far below e^MID. The plot is 4:3 like the window, at
 * PLOT on the 400 × 300 stage (00c-live-gamma.css places the canvas there), 36.8 stage units to a
 * unit of z.
 */
const GRID = { w: 200, h: 150, x0: -5.5, x1: 4.5, y0: -3.75, y1: 3.75 };
const PLOT = { x: 16, y: 12, w: 368, h: 276 };
const S = 1;
const DEPTH = 0.6;
const TREND = 0.8;
const MID = -3;
const SPREAD = 2.5;
const PROBE: [number, number] = [1.5, 2];
/** The colour wheel's place in the plot's top-right corner: its centre and its two radii. */
const WHEEL = { x: 358, y: 37, r: 15, inner: 9 };
/** The milliseconds of painting a frame may hold, so that a frame stays short on a slow phone. */
const BUDGET = 3;
/** A keyboard step, and a step with Shift, in units of z. */
const STEP = 0.25;
const BIG = 1;
const NS = "http://www.w3.org/2000/svg";

const NAMES: Record<Fn, { label: string; of: (z: string) => string; describe: string }> = {
  gamma: { label: "Γ(z)", of: (z) => `Γ(${z})`, describe: "the Gamma function Γ(z)" },
  rgamma: { label: "1/Γ(z)", of: (z) => `1/Γ(${z})`, describe: "its reciprocal 1/Γ(z), which is entire" },
  loggamma: { label: "log Γ(z)", of: (z) => `log Γ(${z})`, describe: "log Γ(z), SciPy’s branch" },
};

/** A coordinate with a true minus, at most two decimals. */
const coord = (v: number) => String(Math.round(v * 100) / 100).replace("-", "−");
/** z as it reads: 1.5 + 2i, −0.25 − i, 3, 2i. */
function zText(re: number, im: number) {
  if (im === 0) return coord(re);
  const i = Math.abs(im) === 1 ? "i" : `${coord(Math.abs(im))}i`;
  if (re === 0) return im < 0 ? `−${i}` : i;
  return `${coord(re)} ${im < 0 ? "−" : "+"} ${i}`;
}
/** A complex value with five significant digits a part; at a pole of Γ, Γ and log Γ have none. */
function wText(re: number, im: number) {
  if (!Number.isFinite(re) || !Number.isFinite(im)) return "∞ at a pole of Γ";
  if (im === 0) return sig(re, 5);
  return `${sig(re, 5)} ${im < 0 || Object.is(im, -0) ? "−" : "+"} ${sig(Math.abs(im), 5)}i`;
}
/** A modulus in a few characters: 0.223, 24.0, 2.4e5, 1.2e−6. */
function short(v: number) {
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e4)) return v.toExponential(1).replace("e+", "e").replace("-", "−");
  return Number(v.toPrecision(3)).toString();
}
/** The value as the readout shows it: its modulus and its phase, the two things the colour shows. */
function polar(re: number, im: number) {
  if (!Number.isFinite(re) || !Number.isFinite(im)) return "∞ (pole)";
  const deg = Math.round((Math.atan2(im, re) * 180) / Math.PI);
  return `${short(Math.hypot(re, im))}∠${String(deg === -180 ? 180 : deg).replace("-", "−")}°`;
}

export default async function mount(root: HTMLElement) {
  const t = tile(root, "fsci-special");
  const { w: W, h: H } = GRID;
  const toX = (re: number) => PLOT.x + ((re - GRID.x0) / (GRID.x1 - GRID.x0)) * PLOT.w;
  const toY = (im: number) => PLOT.y + ((GRID.y1 - im) / (GRID.y1 - GRID.y0)) * PLOT.h;

  /* ---------- The drawing: the plane on a canvas, the probe and the colour wheel in an SVG over it ---------- */
  // Made at mount, well before the tile is seen; hidden behind the still until the first picture is
  // whole. The picture is painted point by point into `grid`, one pixel to a point, and drawn from
  // there onto the canvas on the page, which is kept at the size it shows at (lib.ts `fit`), with the
  // browser's best smoothing, as it scales the still's raster.
  const grid = document.createElement("canvas");
  grid.width = W;
  grid.height = H;
  const gridCtx = grid.getContext("2d")!;
  const image = gridCtx.createImageData(W, H);
  const canvas = document.createElement("canvas");
  canvas.className = "lvg-plot";
  canvas.setAttribute("aria-hidden", "true");
  const ctx = canvas.getContext("2d")!;
  let pictured = false;
  const show = () => {
    if (!pictured) return;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(grid, 0, 0, canvas.width, canvas.height);
  };
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${STAGE.w} ${STAGE.h}`);
  svg.setAttribute("class", "lvg-over");
  svg.setAttribute("aria-hidden", "true");
  const ticks = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
  ]
    .map(([dx, dy]) => `M${dx! * 8} ${dy! * 8}L${dx! * 15} ${dy! * 15}`)
    .join("");
  svg.innerHTML =
    `<g class="lvg-wheel"></g>` +
    `<g class="lvg-probe"><path class="lvg-halo" d="${ticks}"/><circle class="lvg-halo" r="5"/><path d="${ticks}"/><circle r="5"/></g>` +
    `<g class="lvg-tip"><rect rx="5" height="33"/><text class="lvg-z" x="7" y="13.5"></text><text class="lvg-w" x="7" y="26.5"></text></g>`;
  const probeMark = svg.querySelector<SVGGElement>(".lvg-probe")!;
  const tip = svg.querySelector<SVGGElement>(".lvg-tip")!;
  const tipBox = tip.querySelector("rect")!;
  const [tipZ, tipW] = [...tip.querySelectorAll("text")] as [SVGTextElement, SVGTextElement];
  const wheelGroup = svg.querySelector<SVGGElement>(".lvg-wheel")!;
  // Read aloud when the probe moves by key: the drawing itself is one image to a screen reader.
  const said = document.createElement("p");
  said.className = "lvg-said";
  said.setAttribute("aria-live", "polite");
  t.stage.append(canvas, svg, said);
  fit(canvas, show);
  // The plane answers to the pointer and to the arrow keys, so it takes focus and passes the keys on.
  t.stage.classList.add("lvg-stage");
  t.stage.setAttribute("role", "application");
  t.stage.tabIndex = 0;

  /* ---------- State ---------- */
  let fn: Fn = "gamma";
  let probe: [number, number] = [...PROBE];
  /** f at the probe, as the engine (or until it answers, SciPy's recording) gave it. */
  let value: [number, number] = [NaN, NaN];
  let gridMs = NaN;
  let live = false;
  let dead = false;

  /** The probe's cell of the readout: its value, and the cell that holds it, for its title. */
  let cell: HTMLElement | null = null;
  const valueTitle = () => `${NAMES[fn].of(zText(probe[0], probe[1]))} = ${wText(value[0], value[1])}: the modulus and the phase, which the brightness bands and the hue show`;
  /** Writes the whole readout and the description: when the tile goes live or the function changes. */
  function report() {
    const n = NAMES[fn];
    t.readout([
      ["Points", "30,000", `${n.label} evaluated by fsci-special at the centre of every cell of a ${W} × ${H} grid, Re z from −5.5 to 4.5 and Im z from −3.75 to 3.75`],
      [n.label, `<span class="lvg-v">${polar(value[0], value[1])}</span>`, valueTitle()],
      ["fsci-special", Number.isNaN(gridMs) ? "–" : `${gridMs.toFixed(1)} ms`, `fsci-special’s ${fn} over all ${W * H} points, timed inside the engine in this tab`],
    ]);
    cell = t.root.querySelector<HTMLElement>(".lvg-v");
    describe();
  }
  /**
   * Writes the probe's value alone, as the probe moves. Its text sits in a box of its own size
   * (00c-live-gamma.css `.lvg-v`), so a new value lays out that box and nothing around it.
   */
  function reportValue() {
    if (!cell) return report();
    cell.textContent = polar(value[0], value[1]);
    cell.parentElement!.parentElement!.title = valueTitle();
    describe();
  }
  function describe() {
    const n = NAMES[fn];
    t.describe(
      `Domain colouring of ${n.describe}, for Re z from −5.5 to 4.5 and Im z from −3.75 to 3.75: the hue is the phase and the brightness steps at every factor of e in the modulus. ` +
        (fn === "gamma"
          ? "The poles at 0, −1, −2, −3, −4 and −5 sit on the real axis, each ringed by every hue. "
          : fn === "rgamma"
            ? "Its zeros at 0, −1, −2, −3, −4 and −5 sit on the real axis, each ringed by every hue. "
            : "Its branch cut runs along the negative real axis, and its zeros sit at 1 and 2. ") +
        `Probe at z = ${zText(probe[0], probe[1])}: ${n.of("z")} = ${wText(value[0], value[1])}.` +
        (dead ? "" : " Point at the plane or use the arrow keys to move the probe."),
    );
  }

  /** Puts the probe's mark, its label and the wheel's needle where the probe and its value are. */
  function mark() {
    const x = toX(probe[0]);
    const y = toY(probe[1]);
    probeMark.setAttribute("transform", `translate(${x.toFixed(2)} ${y.toFixed(2)})`);
    const zLine = `z = ${zText(probe[0], probe[1])}`;
    const wLine = `${NAMES[fn].of("z")} = ${wText(value[0], value[1])}`;
    tipZ.textContent = zLine;
    tipW.textContent = wLine;
    // The page's mono face is 0.6 em wide a character: the label's width without a layout read.
    const w = Math.max(zLine.length, wLine.length) * 6.3 + 14;
    const h = 33;
    let lx = x + 13;
    let ly = y - 13 - h;
    const [left, top, right, bottom] = [PLOT.x + 5, PLOT.y + 5, PLOT.x + PLOT.w - 5, PLOT.y + PLOT.h - 5];
    if (lx + w > right) lx = x - 13 - w;
    if (ly < top || (lx + w > WHEEL.x - WHEEL.r - 6 && ly < WHEEL.y + WHEEL.r + 6)) ly = y + 13;
    // The chip covers the bottom-left corner, by up to 34 units, wider on a phone.
    if (ly + h > STAGE.h - 34 && lx < 320) ly = y - 13 - h;
    lx = Math.min(Math.max(lx, left), right - w);
    ly = Math.min(Math.max(ly, top), bottom - h);
    tip.setAttribute("transform", `translate(${lx.toFixed(2)} ${ly.toFixed(2)})`);
    tipBox.setAttribute("width", w.toFixed(1));
    const needle = wheelGroup.querySelector(".lvg-needle");
    const a = Math.atan2(value[1], value[0]);
    if (needle) {
      needle.setAttribute("transform", `rotate(${((-a * 180) / Math.PI).toFixed(2)} ${WHEEL.x} ${WHEEL.y})`);
      needle.setAttribute("visibility", Number.isFinite(a) ? "visible" : "hidden");
    }
  }

  /* ---------- The controls ---------- */
  let picked = (_: Fn) => {};
  addSeg(
    t,
    "fn",
    "Function",
    [
      ["gamma", "Γ(z)"],
      ["rgamma", "1/Γ(z)"],
      ["loggamma", "log Γ(z)"],
    ],
    fn,
    (v) => picked(v as Fn),
  );

  // Nothing is fetched until the tile is about to be seen; the still holds the stage meanwhile.
  await t.near();
  warm("live");
  const rec = await recorded<Rec>("live-gamma");
  const at = Array.from(doubles(rec.at));
  const scipy = Object.fromEntries((Object.keys(rec.values) as Fn[]).map((k) => [k, doubles(rec.values[k])])) as Record<Fn, Float64Array>;
  const wheel = bytes(rec.wheel);
  const n = at.length;
  value = [scipy.gamma[n - 2]!, scipy.gamma[n - 1]!];
  report();

  /* ---------- The colour wheel: the legend, hue against phase, with a needle at the probe's phase ---------- */
  {
    let wedges = "";
    const K = 48;
    for (let k = 0; k < K; k++) {
      const a0 = (k / K) * 2 * Math.PI;
      const a1 = ((k + 1.05) / K) * 2 * Math.PI;
      const c = Math.round((((k + 0.5) / K) * 256) % 256) * 3;
      const p = (r: number, a: number) => `${(WHEEL.x + r * Math.cos(a)).toFixed(2)} ${(WHEEL.y - r * Math.sin(a)).toFixed(2)}`;
      wedges += `<path fill="rgb(${wheel[c]} ${wheel[c + 1]} ${wheel[c + 2]})" d="M${p(WHEEL.inner, a0)}L${p(WHEEL.r, a0)}A${WHEEL.r} ${WHEEL.r} 0 0 0 ${p(WHEEL.r, a1)}L${p(WHEEL.inner, a1)}A${WHEEL.inner} ${WHEEL.inner} 0 0 1 ${p(WHEEL.inner, a0)}Z"/>`;
    }
    wheelGroup.innerHTML = `<circle class="lvg-rim" cx="${WHEEL.x}" cy="${WHEEL.y}" r="${WHEEL.r + 2.5}"/>${wedges}<path class="lvg-needle" d="M${WHEEL.x + WHEEL.inner - 3} ${WHEEL.y}H${WHEEL.x + WHEEL.r + 3}"/>`;
  }

  /* ---------- The picture: the engine's packed answer, painted a few rows a frame ---------- */
  // ln|w| is unpacked a few rows ahead of the painting, which needs each point's neighbours for its bands.
  const lm = new Float64Array(W * H);
  let q = new Uint16Array(0);
  let ph = new Uint8Array(0);
  /** The row the painting has reached, or −1 when there is nothing to paint, and whether the whole picture is on the canvas. */
  let row = -1;
  let placed = false;
  const F = (x: number) => {
    const fl = Math.floor(x);
    return fl / 2 + ((x - fl) * (x - fl)) / 2;
  };
  /** Paints rows [from, to) into `image`: tools/rec_live_gamma.py `paint`, step for step. */
  function paint(from: number, to: number) {
    const d = image.data;
    for (let j = from; j < to; j++) {
      const up = j === 0 ? 0 : j - 1;
      const down = j === H - 1 ? H - 1 : j + 1;
      const ky = j === 0 || j === H - 1 ? 1 : 0.5;
      for (let i = 0; i < W; i++) {
        const k = j * W + i;
        const o = k * 4;
        if (q[k] === 0) {
          d[o] = d[o + 1] = d[o + 2] = 0;
          d[o + 3] = 255;
          continue;
        }
        const l = lm[k]!;
        const u = l / S;
        const left = i === 0 ? k : k - 1;
        const right = i === W - 1 ? k : k + 1;
        const gx = ((lm[right]! - lm[left]!) / S) * (i === 0 || i === W - 1 ? 1 : 0.5);
        const gy = ((lm[down * W + i]! - lm[up * W + i]!) / S) * ky;
        const fw = Math.max(Math.sqrt(gx * gx + gy * gy), 1e-4);
        // The sawtooth averaged over the cell: smooth band edges, and rings packed tighter than
        // the grid, round a pole or a zero, fade to an even tone rather than alias.
        const p = (F(u + fw / 2) - F(u - fw / 2)) / fw;
        const shade = (1 - DEPTH * (1 - p)) * (1 - TREND + TREND / (1 + Math.exp(-(l - MID) / SPREAD)));
        const c = ph[k]! * 3;
        // A Uint8ClampedArray rounds half to even, as NumPy's round does in the recorder.
        d[o] = wheel[c]! * shade;
        d[o + 1] = wheel[c + 1]! * shade;
        d[o + 2] = wheel[c + 2]! * shade;
        d[o + 3] = 255;
      }
    }
  }

  /** The packed answer being painted: ln|w| on the scale lo…hi, and the rows unpacked so far. */
  let lo = 0;
  let scale = 0;
  let unpacked = 0;
  /** Unpacks ln|w| up to row `to`, so that painting a row finds its neighbours unpacked. */
  function unpack(to: number) {
    for (let k = unpacked * W, end = to * W; k < end; k++) lm[k] = lo + (q[k]! - 1) * scale;
    unpacked = Math.max(unpacked, to);
  }
  /** Takes in an engine's grid: the packed planes, unpacked a few rows at a time as they are painted. */
  function take(reply: Record<string, unknown>) {
    const raw = bytes(reply.grid as string);
    q = new Uint16Array(raw.buffer, 0, W * H);
    ph = raw.subarray(2 * W * H, 3 * W * H);
    lo = Number(reply.lo);
    scale = (Number(reply.hi) - lo) / 65534;
    unpacked = 0;
    row = 0;
    placed = false;
  }

  /**
   * What to write when a new picture starts, and once it is whole. The first picture shows the
   * function the still shows, so its readout and chip go first, a frame each; a new
   * function's readout and chip change with its picture, once it is whole.
   */
  let start: (() => void)[] = [];
  let whole = () => {};
  const redraw = frames(root, () => {
    if (row < 0) return false;
    const step = start.shift();
    if (step) {
      step();
      return true;
    }
    if (row < H) {
      // Rows until the frame's budget is spent: few while the loop is new to the browser, or on a
      // slow phone, and the whole picture in a few frames once it is optimized.
      const t0 = performance.now();
      do {
        unpack(Math.min(H, row + 2));
        paint(row, row + 1);
        row++;
      } while (row < H && performance.now() - t0 < BUDGET);
      return true;
    }
    // The picture is whole: it goes on the canvas in a frame of its own, and shows in the next,
    // with its readout and its label.
    if (!placed) {
      placed = true;
      gridCtx.putImageData(image, 0, 0);
      pictured = true;
      show();
      return true;
    }
    row = -1;
    placed = false;
    whole();
    mark();
    if (!live) {
      live = true;
      t.live();
    }
    return false;
  });

  /* ---------- Calls ---------- */
  /** The grid of `which`, and its values at the compared points and at the probe. */
  const fresh = latest();
  async function draw(which: Fn) {
    const asked = [probe[0], probe[1]];
    const reply = await fresh(call("live.gamma", { fn: which, ...GRID, at: [...at, asked[0], asked[1]] }));
    if (!reply) return;
    if (!reply.ok) {
      // The still stays, and with nothing to move, the plane is a picture again rather than a control.
      dead = true;
      t.stage.removeAttribute("tabindex");
      t.stage.setAttribute("role", "img");
      describe();
      return t.fail(reply.error);
    }
    take(reply);
    const compare = () => {
      const vals = decodeAll(reply.at as unknown[]);
      fn = which;
      gridMs = Number(reply.grid_ms);
      value = [vals[n]!, vals[n + 1]!];
      t.agree(digits(vals.slice(0, n), scipy[which]), "real and imaginary parts");
      // The probe moved while the grid was computed: its value is asked for where it is now.
      if (asked[0] !== probe[0] || asked[1] !== probe[1]) point(false);
    };
    if (live) {
      start = [];
      whole = () => {
        compare();
        report();
      };
    } else {
      start = [compare, report];
      whole = () => {};
    }
    redraw();
  }
  /** f at the probe alone, as the pointer or the keys move it: one call in flight, the newest next. */
  const point = oneAtATime(async (spoken: boolean) => {
    const z: [number, number] = [probe[0], probe[1]];
    const which = fn;
    const reply = await call("live.gamma", { fn: which, at: z });
    if (!reply.ok || which !== fn || z[0] !== probe[0] || z[1] !== probe[1]) return;
    const v = decodeAll(reply.at as unknown[]);
    value = [v[0]!, v[1]!];
    reportValue();
    mark();
    if (spoken) said.textContent = `${NAMES[fn].of(zText(z[0], z[1]))} = ${wText(value[0], value[1])}`;
  });
  function move(re: number, im: number, spoken = false) {
    const r = (v: number, from: number, to: number) => Math.round(Math.min(to, Math.max(from, v)) * 100) / 100;
    const next: [number, number] = [r(re, GRID.x0, GRID.x1), r(im, GRID.y0, GRID.y1)];
    if (next[0] === probe[0] && next[1] === probe[1]) return;
    probe = next;
    // The mark follows at once; the value follows when the engine answers, a few milliseconds on.
    probeMark.setAttribute("transform", `translate(${toX(probe[0]).toFixed(2)} ${toY(probe[1]).toFixed(2)})`);
    point(spoken);
  }

  picked = (v) => {
    if (dead) return;
    void draw(v);
  };

  /*
   * Pointing. A mouse or a pen moves the probe as it passes over the plane. A finger is left to
   * the browser for vertical scrolling (`touch-action: pan-y`), so a swipe scrolls the page; a tap
   * puts the probe where it lands, and a drag that begins sideways moves it.
   */
  const SLOP = 10;
  const place = (e: PointerEvent) => {
    if (!live || dead) return;
    const box = t.stage.getBoundingClientRect();
    const fx = ((e.clientX - box.left) / box.width) * (STAGE.w / PLOT.w) - PLOT.x / PLOT.w;
    const fy = ((e.clientY - box.top) / box.height) * (STAGE.h / PLOT.h) - PLOT.y / PLOT.h;
    // Off the plot, in the stage's margin, the probe stays where it is.
    if (fx < 0 || fx > 1 || fy < 0 || fy > 1) return;
    move(GRID.x0 + fx * (GRID.x1 - GRID.x0), GRID.y1 - fy * (GRID.y1 - GRID.y0));
  };
  let finger: { id: number; x: number; y: number } | null = null;
  let dragging = false;
  t.stage.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "touch") {
      if (e.isPrimary) finger = { id: e.pointerId, x: e.clientX, y: e.clientY };
      return;
    }
    place(e);
  });
  t.stage.addEventListener("pointermove", (e) => {
    if (e.pointerType !== "touch") return place(e);
    if (!dragging && finger?.id === e.pointerId) {
      const dx = Math.abs(e.clientX - finger.x);
      if (dx <= SLOP || dx <= Math.abs(e.clientY - finger.y)) return;
      dragging = true;
    }
    if (dragging) place(e);
  });
  t.stage.addEventListener("pointerup", (e) => {
    const tap = !dragging && finger?.id === e.pointerId && Math.hypot(e.clientX - finger.x, e.clientY - finger.y) <= SLOP;
    finger = null;
    dragging = false;
    if (tap) place(e);
  });
  t.stage.addEventListener("pointercancel", () => {
    finger = null;
    dragging = false;
  });
  t.stage.addEventListener("keydown", (e) => {
    if (!live || dead) return;
    const s = e.shiftKey ? BIG : STEP;
    const keys: Record<string, [number, number]> = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] };
    if (e.key === "Home") {
      e.preventDefault();
      move(PROBE[0], PROBE[1], true);
      return;
    }
    const d = keys[e.key];
    if (!d) return;
    e.preventDefault();
    move(probe[0] + d[0], probe[1] + d[1], true);
  });

  await draw(fn);
}
