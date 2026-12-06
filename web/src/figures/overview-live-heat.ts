/**
 * Tile 2 of the overview's live gallery, sparse matrices: steady heat on a square plate whose
 * edges are held cold. The reader places heaters and sinks; on every change fsci-sparse, on the
 * gallery's engine, assembles the 5-point Laplacian of a 64×64 grid as a CSR matrix (its `diags`
 * and `kronsum`, 4,096 unknowns) and solves for the temperatures with its conjugate gradient. The
 * page draws the field as a thermal image with its isotherms, and a column of how much of the plate
 * sits at each temperature. The opening layout's temperatures are compared with SciPy 1.17.1's
 * `cg` on the same system at the same tolerance, recorded when the page was built
 * (tools/rec_live_heat.py, which also draws the still from SciPy's answer).
 */
import { call, warm } from "../client/engine";
import { agreement } from "./lib";
import { addRange, bytes, frames, oneAtATime, recorded, STAGE, tile } from "./_live-common";

interface Rec {
  /** The grid's side: n² unknowns. */
  n: number;
  /** The sources' radius, in nodes. */
  r: number;
  rtol: number;
  /** The opening layout, x, y, strength for each source, in the picture's node coordinates. */
  src: number[];
  selected: number;
  nnz: number;
  /** The iterations SciPy's cg took on the opening layout. */
  iterations: number;
  /** scipy.sparse.linalg.cg's temperatures, row by row, as doubles in base64. */
  t: string;
}

interface Source {
  x: number;
  y: number;
  q: number;
}

/**
 * Where things sit on the 400×300 stage, the same numbers as tools/rec_live_heat.py, which draws
 * the still: the plate's square (x, y, side) and the column of temperatures (x, y, w, h) with its
 * NB bins. 00c-live-heat.css places the canvas on the plate's square.
 */
const PLATE = { x: 14, y: 14, side: 272 };
const COL = { x: 300, y: 14, w: 86, h: 272 };
const NB = 68;
/** Isotherms every M/LEVELS, where M is the largest |temperature|. */
const LEVELS = 8;
/** The grid's side as the recording has it (`N`), so the canvas has its size at mount. */
const N = 64;
/** The most sources on the plate at once, and the fewest a removal leaves. */
const MAX = 4;
const MIN = 2;
const NS = "http://www.w3.org/2000/svg";

/**
 * The palette for u = temperature / M from −1 to 1: inferno for heat, an ice ramp for cold, both
 * from the same near-black at zero, the plate's held edges. Eleven stops a side, as the recorder's.
 */
const HOT = [[0, 0, 4], [22, 11, 57], [66, 10, 104], [106, 23, 110], [147, 38, 103], [188, 55, 84], [221, 81, 58], [243, 120, 25], [252, 165, 10], [246, 215, 70], [252, 255, 164]];
const COLD = [[0, 0, 4], [5, 14, 38], [9, 28, 72], [13, 45, 106], [18, 66, 138], [26, 90, 164], [38, 117, 186], [58, 146, 204], [90, 176, 220], [140, 206, 234], [205, 235, 248]];
/** 511 colours, entry k for u = (k − 255)/255, packed as RGBA in one 32-bit word for the canvas. */
const LUT = new Uint32Array(511);
const RGB: string[] = [];
for (let k = 0; k < 511; k++) {
  const u = (k - 255) / 255;
  const stops = u >= 0 ? HOT : COLD;
  const x = Math.abs(u) * 10;
  const i = Math.min(9, Math.floor(x));
  const f = x - i;
  const a = stops[i]!;
  const b = stops[i + 1]!;
  const c = [0, 1, 2].map((j) => Math.floor(a[j]! + (b[j]! - a[j]!) * f + 0.5));
  // Little-endian, as every browser lays out a Uint32Array over ImageData: R in the lowest byte.
  LUT[k] = (255 << 24) | (c[2]! << 16) | (c[1]! << 8) | c[0]!;
  RGB.push(`rgb(${c[0]},${c[1]},${c[2]})`);
}
/** A temperature's entry in the palette, for a field whose largest |temperature| is m. */
const index = (t: number, m: number) => (m > 0 ? Math.min(510, Math.max(0, Math.floor(255 + 255 * (t / m) + 0.5))) : 255);

/** A count with grouping commas, without toLocaleString's first-call cost on a slow phone. */
const group = (n: number) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
const f2 = (v: number) => v.toFixed(2);
const minus = (s: string) => s.replace("-", "−");
/** Base64 of little-endian doubles to a Float64Array, decoded by the browser where it can. */
const f64 = (b64: string) => new Float64Array(bytes(b64).buffer);

export default async function mount(root: HTMLElement) {
  const t = tile(root, "fsci-sparse");
  const size = N + 2;
  /** Stage units per node: the plate's (N + 2)² nodes, its held edges included, fill its square. */
  const S = PLATE.side / size;
  const px = (gx: number) => PLATE.x + (gx + 0.5) * S;
  const py = (gy: number) => PLATE.y + (gy + 0.5) * S;

  /* ---------- The drawing: the field on a canvas, everything else in an SVG over the stage ---------- */
  // Made at mount, well before the tile is seen; hidden behind the still until the first field is drawn.
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  canvas.className = "lvh-plate";
  const ctx = canvas.getContext("2d")!;
  const image = ctx.createImageData(size, size);
  const pixels = new Uint32Array(image.data.buffer);
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${STAGE.w} ${STAGE.h}`);
  svg.setAttribute("class", "lvh-over");
  svg.setAttribute("aria-hidden", "true");
  let bars = "";
  for (let k = 0; k < NB; k++) bars += `<rect x="${COL.x}" y="${f2(COL.y + k * (COL.h / NB))}" width="0" height="${f2((COL.h / NB) * 0.62)}"/>`;
  const ring = `<circle class="lvh-halo" r="6.5"/><circle class="lvh-ink" r="6.5"/><circle class="lvh-dot" r="1.6"/>`;
  const ticks = "M0 -10v-4M10 0h4M0 10v4M-10 0h-4";
  const mark = `<g class="lvh-src">${ring}<path class="lvh-halo lvh-tick" d="${ticks}"/><path class="lvh-ink lvh-tick" d="${ticks}"/></g>`;
  svg.innerHTML = `<path class="lvh-iso" d=""/><rect class="lvh-edge" x="${PLATE.x + 0.5}" y="${PLATE.y + 0.5}" width="${PLATE.side - 1}" height="${PLATE.side - 1}" rx="7.5"/><g>${mark.repeat(MAX)}</g><g class="lvh-bars">${bars}</g><path class="lvh-zero" d=""/><path class="lvh-at" d=""/>`;
  const iso = svg.querySelector(".lvh-iso")!;
  const marks = [...svg.querySelectorAll<SVGGElement>(".lvh-src")];
  const rects = [...svg.querySelectorAll<SVGRectElement>(".lvh-bars rect")];
  const zero = svg.querySelector(".lvh-zero")!;
  const at = svg.querySelector(".lvh-at")!;
  // The matrix behind the picture, a tag in the plate's corner as a camera prints its settings.
  const tag = document.createElement("p");
  tag.className = "lvh-tag";
  tag.setAttribute("aria-hidden", "true");
  t.stage.append(canvas, svg, tag);
  t.stage.classList.add("lvh-stage");

  /* ---------- The sources and the control ---------- */
  const sources: Source[] = [];
  let selected = 0;
  let ready = false;
  let changed = () => {};
  const power = addRange(t, {
    name: "power",
    label: "Source power",
    min: -1,
    max: 1,
    step: 0.05,
    value: 1,
    shown: (v) => (v > 0 ? `+${f2(v)} heat` : v < 0 ? `${minus(f2(v))} sink` : "0 off"),
    onInput: (v) => {
      if (!ready || !sources[selected]) return;
      sources[selected]!.q = v;
      changed();
    },
  });
  const input = t.controls.querySelector<HTMLInputElement>('[data-range="power"] input')!;
  input.disabled = true;

  // Nothing is fetched until the tile is about to be seen: the recording and the gallery's engine
  // then load side by side. The still holds the stage meanwhile.
  await t.near();
  warm("live");
  const rec = await recorded<Rec>("live-heat");
  const n = rec.n;
  if (n !== N) return t.fail(`The recording is of a ${n} by ${n} plate; this page draws ${N} by ${N}.`);
  const scipy = f64(rec.t);
  for (let i = 0; i + 2 < rec.src.length; i += 3) sources.push({ x: rec.src[i]!, y: rec.src[i + 1]!, q: rec.src[i + 2]! });
  selected = rec.selected;
  power.set(sources[selected]!.q);
  tag.textContent = `CSR · ${group(rec.nnz)} nnz`;

  /* ---------- The readout and the description ---------- */
  let iterations = rec.iterations;
  let solveMs = NaN;
  let hottest = 0;
  let coldest = 0;
  function report() {
    t.readout([
      ["Unknowns", group(n * n), `The 5-point Laplacian of a ${n} × ${n} grid, assembled by fsci-sparse as a ${group(n * n)} × ${group(n * n)} CSR matrix with ${group(rec.nnz)} nonzeros, ${((100 * rec.nnz) / (n * n * n * n)).toFixed(2)}% of its entries`],
      ["CG iters", String(iterations), `Conjugate-gradient iterations to a relative residual of ${rec.rtol}; SciPy’s cg took ${rec.iterations} on the opening layout`],
      ["Solve", Number.isNaN(solveMs) ? "–" : `${solveMs.toFixed(1)} ms`, `fsci-sparse’s cg on ${group(n * n)} unknowns, timed inside the engine in this tab`],
    ]);
  }
  function describe() {
    const heat = sources.filter((s) => s.q > 0).length;
    const sink = sources.filter((s) => s.q < 0).length;
    const count = (k: number, one: string, many: string) => `${k} ${k === 1 ? one : many}`;
    t.describe(
      `A square plate with its edges held cold, ${count(heat, "heater", "heaters")} and ${count(sink, "sink", "sinks")} on it, drawn as a thermal image with isotherms: the steady temperatures of ${group(n * n)} unknowns, solved by fsci-sparse’s conjugate gradient, hottest ${f2(hottest)} and coldest ${minus(f2(coldest))}, beside a column of how much of the plate sits at each temperature. Click or tap the plate to add a heater, or to move the selected source once there are ${MAX}; drag a source to move it, sideways on a touch screen; double-click a source to remove it. With the plate focused, arrow keys move source ${selected + 1} of ${sources.length}, Enter selects the next, Delete removes it.`,
    );
  }
  report();

  /* ---------- The field: the canvas, the isotherms and the column ---------- */
  /** The temperatures on the (n + 2)² node grid, the held edges included, row by row. */
  const g = new Float64Array(size * size);
  let m = 0;
  let lo = 0;
  let hi = 0;
  function take(temps: ArrayLike<number>) {
    m = 0;
    lo = 0;
    hi = 0;
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        const v = temps[i * n + j]!;
        g[(i + 1) * size + j + 1] = v;
        if (v > hi) hi = v;
        if (v < lo) lo = v;
      }
    m = Math.max(hi, -lo);
    hottest = hi;
    coldest = lo;
  }
  function paint() {
    for (let p = 0; p < g.length; p++) pixels[p] = LUT[index(g[p]!, m)]!;
    ctx.putImageData(image, 0, 0);
  }
  /*
   * The isotherms: marching squares at every level k·M/LEVELS inside the field's range, as the
   * recorder's `isotherms`, one segment per pair of crossings and a saddle split by its centre. The
   * scan runs a band of rows at a time and resumes where it stopped, so that a slow phone can spread
   * it over frames; `levels` is ascending, so a cell stops at the first level above its corners.
   */
  const levels: number[] = [];
  /** A cell's crossings, x and y in stage units, in the order top, right, bottom, left. */
  const xs = new Float64Array(4);
  const ys = new Float64Array(4);
  let row = 0;
  let path = "";
  const r2 = (v: number) => Math.round(v * 100) / 100;
  function isoStart() {
    levels.length = 0;
    for (let k = -LEVELS + 1; k < LEVELS; k++) {
      const v = (k * m) / LEVELS;
      if (k !== 0 && lo < v && v < hi) levels.push(v);
    }
    row = 0;
    path = "";
  }
  /** Scans rows until the scan is done (true) or the clock passes `until` (false). */
  function isoRun(until: number) {
    const nl = levels.length;
    for (; row < size - 1; row++) {
      if (performance.now() > until) return false;
      const r = row;
      const top = r * size;
      const bottom = top + size;
      for (let c = 0; c < size - 1; c++) {
        const a = g[top + c]!;
        const b = g[top + c + 1]!;
        const d = g[bottom + c + 1]!;
        const e = g[bottom + c]!;
        const cmin = Math.min(a, b, d, e);
        const cmax = Math.max(a, b, d, e);
        for (let l = 0; l < nl; l++) {
          const lv = levels[l]!;
          if (lv < cmin) continue;
          if (lv > cmax) break;
          let k = 0;
          // Top, right, bottom, left, each from its first corner to its second.
          if (a > lv !== b > lv) {
            const f = (lv - a) / (b - a);
            xs[k] = PLATE.x + (c + f + 0.5) * S;
            ys[k++] = PLATE.y + (r + 0.5) * S;
          }
          if (b > lv !== d > lv) {
            const f = (lv - b) / (d - b);
            xs[k] = PLATE.x + (c + 1 + 0.5) * S;
            ys[k++] = PLATE.y + (r + f + 0.5) * S;
          }
          if (d > lv !== e > lv) {
            const f = (lv - d) / (e - d);
            xs[k] = PLATE.x + (c + 1 - f + 0.5) * S;
            ys[k++] = PLATE.y + (r + 1 + 0.5) * S;
          }
          if (e > lv !== a > lv) {
            const f = (lv - e) / (a - e);
            xs[k] = PLATE.x + (c + 0.5) * S;
            ys[k++] = PLATE.y + (r + 1 - f + 0.5) * S;
          }
          if (k === 2) path += `M${r2(xs[0]!)} ${r2(ys[0]!)}L${r2(xs[1]!)} ${r2(ys[1]!)}`;
          else if (k === 4) {
            // A saddle: the centre's side says which corners the contour joins.
            const [i, j, p, q] = (a + b + d + e) / 4 > lv === a > lv ? [0, 1, 2, 3] : [0, 3, 1, 2];
            path += `M${r2(xs[i]!)} ${r2(ys[i]!)}L${r2(xs[j]!)} ${r2(ys[j]!)}M${r2(xs[p]!)} ${r2(ys[p]!)}L${r2(xs[q]!)} ${r2(ys[q]!)}`;
          }
        }
      }
    }
    iso.setAttribute("d", path);
    return true;
  }
  /** The field at node coordinates (x, y), bilinear between the four nodes around it. */
  function sample(x: number, y: number) {
    const c = Math.min(n, Math.max(0, Math.floor(x)));
    const r = Math.min(n, Math.max(0, Math.floor(y)));
    const fx = x - c;
    const fy = y - r;
    const top = g[r * size + c]! + (g[r * size + c + 1]! - g[r * size + c]!) * fx;
    const bottom = g[(r + 1) * size + c]! + (g[(r + 1) * size + c + 1]! - g[(r + 1) * size + c]!) * fx;
    return top + (bottom - top) * fy;
  }
  const counts = new Int32Array(NB);
  /** How much of the plate sits at each temperature, as the recorder's `column`. */
  function column() {
    const width = (hi - lo) / NB;
    counts.fill(0);
    let most = 0;
    if (width > 0)
      for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) {
          const k = Math.min(NB - 1, Math.max(0, Math.floor((hi - g[(i + 1) * size + j + 1]!) / width)));
          if (++counts[k]! > most) most = counts[k]!;
        }
    const top = Math.log1p(most);
    for (let k = 0; k < NB; k++) {
      const bar = rects[k]!;
      if (!counts[k]) {
        bar.setAttribute("width", "0");
        continue;
      }
      bar.setAttribute("width", f2(Math.max(1, (COL.w * Math.log1p(counts[k]!)) / top)));
      bar.setAttribute("fill", RGB[index(hi - (k + 0.5) * width, m)]!);
    }
    const y0 = hi > lo ? COL.y + (hi / (hi - lo)) * COL.h : COL.y + COL.h / 2;
    zero.setAttribute("d", `M${COL.x - 6} ${f2(y0)}H${COL.x + COL.w}`);
  }
  /** The selected source's temperature, a mark beside the column. */
  function pointer() {
    const s = sources[selected];
    if (!s || !(hi > lo)) return at.setAttribute("d", "");
    const y = COL.y + ((hi - sample(s.x, s.y)) / (hi - lo)) * COL.h;
    at.setAttribute("d", `M${COL.x - 9} ${f2(y - 4)}L${COL.x - 3} ${f2(y)}L${COL.x - 9} ${f2(y + 4)}Z`);
  }
  /** Each source as a ring and a dot over a dark halo; the selected one with four ticks. */
  function markers() {
    marks.forEach((el, i) => {
      const s = sources[i];
      el.style.display = s ? "" : "none";
      if (!s) return;
      el.setAttribute("transform", `translate(${f2(px(s.x))} ${f2(py(s.y))})`);
      el.classList.toggle("lvh-sink", s.q < 0);
      el.classList.toggle("lvh-off", s.q === 0);
      el.classList.toggle("lvh-sel", i === selected);
    });
  }

  /*
   * The comparison with SciPy, by `digits`' measure (_live-common.ts: lib.ts `agreement`, floored at
   * a thousandth of SciPy's largest |value|), worked out a block of temperatures a step so that it
   * never holds a frame on a phone: the first time through, the 4,096 logarithms and the sort
   * cost a slow phone more than a frame.
   */
  const scores = new Float64Array(scipy.length);
  let floor = 0;
  for (let i = 0; i < scipy.length; i++) if (Number.isFinite(scipy[i]!)) floor = Math.max(floor, Math.abs(scipy[i]!));
  floor *= 1e-3;
  let scored = 0;
  let same = 0;
  let live: Float64Array = scipy;
  const agreeStart = (temps: Float64Array) => () => {
    live = temps;
    same = 0;
    // An answer of another size shares no digits with SciPy's, as `digits` has it.
    scored = live.length === scipy.length ? 0 : scipy.length;
    if (scored) scores.fill(0);
    return true;
  };
  function agreeRun(until: number) {
    while (scored < scipy.length) {
      const end = Math.min(scipy.length, scored + 512);
      for (let i = scored; i < end; i++) {
        scores[i] = agreement(live[i]!, scipy[i]!, floor);
        if (Object.is(live[i], scipy[i])) same++;
      }
      scored = end;
      if (performance.now() > until) return scored === scipy.length;
    }
    return true;
  }
  function agreeEnd() {
    scores.sort();
    t.agree({ min: scores[0] ?? 0, median: scores[scores.length >> 1] ?? 0, same, n: scores.length }, "temperatures");
    return true;
  }

  /* ---------- Solving: one call in flight, the newest layout next ---------- */
  let field: Float64Array | null = null;
  let compared = false;
  let failed = false;
  const solve = oneAtATime(async (layout: Source[]) => {
    const reply = await call("live.heat", { n, r: rec.r, rtol: rec.rtol, src: layout.flatMap((s) => [s.x, s.y, s.q]) });
    if (!reply.ok) {
      failed = true;
      t.stage.removeAttribute("tabindex");
      t.stage.setAttribute("role", "img");
      return t.fail(reply.error);
    }
    field = f64(reply.t as string);
    iterations = Number(reply.iterations);
    solveMs = Number(reply.solve_ms);
    redraw();
  });
  const snapshot = () => sources.map((s) => ({ ...s }));

  /*
   * The frames. A new field is drawn as a list of steps: the canvas, the column, the isotherms a
   * band of rows at a time, the first time the comparison with SciPy, and last the markers and the
   * readout. Each frame runs steps until BUDGET milliseconds have passed, so a slow phone spreads
   * the work over a few frames and a fast one does it in one. The first field takes the still's
   * place only once every step is done. Between fields, the markers follow the sources at once.
   */
  const BUDGET = 4;
  let steps: ((until: number) => boolean)[] = [];
  let shown = false;
  let moved = false;
  function plan(temps: Float64Array) {
    steps = [() => (take(temps), true), () => (paint(), true), () => (column(), pointer(), isoStart(), true), (until) => isoRun(until)];
    if (!compared) {
      compared = true;
      steps.push(agreeStart(temps), agreeRun, agreeEnd);
    }
    steps.push(() => {
      markers();
      report();
      describe();
      if (!shown) {
        shown = true;
        t.live();
        ready = true;
        input.disabled = false;
      }
      return true;
    });
  }
  const redraw = frames(root, () => {
    const until = performance.now() + BUDGET;
    if (field) {
      plan(field);
      field = null;
    }
    if (moved && shown) {
      moved = false;
      markers();
      pointer();
      describe();
    }
    while (steps.length) {
      if (!steps[0]!(until)) break;
      steps.shift();
      if (performance.now() > until) break;
    }
    return steps.length > 0;
  });
  changed = () => {
    if (failed) return;
    moved = true;
    redraw();
    solve(snapshot());
  };
  solve(snapshot());

  /* ---------- Pointing and keys ---------- */
  // The plate is the stage's one control: it takes focus, and its role says it handles its own keys.
  t.stage.setAttribute("tabindex", "0");
  t.stage.setAttribute("role", "application");
  const SLOP = 10;
  /** The pointer in node coordinates, or null outside the plate. */
  const node = (e: PointerEvent | MouseEvent) => {
    const box = t.stage.getBoundingClientRect();
    const sx = ((e.clientX - box.left) / box.width) * STAGE.w;
    const sy = ((e.clientY - box.top) / box.height) * STAGE.h;
    if (sx < PLATE.x - 4 || sx > PLATE.x + PLATE.side + 4 || sy < PLATE.y - 4 || sy > PLATE.y + PLATE.side + 4) return null;
    const clampNode = (v: number) => Math.round(Math.min(n, Math.max(1, v)) * 100) / 100;
    return { x: clampNode((sx - PLATE.x) / S - 0.5), y: clampNode((sy - PLATE.y) / S - 0.5), sx, sy };
  };
  /** The source under the pointer, within a fingertip's reach. */
  const hit = (sx: number, sy: number, reach: number) => {
    let best = -1;
    let dist = reach;
    sources.forEach((s, i) => {
      const d = Math.hypot(px(s.x) - sx, py(s.y) - sy);
      if (d < dist) {
        dist = d;
        best = i;
      }
    });
    return best;
  };
  const select = (i: number) => {
    selected = i;
    power.set(sources[i]!.q);
  };
  /** A tap: on a source, selects it (a second tap soon after removes it); elsewhere, adds a heater, or moves the selected source there when the plate is full. */
  let lastTap = { i: -1, at: 0 };
  function tap(e: PointerEvent, reach: number) {
    const p = node(e);
    if (!p) return;
    const i = hit(p.sx, p.sy, reach);
    if (i >= 0) {
      const now = performance.now();
      if (lastTap.i === i && now - lastTap.at < 400 && sources.length > MIN) {
        sources.splice(i, 1);
        select(Math.min(selected, sources.length - 1));
        lastTap = { i: -1, at: 0 };
        return changed();
      }
      lastTap = { i, at: now };
      select(i);
      moved = true;
      return redraw();
    }
    lastTap = { i: -1, at: 0 };
    if (sources.length < MAX) {
      sources.push({ x: p.x, y: p.y, q: 1 });
      select(sources.length - 1);
    } else {
      sources[selected]!.x = p.x;
      sources[selected]!.y = p.y;
    }
    changed();
  }
  /** Moves the dragged source to the pointer. */
  function drag(e: PointerEvent) {
    const p = node(e);
    if (!p || dragging < 0 || !sources[dragging]) return;
    sources[dragging]!.x = p.x;
    sources[dragging]!.y = p.y;
    changed();
  }
  // A mouse or a pen drags a source from the moment it goes down on one. A finger is left to the
  // browser for vertical scrolling (`touch-action: pan-y` on the stage): a tap places or selects a
  // source, and a drag that begins sideways, which the browser leaves to the page, moves the source
  // under the finger, or the selected one when the finger began on open plate.
  let dragging = -1;
  let down: { id: number; x: number; y: number; touch: boolean; i: number } | null = null;
  t.stage.addEventListener("pointerdown", (e) => {
    if (!ready || failed || !e.isPrimary) return;
    const p = node(e);
    if (!p) return;
    const touch = e.pointerType === "touch";
    const i = hit(p.sx, p.sy, touch ? 20 : 12);
    down = { id: e.pointerId, x: e.clientX, y: e.clientY, touch, i };
    if (!touch && i >= 0) {
      dragging = i;
      t.stage.setPointerCapture(e.pointerId);
      t.stage.classList.add("lvh-dragging");
    }
  });
  t.stage.addEventListener("pointermove", (e) => {
    if (!ready) return;
    if (down?.id === e.pointerId) {
      const dx = Math.abs(e.clientX - down.x);
      const dy = Math.abs(e.clientY - down.y);
      if (dragging < 0 && down.touch && dx > SLOP && dx > dy) {
        dragging = down.i >= 0 ? down.i : selected;
        t.stage.classList.add("lvh-dragging");
      }
      if (dragging >= 0) {
        if (dragging !== selected) select(dragging);
        if (dx > 2 || dy > 2) drag(e);
      }
      return;
    }
    if (e.pointerType === "mouse") {
      const p = node(e);
      t.stage.classList.toggle("lvh-over-src", !!p && hit(p.sx, p.sy, 12) >= 0);
    }
  });
  const end = () => {
    down = null;
    dragging = -1;
    t.stage.classList.remove("lvh-dragging");
  };
  t.stage.addEventListener("pointerup", (e) => {
    if (down?.id !== e.pointerId) return;
    const still = Math.hypot(e.clientX - down.x, e.clientY - down.y) <= SLOP;
    const reach = down.touch ? 20 : 12;
    end();
    if (still) tap(e, reach);
  });
  // The browser took the touch for a scroll or a pinch: the sources stay where they were.
  t.stage.addEventListener("pointercancel", end);
  t.stage.addEventListener("keydown", (e) => {
    if (!ready || failed) return;
    const s = sources[selected];
    if (!s) return;
    const step = e.shiftKey ? 4 : 1;
    const keys: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    const d = keys[e.key];
    if (d) {
      e.preventDefault();
      s.x = Math.min(n, Math.max(1, Math.round(s.x + d[0])));
      s.y = Math.min(n, Math.max(1, Math.round(s.y + d[1])));
      return changed();
    }
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      select((selected + 1) % sources.length);
      moved = true;
      return redraw();
    }
    if ((e.key === "Delete" || e.key === "Backspace") && sources.length > MIN) {
      e.preventDefault();
      sources.splice(selected, 1);
      select(Math.min(selected, sources.length - 1));
      return changed();
    }
  });
}
