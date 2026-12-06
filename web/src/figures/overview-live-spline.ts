/**
 * Tile 8 of the overview's live gallery, interpolation: three curves through the same ten points,
 * which the reader moves up and down. On every move fsci-interpolate fits SciPy's three piecewise
 * cubics through the points, CubicSpline (with its default not-a-knot ends), PCHIP and Akima, and
 * evaluates each at 400 x. The page draws them, and shades where a curve leaves the band between
 * the two points around it: the cubic spline swings out beside the jump, and PCHIP, which keeps
 * every piece between its two points, never does. For the default points the three curves are
 * compared with SciPy 1.17.1's on the same x, recorded when the page was built
 * (tools/rec_live_spline.py).
 *
 * Moving a point. A mouse or a pen drags the point nearest it, and a click moves the nearest
 * point to where it clicked. A finger is left to the browser for vertical scrolling (the stage's
 * `touch-action: pan-y`), so a swipe up or down scrolls the page as anywhere else: a tap moves the
 * nearest point to where the finger tapped, and a sideways swipe, which the browser leaves to the
 * page, moves each point it passes to the finger's height. The arrow keys on the stage pick a
 * point (left, right) and move it (up, down; Shift for larger steps).
 */
import { call, warm } from "../client/engine";
import { doubles } from "./lib";
import { addSeg, digits, frames, oneAtATime, recorded, STAGE, tile } from "./_live-common";

interface Rec {
  /** The default points, which the still shows. */
  x: number[];
  y: number[];
  /** How many x each curve is evaluated at. */
  m: number;
  /** SciPy's CubicSpline, PchipInterpolator and Akima1DInterpolator at linspace(x[0], x[-1], m), as doubles, base64. */
  cubic: string;
  pchip: string;
  akima: string;
}

/**
 * Where things sit on the 400×300 stage, the same numbers as tools/rec_live_spline.py, which draws
 * the still: x runs from LEFT to RIGHT across the points, and a height v sits at BASE − v·SPAN, so
 * 0 and 1, the range a point moves in, are at 240 and 50. The chip covers the stage's bottom-left
 * corner, below 0.
 */
const LEFT = 24;
const RIGHT = 376;
const BASE = 240;
const SPAN = 190;
/** A curve is outside a band when it is further out than this (the recorder's EPS). */
const EPS = 1e-9;
/** The recorder's points, for the elements the drawing makes at mount. */
const POINTS = 10;
/** The curves' colours and widths, as the recorder draws them, in the order it draws them. */
const COLOUR = { akima: "#6f9be0", cubic: "#ff6b81", pchip: "#c8e04a" } as const;
const WIDTH = { akima: 1.8, cubic: 1.8, pchip: 2.2 } as const;
/** The opacity of the leading curve's area at the height of 1, fading to nothing at 0 (the recorder's AREA). */
const AREA = 0.3;
type Method = keyof typeof COLOUR;
const METHODS = Object.keys(COLOUR) as Method[];
const NAME: Record<Method, string> = { cubic: "CubicSpline", pchip: "PCHIP", akima: "Akima" };
/** What the arrow keys move a point by, and with Shift. */
const STEP = 0.02;
const BIG = 0.1;
/** CSS pixels a finger moves before it is a swipe, not a tap. */
const SLOP = 10;
const NS = "http://www.w3.org/2000/svg";
/** A point, as the recorder draws it. */
const DOT = '<circle r="4.4" fill="#e9eef5" stroke="#05080c" stroke-width="1.6"/>';
/** The tag's baseline at the stage's top left, and the width of one of its characters: 10.5-unit monospace, 0.6 em, spaced 0.1 em (00c-live-spline.css). */
const TAG = { x: 14, y: 24, ch: 10.5 * 0.7 };

const f2 = (v: number) => v.toFixed(2);
const rgba = (hex: string, a: number) => `rgba(${parseInt(hex.slice(1, 3), 16)},${parseInt(hex.slice(3, 5), 16)},${parseInt(hex.slice(5, 7), 16)},${a})`;
/** A height a point can take: within 0…1, in hundredths. */
const height = (v: number) => Math.min(1, Math.max(0, Math.round(v * 100) / 100));
/** An excursion for the readout: 0 below half a thousandth, else two figures past the point. */
const amount = (v: number) => (v < 5e-4 ? "0" : v.toFixed(v < 0.01 ? 3 : 2));
/** A time in microseconds below a millisecond. */
const time = (ms: number) => (ms < 1 ? `${(ms * 1000).toFixed(ms < 0.01 ? 1 : 0)} µs` : `${ms.toFixed(2)} ms`);

/**
 * For each x of `g`, how far the curve `s` lies outside the band between the heights of the two
 * points around it (signed, 0 inside) into `out`, and the band's edge nearest the curve into
 * `edge`, as the recorder's `excursions`. Returns the index of the largest excursion, the first
 * where several tie.
 */
function excursions(xs: number[], ys: number[], g: Float64Array, s: Float64Array, out: Float64Array, edge: Float64Array) {
  let i = 0;
  let worst = 0;
  const last = xs.length - 2;
  for (let k = 0; k < g.length; k++) {
    // The last point at or left of g[k], short of the final one: numpy's searchsorted, side right, less 1.
    while (i < last && xs[i + 1]! <= g[k]!) i++;
    const a = ys[i]!;
    const b = ys[i + 1]!;
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const v = s[k]!;
    const e = v < lo ? lo : v > hi ? hi : v;
    edge[k] = e;
    out[k] = v - e;
    if (Math.abs(out[k]!) > Math.abs(out[worst]!)) worst = k;
  }
  return worst;
}

export default async function mount(root: HTMLElement) {
  const t = tile(root, "fsci-interpolate");
  const stage = t.stage;

  /* ---------- The drawing, made at mount and hidden behind the still until the first live frame ---------- */
  // In the still's order: on a canvas, the 0 and 1 guides, the leading curve's area (PCHIP's when
  // all three show), the shaded excursions, Akima, the cubic spline and PCHIP, and the mark on the
  // largest excursion; over it, in an SVG, the points. A canvas because the curves change on every
  // move of a drag, and four paths of 400 points in an SVG cost a phone several milliseconds a
  // frame to lay out, paint and commit. The size by the mark, the ring on the picked point, the
  // tag and the reset button are the live drawing's own.
  const canvas = document.createElement("canvas");
  canvas.className = "lvp-cv";
  canvas.setAttribute("aria-hidden", "true");
  const ctx = canvas.getContext("2d")!;
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${STAGE.w} ${STAGE.h}`);
  svg.setAttribute("class", "lvp-svg");
  svg.setAttribute("aria-hidden", "true");
  // The tag (what to do, then the point last moved) is SVG text, like the size by the mark: text
  // that changes on every move of a drag stays inside the SVG's own layout, where HTML text would
  // lay out the page again.
  svg.innerHTML = `<text class="lvp-tag" x="${TAG.x}" y="${TAG.y}"></text><text class="lvp-over" text-anchor="middle"></text><circle class="lvp-ring" r="7.5" fill="none"/><g>${DOT.repeat(POINTS)}</g>`;
  const dotG = svg.querySelector("g")!;
  let dots = [...dotG.querySelectorAll("circle")];
  const tag = svg.querySelector<SVGTextElement>(".lvp-tag")!;
  const overEl = svg.querySelector<SVGTextElement>(".lvp-over")!;
  const ring = svg.querySelector<SVGCircleElement>(".lvp-ring")!;
  const reset = document.createElement("button");
  reset.type = "button";
  reset.className = "lvp-reset";
  reset.textContent = "Reset";
  reset.hidden = true;
  stage.append(canvas, svg, reset);

  /*
   * Sizes, measured after layout (a ResizeObserver) so that no frame reads layout: the canvas's
   * pixels, one per device pixel of the stage, repainted at once when they change; and the top
   * corners the tag and the reset button cover, in the stage's units (the tag's right edge, from
   * its length in monospace; the button's left edge; the lower of their bottoms), which the size
   * by the mark keeps clear of.
   */
  const hud = { left: 0, right: STAGE.w, bottom: TAG.y + 5 };
  let painted = false;
  let onCorners = () => {};
  const sizes = new ResizeObserver(() => {
    const s = stage.getBoundingClientRect();
    if (!s.width) return;
    const w = Math.round(s.width * devicePixelRatio);
    const h = Math.round(s.height * devicePixelRatio);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      // Drawing anything makes the browser set the canvas up now, at mount, rather than in the
      // frame that draws the first picture.
      if (painted) paint();
      else ctx.clearRect(0, 0, 1, 1);
    }
    const b = reset.hidden ? null : reset.getBoundingClientRect();
    hud.right = b ? ((b.left - s.left) * STAGE.w) / s.width - 3 : STAGE.w;
    hud.bottom = Math.max(TAG.y + 5, b ? ((b.bottom - s.top) * STAGE.h) / s.height + 2 : 0);
    onCorners();
  });
  for (const el of [stage, reset]) sizes.observe(el);

  /* ---------- The control: all three curves, or one ---------- */
  let mode: "all" | Method = "all";
  let changed = () => {};
  addSeg(
    t,
    "lvp-show",
    "Curves shown",
    [
      ["all", "All"],
      ["cubic", "Cubic"],
      ["pchip", "PCHIP"],
      ["akima", "Akima"],
    ],
    "all",
    (v) => {
      mode = v as typeof mode;
      changed();
    },
  );
  const group = t.controls.querySelector<HTMLElement>('[data-seg="lvp-show"]')!;
  group.classList.add("lvp-seg");
  for (const b of group.querySelectorAll<HTMLButtonElement>("button[data-v]")) {
    const m = b.dataset.v as Method;
    if (m in COLOUR) b.insertAdjacentHTML("afterbegin", `<i class="lvp-sw lvp-sw-${m}" aria-hidden="true"></i>`);
  }

  // Nothing is fetched until the tile is about to be seen; the still holds the stage meanwhile.
  await t.near();
  warm("live");
  const rec = await recorded<Rec>("live-spline");
  const xs = rec.x;
  const home = rec.y;
  const n = xs.length;
  if (n !== POINTS) {
    // Another recording than this script was written for: a dot for each of its points.
    dotG.innerHTML = DOT.repeat(n);
    dots = [...dotG.querySelectorAll("circle")];
  }
  const m = rec.m;
  const sx = (v: number) => LEFT + ((v - xs[0]!) / (xs[n - 1]! - xs[0]!)) * (RIGHT - LEFT);
  const sy = (v: number) => BASE - v * SPAN;
  // numpy's linspace(x[0], x[-1], m), by its own formula, as the engine makes it.
  const g = new Float64Array(m);
  const dx = (xs[n - 1]! - xs[0]!) / (m - 1);
  for (let i = 0; i < m; i++) g[i] = i * dx + xs[0]!;
  g[m - 1] = xs[n - 1]!;
  const gx = g.map(sx);
  const px = xs.map(sx);
  const scipy = { cubic: doubles(rec.cubic), pchip: doubles(rec.pchip), akima: doubles(rec.akima) };

  /* ---------- State: the points, and the curves the engine fitted to them ---------- */
  let ys = [...home];
  // The point the arrow keys move: the top of the largest jump.
  let pick = 1;
  for (let i = 2; i < n; i++) if (Math.abs(home[i]! - home[i - 1]!) > Math.abs(home[pick]! - home[pick - 1]!)) pick = i;
  let curves: Record<Method, Float64Array> = scipy;
  /** The points `curves` were fitted to; the points drawn may already be ahead of them. */
  let fitted = home;
  const out = Object.fromEntries(METHODS.map((k) => [k, new Float64Array(m)])) as Record<Method, Float64Array>;
  const edge = Object.fromEntries(METHODS.map((k) => [k, new Float64Array(m)])) as Record<Method, Float64Array>;
  const worst = { cubic: 0, pchip: 0, akima: 0 };
  const most = (k: Method) => Math.abs(out[k][worst[k]]!);
  const measure = () => {
    for (const k of METHODS) worst[k] = excursions(xs, fitted, g, curves[k], out[k], edge[k]);
  };
  measure();
  let ms: Record<Method | "fit", number> | null = null;
  let moved = false;

  /* ---------- The readout, the tag and the description ---------- */
  const coarse = matchMedia("(pointer: coarse)").matches;
  // What was last written, so that a frame in which only a point moved rewrites nothing else; and
  // when the readout was, which a drag rewrites at most every READ ms: the strip is HTML, and a
  // change to its text lays out the page again.
  let wrote = "";
  let said = "";
  let readAt = 0;
  const READ = 120;
  /** Whether a pointer is moving a point now (set by the pointer handlers below). */
  let dragNow = false;
  const dragging = () => dragNow;
  let pending = 0;
  const later = () => {
    pending ||= window.setTimeout(() => {
      pending = 0;
      redraw();
    }, READ);
  };
  function report() {
    const [c, p, a] = [most("cubic"), most("pchip"), most("akima")];
    const shown = mode === "all" ? "CubicSpline, PCHIP and Akima" : NAME[mode];
    const label =
      `${shown} through ${n} points that the arrow keys move: left and right pick a point, up and down move it. ` +
      `The cubic spline swings ${amount(c)} past its points, PCHIP ${amount(p)}, Akima ${amount(a)}. ` +
      `Point ${pick + 1} is at x ${xs[pick]}, y ${ys[pick]!.toFixed(2)}.`;
    if (label + moved !== said) {
      said = label + moved;
      t.describe(label);
      const text = (moved ? `Point ${pick + 1} · y ${ys[pick]!.toFixed(2)}` : coarse ? "Tap to move a point" : "Drag a point").toUpperCase();
      tag.textContent = text;
      hud.left = TAG.x + text.length * TAG.ch + 3;
      reset.hidden = !moved || ys.every((v, i) => v === home[i]);
    }
    const key = `${amount(c)} ${amount(p)} ${amount(a)} ${ms ? `${time(ms.fit)} ${time(ms.cubic)} ${time(ms.pchip)} ${time(ms.akima)}` : ""}`;
    if (key === wrote) return;
    const now = performance.now();
    if (dragging() && now - readAt < READ) {
      // Written when the drag pauses or ends.
      later();
      return;
    }
    wrote = key;
    readAt = now;
    t.readout([
      ["Points", `${n} → ${m}`, `${n} points; CubicSpline, PCHIP and Akima each evaluated at ${m} x across them`],
      [
        "Overshoot",
        `<span class="lvp-c">${amount(c)}</span><span class="lvp-vs"> vs </span><span class="lvp-p">${amount(p)}</span>`,
        `How far each curve swings outside the band between the two points around it, at its worst: CubicSpline ${amount(c)}, PCHIP ${amount(p)}, Akima ${amount(a)}. PCHIP keeps every piece between its two points, so it never overshoots.`,
      ],
      [
        "Fit + eval",
        ms ? time(ms.fit) : "–",
        ms
          ? `fsci-interpolate’s time in this tab to fit each curve and evaluate it at ${m} x: CubicSpline ${time(ms.cubic)}, PCHIP ${time(ms.pchip)}, Akima ${time(ms.akima)}, each the mean of repeated runs`
          : "fsci-interpolate’s time in this tab, once it answers",
      ],
    ]);
  }
  report();

  /* ---------- Drawing ---------- */
  const trace = (s: Float64Array) => {
    ctx.moveTo(gx[0]!, BASE - s[0]! * SPAN);
    for (let i = 1; i < m; i++) ctx.lineTo(gx[i]!, BASE - s[i]! * SPAN);
  };
  /**
   * The canvas, from the latest fit: everything the still draws but the points. `part` 1 draws
   * the first half (guides, area, shading, Akima) and 2 the rest, for the first picture, which is
   * drawn over two frames behind the still; 0 draws it all.
   */
  function paint(part: 0 | 1 | 2 = 0) {
    painted = true;
    const stroke = (c: Method) => {
      if (mode !== "all" && mode !== c) return;
      ctx.beginPath();
      trace(curves[c]);
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.lineWidth = WIDTH[c];
      ctx.strokeStyle = COLOUR[c];
      ctx.stroke();
    };
    if (part !== 2) {
      const k = canvas.width / STAGE.w;
      ctx.setTransform(k, 0, 0, k, 0, 0);
      ctx.clearRect(0, 0, STAGE.w, STAGE.h);
      back();
      stroke("akima");
    }
    if (part !== 1) {
      stroke("cubic");
      stroke("pchip");
      front();
    }
  }
  /** The guides, the leading curve's area and the shading, under the curves. */
  function back() {
    // The 0 and 1 guides.
    ctx.setLineDash([2, 4]);
    ctx.lineCap = "butt";
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(190,210,230,0.16)";
    ctx.beginPath();
    ctx.moveTo(LEFT, BASE);
    ctx.lineTo(RIGHT, BASE);
    ctx.moveTo(LEFT, BASE - SPAN);
    ctx.lineTo(RIGHT, BASE - SPAN);
    ctx.stroke();
    ctx.setLineDash([]);
    // The leading curve's area, fading from the height of 1 to nothing at 0.
    const lead: Method = mode === "all" ? "pchip" : mode;
    const fade = ctx.createLinearGradient(0, BASE - SPAN, 0, BASE);
    fade.addColorStop(0, rgba(COLOUR[lead], AREA));
    fade.addColorStop(1, rgba(COLOUR[lead], 0));
    ctx.beginPath();
    trace(curves[lead]);
    ctx.lineTo(RIGHT, BASE);
    ctx.lineTo(LEFT, BASE);
    ctx.closePath();
    ctx.fillStyle = fade;
    ctx.fill();
    // Each run of x where the shaded curve (the cubic spline when all three show, else the one
    // shown) is outside its band, closed back along the band's edge, with one point inside at
    // either end, as the recorder's `shade`.
    const sk: Method = mode === "all" ? "cubic" : mode;
    const s = curves[sk];
    const o = out[sk];
    const e = edge[sk];
    ctx.beginPath();
    for (let i = 0; i < m; ) {
      if (Math.abs(o[i]!) <= EPS) {
        i++;
        continue;
      }
      let j = i;
      while (j < m && Math.abs(o[j]!) > EPS) j++;
      const a = Math.max(i - 1, 0);
      const b = Math.min(j, m - 1);
      ctx.moveTo(gx[a]!, sy(s[a]!));
      for (let q = a + 1; q <= b; q++) ctx.lineTo(gx[q]!, sy(s[q]!));
      for (let q = b; q >= a; q--) ctx.lineTo(gx[q]!, sy(e[q]!));
      ctx.closePath();
      i = j;
    }
    ctx.fillStyle = rgba(COLOUR[sk], 0.26);
    ctx.fill();
  }
  /** The largest excursion, marked from the band's edge to the curve, over the curves, and its size beside it. */
  function front() {
    const sk: Method = mode === "all" ? "cubic" : mode;
    const s = curves[sk];
    const o = out[sk];
    const e = edge[sk];
    const w = worst[sk];
    const big = Math.abs(o[w]!) >= 5e-3;
    const x = gx[w]!;
    const tip = sy(s[w]!);
    if (big) {
      const top = sy(e[w]!);
      ctx.beginPath();
      ctx.moveTo(x - 3, top);
      ctx.lineTo(x + 3, top);
      ctx.moveTo(x, top);
      ctx.lineTo(x, tip);
      ctx.moveTo(x - 3, tip);
      ctx.lineTo(x + 3, tip);
      ctx.lineWidth = 1;
      ctx.lineCap = "butt";
      ctx.strokeStyle = COLOUR[sk];
      ctx.stroke();
    }
    overEl.textContent = big ? `${o[w]! > 0 ? "+" : "−"}${amount(Math.abs(o[w]!))}` : "";
    overEl.setAttribute("fill", COLOUR[sk]);
    tipAt = { x, tip, up: o[w]! > 0 };
    place();
  }
  /**
   * Puts the size of the largest excursion past the tip of its mark, above an overshoot and below
   * an undershoot; where that is under the tag or the reset button along the top, or the chip at
   * the bottom, beside the tip instead, and failing that on the mark's other side.
   */
  let tipAt = { x: 0, tip: 0, up: true };
  function place() {
    const { x, tip, up } = tipAt;
    // 10.5-unit monospace: about 6.3 units a character.
    const w = (overEl.textContent?.length ?? 0) * 6.3;
    const mid = Math.min(STAGE.w - 6 - w / 2, Math.max(6 + w / 2, x));
    type Spot = [x: number, y: number, anchor: "start" | "middle" | "end"];
    const right: Spot = [x + 8, tip + 4, "start"];
    const left: Spot = [x - 8, tip + 4, "end"];
    const spots: Spot[] = [[mid, up ? tip - 7 : tip + 15, "middle"], ...(x > STAGE.w / 2 ? [left, right] : [right, left]), [mid, up ? tip + 18 : tip - 10, "middle"]];
    const clear = ([cx, y, anchor]: Spot) => {
      const l = anchor === "middle" ? cx - w / 2 : anchor === "start" ? cx : cx - w;
      if (y < 11 || y > 250) return false;
      return !(y - 9 < hud.bottom && (l < hud.left || l + w > hud.right));
    };
    const [cx, y, anchor] = spots.find(clear) ?? spots[0]!;
    overEl.setAttribute("text-anchor", anchor);
    overEl.setAttribute("x", f2(cx));
    overEl.setAttribute("y", f2(y));
  }
  onCorners = () => {
    if (painted && overEl.textContent) place();
  };
  /** The points as they are now: they follow the pointer, a frame or so ahead of the curves. */
  const drawn: number[] = [];
  function drawPoints() {
    for (let i = 0; i < n; i++) {
      if (drawn[i] === ys[i]) continue;
      drawn[i] = ys[i]!;
      dots[i]!.setAttribute("cx", f2(px[i]!));
      dots[i]!.setAttribute("cy", f2(sy(ys[i]!)));
    }
    ring.setAttribute("cx", f2(px[pick]!));
    ring.setAttribute("cy", f2(sy(ys[pick]!)));
  }

  /* ---------- The engine ---------- */
  const fit = async (y: number[]) => {
    const reply = await call("live.spline", { x: xs, y, m });
    if (!reply.ok) return reply.error ?? "The engine did not answer.";
    curves = { cubic: doubles(reply.cubic as string), pchip: doubles(reply.pchip as string), akima: doubles(reply.akima as string) };
    fitted = y;
    ms = { cubic: Number(reply.cubic_ms), pchip: Number(reply.pchip_ms), akima: Number(reply.akima_ms), fit: Number(reply.fit_ms) };
    measure();
    return "";
  };
  const first = await fit(home);
  if (first) return t.fail(first);
  const live = { ...curves };

  let shown = false;
  let fresh = true;
  // Going live takes four frames, each short on a phone: the canvas in two halves, behind the
  // still; the points, the readout and the live drawing in the still's place; and the comparison
  // with SciPy. Every frame after draws whatever changed.
  let phase = 0;
  const redraw = frames(root, () => {
    if (phase < 4) {
      phase++;
      if (phase === 1) {
        fresh = false;
        paint(1);
      } else if (phase === 2) {
        paint(2);
      } else if (phase === 3) {
        drawPoints();
        report();
        t.live();
        // Live, the stage takes the keyboard: it is a widget now, not a picture.
        stage.setAttribute("role", "application");
        stage.tabIndex = 0;
        stage.classList.add("lvp-live");
        shown = true;
      } else {
        const both = (a: Record<Method, Float64Array>) => {
          const all = new Float64Array(3 * m);
          METHODS.forEach((k, i) => all.set(a[k], i * m));
          return all;
        };
        t.agree(digits(both(live), both(scipy)), "points");
      }
      return true;
    }
    if (fresh) {
      fresh = false;
      paint();
    }
    drawPoints();
    report();
  });
  changed = () => {
    fresh = true;
    redraw();
  };
  redraw();

  let failed = false;
  const ask = oneAtATime<number[]>(async (y) => {
    const why = await fit(y);
    if (why) {
      failed = true;
      return t.fail(why);
    }
    fresh = true;
    redraw();
  });
  /** Moves point i to height v; returns whether it moved. */
  function set(i: number, v: number) {
    pick = i;
    moved = true;
    const h = height(v);
    if (ys[i] === h) return false;
    ys = ys.slice();
    ys[i] = h;
    return true;
  }
  const after = (any: boolean) => {
    if (any) ask(ys);
    redraw();
  };

  /* ---------- Pointing ---------- */
  // The stage's rectangle is read at every event: the tile slides in when it is revealed, which
  // moves it without a scroll or a resize to say so.
  const at = (e: { clientX: number; clientY: number }) => {
    const box = stage.getBoundingClientRect();
    return { x: ((e.clientX - box.left) / box.width) * STAGE.w, y: ((e.clientY - box.top) / box.height) * STAGE.h };
  };
  const inside = (p: { x: number; y: number }) => p.x >= 0 && p.x <= STAGE.w && p.y >= 0 && p.y <= STAGE.h;
  const value = (y: number) => (BASE - y) / SPAN;
  const nearest = (x: number) => {
    let best = 0;
    for (let i = 1; i < n; i++) if (Math.abs(px[i]! - x) < Math.abs(px[best]! - x)) best = i;
    return best;
  };
  const off = (e: Event) => failed || !shown || !!(e.target as Element).closest?.("button");
  /** A mouse or pen holding a point, or a finger swiping sideways, with where it was last. */
  let drag: { id: number; sweep: boolean; i: number; last: { x: number; y: number } } | null = null;
  /** A finger that is down and not yet a tap or a sideways swipe. */
  let finger: { id: number; clientX: number; clientY: number } | null = null;
  let lastDown = "";
  let swept = false;
  stage.addEventListener("pointerdown", (e) => {
    lastDown = e.pointerType;
    swept = false;
    stage.classList.remove("lvp-keys");
    if (off(e)) return;
    if (e.pointerType === "touch") {
      if (e.isPrimary) finger = { id: e.pointerId, clientX: e.clientX, clientY: e.clientY };
      return;
    }
    if (e.button !== 0) return;
    const p = at(e);
    const i = nearest(p.x);
    drag = { id: e.pointerId, sweep: false, i, last: p };
    dragNow = true;
    stage.setPointerCapture(e.pointerId);
    stage.classList.add("lvp-drag");
    after(set(i, value(p.y)));
  });
  stage.addEventListener("pointermove", (e) => {
    let any = false;
    if (!drag && finger?.id === e.pointerId) {
      const moveX = Math.abs(e.clientX - finger.clientX);
      if (moveX <= SLOP || moveX <= Math.abs(e.clientY - finger.clientY)) return;
      // A sideways swipe, which the browser leaves to the page: it starts at the point under the finger.
      const start = at(finger);
      const i = nearest(start.x);
      drag = { id: e.pointerId, sweep: true, i, last: start };
      dragNow = true;
      swept = true;
      stage.classList.add("lvp-drag");
      any = set(i, value(start.y));
    }
    if (!drag || drag.id !== e.pointerId) return;
    const p = at(e);
    if (drag.sweep) {
      // Every point the finger passed since the last event takes its height there.
      const from = drag.last;
      const lo = Math.min(from.x, p.x);
      const hi = Math.max(from.x, p.x);
      for (let i = 0; i < n; i++) {
        if (px[i]! < lo || px[i]! > hi) continue;
        const f = hi > lo ? (px[i]! - from.x) / (p.x - from.x) : 1;
        any = set(i, value(from.y + f * (p.y - from.y))) || any;
      }
    } else any = set(drag.i, value(p.y));
    drag.last = p;
    after(any);
  });
  const end = () => {
    drag = null;
    finger = null;
    stage.classList.remove("lvp-drag");
    // The readout, held back during the drag, catches up.
    if (dragNow) {
      dragNow = false;
      redraw();
    }
  };
  stage.addEventListener("pointerup", end);
  // The browser took the touch for a scroll or a pinch: the points stay where they are.
  stage.addEventListener("pointercancel", end);
  // A tap: the nearest point moves to where the finger tapped. A click, not a pointerup, so that
  // the touch that stops a fling of the page does not move a point.
  stage.addEventListener("click", (e) => {
    if (lastDown !== "touch" || swept || off(e)) return;
    const p = at(e);
    if (inside(p)) after(set(nearest(p.x), value(p.y)));
  });
  stage.addEventListener("keydown", (e) => {
    if (e.target !== stage || failed || !shown) return;
    const by = e.shiftKey ? BIG : STEP;
    let any = false;
    if (e.key === "ArrowLeft") pick = Math.max(0, pick - 1);
    else if (e.key === "ArrowRight") pick = Math.min(n - 1, pick + 1);
    else if (e.key === "Home") pick = 0;
    else if (e.key === "End") pick = n - 1;
    else if (e.key === "ArrowUp" || e.key === "ArrowDown") any = set(pick, ys[pick]! + (e.key === "ArrowUp" ? by : -by));
    else return;
    e.preventDefault();
    moved = true;
    stage.classList.add("lvp-keys");
    after(any);
  });
  reset.addEventListener("click", () => {
    ys = [...home];
    moved = false;
    stage.focus();
    after(true);
  });
}
