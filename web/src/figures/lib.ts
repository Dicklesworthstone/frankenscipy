/** Shared pieces for the figures: a frame loop that sleeps off screen, canvases that fit, controls, number formats, ULPs and the palette. */

// The figures are also imported by tests and by the stills script, where there is no window.
export const reduced = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;

export const $ = <T extends Element = HTMLElement>(root: ParentNode, selector: string): T => {
  const el = root.querySelector<T>(selector);
  if (!el) throw Error("Missing " + selector);
  return el;
};
export const $$ = <T extends Element = HTMLElement>(root: ParentNode, selector: string): T[] => [...root.querySelectorAll<T>(selector)];
export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const ease = (t: number) => 1 - Math.pow(1 - clamp(t, 0, 1), 3);

/** Reads data a chapter embedded in the figure's markup with `embed()`. */
export function embedded<T>(root: ParentNode, name: string): T {
  return JSON.parse($(root, `script[data-embed="${name}"]`).textContent!) as T;
}

/**
 * The inside of a line that a figure writes once its engine answers: `now`, shown meanwhile, over
 * `then`, the words the figure will write, laid out unseen so the line keeps their room (home.css
 * `.later`). The figure's next write replaces both. The build writes the first state with `then`
 * from the same code the figure uses, run on the recordings the figure compares against, or in the
 * same form with a stand-in where only the engine can give a number.
 */
export const later = (now: string, then: string) => `<span class="now">${now}</span><span class="later" aria-hidden="true">${then}</span>`;

/* ---------- Numbers ---------- */
/** Grouped, with a true minus sign. */
export const fmt = (v: number, digits = 0) =>
  v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }).replace("-", "−");
/** A value as code shows it: 17 significant digits trimmed, exponents as ×10ⁿ only when asked. */
export function sig(v: number, digits = 6) {
  if (Number.isNaN(v)) return "NaN";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "−∞";
  if (v === 0) return Object.is(v, -0) ? "−0" : "0";
  const a = Math.abs(v);
  const s = a >= 1e-4 && a < 1e7 ? Number(v.toPrecision(digits)).toString() : v.toExponential(digits - 1).replace(/\.?0+e/, "e");
  return s.replace("-", "−");
}
/** 1.23e-14 as "1.2 × 10⁻¹⁴" for prose and readouts. */
export function sci(v: number, digits = 2) {
  if (!Number.isFinite(v)) return sig(v);
  if (v === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(v)));
  if (e >= -3 && e <= 4) return sig(v, digits + 1);
  const m = v / 10 ** e;
  const sup = String(e).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(d)]!);
  return `${m.toFixed(digits - 1).replace("-", "−")} × 10${sup}`;
}
/** Every bit of a double, as the shortest decimal that round-trips. */
export const exact = (v: number) => (Object.is(v, -0) ? "-0" : String(v)).replace("-", "−");

const f64 = new Float64Array(1);
const i64 = new BigInt64Array(f64.buffer);
/** The double's bits as a signed integer ordered like the reals, so neighbours differ by one. */
function ordinal(v: number) {
  f64[0] = v;
  const n = i64[0]!;
  return n < 0n ? -0x8000000000000000n - n : n;
}
/**
 * How many representable doubles lie between a and b: 0 means the same bits (±0 counts as equal
 * only when both are zeros of the same sign, since the comparison is of bits).
 */
export function ulps(a: number, b: number): number {
  if (Number.isNaN(a) || Number.isNaN(b)) return Number.isNaN(a) && Number.isNaN(b) ? 0 : Infinity;
  if (a === b && Object.is(a, b)) return 0;
  const d = ordinal(a) - ordinal(b);
  const abs = d < 0n ? -d : d;
  return abs > 9007199254740991n ? Infinity : Number(abs);
}
/**
 * How many significant digits FrankenSciPy's value shares with SciPy's: 16 when the bits are
 * equal, else −log10 of the relative difference. Near a zero of the function a relative difference
 * means nothing, so it is taken against `floor`, which the hero sets at a thousandth of the family's
 * largest value. The hero and the overview's live gallery count agreement this way.
 */
export function agreement(f: number, s: number, floor: number) {
  if (Object.is(f, s)) return 16;
  if (!Number.isFinite(f) || !Number.isFinite(s)) return 0;
  return Math.min(16, Math.max(0, -Math.log10(Math.abs(f - s) / Math.max(Math.abs(s), floor))));
}
/** Base64 of little-endian doubles (tools/record.py writes them this way) to a Float64Array. */
export function doubles(b64: string) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float64Array(bytes.buffer);
}

/* ---------- Colour ---------- */
/** Viridis, matplotlib's default colormap, sampled at eleven stops (0, 0.1, …, 1). */
const VIRIDIS = [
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
export function viridis(t: number, alpha = 1) {
  const x = clamp(t, 0, 1) * 10;
  const i = Math.min(9, Math.floor(x));
  const f = x - i;
  const a = VIRIDIS[i]!;
  const b = VIRIDIS[i + 1]!;
  const c = [0, 1, 2].map((k) => Math.round(mix(a[k]!, b[k]!, f)));
  return alpha === 1 ? `rgb(${c[0]} ${c[1]} ${c[2]})` : `rgb(${c[0]} ${c[1]} ${c[2]} / ${alpha})`;
}

/** The page's colours, for canvases. Kept in step with site.css. */
export const C = {
  ink: "#05080c",
  text: "#e9eef5",
  soft: "#c3ccd8",
  muted: "#94a1b2",
  faint: "#738093",
  line: "rgba(190, 210, 230, 0.09)",
  line2: "rgba(190, 210, 230, 0.17)",
  line3: "rgba(190, 210, 230, 0.3)",
  accent: "#c8e04a",
  ok: "#5fd38d",
  warn: "#f6c453",
  bad: "#ff6b81",
  blue: "#5b8fd1",
  teal: "#2fc0a0",
};

/* ---------- Lifecycle ---------- */
export interface Loop {
  running: boolean;
  /** Draws one frame soon, whether or not the loop is running. */
  poke(): void;
}
/** Calls draw on every frame while `root` is on screen and the page is visible. */
export function loop(root: Element, draw: (dt: number, now: number) => void, running = !reduced): Loop {
  let raf = 0;
  let last = 0;
  let shown = false;
  let once = false;
  const tick = (now: number) => {
    raf = 0;
    once = false;
    const dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
    last = now;
    draw(dt, now);
    if (running) wake();
  };
  const wake = () => {
    if (raf || document.hidden || !shown || !(running || once)) return;
    if (!last || performance.now() - last > 100) last = performance.now() - 16;
    raf = requestAnimationFrame(tick);
  };
  new IntersectionObserver(
    ([entry]) => {
      shown = entry!.isIntersecting;
      if (!shown && raf) {
        cancelAnimationFrame(raf);
        raf = 0;
      }
      wake();
    },
    { rootMargin: "60px" },
  ).observe(root);
  document.addEventListener("visibilitychange", wake);
  return {
    get running() {
      return running;
    },
    set running(v) {
      running = v;
      wake();
    },
    poke() {
      once = true;
      wake();
    },
  };
}

/**
 * Keeps a canvas at its displayed size. Calls back with CSS pixels after every change. A call with
 * the size of the last one is skipped: the canvas still holds that drawing, since only a change of
 * size clears it. The observer's first report, just after the call made here, is one of those.
 */
export function fit(canvas: HTMLCanvasElement, onSize: (w: number, h: number, ratio: number) => void, maxRatio = 2) {
  let drawn = "";
  const apply = () => {
    const { clientWidth: w, clientHeight: h } = canvas;
    if (!w || !h) return;
    const ratio = Math.min(maxRatio, devicePixelRatio || 1);
    const pw = Math.round(w * ratio);
    const ph = Math.round(h * ratio);
    const size = `${w} ${h} ${ratio}`;
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    } else if (size === drawn) return;
    drawn = size;
    onSize(w, h, ratio);
  };
  new ResizeObserver(apply).observe(canvas);
  apply();
}

/* ---------- Controls ---------- */
export interface Slider {
  value: number;
  set(v: number): void;
}
/** Binds a range control: keeps its fill and its readout in step with its value. */
export function range(root: ParentNode, name: string, shown: (v: number) => string, onInput: (v: number) => void): Slider {
  const label = $(root, `[data-range="${name}"]`);
  const input = $<HTMLInputElement>(label, "input");
  const output = $<HTMLOutputElement>(label, "output");
  const paint = () => {
    const lo = Number(input.min);
    const hi = Number(input.max);
    input.style.setProperty("--p", `${((Number(input.value) - lo) / (hi - lo)) * 100}%`);
    const text = shown(slider.value);
    output.textContent = text;
    input.setAttribute("aria-valuetext", text);
  };
  const slider: Slider = {
    value: Number(input.value),
    set(v) {
      slider.value = v;
      input.value = String(v);
      paint();
    },
  };
  input.addEventListener("input", () => {
    slider.value = Number(input.value);
    paint();
    onInput(slider.value);
  });
  paint();
  return slider;
}

export function seg(root: ParentNode, name: string, onPick: (v: string) => void) {
  const group = $(root, `[data-seg="${name}"]`);
  const buttons = $$<HTMLButtonElement>(group, "button");
  const state = {
    value: buttons.find((b) => b.getAttribute("aria-pressed") === "true")?.dataset.v ?? "",
    set(v: string) {
      state.value = v;
      for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.v === v));
    },
  };
  group.addEventListener("click", (event) => {
    const button = (event.target as Element).closest<HTMLButtonElement>("button");
    if (!button || button.disabled) return;
    state.set(button.dataset.v!);
    onPick(state.value);
  });
  return state;
}

export function toggle(root: ParentNode, name: string, onChange: (on: boolean) => void) {
  const button = $(root, `[data-toggle="${name}"]`);
  const state = { on: button.getAttribute("aria-pressed") === "true" };
  button.addEventListener("click", () => {
    state.on = !state.on;
    button.setAttribute("aria-pressed", String(state.on));
    onChange(state.on);
  });
  return state;
}

/** Shows a failed engine call inside a figure instead of leaving it blank. */
export function failed(where: HTMLElement, error: string | undefined) {
  where.innerHTML = "";
  const p = document.createElement("p");
  p.className = "noscript";
  p.textContent = error ?? "The engine did not answer.";
  where.append(p);
}

export const line = (pts: [number, number][]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)}`).join("");
