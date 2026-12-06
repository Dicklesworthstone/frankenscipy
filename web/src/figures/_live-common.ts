/**
 * What the tiles of the overview's live gallery share (overview-live-<tile>.ts). The build draws
 * every tile's frame (chapters/overview.ts `inside`): a head, a stage of fixed shape holding the
 * tile's still, a row for its controls, a readout strip, a chip for its agreement with SciPy, and
 * the census line. A tile's script fills the frame through `tile()`:
 *
 *   const t = tile(root, "fsci-linalg");             the frame's parts and the still-to-live swap
 *   addRange(t, {...}); addToggle(t, ...);           1-2 controls, in the page's markup and style
 *   await t.near();                                  wait until the tile is about to be seen
 *   const reply = await call("live.<tile>", {...});  fsci-live.wasm, the gallery's own engine
 *   ...draw into t.stage..., then t.live();          the live drawing replaces the still
 *   t.readout([...]); t.agree(digits(live, scipy));  the readout and the chip
 *
 * Every part of the frame has its size before any script runs, so nothing on the page moves when
 * a tile mounts: the stage keeps its aspect ratio, and the controls row and the readout strip keep
 * a fixed height (src/styles/00c-live.css).
 */
import { recorded } from "../client/data";
import { agreement, loop, range as bindRange, reduced, seg as bindSeg, toggle as bindToggle, type Loop, type Slider } from "./lib";

export { recorded, reduced, loop, type Loop, type Slider };

/** The stage's coordinates: every tile draws in a box 400 wide and 300 tall, as its still does. */
export const STAGE = { w: 400, h: 300 };

/** A count with grouping commas, without the cost of toLocaleString's first call on a slow phone. */
const group = (n: number) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
const esc = (s: string) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

export interface Tile {
  root: HTMLElement;
  /** The drawing's box, 4:3 at every width, with role="img". Put the live drawing in it. */
  stage: HTMLElement;
  /** The row the controls go in, one line high. */
  controls: HTMLElement;
  /** Puts the live drawing in place of the still. Call it once the first live frame is drawn. */
  live(): void;
  /** Says what the drawing shows now, for screen readers. Keep it current as the controls move. */
  describe(label: string): void;
  /**
   * Writes the readout strip: what was computed, how big, how long it took in the engine, as
   * [label, value] cells. A value is HTML the tile builds from numbers; three or four cells fit.
   */
  readout(cells: [label: string, value: string, title?: string][]): void;
  /** Writes the chip from the comparison of the engine's numbers with SciPy's recording (`digits`). */
  agree(d: Digits, what: string): void;
  /** Shows that the engine did not answer. The still stays, so the tile is never empty. */
  fail(error?: string): void;
  /**
   * Settles once the tile is within `margin` of the window. A tile calls the engine only then, so
   * that the gallery's engine loads when the first tile is about to be seen, not with the page.
   */
  near(margin?: string): Promise<void>;
}

/** The frame the build drew for the tile in `root`, ready for its script. */
export function tile(root: HTMLElement, crate: string): Tile {
  const part = (name: string) => {
    const el = root.querySelector<HTMLElement>(`[data-${name}]`);
    if (!el) throw Error(`The tile ${root.id} has no [data-${name}]`);
    return el;
  };
  const stage = part("stage");
  const controls = part("controls");
  const strip = part("read");
  const chip = part("chip");
  return {
    root,
    stage,
    controls,
    live() {
      root.dataset.live = "";
    },
    describe(label) {
      stage.setAttribute("aria-label", label);
    },
    readout(cells) {
      strip.innerHTML = cells
        .map(([label, value, title]) => `<div${title ? ` title="${esc(title)}"` : ""}><dt>${esc(label)}</dt><dd>${value}</dd></div>`)
        .join("");
    },
    agree(d, what) {
      const all = d.min >= 16;
      chip.className = "lv-chip ok";
      chip.innerHTML = `<i aria-hidden="true"></i>${all ? "Matches SciPy 1.17.1 bit for bit" : `Matches SciPy 1.17.1 to ${Math.floor(d.min)} digits`}`;
      chip.title = all
        ? `All ${group(d.n)} ${what} carry SciPy 1.17.1’s exact bits, computed by ${crate} in this tab.`
        : `All ${group(d.n)} ${what} agree with SciPy 1.17.1’s to at least ${Math.floor(d.min)} significant digits; the median is ${d.median >= 16 ? "every digit" : `${d.median.toFixed(1)} digits`}, and ${group(d.same)} carry identical bits. Computed by ${crate} in this tab.`;
    },
    fail(error) {
      root.dataset.failed = "";
      for (const c of controls.querySelectorAll<HTMLInputElement | HTMLButtonElement>("input, button")) c.disabled = true;
      chip.className = "lv-chip";
      chip.innerHTML = `<i aria-hidden="true"></i>Recorded by SciPy 1.17.1`;
      strip.innerHTML = `<div class="lv-why"><dt>${esc(crate)}</dt><dd>${esc(error ?? "The engine did not answer.")}</dd></div>`;
    },
    near(margin = "250px") {
      return new Promise<void>((resolve) => {
        const seen = new IntersectionObserver(
          (entries) => {
            if (!entries.some((e) => e.isIntersecting)) return;
            seen.disconnect();
            resolve();
          },
          { rootMargin: `${margin} 0px` },
        );
        seen.observe(root);
      });
    },
  };
}

/* ---------- Agreement with SciPy ---------- */
export interface Digits {
  /** The fewest significant digits any value shares with SciPy's, 16 for identical bits. */
  min: number;
  median: number;
  /** How many values carry SciPy's exact bits. */
  same: number;
  n: number;
}
/**
 * How the engine's values agree with SciPy's recorded ones, value by value, by the hero's measure
 * (lib.ts `agreement`): relative difference, floored at a thousandth of the largest value, so that
 * a value near zero is not held to digits it cannot carry.
 */
export function digits(live: ArrayLike<number>, scipy: ArrayLike<number>): Digits {
  if (live.length !== scipy.length) return { min: 0, median: 0, same: 0, n: scipy.length };
  let max = 0;
  for (let i = 0; i < scipy.length; i++) if (Number.isFinite(scipy[i]!)) max = Math.max(max, Math.abs(scipy[i]!));
  const floor = 1e-3 * max;
  const d: number[] = [];
  let same = 0;
  for (let i = 0; i < scipy.length; i++) {
    d.push(agreement(live[i]!, scipy[i]!, floor));
    if (Object.is(live[i], scipy[i])) same++;
  }
  d.sort((a, b) => a - b);
  return { min: d[0] ?? 0, median: d[d.length >> 1] ?? 0, same, n: d.length };
}

/* ---------- Calls ---------- */
/**
 * Latest wins: wraps each engine call so that only the newest one's answer comes back; an older
 * one settles as undefined, and the tile skips it.
 *
 *   const fresh = latest();
 *   const reply = await fresh(call("live.fit", {...}));
 *   if (!reply) return;
 */
export function latest() {
  let n = 0;
  return <T>(p: Promise<T>): Promise<T | undefined> => {
    const mine = ++n;
    return p.then((v) => (mine === n ? v : undefined));
  };
}

/**
 * For a drag that asks the engine for a new answer on every move: one call in flight at a time.
 * A request made meanwhile replaces any other waiting, and runs on the frame after the call in
 * flight ends, so the engine works on the newest input and the page draws at most once a frame.
 */
export function oneAtATime<A>(run: (arg: A) => Promise<void>) {
  let busy = false;
  let frame = 0;
  let waiting: { arg: A } | null = null;
  const pump = () => {
    frame = 0;
    if (busy || !waiting) return;
    const { arg } = waiting;
    waiting = null;
    busy = true;
    void run(arg).finally(() => {
      busy = false;
      if (waiting) frame = requestAnimationFrame(pump);
    });
  };
  return (arg: A) => {
    waiting = { arg };
    if (!busy && !frame) frame = requestAnimationFrame(pump);
  };
}

/**
 * Draws at most once a frame, and only while the tile is on screen and the page is visible (lib.ts
 * `loop`): `redraw()` asks for a frame. A draw that has more to do (work spread over frames) asks
 * again by returning true.
 */
export function frames(root: Element, draw: () => boolean | void) {
  const ticker: Loop = loop(
    root,
    () => {
      if (draw()) ticker.poke();
    },
    false,
  );
  return () => ticker.poke();
}

/* ---------- Controls, in the markup of parts.ts range(), toggle() and seg() ---------- */
const add = (t: Tile, html: string) => {
  t.controls.insertAdjacentHTML("beforeend", html);
  return t.controls.lastElementChild as HTMLElement;
};

/** A slider in the controls row, bound (lib.ts `range`): `shown` writes its value, `onInput` gets each move. */
export function addRange(
  t: Tile,
  o: { name: string; label: string; min: number; max: number; step: number; value: number; shown: (v: number) => string; onInput: (v: number) => void },
): Slider {
  add(
    t,
    `<label class="range" data-range="${esc(o.name)}"><span><b>${esc(o.label)}</b><output aria-live="off">${esc(o.shown(o.value))}</output></span><input type="range" aria-label="${esc(o.label)}" min="${o.min}" max="${o.max}" step="${o.step}" value="${o.value}" style="--p:${((o.value - o.min) / (o.max - o.min)) * 100}%"></label>`,
  );
  return bindRange(t.controls, o.name, o.shown, o.onInput);
}

/** A switch in the controls row (lib.ts `toggle`). */
export function addToggle(t: Tile, name: string, label: string, on: boolean, onChange: (on: boolean) => void) {
  add(t, `<button type="button" class="toggle" data-toggle="${esc(name)}" aria-pressed="${on}"><i></i>${esc(label)}</button>`);
  return bindToggle(t.controls, name, onChange);
}

/** A row of choices in the controls row (lib.ts `seg`). */
export function addSeg(t: Tile, name: string, label: string, options: [value: string, text: string][], on: string, onPick: (v: string) => void) {
  add(
    t,
    `<div class="seg" role="group" aria-label="${esc(label)}" data-seg="${esc(name)}">${options
      .map(([v, text]) => `<button type="button" data-v="${esc(v)}" aria-pressed="${v === on}">${esc(text)}</button>`)
      .join("")}</div>`,
  );
  return bindSeg(t.controls, name, onPick);
}

/* ---------- Bytes ---------- */
/** Base64 to bytes, for 8-bit data a recording carries (an image's pixels). */
export function bytes(b64: string): Uint8Array<ArrayBuffer> {
  // The browser's own decoder where it has one: several times quicker than a loop over atob.
  const native = (Uint8Array as unknown as { fromBase64?: (s: string) => Uint8Array<ArrayBuffer> }).fromBase64;
  if (native) return native(b64);
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
/** Base64 of little-endian f32 (the engine's `live::b64_f32`) to a Float32Array, for arrays that only feed a drawing. */
export const floats32 = (b64: string) => new Float32Array(bytes(b64).buffer);
