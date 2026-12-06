/**
 * What the tiles of the overview's live gallery share (overview-live-<tile>.ts). The build draws
 * every tile's frame (chapters/overview.ts `inside`): a head, a stage of fixed shape holding the
 * tile's still, a row for its controls, a readout strip, a chip for its agreement with SciPy, and
 * the census line. A tile's script fills the frame through `tile()`:
 *
 *   const t = tile(root, "fsci-linalg");             the frame's parts and the still-to-live swap
 *   addRange(t, {...}); addToggle(t, ...);           1-2 controls, in the page's markup and style
 *                                                    (also addSeg, addButton)
 *   await t.near();                                  wait until the tile is about to be seen
 *   const reply = await call("live.<tile>", {...});  fsci-live.wasm, the gallery's own engine
 *   ...draw into t.stage..., then t.live();          the live drawing replaces the still
 *   t.readout([...]); t.agree(digits(live, scipy));  the readout and the chip
 *
 * Every part of the frame has its size before any script runs, so nothing on the page moves when
 * a tile mounts: the stage keeps its aspect ratio, and the controls row and the readout strip keep
 * a fixed height (src/styles/00c-live.css). Each of the three is also a layout boundary of its
 * own, so a new value in the readout, a slider's output or the drawing lays out that box alone.
 */
import { recorded } from "../client/data";
import { agreement, loop, range as bindRange, reduced, seg as bindSeg, toggle as bindToggle, type Loop, type Slider } from "./lib";

export { recorded, reduced, loop, type Loop, type Slider };

/** The stage's coordinates: every tile draws in a box 400 wide and 300 tall, as its still does. */
export const STAGE = { w: 400, h: 300 };

/** A count with grouping commas, without the cost of toLocaleString's first call on a slow phone. */
export const group = (n: number) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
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
   * The strip shows its labels in capitals. With `keepCase`, they show as written, for labels
   * with a Greek letter that capitals would change (τ into Τ); write the rest of them in capitals.
   * A call that would write what the strip already shows does nothing, so a tile may call it on
   * every frame.
   */
  readout(cells: [label: string, value: string, title?: string][], options?: { keepCase?: boolean }): void;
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
  /** What the strip shows, as `readout` last wrote it. */
  let shown = "";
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
    readout(cells, options) {
      const dt = options?.keepCase ? '<dt class="lv-case">' : "<dt>";
      const html = cells.map(([label, value, title]) => `<div${title ? ` title="${esc(title)}"` : ""}>${dt}${esc(label)}</dt><dd>${value}</dd></div>`).join("");
      if (html === shown) return;
      strip.innerHTML = shown = html;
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
      strip.innerHTML = shown = `<div class="lv-why"><dt>${esc(crate)}</dt><dd>${esc(error ?? "The engine did not answer.")}</dd></div>`;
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
  const t = tally();
  t.add(live, scipy);
  return t.digits();
}

/** `digits`' floor for an array: a thousandth of the largest finite |value| of SciPy's. */
export function floorOf(scipy: ArrayLike<number>) {
  let max = 0;
  for (let i = 0; i < scipy.length; i++) if (Number.isFinite(scipy[i]!)) max = Math.max(max, Math.abs(scipy[i]!));
  return 1e-3 * max;
}

/**
 * Agreement pooled over several comparisons into one chip, by `digits`' measure: `add` one array,
 * or a block of one, at a time, so that the work can be spread over frames; `digits()` then gives
 * what `digits` would give for all of them at once. Each `add` floors its values at a thousandth of
 * the largest of SciPy's it is given, unless `floor` says otherwise: a block of a larger array
 * passes the whole array's, `floorOf(scipy)`.
 *
 * The median comes from a selection over the scores rather than a sort: the same value a sort
 * would put in the middle, in a tile's first frame on a phone (CPU 4×) about 10 ms for the chirp
 * tile's 5,835 values where the sort took about 13.
 */
export function tally() {
  let scores = new Float64Array(0);
  let n = 0;
  let min = 16;
  let same = 0;
  /** Values offered, mismatched arrays included: a comparison of arrays of different lengths shares no digits. */
  let offered = 0;
  let bad = false;
  return {
    add(live: ArrayLike<number>, scipy: ArrayLike<number>, floor = floorOf(scipy)) {
      offered += scipy.length;
      if (live.length !== scipy.length) bad = true;
      if (bad) return;
      if (n + scipy.length > scores.length) {
        const more = new Float64Array(Math.max(2 * scores.length, n + scipy.length));
        more.set(scores.subarray(0, n));
        scores = more;
      }
      for (let i = 0; i < scipy.length; i++) {
        let d = agreement(live[i]!, scipy[i]!, floor);
        // NaN only for −0 against 0 where the floor is 0: equal values, apart from the sign of zero.
        if (d !== d) d = 16;
        scores[n++] = d;
        if (d < min) min = d;
        if (Object.is(live[i], scipy[i])) same++;
      }
    },
    digits(): Digits {
      if (bad || !n) return { min: 0, median: 0, same: 0, n: offered };
      // The (n >> 1)-th smallest score, counting from 0, where a sort would place the median.
      return { min, median: kth(scores.subarray(0, n), n >> 1), same, n };
    },
  };
}

/**
 * The k-th smallest of `a`, counting from 0, by Hoare's selection with a median-of-three pivot;
 * `a` is reordered. Runs of equal values, such as the many scores of 16, split evenly.
 */
function kth(a: Float64Array, k: number) {
  let lo = 0;
  let hi = a.length - 1;
  while (lo < hi) {
    const x = a[lo]!;
    const y = a[(lo + hi) >> 1]!;
    const z = a[hi]!;
    const pivot = x < y ? (y < z ? y : x < z ? z : x) : x < z ? x : y < z ? z : y;
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (a[i]! < pivot) i++;
      while (a[j]! > pivot) j--;
      if (i <= j) {
        const v = a[i]!;
        a[i++] = a[j]!;
        a[j--] = v;
      }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else return a[k]!;
  }
  return a[k]!;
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

/** Glyphs a button can carry before its label, as SVG paths in a 16 by 16 box: `again`, a turning arrow. */
const GLYPHS = { again: "M13.2 8.6A5.3 5.3 0 1 1 11.6 4.3M12 1.8v2.9H9.1" };

/**
 * A button in the controls row, in the toggle's pill (00c-live.css `.lv-btn`), such as "New
 * sample" with the `again` glyph, which turns as it is pressed.
 */
export function addButton(t: Tile, label: string, onClick: () => void, glyph?: keyof typeof GLYPHS) {
  const button = add(
    t,
    `<button type="button" class="toggle lv-btn">${glyph ? `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="${GLYPHS[glyph]}"/></svg>` : ""}${esc(label)}</button>`,
  ) as HTMLButtonElement;
  button.addEventListener("click", onClick);
  return button;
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
