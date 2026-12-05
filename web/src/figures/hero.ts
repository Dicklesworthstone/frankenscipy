/**
 * The hero: four families of curves computed by FrankenSciPy in this tab and compared, value by
 * value, with what SciPy 1.17.1 returned for the same inputs when the page was built.
 */
import { call, decodeAll } from "../client/engine";
import { recorded } from "../client/data";
import { $, $$, doubles, embedded, exact, fmt, loop, reduced, sci, seg, sig, ulps, viridis } from "./lib";
import { baseline, nearest, ridge, ridgeAt, ridgeTone, scaleFor, VIEW, xAt } from "./_ridges";

interface Fam {
  id: string;
  label: string;
  crate: string;
  py: string;
  rs: string;
  about: string;
}
interface Rec {
  params: number[];
  xs: number[];
  values: string;
}
interface Drawn {
  fam: Fam;
  params: number[];
  xs: number[];
  scipy: Float64Array;
  live: Float64Array | null;
  scale: number;
  /** A thousandth of the family's largest value: the denominator's floor near the function's zeros. */
  floor: number;
}

const CALL: Record<string, (p: number, x: number) => string> = {
  jv: (p, x) => `jv(${p}, ${sig(x, 5)})`,
  legendre: (p, x) => `eval_legendre(${p}, ${sig(x, 4)})`,
  gamma: (p, x) => `gamma.pdf(${sig(x, 4)}, ${p})`,
  butter: (p, x) => `|H(${sig(x, 4)}j)|, order ${p}`,
};

export default async function mount(root: HTMLElement) {
  const fams = embedded<Fam[]>(root, "hero");
  const svg = $<SVGSVGElement>(root, ".ridges > svg");
  const tip = $(root, "[data-tip]");
  const pin = $(root, "[data-pin]");
  const liveLabel = $(root, "[data-source]");
  const cap = $(root, "[data-cap]");
  const out = {
    digits: $(root, '[data-n="digits"]'),
    floor: $(root, '[data-n="floor"]'),
    gap: $(root, '[data-n="gap"]'),
    total: $(root, '[data-n="total"]'),
    engine: $(root, "[data-engine]"),
    py: $(root, "[data-py]"),
    rs: $(root, "[data-rs]"),
    cells: $$(root, ".digitbar i"),
  };
  let drawn: Drawn | null = null;
  let token = 0;
  /** Whether the exact values of the selected family are on screen (rather than a flow frame). */
  let still = true;
  // The build drew SciPy's Bessel ridges into the page; they draw themselves in now, before any data loads.
  const stage = svg.parentElement!;
  requestAnimationFrame(() => requestAnimationFrame(() => stage.classList.add("drawn")));

  /** Points the ridges at new row-major values, moving the existing paths when the count is unchanged. */
  function paint(values: ArrayLike<number>, n: number, cols: number, scale: number) {
    const groups = $$<SVGGElement>(svg, "g.rg");
    still = true;
    if (groups.length === n) {
      groups.forEach((g, i) => {
        const { line, fill } = ridge(values, i, n, cols, scale);
        const [rf, rl] = $$<SVGPathElement>(g, "path");
        rf!.setAttribute("d", fill);
        rl!.setAttribute("d", line);
        // Undo whatever the flow set: every ridge whole, in its slot's colour.
        g.style.opacity = "";
        g.style.setProperty("--c", viridis(ridgeTone(i, n)));
      });
      return;
    }
    let html = "";
    for (let i = 0; i < n; i++) {
      const { line, fill } = ridge(values, i, n, cols, scale);
      html += `<g class="rg" data-i="${i}" style="--c:${viridis(ridgeTone(i, n))};--d:${(i * 0.045).toFixed(3)}s"><path class="rf" d="${fill}"/><path class="rl" pathLength="1" d="${line}"/></g>`;
    }
    svg.innerHTML = html;
  }

  /**
   * How many significant digits FrankenSciPy's value shares with SciPy's: 16 when the bits are
   * equal, else −log10 of the relative difference. Near a zero of the function a relative
   * difference means nothing, so it is taken against a thousandth of the family's largest value.
   */
  function agreement(f: number, s: number, floor: number) {
    if (Object.is(f, s)) return 16;
    if (!Number.isFinite(f) || !Number.isFinite(s)) return 0;
    return Math.min(16, Math.max(0, -Math.log10(Math.abs(f - s) / Math.max(Math.abs(s), floor))));
  }

  function tally(d: Drawn) {
    const total = d.scipy.length;
    out.total.textContent = fmt(total);
    if (!d.live) {
      for (const k of [out.digits, out.floor, out.gap]) k.textContent = "–";
      for (const c of out.cells) c.style.setProperty("--fill", "0");
      return;
    }
    const digits: number[] = [];
    let gap = 0;
    for (let i = 0; i < total; i++) {
      digits.push(agreement(d.live[i]!, d.scipy[i]!, d.floor));
      const g = Math.abs(d.live[i]! - d.scipy[i]!);
      if (g > gap) gap = g;
    }
    digits.sort((a, b) => a - b);
    const median = digits[digits.length >> 1]!;
    out.digits.textContent = median >= 16 ? "16" : median.toFixed(1);
    out.floor.textContent = String(Math.floor(digits[0]!));
    out.gap.textContent = gap === 0 ? "0" : sci(gap);
    // One cell per digit, filled up to the median.
    out.cells.forEach((c, k) => c.style.setProperty("--fill", String(Math.max(0, Math.min(1, median - k)))));
  }

  async function show(id: string) {
    const fam = fams.find((f) => f.id === id)!;
    const mine = ++token;
    out.py.textContent = fam.py;
    out.rs.textContent = fam.rs;
    cap.textContent = `${fam.about}: 20 ridges of 300 points.`;
    root.dataset.family = id;
    delete root.dataset.live;
    const rec = await recorded<Rec>(`hero-${id}`);
    if (mine !== token) return;
    const scipy = doubles(rec.values);
    const n = rec.params.length;
    const cols = rec.xs.length;
    const scale = scaleFor(scipy);
    let max = 0;
    for (const v of scipy) if (Number.isFinite(v)) max = Math.max(max, Math.abs(v));
    drawn = { fam, params: rec.params, xs: rec.xs, scipy, live: null, scale, floor: 1e-3 * max };
    paint(scipy, n, cols, scale);
    pin.hidden = true;
    liveLabel.textContent = "SciPy 1.17.1, as recorded";
    tally(drawn);
    out.engine.textContent = `Drawn from SciPy’s recorded values. Running ${fam.crate}…`;
    const reply = await call("hero.ridges", { family: id, params: rec.params, xs: rec.xs });
    if (mine !== token) return;
    if (!reply.ok) {
      out.engine.textContent = `${fam.crate} did not answer: ${reply.error}`;
      return;
    }
    const live = new Float64Array(decodeAll((reply.rows as unknown[][]).flat()));
    drawn.live = live;
    paint(live, n, cols, scale);
    liveLabel.textContent = `Live: ${fam.crate}, in this tab`;
    pinNext();
    tally(drawn);
    out.engine.innerHTML = `Drawn by <b>${fam.crate}</b> in this tab: ${fmt(live.length)} values in ${reply.ms.toFixed(1)} ms.`;
    root.dataset.live = "";
    if (id === "jv") void startFlow(rec.xs);
  }

  /* ---------- The flow ---------- */
  // Bessel's ridges drift forward through fractional orders: the ridge in slot k + φ shows J of
  // order k + φ, so one slot later every ridge has become the next and the loop closes. The engine
  // computes FRAMES values of φ; the page interpolates between them. At φ = 0 the frame is exactly
  // the integer family compared against SciPy, and that is where the flow comes to rest.
  const FRAMES = 16;
  const SLOT_SECONDS = 2.6;
  let flow: number[][][] | null = null;
  let phase = 0;
  let userPaused = false;
  let hoverHold = false;
  const pause = $<HTMLButtonElement>(root, "[data-flow]");
  const flowing = () => !!flow && drawn?.fam.id === "jv";

  function drawFlow(phi: number) {
    const groups = $$<SVGGElement>(svg, "g.rg");
    if (!flow || !drawn || groups.length !== flow[0]!.length) return;
    const K = groups.length;
    const pos = phi * FRAMES;
    const f0 = Math.floor(pos) % FRAMES;
    const t = pos - Math.floor(pos);
    for (let k = 0; k < K; k++) {
      const a = flow[f0]![k]!;
      // Past the last computed frame, ridge k has become ridge k + 1 of the first.
      const b = f0 + 1 < FRAMES ? flow[f0 + 1]![k]! : k + 1 < K ? flow[0]![k + 1]! : a;
      const row = a.map((v, j) => v + (b[j]! - v) * t);
      const s = k + phi;
      const { line, fill } = ridgeAt(row, s, K, drawn.scale);
      const g = groups[k]!;
      const [rf, rl] = $$<SVGPathElement>(g, "path");
      rf!.setAttribute("d", fill);
      rl!.setAttribute("d", line);
      // The back ridge fades in as it arrives and the front one fades out as it leaves.
      g.style.opacity = String(k === 0 ? phi : k === K - 1 ? 1 - phi : 1);
      g.style.setProperty("--c", viridis(ridgeTone(Math.min(s, K - 1), K)));
    }
    still = false;
  }

  /** Back to the exact values of the selected family, as compared against SciPy. */
  function rest() {
    if (!drawn) return;
    paint(drawn.live ?? drawn.scipy, drawn.params.length, drawn.xs.length, drawn.scale);
  }

  /* ---------- The pinned value ---------- */
  // Whenever the ridges rest on whole orders, one value is pinned: SciPy's answer and
  // FrankenSciPy's for the same input, to seventeen digits, with the digits they share lit.
  const PINNED = [12, 5, 16, 9, 2];
  let pinTurn = 0;
  const digits17 = (v: number) => (Number.isFinite(v) ? v.toPrecision(17) : String(v));
  let pinned = -1;
  function pinNext() {
    if (!drawn?.live) return;
    placePin(Math.min(drawn.params.length - 1, PINNED[pinTurn++ % PINNED.length]!));
  }
  function placePin(i: number) {
    if (!drawn?.live) return;
    pinned = i;
    const n = drawn.params.length;
    const cols = drawn.xs.length;
    // The ridge's tallest point, where the pin is easy to see.
    let j = 0;
    for (let k = 1; k < cols; k++) if (Math.abs(drawn.scipy[i * cols + k]!) > Math.abs(drawn.scipy[i * cols + j]!)) j = k;
    const s = drawn.scipy[i * cols + j]!;
    const f = drawn.live[i * cols + j]!;
    const [a, b] = [digits17(s), digits17(f)];
    let k = 0;
    while (k < a.length && a[k] === b[k]) k++;
    const shared = a.slice(0, k).replace(/^-/, "").replace(/^0\.0*/, "").replace(/e.*$/, "").replace(".", "").length;
    const u = ulps(f, s);
    const lit = (t: string) => `<b>${t.slice(0, k)}</b><i>${t.slice(k)}</i>`;
    const vx = xAt(i, n, j, cols);
    const vy = baseline(i, n) - (Number.isFinite(s) ? s : 0) * drawn.scale;
    const box = svg.getBoundingClientRect();
    const at = stage.getBoundingClientRect();
    const left = box.left - at.left + (vx / VIEW.w) * box.width;
    const top = box.top - at.top + (vy / VIEW.h) * box.height;
    pin.innerHTML = `<span class="pin-dot"></span><svg class="pin-lead" viewBox="0 0 28 28"><path d="M0 28 28 0"/></svg><div class="pin-card"><p class="pin-call">${CALL[drawn.fam.id]!(drawn.params[i]!, drawn.xs[j]!)}</p><p><span>SciPy</span>${lit(a)}</p><p><span>fsci</span>${lit(b)}</p><p class="pin-u">${u === 0 ? "identical bits" : `the first ${shared} digits match`}</p></div>`;
    pin.style.left = `${left.toFixed(1)}px`;
    pin.style.top = `${top.toFixed(1)}px`;
    pin.style.setProperty("--c", viridis(ridgeTone(i, n)));
    pin.hidden = false;
    // The card opens up and toward the side with room, and never past the picture's edges.
    const card = $(pin, ".pin-card");
    const [w, h] = [card.offsetWidth, card.offsetHeight];
    const flip = left > at.width * 0.6;
    // Above the point if that stays in the picture, else below it, else (a small picture on a phone)
    // level with it, wherever it fits. Only the picture's own geometry decides, so the card lands in
    // the same place whatever the scroll position when the engine answers.
    const minTop = -16;
    const above = top - 30 - h >= minTop;
    const below = !above && top + 30 + h <= at.height + 8;
    const cy = above ? -30 - h : below ? 30 : Math.max(minTop - top, Math.min(at.height - top - h, -h / 2));
    const cx = Math.max(8 - left, Math.min(at.width - 8 - left - w, flip ? -30 - w : 30));
    card.style.left = `${cx.toFixed(1)}px`;
    card.style.top = `${cy.toFixed(1)}px`;
    pin.classList.toggle("flip", flip);
    pin.classList.toggle("below", below);
    pin.classList.toggle("level", !above && !below);
  }
  let pinWidth = 0;
  new ResizeObserver(() => {
    const w = Math.round(stage.clientWidth);
    if (w === pinWidth) return;
    pinWidth = w;
    if (!pin.hidden && pinned >= 0) placePin(pinned);
  }).observe(stage);

  // The flow's rhythm: one slot of drift, then a rest on whole orders with a value pinned.
  const HOLD_SECONDS = 3.6;
  let hold = 0;
  const ticker = loop(
    stage,
    (dt) => {
      if (!flowing()) return;
      const want = !userPaused && !hoverHold;
      if (hold > 0) {
        if (want) hold -= dt;
        return;
      }
      if (!want && phase === 0) return;
      // Asked to stop: run on quickly to the next whole order and rest there.
      phase += (dt / SLOT_SECONDS) * (want ? 1 : 6);
      if (phase >= 1) {
        phase = 0;
        rest();
        pinNext();
        hold = HOLD_SECONDS;
        return;
      }
      pin.hidden = true;
      drawFlow(phase);
    },
    false,
  );

  /* ---------- The live dot ---------- */
  // The dot beside "Live" pulses through its box-shadow, which the browser works out and repaints on
  // the main thread in every frame, on screen or not, so a page scrolled far below the hero went on
  // drawing frames for it. Once the label is above the window the pulse is paused, and when the
  // label comes back the pulse is given back its own start time, so every frame shows what it would
  // have shown had the pulse never stopped. The check runs in the scroll event, ahead of the frame it
  // decides, and reads layout that site.js's scroll handler has already brought up to date; it runs
  // on a resize too, since a new width can move the label without a scroll.
  if (!reduced) {
    const label = liveLabel.parentElement!;
    const dot = $(label, "i");
    const held = new WeakMap<Animation, CSSNumberish>();
    let above = false;
    const pulse = () => {
      for (const a of dot.getAnimations()) {
        if (above) {
          if (a.playState !== "running" || a.startTime === null) continue;
          held.set(a, a.startTime);
          a.pause();
        } else if (held.has(a)) {
          const start = held.get(a)!;
          held.delete(a);
          a.play();
          a.startTime = start;
        }
      }
    };
    const look = (again = false) => {
      const now = label.getBoundingClientRect().bottom < 0;
      if (now === above && !again) return;
      above = now;
      pulse();
    };
    addEventListener("scroll", () => look(), { passive: true });
    addEventListener("resize", () => look());
    // A pulse that starts while the label is out of sight (the engine answered after the reader
    // scrolled on, or the hero mounted as the reader came back up the page) is paused as it starts.
    dot.addEventListener("animationstart", () => look(true));
  }

  pause.addEventListener("click", () => {
    userPaused = !userPaused;
    pause.setAttribute("aria-pressed", String(userPaused));
    pause.setAttribute("aria-label", userPaused ? "Let the ridges flow" : "Pause the flowing ridges");
  });
  svg.addEventListener("pointerenter", () => (hoverHold = true));
  svg.addEventListener("pointerleave", () => {
    setTimeout(() => (hoverHold = false), 900);
  });

  async function startFlow(xs: number[]) {
    if (reduced || flow) return;
    const reply = await call("hero.flow", { ridges: 20, frames: FRAMES, xs: xs.filter((_, j) => j % 2 === 0 || j === xs.length - 1) });
    if (!reply.ok) return;
    flow = reply.frames as number[][][];
    pause.hidden = false;
    // Rest first on the exact values, with the first pin up, then begin to drift.
    hold = HOLD_SECONDS;
    ticker.running = true;
  }

  seg(root, "family", (id) => {
    phase = 0;
    pause.hidden = id !== "jv" || !flow;
    void show(id);
  });

  /* ---------- Reading a value ---------- */
  const hot = (i: number | null) => {
    svg.classList.toggle("focus", i !== null);
    for (const g of $$<SVGGElement>(svg, "g.rg")) g.classList.toggle("hot", Number(g.dataset.i) === i);
  };
  let tipHtml = "";
  svg.addEventListener("pointermove", (event) => {
    // Values are read only from the exact ridges, never from a frame of the flow.
    if (!drawn || !still) {
      tip.hidden = true;
      return;
    }
    const box = svg.getBoundingClientRect();
    const x = ((event.clientX - box.left) / box.width) * VIEW.w;
    const y = ((event.clientY - box.top) / box.height) * VIEW.h;
    const values = drawn.live ?? drawn.scipy;
    const hit = nearest(values, drawn.params.length, drawn.xs.length, drawn.scale, x, y);
    if (!hit) {
      hot(null);
      tip.hidden = true;
      return;
    }
    hot(hit.i);
    const k = hit.i * drawn.xs.length + hit.j;
    const p = drawn.params[hit.i]!;
    const xv = drawn.xs[hit.j]!;
    const s = drawn.scipy[k]!;
    const lines = [`<b>${CALL[drawn.fam.id]!(p, xv)}</b>`];
    if (drawn.live) {
      const f = drawn.live[k]!;
      lines.push(`<span>fsci</span> ${exact(f)}`, `<span>SciPy</span> ${exact(s)}`, `<em>${Object.is(f, s) ? "identical bits" : `agrees to ${agreement(f, s, drawn.floor).toFixed(1)} digits`}</em>`);
    } else {
      lines.push(`<span>SciPy</span> ${exact(s)}`);
    }
    // Rebuilt only when the value under the pointer changes; moves within one value only place it.
    const html = lines.join("<br>");
    if (html !== tipHtml) {
      tip.innerHTML = html;
      tipHtml = html;
    }
    tip.hidden = false;
    pin.hidden = true;
    const tx = event.clientX - box.left;
    const ty = event.clientY - box.top;
    tip.style.left = `${Math.min(tx + 16, box.width - tip.offsetWidth - 8)}px`;
    tip.style.top = `${Math.max(8, ty - tip.offsetHeight - 14)}px`;
  });
  svg.addEventListener("pointerleave", () => {
    hot(null);
    tip.hidden = true;
    if (still && pinned >= 0) placePin(pinned);
  });

  await show(fams[0]!.id);
}
