/**
 * Chapter 02's drawings, as SVG markup at a given width: the five steps of a differential test, the
 * ledger of exact matches, the tolerance histogram and the two CI lanes. The build draws each at a
 * desktop width so the page is complete without scripts; the figures draw them again at the width
 * they are shown, so text keeps its size on a phone.
 */

const esc = (s: string) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

/** Splits text into lines of at most `max` characters, at spaces. */
export function wrap(text: string, max: number) {
  const lines: string[] = [];
  let line = "";
  for (const word of text.split(" ")) {
    if (line && line.length + 1 + word.length > max) {
      lines.push(line);
      line = word;
    } else line = line ? `${line} ${word}` : word;
  }
  if (line) lines.push(line);
  return lines;
}

/* ---------- The five steps of a differential test ---------- */
export interface Step {
  who: string;
  what: string;
  line: string;
}
export function flow(steps: Step[], width: number, on: number) {
  const wide = width >= 720;
  const gap = wide ? 30 : 14;
  let g = "";
  let height = 0;
  const node = (i: number, x: number, y: number, w: number, h: number, lines: string[]) => {
    const s = steps[i]!;
    const cls = `df-node${i === on ? " on" : ""}${i < on ? " done" : ""}`;
    const text = wide
      ? `<text class="df-who" x="${x + 16}" y="${y + 58}">${esc(s.who)}</text><text class="df-what" x="${x + 16}" y="${y + 80}">${esc(s.what)}</text>${lines.map((l, k) => `<text class="df-line" x="${x + 16}" y="${y + 100 + 15 * k}">${esc(l)}</text>`).join("")}`
      : `<text class="df-who" x="${x + 54}" y="${y + 21}">${esc(s.who)}</text><text class="df-what" x="${x + 54}" y="${y + 40}">${esc(s.what)}</text>${lines.map((l, k) => `<text class="df-line" x="${x + 54}" y="${y + 57 + 15 * k}">${esc(l)}</text>`).join("")}`;
    const [cx, cy] = wide ? [x + 28, y + 28] : [x + 26, y + h / 2];
    return `<g class="${cls}" role="tab" tabindex="${i === on ? 0 : -1}" aria-selected="${i === on}" aria-controls="df-panel" data-step="${i}"><rect class="df-box" x="${x + 0.5}" y="${y + 0.5}" width="${w - 1}" height="${h - 1}" rx="14"/><circle class="df-dot" cx="${cx}" cy="${cy}" r="13"/><text class="df-num" x="${cx}" y="${cy + 4.5}" text-anchor="middle">${i + 1}</text>${text}</g>`;
  };
  if (wide) {
    const w = (width - gap * (steps.length - 1)) / steps.length;
    const all = steps.map((s) => wrap(s.line, Math.floor((w - 30) / 6.3)));
    const h = 104 + 15 * Math.max(...all.map((l) => l.length));
    steps.forEach((_, i) => {
      const x = i * (w + gap);
      g += node(i, x, 0, w, h, all[i]!);
      if (i) g += `<path class="df-arrow" d="M${x - gap + 6} ${h / 2}H${x - 6}m-6 -5l6 5l-6 5"/>`;
    });
    height = h;
  } else {
    let y = 0;
    steps.forEach((s, i) => {
      const lines = wrap(s.line, Math.floor((width - 70) / 6.3));
      const h = 48 + 15 * lines.length;
      if (i) g += `<path class="df-arrow" d="M28 ${y - gap + 3}V${y - 3}m-5 -6l5 6l5 -6"/>`;
      g += node(i, 0, y, width, h, lines);
      y += h + gap;
    });
    height = y - gap;
  }
  return { svg: g, height };
}

/* ---------- The run's chart: a track per case ---------- */
/**
 * The chart's frame at the width it is shown, read from its box: on a phone each case's name sits
 * above its track. The build reads the height from here too, to keep the chart's room before it runs.
 */
export function diffFrame(clientWidth: number, cases: number) {
  const W = Math.max(280, Math.round(clientWidth));
  const narrow = W < 460;
  const top = narrow ? 34 : 28;
  const rowH = narrow ? 40 : 26;
  return { W, narrow, L: narrow ? 8 : 122, R: narrow ? 8 : 16, top, rowH, H: top + cases * rowH + 30 };
}

/** The run's verdict as the figure writes it: every case passing, with the largest difference, or how many failed. */
export const diffVerdict = (ok: boolean, passed: number, total: number, largest: string) =>
  ok
    ? `<b class="ok-text">${passed} of ${total} pass.</b> Largest difference ${largest} of the scale.`
    : `<b class="no-text">${total - passed} case(s) failed.</b> The test would report this.`;
/**
 * The largest difference in the form sci() writes the ones a run finds, digit for digit, for the
 * room the verdict keeps until the run knows its own; it is never shown.
 */
export const SOME_DIFFERENCE = "0.0 × 10⁻⁰⁰";

/* ---------- The battery: a strip per function ---------- */
/** The battery's frame at the width it is shown: on a phone each name and verdict sit on a line above a full-width strip. */
export function gauntletFrame(clientWidth: number, rows: number) {
  const W = Math.max(280, Math.round(clientWidth));
  const narrow = W < 640;
  const rowH = narrow ? 36 : 30;
  const stripH = narrow ? 14 : 20;
  return { W, narrow, L: narrow ? 0 : 168, R: narrow ? 0 : 128, rowH, stripH, H: rows * rowH - (rowH - stripH) + (narrow ? 16 : 0) };
}

/* ---------- The ledger of exact matches ---------- */
export interface Claim {
  title: string;
  /** Cases, in order: asserted by the test, measured and logged, or not matched. */
  cells: { a?: number; m?: number; x?: number };
  /** How many of the cases a second, measured property also holds for: drawn as a line under them. */
  marks?: number;
  /** On the bar. */
  label: string;
  /** Beside the title: what the bar does not say, if anything. */
  side?: string;
}
export function ledger(claims: Claim[], width: number) {
  const wide = width >= 560;
  let g = "";
  let y = 0;
  for (const c of claims) {
    const n = (c.cells.a ?? 0) + (c.cells.m ?? 0) + (c.cells.x ?? 0);
    g += `<text class="ex-t" x="0" y="${y + 13}">${esc(c.title)}</text>`;
    if (wide && c.side) g += `<text class="ex-s" x="${width}" y="${y + 13}" text-anchor="end">${esc(c.side)}</text>`;
    const top = y + 21;
    const bar = 20;
    const cw = width / n;
    const gap = cw >= 4 ? 1 : 0;
    let k = 0;
    for (const kind of ["a", "m", "x"] as const) {
      const count = c.cells[kind] ?? 0;
      if (!count) continue;
      if (gap) {
        for (let i = 0; i < count; i++, k++)
          g += `<rect class="ex-${kind}" x="${(k * cw).toFixed(2)}" y="${top}" width="${(cw - gap).toFixed(2)}" height="${bar}" rx="${cw > 10 ? 2 : 0.5}"/>`;
      } else {
        g += `<rect class="ex-${kind}" x="${(k * cw).toFixed(2)}" y="${top}" width="${(count * cw).toFixed(2)}" height="${bar}" rx="2"/>`;
        k += count;
      }
    }
    // The label sits on a solid tag in the first cells' colour, so cell gaps do not cut through it.
    const first = c.cells.a ? "a" : c.cells.m ? "m" : "x";
    g += `<rect class="ex-${first}" x="0" y="${top}" width="${Math.min(width, c.label.length * 5.9 + 16)}" height="${bar}" rx="2"/><text class="ex-l" x="8" y="${top + 14}">${esc(c.label)}</text>`;
    y = top + bar;
    if (c.marks) {
      g += `<rect class="ex-mark" x="0" y="${y + 3}" width="${(c.marks * cw - gap).toFixed(2)}" height="3" rx="1.5"/>`;
      y += 6;
    }
    if (!wide && c.side) {
      g += `<text class="ex-s" x="0" y="${y + 15}">${esc(c.side)}</text>`;
      y += 18;
    }
    y += 16;
  }
  return { svg: g, height: y - 14 };
}

/* ---------- The tolerance contracts by decade ---------- */
const sup = (e: number) => String(e).replace("-", "⁻").replace(/\d/g, (k) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(k)]!);
export function histogram(counts: [decade: number, count: number][], colours: string[], width: number, mark: number | null, markLabel: string) {
  const H = width < 500 ? 230 : 290;
  const top = 34;
  const axis = 26;
  const n = counts.length;
  const gap = width < 500 ? 2 : 5;
  const bw = (width - gap * (n - 1)) / n;
  const max = Math.max(...counts.map(([, c]) => c));
  let g = `<line class="hg-base" x1="0" x2="${width}" y1="${H - axis + 0.5}" y2="${H - axis + 0.5}"/>`;
  counts.forEach(([d, c], i) => {
    const x = i * (bw + gap);
    const h = c ? Math.max(2, ((H - axis - top) * c) / max) : 0;
    const y = H - axis - h;
    const hot = mark === d;
    g += `<rect class="hg-bar${hot ? " hot" : ""}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${colours[i]}"><title>${c} contracts from 10${sup(d)} up to 10${sup(d + 1)}</title></rect>`;
    if (c && (bw >= 18 || c === max)) g += `<text class="hg-n" x="${(x + bw / 2).toFixed(1)}" y="${(y - 5).toFixed(1)}" text-anchor="middle">${c}</text>`;
    // The first tick sits at the left edge, so it starts there instead of centring on its bar.
    if ((d - counts[0]![0]) % 3 === 0)
      g += i === 0 ? `<text class="hg-x" x="0" y="${H - 8}">10${sup(d)}</text>` : `<text class="hg-x" x="${(x + bw / 2).toFixed(1)}" y="${H - 8}" text-anchor="middle">10${sup(d)}</text>`;
    if (hot) {
      const cx = x + bw / 2;
      const right = cx < width * 0.6;
      g += `<path class="hg-pin" d="M${cx.toFixed(1)} ${(y - (c && (bw >= 18 || c === max) ? 18 : 4)).toFixed(1)}V${top - 14}"/><text class="hg-pin-t" x="${(cx + (right ? 6 : -6)).toFixed(1)}" y="${top - 18}" text-anchor="${right ? "start" : "end"}">${esc(markLabel)}</text>`;
    }
  });
  return { svg: g, height: H };
}

/* ---------- The control job: one oracle test, two CI lanes ---------- */
export interface Lane {
  name: string;
  sub: string;
  steps: [text: string, state: "" | "pass" | "fail"][];
}
export function lanes(all: Lane[], width: number) {
  const wide = width >= 760;
  const headW = wide ? 230 : 0;
  const box = 32;
  const arrow = 26;
  const cw = 6.6;
  let g = "";
  let y = 0;
  for (const lane of all) {
    if (wide) {
      g += `<text class="ctl-n" x="0" y="${y + 14}">${esc(lane.name)}</text><text class="ctl-sub" x="0" y="${y + 31}">${esc(lane.sub)}</text>`;
    } else {
      g += `<text class="ctl-n" x="0" y="${y + 14}">${esc(lane.name)}</text><text class="ctl-sub" x="0" y="${y + 31}">${esc(lane.sub)}</text>`;
      y += 44;
    }
    let x = headW;
    let row = y;
    lane.steps.forEach(([text, state], i) => {
      const w = text.length * cw + 26;
      if (x + w > width && x > headW) {
        x = headW;
        row += box + 14;
        g += `<path class="ctl-arrow" d="M${headW + 14} ${row - 13}v9m-5 -5l5 5l5 -5"/>`;
      } else if (i) {
        g += `<path class="ctl-arrow" d="M${x - arrow + 5} ${row + box / 2}H${x - 5}m-5 -5l5 5l-5 5"/>`;
      }
      g += `<g class="ctl-step ${state}"><rect x="${x + 0.5}" y="${row + 0.5}" width="${w - 1}" height="${box - 1}" rx="9"/><text x="${x + 13}" y="${row + 20.5}">${esc(text)}</text></g>`;
      x += w + arrow;
    });
    y = row + box + (wide ? 22 : 26);
  }
  return { svg: g, height: y - (wide ? 22 : 26) };
}
