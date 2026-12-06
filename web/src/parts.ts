import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { later } from "./figures/lib";
import { escape } from "./layout";

/**
 * A chapter's picture beside its opener: the art of its share card without the card's words, drawn
 * by `bun run stills` into media/art/<id>.jpg. Without it the opener shows the chapter's number.
 */
const artDir = resolve(import.meta.dir, "../media/art");
export const ART = { w: 1140, h: 840 };
function openerArt(id: string) {
  const file = join(artDir, `${id}.jpg`);
  if (!existsSync(file)) return "";
  const v = Bun.hash(readFileSync(file)).toString(16).padStart(16, "0").slice(0, 10);
  return `<figure class="opener-art" aria-hidden="true"><img src="/media/art/${id}.jpg?v=${v}" alt="" width="${ART.w}" height="${ART.h}" loading="lazy" decoding="async"></figure>`;
}

/** The small tag on a figure: `live` runs FrankenSciPy in the page; `example` is a worked example; `repo` is read from the repository. */
export type Kind = "live" | "example" | "repo";
const KIND: Record<Kind, string> = { live: "Runs in your browser", example: "Worked example", repo: "From the repository" };

/**
 * Where the numbers in a figure come from. Every live figure names the crates that computed what
 * it shows, so that nothing on the page is a mock-up of the library.
 */
export type Source =
  | "linalg"
  | "runtime"
  | "special"
  | "stats"
  | "signal"
  | "integrate"
  | "opt"
  | "fft"
  | "sparse"
  | "interpolate"
  | "scipy"
  | "native"
  | "repo"
  | "census";
const SOURCE: Record<Source, [string, string]> = {
  linalg: ["fsci-linalg", "FrankenSciPy's linear algebra crate, compiled to WebAssembly and run in this tab"],
  runtime: ["fsci-runtime", "the CASP engine and audit ledger, compiled to WebAssembly and run in this tab"],
  special: ["fsci-special", "FrankenSciPy's special functions, compiled to WebAssembly and run in this tab"],
  stats: ["fsci-stats", "FrankenSciPy's statistics crate, compiled to WebAssembly and run in this tab"],
  signal: ["fsci-signal", "FrankenSciPy's signal processing crate, compiled to WebAssembly and run in this tab"],
  integrate: ["fsci-integrate", "FrankenSciPy's integrators, compiled to WebAssembly and run in this tab"],
  opt: ["fsci-opt", "FrankenSciPy's optimizers, compiled to WebAssembly and run in this tab"],
  fft: ["fsci-fft", "FrankenSciPy's FFT crate, compiled to WebAssembly and run in this tab"],
  sparse: ["fsci-sparse", "FrankenSciPy's sparse matrix crate, compiled to WebAssembly and run in this tab"],
  interpolate: ["fsci-interpolate", "FrankenSciPy's interpolation crate, compiled to WebAssembly and run in this tab"],
  scipy: ["SciPy 1.17.1", "recorded when this page was built by running the pinned SciPy 1.17.1 with NumPy 2.4.3 on the same inputs"],
  native: ["native build", "recorded when this page was built by running the same engine compiled for the build machine"],
  repo: ["repository", "read from the FrankenSciPy repository when this page was built"],
  census: ["symbol census", "docs/planning/symbol_census.json, the census CI regenerates against SciPy 1.17.1"],
};

export const icon = (name: keyof typeof ICONS) =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]}</svg>`;
export const ICONS = {
  search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/>',
  down: '<path d="M12 5v14M6 13l6 6 6-6"/>',
  right: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  left: '<path d="M19 12H5M11 6l-6 6 6 6"/>',
  out: '<path d="M8 6h10v10M18 6 6 18"/>',
  pause: '<path d="M9 5v14M15 5v14"/>',
  play: '<path d="M8 5.5v13l10.5-6.5z"/>',
  redo: '<path d="M4 12a8 8 0 1 0 2.6-5.9M4 4v5h5"/>',
  menu: '<path d="M4 8h16M4 16h16"/>',
  check: '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
  cross: '<path d="M6 6l12 12M18 6 6 18"/>',
  star: '<path d="m12 3.6 2.6 5.3 5.8.8-4.2 4.1 1 5.8-5.2-2.7-5.2 2.7 1-5.8-4.2-4.1 5.8-.8z"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2.5"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>',
  crate: '<path d="M12 3 4 7v10l8 4 8-4V7z"/><path d="m4 7 8 4 8-4M12 11v10"/>',
  map: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  proof: '<path d="M12 3 4 6v6c0 4.5 3.4 8 8 9 4.6-1 8-4.5 8-9V6z"/><path d="m8.8 12.2 2.2 2.2 4.4-4.6"/>',
  matrix: '<path d="M7 4H4v16h3M17 4h3v16h-3M9 9h.01M12 9h.01M15 9h.01M9 15h.01M12 15h.01M15 15h.01"/>',
  wave: '<path d="M2 12c2.5-6 4.5-6 7 0s4.5 6 7 0 3.5-4 6-4"/>',
  lock: '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
  gauge: '<path d="M4 18a8 8 0 1 1 16 0"/><path d="m12 18 4-6"/>',
  file: '<path d="M6 3h9l4 4v14H6zM15 3v4h4M9 12h7M9 16h7"/>',
  terminal: '<rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="m7 9 3 3-3 3M12 15h5"/>',
} as const;

/** A heading with one phrase picked out: `Every solve *shows its work*.` */
export const title = (s: string) => escape(s).replace(/\*(.+?)\*/g, '<em class="g">$1</em>');

/** Inline copy: `code`, **bold** and [links](url). The text is ours, and is escaped all the same. */
export const copy = (s: string) =>
  escape(s)
    .replace(/`(.+?)`/g, "<code>$1</code>")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(.+?)\]\((.+?)\)/g, (_, text, to) => `<a class="txt" href="${to}">${text}</a>`);

export interface Chapter {
  id: string;
  number: string;
  label: string;
  short: string;
  colour: string;
  title: string;
  thesis: string;
  sections: [id: string, label: string][];
  /** One plain sentence for search results and link previews of the chapter's own page, `/<id>/`. */
  blurb: string;
  /**
   * Three or four numbers that carry the chapter, shown under its thesis in place of more prose:
   * the value as set in type, what it counts, and an optional section id it opens.
   */
  facts?: [value: string, label: string, to?: string][];
  /** The chapter's share card, drawn by `bun run stills` (src/stills.ts) over its own picture. */
  card?: Card;
}

/** What a chapter says on its share card (1200×630, and 1200×600 for X). */
export interface Card {
  /** The card's headline, `*emphasis*` as in titles; the chapter title when absent. */
  headline?: string;
}

export const chapterOpen = (c: Chapter) => {
  const art = openerArt(c.id);
  return `
<div class="chapter" data-chapter="${c.id}" style="--chapter:${c.colour}">
<section class="opener${art ? " has-art" : ""}" aria-labelledby="${c.id}-title"><div class="wrap" id="${c.id}" data-num="${c.number}"><div class="reveal">
<p class="kick"><span class="joint on" aria-hidden="true"></span><span class="num">${c.number}</span>${escape(c.label)}</p>
<h2 class="d2" id="${c.id}-title">${title(c.title)}</h2><p class="lede">${copy(c.thesis)}</p>
${c.facts?.length ? `<ul class="opener-facts">${c.facts.map(([v, label, to]) => `<li>${to ? `<a href="#${to}">` : "<div>"}<b>${escape(v)}</b><span>${copy(label)}</span>${to ? "</a>" : "</div>"}</li>`).join("")}</ul>` : ""}
<ul class="opener-index">${c.sections.map(([id, label]) => `<li><a href="#${id}">${escape(label)}</a></li>`).join("")}</ul>
</div>${art}</div></section>`;
};
export const chapterClose = "</div>";

export function section(o: {
  id: string;
  eyebrow: string;
  title: string;
  kicker?: string;
  /** A link out, usually into the repository: what the link says, and where it goes. */
  more?: [text: string, href: string];
  body: string;
  layout?: "wide" | "split";
}) {
  const head = `<p class="kick small"><span class="joint on" aria-hidden="true"></span>${escape(o.eyebrow)}</p><h3 class="d3" id="${o.id}-title">${title(o.title)}</h3>`;
  const more = o.more ? `<a class="more" href="${o.more[1]}">${escape(o.more[0])}${icon("right")}</a>` : "";
  const kicker = o.kicker ? `<p class="kicker">${copy(o.kicker)}</p>` : "";
  return o.layout === "split"
    ? `<section class="sec split" id="${o.id}" aria-labelledby="${o.id}-title"><div class="wrap split-grid"><div class="sec-head reveal">${head}${kicker}${more}</div><div class="sec-body">${o.body}</div></div></section>`
    : `<section class="sec" id="${o.id}" aria-labelledby="${o.id}-title"><div class="wrap"><div class="sec-head wide reveal"><div>${head}${kicker}</div>${more}</div><div class="sec-body">${o.body}</div></div></section>`;
}

/**
 * The footnote under a figure: one visible line, then the rest folded under a short summary, so
 * fine print never stands between one figure and the next. Paragraphs in `more` are separated by
 * a blank line.
 */
function foot(note?: string, more?: string | [summary: string, text: string]) {
  if (!note && !more) return "";
  const [summary, text] = typeof more === "string" ? ["How this works", more] : (more ?? ["", ""]);
  const fold = text
    ? `<details class="deep fig-fold"><summary>${escape(summary)}</summary><div class="deep-body">${text
        .split(/\n\n+/)
        .map((p) => `<p>${copy(p)}</p>`)
        .join("")}</div></details>`
    : "";
  return `
<figcaption class="fig-foot${fold ? " has-fold" : ""}">${note ? `<p class="fig-note">${copy(note)}</p>` : ""}${fold}</figcaption>`;
}

/** A figure: one line that says what to do with it, the thing itself, where its numbers come from, and a footnote where one helps. */
export function figure(o: {
  name: string;
  todo: string;
  kind?: Kind;
  /** Which crates compute what the figure shows, and which recorded runs it compares against. */
  source?: Source[];
  /** The footnote's one visible line: usually where the figure's numbers come from. */
  note?: string;
  /** The rest of the footnote, folded under the note: the text alone, under "How this works", or [summary, text]. */
  more?: string | [summary: string, text: string];
  body: string;
  className?: string;
  /** Height kept free until the script has drawn it: phone, tablet, desktop. */
  room?: [number, number, number];
}) {
  const room = o.room ? ` style="--hp:${o.room[0]}px;--ht:${o.room[1]}px;--hd:${o.room[2]}px"` : "";
  const sources = (o.source ?? [])
    .map((s) => `<span class="src" title="${escape(SOURCE[s][1])}"><i></i>${escape(SOURCE[s][0])}</span>`)
    .join("");
  return `<figure class="fig reveal ${o.className ?? ""}" id="fig-${o.name}" data-fig="${o.name}">
<header class="fig-head"><p class="todo">${escape(o.todo)}</p><div class="fig-tags">${sources}${o.kind ? `<span class="tagged ${o.kind}">${KIND[o.kind]}</span>` : ""}</div></header>
<div class="fig-body"${room}>${o.body}</div>${foot(o.note, o.more)}</figure>`;
}

/* ---------- Room for what a figure's script draws ---------- */
const held: string[] = [];
/** The rules `hold` gathered while the chapters rendered, appended to the home stylesheet. */
export const heldRules = () => held.join("\n");
const px = (v: number) => `${Number(v.toFixed(3))}px`;

/**
 * Gives a drawing the height its figure's script will draw it at, from the first paint, so that
 * nothing below it moves when the script runs. `height(w)` is that height at width w, where w is
 * the rounded clientWidth of `box`, the width the script reads. A container query sees `box`'s
 * content box, so `pad` is its horizontal padding in px, if any: the drawing then spans the content
 * box and is drawn w wide, so it shows at height × content / w. The build evaluates `height` at
 * every whole width and writes one container query per run of equal heights. The rules hold while
 * the figure is not ready, and every figure that uses them draws before it is. `media` limits them
 * to a media query, for a drawing whose height also depends on the page's layout there. Once they
 * stop holding, the page is what it was without them.
 */
export function hold(o: { fig: string; box: string; drawing: string; height: (w: number) => number; media?: string; pad?: number }) {
  // Below the narrowest width a figure draws at, it draws at that width; the first run extends down.
  const FROM = 100;
  const TO = 1600;
  const scope = `.js #fig-${o.fig}:not([data-ready])`;
  const target = `${scope} ${o.box} ${o.drawing}`;
  const pad = o.pad ?? 0;
  // Runs of the content box's width, w, where the script reads w + pad.
  const runs: [from: number, to: number, h: number][] = [];
  for (let w = FROM; w <= TO; w++) {
    const h = o.height(w + pad);
    const last = runs.at(-1);
    if (last && last[2] === h) last[1] = w;
    else runs.push([w, w, h]);
  }
  // tan(atan2(a, b)) is a / b for two lengths, which calc() cannot divide directly.
  const tall = (h: number) => (pad ? `calc(${px(h)} * tan(atan2(100cqw, 100cqw + ${px(pad)})))` : px(h));
  let css: string;
  if (runs.length === 1 && !pad) css = `${target}{height:${px(runs[0]![2])}}`;
  else {
    // A width of w.5 or more rounds up to w + 1, so each run starts half a pixel below its first width.
    css = `${scope} ${o.box}{container-type:inline-size}`;
    for (const [i, [from, to, h]] of runs.entries()) {
      const q = [i ? `(width >= ${from - 0.5}px)` : "", i < runs.length - 1 ? `(width < ${to + 0.5}px)` : ""].filter(Boolean).join(" and ");
      css += q ? `@container ${q}{${target}{height:${tall(h)}}}` : `${target}{height:${tall(h)}}`;
    }
  }
  held.push(o.media ? `@media ${o.media}{${css}}` : css);
}

/** A line a figure writes once its engine answers (figures/lib.ts `later`), written here for its first state. */
export { later };
/** The same for a list: the item shown meanwhile, then the items to come, each as [class, html]. */
export const laterItems = ([cls, html]: [string, string], then: [cls: string, html: string][]) =>
  `<li class="${cls} now">${html}</li>${then.map(([c, h]) => `<li class="${c} later" aria-hidden="true">${h}</li>`).join("")}`;

export const seg = (name: string, label: string, options: [value: string, text: string][], on: string) =>
  `<div class="seg" role="group" aria-label="${escape(label)}" data-seg="${name}">${options
    .map(([v, text]) => `<button type="button" data-v="${v}" aria-pressed="${v === on}">${escape(text)}</button>`)
    .join("")}</div>`;

export const range = (name: string, label: string, min: number, max: number, step: number, value: number, shown: string) =>
  `<label class="range" data-range="${name}"><span><b>${escape(label)}</b><output aria-live="off">${escape(shown)}</output></span><input type="range" aria-label="${escape(label)}" min="${min}" max="${max}" step="${step}" value="${value}" style="--p:${((value - min) / (max - min)) * 100}%"></label>`;

export const toggle = (name: string, label: string, on = false) =>
  `<button type="button" class="toggle" data-toggle="${name}" aria-pressed="${on}"><i></i>${escape(label)}</button>`;

export const read = (name: string, label: string, value: string, note = "") =>
  `<div class="read" data-read="${name}"><small>${escape(label)}</small><b>${escape(value)}</b><span>${escape(note)}</span></div>`;

/**
 * Detail that most readers can skip: a one-line summary that opens to the rest. Use it to move
 * explanation out of kickers and footnotes rather than to hide anything a claim depends on.
 */
export const deep = (summary: string, body: string) =>
  `<details class="deep"><summary>${escape(summary)}</summary><div class="deep-body">${body}</div></details>`;

/** Embeds data for a figure's script in its markup, so the figure needs no second request. */
export const embed = (name: string, data: unknown) =>
  `<script type="application/json" data-embed="${name}">${JSON.stringify(data).replaceAll("<", "\\u003c")}</script>`;

/** How an exact-match claim is backed: asserted by a test, or measured and logged. */
export const backing = (kind: "asserted" | "measured") =>
  `<span class="status ${kind}">${kind === "asserted" ? "Asserted by the test" : "Measured, logged"}</span>`;

const ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(" ");
const TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split(" ");
/** 24 as "twenty-four", for counts that open a sentence. */
export function spell(n: number, capital = false) {
  const s = n < 20 ? ONES[n]! : n < 100 ? `${TENS[Math.floor(n / 10) - 2]}${n % 10 ? `-${ONES[n % 10]}` : ""}` : String(n);
  return capital ? s[0]!.toUpperCase() + s.slice(1) : s;
}
