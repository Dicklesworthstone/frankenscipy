/** The home page's behaviour: entrances, the chapter marker, and figures that load as they come near. */

import { figures } from "virtual:figures";

// A chapter's own page (/casp/ and so on) is the whole site, opened at that chapter. Figures above
// it mount and grow while it loads, so the chapter is held in place until the reader scrolls,
// clicks or types, or for a few seconds.
const opening = document.body.dataset.start;
if (opening && !location.hash) {
  const target = document.getElementById(opening);
  if (target) {
    if ("scrollRestoration" in history) history.scrollRestoration = "manual";
    let held = true;
    const pin = () => held && target.scrollIntoView({ block: "start" });
    const grown = new ResizeObserver(pin);
    const release = () => {
      held = false;
      grown.disconnect();
    };
    for (const kind of ["wheel", "touchstart", "keydown", "pointerdown"]) addEventListener(kind, release, { once: true, passive: true });
    setTimeout(release, 6000);
    requestAnimationFrame(pin);
    grown.observe(document.querySelector("main") ?? document.body);
  }
}

async function mount(el: HTMLElement) {
  const load = figures[el.dataset.fig!];
  // A figure without a module is drawn entirely by the build: it is ready as it stands.
  if (!load) {
    el.dataset.ready = "";
    return;
  }
  try {
    await (await load()).default(el);
    el.dataset.ready = "";
  } catch (error) {
    console.error(`Figure ${el.dataset.fig} did not start`, error);
    const note = document.createElement("p");
    note.className = "noscript";
    note.textContent = "This figure didn’t load. Reloading the page usually brings it back.";
    (el.querySelector(".fig-body") ?? el).append(note);
  }
}

const near = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      near.unobserve(e.target);
      void mount(e.target as HTMLElement);
    }
  },
  { rootMargin: "900px 0px" },
);
for (const el of document.querySelectorAll<HTMLElement>("[data-fig]")) near.observe(el);

const shown = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      shown.unobserve(e.target);
      e.target.classList.add("seen");
    }
  },
  { rootMargin: "0px 0px -6% 0px", threshold: 0.02 },
);
for (const el of document.querySelectorAll(".reveal, .fig")) shown.observe(el);

// Marks the chapter being read in the header: the one whose box crosses a line 42% of the way down
// the window. The observer's root is that line, a band of no height, so the browser reports each
// chapter reaching or leaving it as it lays out the frame, and nothing here measures the page.
const spies = [...document.querySelectorAll<HTMLElement>("[data-spy]")];
const chapters = [...document.querySelectorAll<HTMLElement>("[data-chapter]")];
const crossing = new Set<Element>();
let current = "";
function note(entries: IntersectionObserverEntry[]) {
  for (const e of entries) {
    if (e.isIntersecting) crossing.add(e.target);
    else crossing.delete(e.target);
  }
}
function mark() {
  // Where one chapter ends on the line and the next begins there, both touch it. The line belongs
  // to the later one, since a box's bottom edge is not part of it.
  let hit: HTMLElement | undefined;
  for (const c of chapters) if (crossing.has(c)) hit = c;
  const id = hit?.dataset.chapter ?? "";
  if (id === current) return;
  current = id;
  for (const a of spies) {
    if (a.dataset.spy === id) a.setAttribute("aria-current", "true");
    else a.removeAttribute("aria-current");
  }
}
// The mark moves only with the scroll. A chapter that slides under the line while the page stands
// still (a font arriving, a figure growing above it) is marked at the next scroll, as it always was.
// So a report counts while the page scrolls and in the frame after the last scrolled one, by which
// time the observer has seen that frame; takeRecords collects its report if the callback is still
// to come. The first two frames count too, for the position the page opens at.
let scrolling = true;
let scrolled = true;
let tick = 0;
const spy = new IntersectionObserver(
  (entries) => {
    note(entries);
    if (scrolling) mark();
  },
  { rootMargin: "-42% 0px -58% 0px" },
);
for (const c of chapters) spy.observe(c);
function follow() {
  tick = 0;
  note(spy.takeRecords());
  mark();
  if (scrolled) {
    scrolled = false;
    tick = requestAnimationFrame(follow);
  } else scrolling = false;
}
addEventListener(
  "scroll",
  () => {
    scrolling = scrolled = true;
    tick ||= requestAnimationFrame(follow);
  },
  { passive: true },
);
tick = requestAnimationFrame(follow);

// Blocks of the page far from the window are not rendered. Any frame that repaints anything, however
// small (the header's wave as the page scrolls), walks everything rendered on the page, which is some
// 52,000 px tall at phone width. So once the page has loaded, a block (a section, a chapter's opener,
// the closing call) more than NEAR px above or below the window is marked far and skipped with
// content-visibility: auto, and renders again as it comes within NEAR px. The blocks near the window
// render as they always did, without containment, so everything the reader can see is drawn as
// before. NEAR is beyond everything that works ahead of the window: figures mount 900 px out, lazy
// images load at most 2,500 px out, and the browser paints about 4,000 px out. Which blocks are near
// is decided in the scroll event, ahead of the frame that shows the new position, so a jump (a
// chapter link, the End key) never shows a block that has yet to render.
//
// A skipped block takes the size it last rendered at (contain-intrinsic-size: auto, home.css), so the
// page keeps its height and nothing moves, as long as nothing has changed it since:
// - Its width. The size holds only at the width and pixel ratio it was rendered at, so the rule names
//   both in a media query. At any other width the rule stops applying in the first frame laid out
//   there, every block renders at the new width, which records the blocks' sizes, and the rule is
//   written again for it once the width has held for a second. That second also covers a window
//   being dragged to a new size, and a screenshot of the whole page, which resizes the window
//   around it.
// - Its contents. A block out of range is first watched for changes, and skipped only from the frame
//   after next, by when a frame has laid it out with every change made before the watch began. A
//   change to a watched block (a figure that answers after the reader has moved on) renders it again
//   at once, as it would have rendered without the rule, and it stays rendered until it has been
//   quiet for a second.
// - A font that arrives later. Every block renders until the page has been laid out with it.
const NEAR = 4000;
const QUIET = 1000;
const blocks = [...document.querySelectorAll<HTMLElement>(".sec, .opener, .libcta")];
const tops = blocks.map(() => 0);
const bottoms = blocks.map(() => 0);
const woken = blocks.map(() => -Infinity);
// Each block is rendered and unwatched (0), watched and waiting to be skipped (1), or skipped (2).
const state = blocks.map(() => 0);
const skip = new CSSStyleSheet();
document.adoptedStyleSheets = [...document.adoptedStyleSheets, skip];
const viewport = () => `(width: ${innerWidth}px) and (resolution: ${devicePixelRatio}dppx)`;
// The media query the rule applies at, empty while every block renders; and the one the last frame
// that resized the page was laid out at.
let skipping = "";
let laidOut = "";
let started = false;
let committing = 0;
function place() {
  const y = scrollY;
  blocks.forEach((b, i) => {
    const r = b.getBoundingClientRect();
    tops[i] = r.top + y;
    bottoms[i] = r.bottom + y;
  });
}
const watchers = blocks.map((_, i) => new MutationObserver(() => wake(i)));
function release(i: number) {
  watchers[i]!.disconnect();
  if (state[i] === 2) blocks[i]!.classList.remove("far");
  state[i] = 0;
}
function sort(y: number) {
  const from = y - NEAR;
  const to = y + innerHeight + NEAR;
  const now = performance.now();
  blocks.forEach((b, i) => {
    const out = (bottoms[i]! < from || tops[i]! > to) && now - woken[i]! > QUIET;
    if (!out) {
      if (state[i]) release(i);
    } else if (!state[i]) {
      state[i] = 1;
      watchers[i]!.observe(b, { subtree: true, childList: true, attributes: true, characterData: true });
      later();
    }
  });
}
// The frame after next: one whole frame's layout lies between a block's watch and its skip. A block
// watched while a commit waits starts the wait again, so it holds for that block too.
function later() {
  cancelAnimationFrame(committing);
  committing = requestAnimationFrame(() => (committing = requestAnimationFrame(commit)));
}
function commit() {
  committing = 0;
  if (!skipping) return;
  // A skipped block keeps the style it had when it was skipped, and that is what a script reading
  // its style (getComputedStyle, an accessibility checker's contrast test) is given. Skipped in the
  // middle of a transition (a section head's entrance), it would report a half-faded head. So a
  // block with anything running in it is skipped only once that has ended. Every block is read
  // before any is marked: a read after a mark would make the browser work out the style again.
  const go = blocks.map((b, i) => {
    if (state[i] !== 1) return false;
    const running = b.getAnimations({ subtree: true }).filter((a) => a.playState === "running");
    if (running.length) void Promise.allSettled(running.map((a) => a.finished)).then(later);
    return !running.length;
  });
  blocks.forEach((b, i) => {
    if (!go[i]) return;
    state[i] = 2;
    b.classList.add("far");
    // Drops the record of that class change, the only one queued: earlier changes were delivered.
    watchers[i]!.takeRecords();
  });
}
function wake(i: number) {
  woken[i] = performance.now();
  release(i);
  setTimeout(() => requestAnimationFrame(() => skipping && sort(scrollY)), QUIET + 50);
}
function skipFar() {
  const q = viewport();
  // A width that no frame has been laid out at yet, or one the media query cannot name exactly (a
  // zoomed page's fractional width), renders every block.
  if (q === skipping || q !== laidOut || !matchMedia(q).matches) return;
  skip.replaceSync(`@media ${q}{.far{content-visibility:auto}}`);
  skipping = q;
  place();
  sort(scrollY);
  later();
}
// Every block renders from the next frame, and blocks far from the window are skipped again once a
// second has passed without another call.
let settling: ReturnType<typeof setTimeout> | undefined;
function renderAll() {
  if (skipping) {
    skipping = "";
    skip.replaceSync("");
  }
  clearTimeout(settling);
  if (started) settling = setTimeout(skipFar, QUIET);
}
// Reports after layout, in the frame that changed a size: a new width (every block rendered at it,
// since the rule no longer applies), or a block or the page grown or shrunk, which moves the blocks.
const resized = new ResizeObserver(() => {
  const q = viewport();
  if (q !== laidOut) {
    laidOut = q;
    renderAll();
  } else if (skipping) {
    place();
    sort(scrollY);
  }
});
resized.observe(document.documentElement);
for (const b of blocks) resized.observe(b);
addEventListener("scroll", () => skipping && sort(scrollY), { passive: true });
// Starts once every font the page uses has loaded and the page has been laid out with it, so the
// sizes the blocks remember are their final ones.
const frame = () => new Promise((done) => requestAnimationFrame(done));
void (async () => {
  if (document.readyState !== "complete") await new Promise((done) => addEventListener("load", done, { once: true }));
  do {
    await document.fonts.ready;
    await frame();
    await frame();
  } while (document.fonts.status !== "loaded");
  started = true;
  document.fonts.addEventListener("loadingdone", renderAll);
  skipFar();
})();
