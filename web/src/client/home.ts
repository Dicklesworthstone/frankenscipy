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
