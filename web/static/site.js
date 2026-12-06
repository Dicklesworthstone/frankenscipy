const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------- Header ---------- */
// Where scroll-driven animations run, site.css draws the progress bar from the scroll position, so
// only browsers without them have it written here.
const bar = CSS.supports("animation-timeline: scroll()") ? null : $(".progress i");
// The mark's wave is a damped cosine; scrolling advances its phase, so it travels as the page moves.
const waves = $$(".top .mark [data-wave]");
function wave(phase) {
  let d = "";
  for (let i = 0; i <= 24; i++) {
    const x = 9.5 + (21 * i) / 24;
    const y = 16 - 7.2 * Math.exp(-i / 16) * Math.cos(i * 0.62 - phase);
    d += `${i ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)}`;
  }
  return d;
}
// A scroll frame only writes. The scroll position is read as the scroll event arrives, ahead of every
// animation-frame callback, so the read can only bring forward layout the frame owes anyway and never
// lays out again after a write. The room left to scroll is measured only when the page or the window
// changes size.
let pos = scrollY;
let room = 0;
const measure = () => {
  room = document.documentElement.scrollHeight - innerHeight;
};
measure();
// CSS pixels per viewBox unit of the mark: its 40 × 32 units are scaled to fit the box it is drawn in.
let unit = Infinity;
const mark = waves[0]?.ownerSVGElement;
const sized = new ResizeObserver((entries) => {
  for (const e of entries) if (e.target === mark) unit = Math.min(e.contentRect.width / 40, e.contentRect.height / 32);
  measure();
});
for (const el of [document.documentElement, document.body, mark]) if (el) sized.observe(el);
addEventListener("resize", measure);

// What the header shows now, so that a frame writes only what changed.
let raised;
let scale = "";
let shown = NaN;
let path = "";
function draw(phase) {
  shown = phase;
  const d = wave(phase);
  if (d === path) return;
  path = d;
  for (const w of waves) w.setAttribute("d", d);
}
// No point of the wave moves more than 7.2 units per radian of phase, so a step that would move it
// less than one device pixel at the mark's scale waits. Once the scroll stops (a frame without a
// scroll event), the exact phase is drawn, so the wave comes to rest where the scroll position puts it.
let settle = 0;
function rest() {
  settle = 0;
  if (!queued) draw(pos / 90);
}
let queued = 0;
function scrolled() {
  queued = 0;
  const up = pos > 24;
  if (up !== raised) {
    raised = up;
    document.body.classList.toggle("scrolled", up);
  }
  const s = `scaleX(${room > 0 ? Math.min(1, pos / room) : 0})`;
  if (bar && s !== scale) {
    scale = s;
    bar.style.transform = s;
  }
  if (calm) return;
  const phase = pos / 90;
  if (phase === shown) return;
  if (Math.abs(phase - shown) * 7.2 * unit * devicePixelRatio < 1) settle ||= requestAnimationFrame(rest);
  else draw(phase);
}
addEventListener(
  "scroll",
  () => {
    pos = scrollY;
    queued ||= requestAnimationFrame(scrolled);
  },
  { passive: true },
);
scrolled();

const menu = $(".menu");
if (menu) {
  addEventListener("click", (event) => {
    if (menu.open && (!menu.contains(event.target) || event.target.closest("a"))) menu.open = false;
  });
  addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !menu.open) return;
    menu.open = false;
    $("summary", menu).focus();
  });
}

/* ---------- Copy buttons ---------- */
// <button data-copy="text">: copies its text and says so for a moment.
addEventListener("click", async (event) => {
  const button = event.target.closest?.("[data-copy]");
  if (!button) return;
  try {
    await navigator.clipboard.writeText(button.dataset.copy);
    button.dataset.copied = "";
    setTimeout(() => delete button.dataset.copied, 1600);
  } catch {
    /* The text stays visible to select by hand. */
  }
});
