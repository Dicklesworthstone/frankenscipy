const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------- Header ---------- */
const bar = $(".progress i");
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
let queued = 0;
function scrolled() {
  queued = 0;
  document.body.classList.toggle("scrolled", scrollY > 24);
  const room = document.documentElement.scrollHeight - innerHeight;
  if (bar) bar.style.transform = `scaleX(${room > 0 ? Math.min(1, scrollY / room) : 0})`;
  if (calm) return;
  const d = wave(scrollY / 90);
  for (const w of waves) w.setAttribute("d", d);
}
addEventListener("scroll", () => (queued ||= requestAnimationFrame(scrolled)), { passive: true });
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
