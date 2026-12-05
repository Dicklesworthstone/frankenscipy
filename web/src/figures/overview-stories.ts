/** The jobs list: one story at a time, picked from the list, by the arrows, or with arrow keys. */
import { $, $$ } from "./lib";

export default function mount(root: HTMLElement) {
  const tabs = $$<HTMLButtonElement>(root, "[data-story]");
  const panels = $$<HTMLElement>(root, "[data-panel]");
  const at = $(root, "[data-at]");
  let current = 0;
  const show = (i: number, focus = false) => {
    current = (i + tabs.length) % tabs.length;
    tabs.forEach((t, k) => {
      t.setAttribute("aria-selected", String(k === current));
      t.tabIndex = k === current ? 0 : -1;
    });
    panels.forEach((p, k) => p.classList.toggle("on", k === current));
    at.textContent = `${current + 1} of ${tabs.length}`;
    if (focus) tabs[current]!.focus();
  };
  tabs.forEach((t, k) => t.addEventListener("click", () => show(k)));
  $(root, ".ov-list").addEventListener("keydown", (event) => {
    const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
    if (step === undefined) return;
    event.preventDefault();
    show(current + step, true);
  });
  $(root, "[data-prev]").addEventListener("click", () => show(current - 1));
  $(root, "[data-next]").addEventListener("click", () => show(current + 1));
  show(0);
}
