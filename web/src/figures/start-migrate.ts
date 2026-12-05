/**
 * The migration table: one area of SciPy at a time, picked from the bar chart beside it, which
 * behaves as a group of radio buttons. Without scripts every area is shown, one under the other.
 */
import { $, $$ } from "./lib";

export default function mount(root: HTMLElement) {
  const panels = $$<HTMLElement>(root, ".mg-panel");
  const rows = $$<SVGGElement>(root, ".mgp-row");
  const group = $<SVGSVGElement>(root, ".mgp");
  let at = 0;

  const show = (i: number, focus = false) => {
    at = (i + rows.length) % rows.length;
    const id = rows[at]!.dataset.domain;
    rows.forEach((r, k) => {
      r.setAttribute("aria-checked", String(k === at));
      r.setAttribute("tabindex", k === at ? "0" : "-1");
    });
    for (const p of panels) p.hidden = p.dataset.domain !== id;
    if (focus) rows[at]!.focus();
  };

  group.addEventListener("click", (e) => {
    const row = (e.target as Element).closest<SVGGElement>(".mgp-row");
    if (row) show(rows.indexOf(row));
  });
  group.addEventListener("keydown", (e) => {
    const to = { ArrowDown: at + 1, ArrowRight: at + 1, ArrowUp: at - 1, ArrowLeft: at - 1, Home: 0, End: rows.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    show(to, true);
  });
  show(0);
  root.classList.add("picking");
}
