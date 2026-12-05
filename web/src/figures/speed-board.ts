/**
 * The scoreboard: one chart of every same-run win, redrawn at the width it is shown, and one
 * panel that shows the picked row. On a wide screen the panel slides to sit level with its row;
 * on a phone its top half stays at the foot of the screen while the chart scrolls past.
 */
import { $, $$, clamp, embedded, reduced } from "./lib";
import { drawBoard, type BoardRow } from "./_speed-draw";

type Row = BoardRow & { head: string; body: string };

export default function mount(root: HTMLElement) {
  const rows = embedded<Row[]>(root, "speed-board");
  const svg = $<SVGSVGElement>(root, ".sbc-svg");
  const chart = $(root, ".sbc-chart");
  const panel = $(root, ".sbc-panel");
  const head = $(root, ".sbc-head");
  const body = $(root, ".sbc-body");
  const wide = matchMedia("(min-width: 1000px)");
  let picked = 0;
  let width = 0;
  let ys: number[] = [];
  let height = 1;

  function draw() {
    const W = Math.round(chart.clientWidth);
    if (!W || W === width) return;
    width = W;
    // Redrawing replaces the rows, so a row that had the keyboard's focus gets it back.
    const focused = svg.contains(document.activeElement);
    const b = drawBoard(rows, W);
    svg.setAttribute("viewBox", `0 0 ${b.width} ${b.height}`);
    svg.innerHTML = b.svg;
    ys = b.ys;
    height = b.height;
    mark();
    if (focused) svg.querySelector<SVGGElement>(`.sbc-row[data-i="${picked}"]`)?.focus({ preventScroll: true });
  }

  function mark() {
    for (const g of $$<SVGGElement>(svg, ".sbc-row")) {
      const on = Number(g.dataset.i) === picked;
      g.setAttribute("aria-selected", String(on));
      g.setAttribute("tabindex", on ? "0" : "-1");
    }
  }

  /** On a wide screen, the panel's middle level with the picked row, kept inside the chart. */
  function follow() {
    if (!wide.matches) {
      panel.style.removeProperty("--y");
      panel.style.removeProperty("--n");
      return;
    }
    const scale = svg.getBoundingClientRect().height / height;
    const row = (ys[picked] ?? 0) * scale;
    const tall = panel.offsetHeight;
    const y = clamp(row - tall / 2, 0, Math.max(0, chart.offsetHeight - tall));
    panel.style.setProperty("--y", `${y.toFixed(0)}px`);
    // The notch on the panel's edge points at the row even where the panel is held inside the chart.
    panel.style.setProperty("--n", `${clamp(row - y, 14, tall - 14).toFixed(0)}px`);
  }

  function pick(i: number, focus = false) {
    picked = clamp(i, 0, rows.length - 1);
    head.innerHTML = rows[picked]!.head;
    body.innerHTML = rows[picked]!.body;
    mark();
    follow();
    if (focus) svg.querySelector<SVGGElement>(`.sbc-row[data-i="${picked}"]`)?.focus();
  }

  svg.addEventListener("click", (e) => {
    const g = (e.target as Element).closest<SVGGElement>(".sbc-row");
    if (g) pick(Number(g.dataset.i));
  });
  svg.addEventListener("keydown", (e) => {
    const to = { ArrowDown: picked + 1, ArrowUp: picked - 1, Home: 0, End: rows.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    pick(to, true);
  });

  new ResizeObserver(() => {
    if (!svg.isConnected) return;
    draw();
    follow();
  }).observe(chart);
  wide.addEventListener("change", follow);
  draw();
  follow();

  // Bars grow from parity once the chart is on screen; the build drew them at full length.
  if (reduced) return;
  svg.classList.add("grow");
  const seen = new IntersectionObserver(
    (entries) => {
      if (!entries.some((e) => e.isIntersecting)) return;
      seen.disconnect();
      requestAnimationFrame(() => svg.classList.add("grown"));
    },
    { threshold: 0.2 },
  );
  seen.observe(svg);
}
