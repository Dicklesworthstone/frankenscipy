/**
 * The port map: redraws the lineage graph at the width it is shown, lights one port at a time on
 * hover, click or the arrow keys, and shows that port's evidence in the card beside it.
 */
import { drawLineage, type LinPort } from "./_ports-lineage";
import { $, $$, embedded } from "./lib";

interface Data {
  ports: LinPort[];
  /** Each port's card, as the page's build wrote it. */
  cards: string[];
}

export default function mount(root: HTMLElement) {
  const data = embedded<Data>(root, "ports-lineage");
  const graph = $(root, "[data-graph]");
  const svg = $<SVGSVGElement>(graph, "svg");
  const card = $(root, "[data-card]");
  let pinned = 0;
  let on = 0;
  let order: number[] = [];
  let width = 0;

  function draw() {
    const W = Math.max(280, Math.round(graph.clientWidth));
    width = W;
    const d = drawLineage(data.ports, W, on);
    order = d.order;
    svg.setAttribute("viewBox", `0 0 ${d.width} ${d.height}`);
    svg.setAttribute("width", String(d.width));
    svg.setAttribute("height", String(d.height));
    svg.innerHTML = d.svg;
  }

  function light(i: number) {
    if (i === on && card.dataset.i === String(i)) return;
    on = i;
    for (const el of $$(svg, "[data-i]")) {
      const k = Number(el.getAttribute("data-i"));
      el.classList.toggle("on", k === i);
      el.classList.toggle("off", k !== i);
    }
    card.innerHTML = data.cards[i]!;
    card.dataset.i = String(i);
  }

  const at = (e: Event) => {
    const hit = (e.target as Element).closest?.("[data-i]");
    return hit ? Number(hit.getAttribute("data-i")) : -1;
  };
  graph.addEventListener("pointerover", (e) => {
    const i = at(e);
    if (i >= 0) light(i);
  });
  graph.addEventListener("pointerleave", () => light(pinned));
  graph.addEventListener("click", (e) => {
    const i = at(e);
    if (i < 0) return;
    pinned = i;
    light(i);
  });
  graph.addEventListener("keydown", (e) => {
    const k = order.indexOf(pinned);
    let next = -1;
    if (e.key === "ArrowDown" || e.key === "ArrowRight") next = order[Math.min(order.length - 1, k + 1)]!;
    else if (e.key === "ArrowUp" || e.key === "ArrowLeft") next = order[Math.max(0, k - 1)]!;
    else if (e.key === "Home") next = order[0]!;
    else if (e.key === "End") next = order.at(-1)!;
    else return;
    e.preventDefault();
    pinned = next;
    light(next);
  });

  new ResizeObserver(() => {
    if (Math.abs(graph.clientWidth - width) > 1) draw();
  }).observe(graph);
  draw();
  light(0);
}
