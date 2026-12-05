/** The optimization loop: each change redrawn at the width it is shown, its path drawn in once it is on screen. */
import { $$, embedded, reduced } from "./lib";
import { drawLoop, type LoopCase } from "./_speed-draw";

export default function mount(root: HTMLElement) {
  const cases = embedded<LoopCase[]>(root, "speed-loop");
  const svgs = $$<SVGSVGElement>(root, ".lp-svg");
  const widths = new Map<SVGSVGElement, number>();

  function draw(svg: SVGSVGElement) {
    const c = cases.find((k) => k.id === svg.dataset.case);
    const W = Math.round(svg.parentElement?.clientWidth ?? 0);
    if (!c || !W || widths.get(svg) === W) return;
    widths.set(svg, W);
    const d = drawLoop(c, W);
    svg.setAttribute("viewBox", `0 0 ${d.width} ${d.height}`);
    svg.innerHTML = d.svg;
  }

  const resized = new ResizeObserver(() => {
    for (const svg of svgs) if (svg.isConnected) draw(svg);
  });
  for (const svg of svgs) {
    draw(svg);
    resized.observe(svg.parentElement!);
  }

  if (reduced) return;
  for (const svg of svgs) svg.classList.add("grow");
  const seen = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        seen.unobserve(e.target);
        requestAnimationFrame(() => e.target.classList.add("grown"));
      }
    },
    { threshold: 0.35 },
  );
  for (const svg of svgs) seen.observe(svg);
}
