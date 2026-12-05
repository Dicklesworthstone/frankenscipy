/** The control job's two lanes, drawn again at the width they are shown: across on a wide screen, down on a phone. */
import { $, embedded } from "./lib";
import { lanes, type Lane } from "./_proof-draw";

export default function mount(root: HTMLElement) {
  const all = embedded<Lane[]>(root, "proof-control");
  const svg = $<SVGSVGElement>(root, "[data-lanes]");
  let width = 0;
  const draw = () => {
    if (!svg.isConnected) return;
    const w = Math.max(260, Math.round(svg.parentElement!.clientWidth));
    if (w === width) return;
    width = w;
    const l = lanes(all, w);
    svg.setAttribute("viewBox", `0 0 ${w} ${l.height}`);
    svg.innerHTML = l.svg;
  };
  new ResizeObserver(draw).observe(svg.parentElement!);
  draw();
}
