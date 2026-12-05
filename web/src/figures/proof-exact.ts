/** The ledger of exact matches, drawn again at the width it is shown so its labels keep their size. */
import { $, embedded } from "./lib";
import { ledger, type Claim } from "./_proof-draw";

export default function mount(root: HTMLElement) {
  const bars = embedded<Claim[]>(root, "proof-exact");
  const svg = $<SVGSVGElement>(root, "[data-chart]");
  let width = 0;
  const draw = () => {
    if (!svg.isConnected) return;
    const w = Math.max(260, Math.round(svg.parentElement!.clientWidth));
    if (w === width) return;
    width = w;
    const l = ledger(bars, w);
    svg.setAttribute("viewBox", `0 0 ${w} ${l.height}`);
    svg.innerHTML = l.svg;
  };
  new ResizeObserver(draw).observe(svg.parentElement!);
  draw();
}
