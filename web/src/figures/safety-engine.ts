/**
 * The engine as this browser sees it: a diagram of the path every call takes, with the crates the
 * engine reports, a pulse along it for each call, and a strip of live numbers: size on the wire,
 * compile time, and the calls the page has made.
 */
import { call, engineEntry, onCall, stats } from "../client/engine";
import { $, failed, fmt, reduced } from "./lib";

const kb = (bytes: number) => (bytes >= 1024 * 1024 ? `${fmt(bytes / 1024 / 1024, 2)} MB` : `${fmt(bytes / 1024, bytes < 100 * 1024 ? 1 : 0)} KB`);
const esc = (s: string) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");

/**
 * The height draw() gives the diagram at the width it is shown, for an engine of `crates` crates (it
 * draws ten at most): one row across from 760px, the engine below the shim under that. The build
 * keeps this height for the diagram until it is drawn.
 */
export function engineHeight(clientWidth: number, crates: number) {
  const W = Math.max(280, Math.round(clientWidth));
  if (W >= 760) return 34 + 92 + 26;
  const rows = Math.ceil(Math.min(10, crates) / (W >= 560 ? 5 : 2));
  return 150 + 60 + rows * 34 + 2;
}

export default async function mount(root: HTMLElement) {
  const plot = $(root, "[data-plot]");
  const svg = $<SVGSVGElement>(root, "[data-svg]");
  const set = (name: string, value: string, title?: string) => {
    const el = $(root, `[data-read="${name}"]`);
    $(el, "b").textContent = value;
    if (title) el.title = title;
  };
  const reply = await call("engine.info");
  if (!reply.ok) return failed(plot, reply.error);
  const crates = reply.crates as string[];
  set("commit", String(reply.commit).slice(0, 7), `${reply.commit}, ${reply.target}, built ${reply.built}`);

  let width = 0;
  let path = { out: "", back: "" };

  function draw() {
    const W = Math.max(280, Math.round(plot.clientWidth));
    width = W;
    const wide = W >= 760;
    let g = "";
    const box = (x: number, y: number, w: number, h: number, title: string, sub: string, cls = "") =>
      `<rect class="bx ${cls}" x="${x}" y="${y}" width="${w}" height="${h}" rx="12"/><text class="bt" x="${x + 14}" y="${y + 24}">${title}</text><text class="bs" x="${x + 14}" y="${y + 41}">${sub}</text>`;
    const arrow = (x1: number, y1: number, x2: number, y2: number, label: string, below = false) => {
      const dir = Math.sign(x2 - x1) || 1;
      const vertical = x1 === x2;
      const head = vertical ? `M${x2 - 4} ${y2 - 6 * Math.sign(y2 - y1)}l4 ${6 * Math.sign(y2 - y1)} 4 ${-6 * Math.sign(y2 - y1)}` : `M${x2 - 6 * dir} ${y2 - 4}l${6 * dir} 4l${-6 * dir} 4`;
      const lx = vertical ? x1 + 10 : (x1 + x2) / 2;
      const ly = vertical ? (y1 + y2) / 2 + 4 : below ? y1 + 16 : y1 - 8;
      return `<path class="ar" d="M${x1} ${y1}L${x2} ${y2}"/><path class="ah" d="${head}"/><text class="al" x="${lx}" y="${ly}" text-anchor="${vertical ? "start" : "middle"}">${label}</text>`;
    };
    let H: number;
    if (wide) {
      const bw = 168;
      const by = 34;
      const bh = 92;
      const px = 0;
      const sx = bw + 96;
      const ex = sx + bw + 96;
      const ew = W - ex;
      g += box(px, by + 14, bw, 90, "A live figure", "on this page");
      g += box(sx, by + 14, bw, 90, "WASI shim", "wasi.ts, 1 file");
      g += `<rect class="bx eng" x="${ex}" y="${by - 22}" width="${ew}" height="${bh + 44}" rx="14"/><text class="bt" x="${ex + 16}" y="${by + 4}">fsci-web.wasm</text><text class="bs" x="${ex + 16}" y="${by + 21}">wasm32-wasip1 · forbid(unsafe_code)</text>`;
      g += `<g class="nonet"><circle cx="${W - 26}" cy="${by - 2}" r="9"/><path d="M${W - 32} ${by - 8}l12 12"/></g><text class="bs" x="${W - 42}" y="${by + 2}" text-anchor="end">no network</text>`;
      const cols = 5;
      const cw = (ew - 32 - (cols - 1) * 8) / cols;
      crates.slice(0, 10).forEach((c, i) => {
        const x = ex + 16 + (i % cols) * (cw + 8);
        const y = by + 36 + Math.floor(i / cols) * 36;
        g += `<rect class="chip" x="${x}" y="${y}" width="${cw}" height="28" rx="7"/><text class="ct" x="${x + cw / 2}" y="${y + 18}" text-anchor="middle">${esc(c)}</text>`;
      });
      const ya = by + 46;
      const yb = by + 80;
      g += arrow(px + bw + 8, ya, sx - 8, ya, "JSON request") + arrow(sx - 8, yb, px + bw + 8, yb, "JSON reply", true);
      g += arrow(sx + bw + 8, ya, ex - 8, ya, "stdin") + arrow(ex - 8, yb, sx + bw + 8, yb, "stdout", true);
      path = { out: `M${px + bw / 2} ${ya}H${ex + 40}`, back: `M${ex + 40} ${yb}H${px + bw / 2}` };
      H = by + bh + 26;
    } else {
      const bw = (W - 56) / 2;
      g += box(0, 22, bw, 64, "A live figure", "on this page");
      g += box(bw + 56, 22, bw, 64, "WASI shim", "wasi.ts");
      g += arrow(bw + 6, 46, bw + 50, 46, "") + arrow(bw + 50, 66, bw + 6, 66, "");
      g += `<text class="al" x="${bw + 28}" y="16" text-anchor="middle">JSON</text>`;
      const ey = 150;
      const cols = W >= 560 ? 5 : 2;
      const rowsN = Math.ceil(Math.min(10, crates.length) / cols);
      const eh = 60 + rowsN * 34;
      g += arrow(bw + 56 + bw / 2, 92, bw + 56 + bw / 2, ey - 6, "") + `<text class="al" x="${bw + 56 + bw / 2 - 10}" y="${(92 + ey) / 2 + 4}" text-anchor="end">stdin, stdout</text>`;
      g += `<rect class="bx eng" x="0" y="${ey}" width="${W}" height="${eh}" rx="14"/><text class="bt" x="14" y="${ey + 24}">fsci-web.wasm</text><text class="bs" x="14" y="${ey + 41}">wasm32-wasip1 · no network</text>`;
      const cw = (W - 28 - (cols - 1) * 8) / cols;
      crates.slice(0, 10).forEach((c, i) => {
        const x = 14 + (i % cols) * (cw + 8);
        const y = ey + 52 + Math.floor(i / cols) * 34;
        g += `<rect class="chip" x="${x}" y="${y}" width="${cw}" height="26" rx="7"/><text class="ct" x="${x + cw / 2}" y="${y + 17}" text-anchor="middle">${esc(c)}</text>`;
      });
      path = { out: `M${bw / 2} 46H${bw + 56 + bw / 2}V${ey + 20}`, back: `M${bw + 56 + bw / 2} ${ey + 20}V66H${bw / 2}` };
      H = ey + eh + 2;
    }
    g += `<g data-pulses></g>`;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("width", String(W));
    svg.setAttribute("height", String(H));
    svg.innerHTML = g;
  }

  /** A dot that runs out to the engine and back, once per call. */
  function pulse() {
    if (reduced || !svg.isConnected) return;
    const layer = svg.querySelector("[data-pulses]");
    if (!layer || layer.childElementCount > 6) return;
    const ns = "http://www.w3.org/2000/svg";
    const dot = document.createElementNS(ns, "circle");
    dot.setAttribute("r", "4");
    dot.setAttribute("class", "pulse");
    const move = document.createElementNS(ns, "animateMotion");
    move.setAttribute("dur", "1.1s");
    move.setAttribute("fill", "freeze");
    move.setAttribute("path", `${path.out}${path.back.replace(/^M/, "L")}`);
    dot.append(move);
    layer.append(dot);
    (move as unknown as { beginElement(): void }).beginElement();
    setTimeout(() => dot.remove(), 1200);
  }

  // Resource Timing knows what the engine cost on the wire: encodedBodySize is the bytes as sent
  // (brotli on the real site), decodedBodySize the module after decompression. The engine's worker
  // fetched it, so the entry comes from the worker (engineEntry). On the last try, a number the
  // browser did not report shows as a dash rather than an ellipsis forever.
  const sizes = (last: boolean) => {
    const entry = engineEntry();
    if (entry?.encodedBodySize) {
      const compressed = entry.encodedBodySize < entry.decodedBodySize;
      set("size", kb(entry.encodedBodySize), compressed ? `Compressed over the network: ${Math.round((100 * entry.encodedBodySize) / entry.decodedBodySize)}% of the module’s size` : "Sent uncompressed");
    } else if (entry && entry.transferSize === 0 && entry.decodedBodySize) set("size", "cached", "From this browser’s cache");
    else if (last) set("size", "–", "This browser did not report the transfer");
    if (entry?.decodedBodySize) set("decoded", kb(entry.decodedBodySize));
    else if (last) set("decoded", "–", "This browser did not report the module’s size");
  };
  // The panel describes fsci-web.wasm, so it counts that engine's calls; the overview's gallery
  // runs on fsci-live.wasm, an engine of its own, and its calls are not this engine's.
  const tick = () => {
    set("calls", fmt(stats.web.calls), "Engine calls this page has made so far");
    set("ms", `${fmt(stats.web.ms, 1)} ms`);
    set("load", `${fmt(stats.web.loadMs, 0)} ms`);
  };
  draw();
  sizes(false);
  tick();
  onCall((engine) => {
    if (engine !== "web") return;
    tick();
    pulse();
  });
  new ResizeObserver(() => {
    if (Math.abs(plot.clientWidth - width) > 1) draw();
  }).observe(plot);
  // The timing entry can land a moment after the module compiles.
  setTimeout(() => sizes(true), 1500);
}
