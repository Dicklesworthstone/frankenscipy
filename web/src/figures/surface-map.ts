/**
 * The module map with its lookup: one square per public SciPy name, drawn again here at the width it
 * is shown. Searching lights the matching squares and lists the first few; the key lights a status;
 * pointing at a square names it, and selecting one opens its card.
 */
import { recorded } from "../client/data";
import { $, $$, clamp, fmt } from "./lib";
import { byModule, cellAt, cellXY, esc, mosaic, STATUS, type Block, type Mosaic, type Row, type Status, type Symbols } from "./_surface-symbols";
import { describe, finder } from "./surface-lookup";

const SHOW = 6;
const KEYED: Record<Status, (n: string) => string> = {
  c: (n) => `${n} names compared against a live SciPy, lit on the map.`,
  r: (n) => `${n} more names implemented in Rust, lit on the map.`,
  m: (n) => `The ${n} names without a Rust item, each with the census’s note:`,
  n: (n) => `${n} names the census sets aside as not applicable to Rust:`,
};

export default async function mount(root: HTMLElement) {
  const chart = $(root, "[data-chart]");
  const svg = $<SVGSVGElement>(chart, "svg");
  const tip = $(root, "[data-tip]");
  const card = $(root, "[data-card]");
  const input = $<HTMLInputElement>(root, "[data-q]");
  const results = $(root, "[data-results]");
  const keys = $$<HTMLButtonElement>(root, "[data-st]");
  const chips = $$<HTMLButtonElement>(root, "[data-chip]");
  const s = await recorded<Symbols>("surface-symbols");
  const order = byModule(s);
  const all = order.flat();
  const find = finder(s, all);
  const at = new Map<Row, [Block, number]>();
  let m: Mosaic;
  let lit: Row[] = [];
  let held: Row | null = null;
  let hover: Row | null = null;

  const cell = (r: Row, cls: string, pad: number) => {
    const [b, j] = at.get(r)!;
    const [x, y] = cellXY(m, b, j);
    const w = m.pitch - 2 + 2 * pad;
    return `<rect class="${cls} ${r[2]}" x="${x - pad}" y="${y - pad}" width="${w}" height="${w}" rx="${pad ? 3 : 1.5}"/>`;
  };
  function paint() {
    svg.classList.toggle("dim", lit.length > 0);
    svg.querySelector(".cv-lit")!.innerHTML = lit.map((r) => cell(r, "hit", 0)).join("");
  }
  function ring() {
    svg.querySelector(".cv-ring")!.innerHTML = [...new Set([held, hover])]
      .filter((r): r is Row => !!r)
      .map((r) => cell(r, "ring", 2.5))
      .join("");
  }
  /** The width the map was last drawn at, as the resize observer reads it. */
  let width = 0;
  function draw() {
    // Read before the map is written: reading after would lay the page out again just for this.
    width = Math.round(chart.clientWidth);
    m = mosaic(s, Math.max(280, width));
    at.clear();
    for (const b of m.blocks) order[b.m]!.forEach((r, j) => at.set(r, [b, j]));
    svg.setAttribute("viewBox", `0 0 ${m.width} ${m.height}`);
    svg.innerHTML = `${m.svg}<g class="cv-lit"></g><g class="cv-ring"></g>`;
    paint();
    ring();
    if (held) place(held);
  }

  /* ---------- The lookup ---------- */
  function show(rows: Row[], what: string, list: boolean) {
    lit = rows;
    paint();
    results.hidden = !what;
    const shown = list ? rows.slice(0, SHOW) : [];
    results.innerHTML = what
      ? `<p class="lk-count">${what}</p>${shown.length ? `<ol class="lk-list">${shown.map((r) => `<li class="lk-row ${r[2]}" data-row="${all.indexOf(r)}">${describe(s, r)}</li>`).join("")}</ol>` : ""}`
      : "";
  }
  function press(on: HTMLButtonElement | null) {
    for (const b of [...keys, ...chips]) b.setAttribute("aria-pressed", String(b === on));
  }
  function search(raw: string) {
    const q = raw.trim();
    if (!q) return show([], "", false);
    const hits = find(q);
    const n = hits.length;
    show(
      hits,
      n
        ? `${fmt(n)} ${n === 1 ? "name matches" : "names match"} “${esc(q)}”${n > SHOW ? `: all lit on the map, the first ${SHOW} listed` : n > 1 ? ", lit on the map" : ""}.`
        : `No public SciPy name matches “${esc(q)}”.`,
      true,
    );
  }
  input.disabled = false;
  input.addEventListener("input", () => {
    press(null);
    search(input.value);
  });
  for (const chip of chips) {
    chip.disabled = false;
    chip.addEventListener("click", () => {
      input.value = chip.dataset.chip!;
      press(chip);
      search(input.value);
    });
  }
  for (const key of keys) {
    key.disabled = false;
    key.addEventListener("click", () => {
      const st = key.dataset.st as Status;
      const on = key.getAttribute("aria-pressed") !== "true";
      press(on ? key : null);
      input.value = "";
      if (!on) return show([], "", false);
      const rows = all.filter((r) => r[2] === st);
      show(rows, KEYED[st](fmt(rows.length)), st === "m" || st === "n");
    });
  }
  results.addEventListener("pointerover", (e) => {
    const li = (e.target as HTMLElement).closest<HTMLElement>("[data-row]");
    const r = li ? all[Number(li.dataset.row)]! : null;
    if (r === hover) return;
    hover = r;
    ring();
  });
  results.addEventListener("pointerleave", () => {
    hover = null;
    ring();
  });

  /* ---------- Pointing and selecting ---------- */
  const rowAt = (e: MouseEvent) => {
    const box = svg.getBoundingClientRect();
    const hit = cellAt(m, ((e.clientX - box.left) * m.width) / box.width, ((e.clientY - box.top) * m.height) / box.height);
    return hit ? order[hit.block.m]![hit.j]! : null;
  };
  let tipHtml = "";
  svg.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") return;
    const r = rowAt(e);
    if (r !== hover) {
      hover = r;
      ring();
    }
    if (!r || r === held) return void (tip.hidden = true);
    // Rebuilt only when the name under the pointer changes; moves within one square only place it.
    const html = `<b>${esc(r[1])}</b><span class="${r[2]}">${esc(STATUS[r[2]].short)}</span>`;
    if (html !== tipHtml) {
      tip.innerHTML = html;
      tipHtml = html;
    }
    tip.hidden = false;
    const box = chart.getBoundingClientRect();
    tip.style.left = `${clamp(e.clientX - box.left + 14, 4, box.width - tip.offsetWidth - 4)}px`;
    tip.style.top = `${Math.max(4, e.clientY - box.top - tip.offsetHeight - 12)}px`;
  });
  svg.addEventListener("pointerleave", () => {
    hover = null;
    ring();
    tip.hidden = true;
  });
  function place(r: Row) {
    const [b, j] = at.get(r)!;
    const [x, y] = cellXY(m, b, j);
    const k = svg.getBoundingClientRect().width / m.width || 1;
    const w = card.offsetWidth;
    const h = card.offsetHeight;
    const cw = chart.clientWidth;
    let left = (x + m.pitch + 10) * k;
    if (left + w > cw) left = x * k - w - 10;
    card.style.left = `${clamp(left, 0, Math.max(0, cw - w))}px`;
    card.style.top = `${clamp(y * k - 12, 0, Math.max(0, chart.clientHeight - h))}px`;
  }
  function open(r: Row | null) {
    held = r;
    ring();
    tip.hidden = true;
    if (!r) return void (card.hidden = true);
    card.innerHTML = `<button type="button" class="cv-x" aria-label="Close" data-x>×</button>${describe(s, r, 3)}`;
    card.hidden = false;
    place(r);
  }
  svg.addEventListener("click", (e) => open(rowAt(e)));
  card.addEventListener("click", (e) => {
    if ((e.target as HTMLElement).closest("[data-x]")) open(null);
  });
  root.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && held) open(null);
  });

  new ResizeObserver(() => {
    if (!svg.isConnected) return;
    if (Math.round(chart.clientWidth) === width) return;
    draw();
  }).observe(chart);
  draw();
}
