/**
 * A worked example of the tolerance ratchet: set the scaled-Bessel test's tolerance and see what
 * tolerance_lint prints, with or without --write-baseline. The comparison is the binary's own:
 * looser than the baseline is a violation; tighter is reported and adopted on --write-baseline.
 */
import { $, embedded, range, seg } from "./lib";
import { histogram } from "./_proof-draw";

/** Rust's `{:e}` for these values: 5e-8, 1e-6, 3.1622776601683795e-7. */
const rustE = (v: number) => {
  const [m, e] = v.toExponential().split("e");
  return `${m}e${Number(e)}`;
};
/** The literal a contributor would type. */
const literal = (v: number) => {
  const [m, e] = v.toExponential(1).split("e");
  return `${m}e${Number(e)}`;
};

export default function mount(root: HTMLElement) {
  const { base, choices, file, name, decades, colours } = embedded<{
    base: number;
    choices: number[];
    file: string;
    name: string;
    decades: [number, number][];
    colours: string[];
  }>(root, "proof-ratchet");
  const fromSlider = (i: number) => choices[Math.round(i)] ?? base;
  const term = $(root, "[data-term]");
  const constant = $(root, "[data-tol]");
  const hist = $<SVGSVGElement>(root, "[data-hist]");
  let value = base;
  let cmd = "lint";

  /** The width the histogram was last drawn at, as the resize observer reads it. */
  let width = 0;
  /** The histogram, with a pin on the decade the example's tolerance now sits in. */
  const drawHist = () => {
    if (!hist.isConnected) return;
    width = Math.round(hist.parentElement!.clientWidth);
    const w = Math.max(260, width);
    const h = histogram(decades, colours, w, Math.floor(Math.log10(value) + 1e-12), name);
    hist.setAttribute("viewBox", `0 0 ${w} ${h.height}`);
    hist.innerHTML = h.svg;
  };
  // Redrawn when the width changes; height changes (the drawing's own) need nothing. The first
  // report finds the width the mount drew at.
  new ResizeObserver(() => {
    if (Math.round(hist.parentElement!.clientWidth) === width) return;
    drawHist();
  }).observe(hist.parentElement!);

  const paint = () => {
    drawHist();
    constant.textContent = literal(value);
    const lines: string[] = [];
    let code = 0;
    const tag = `${file}:${name} ${rustE(base)} -> ${rustE(value)}`;
    if (cmd === "lint") {
      lines.push(`<span class="c">$ tolerance_lint</span>`, `<span class="c"># the lines about ${name}</span>`);
      if (value > base) {
        lines.push(`<span class="bad">LOOSENED  ${tag}</span>`, `<span class="bad">FAIL: 1 harness tolerance violation(s): loosening or unanchored contracts in tests/diff_*.rs — see the report above</span>`);
        code = 1;
      } else if (value < base) {
        lines.push(`<span class="good">tightened: ${tag} (adopt with --write-baseline)</span>`);
      } else {
        lines.push("(nothing: the contract matches its baseline)");
      }
    } else {
      lines.push(`<span class="c">$ tolerance_lint --write-baseline</span>`);
      if (value > base) {
        lines.push(
          `<span class="bad">loosened: ${tag}</span>`,
          `<span class="bad">REFUSING to write baseline: 1 tolerance(s) loosened. Loosening a tolerance contract requires hand-editing fixtures/tolerance_baseline.json in the same commit so reviewers can grep for it.</span>`,
        );
        code = 1;
      } else {
        lines.push(value < base ? `<span class="good">baseline written: ${name} is now ${rustE(value)}</span>` : "baseline written: this contract is unchanged");
      }
    }
    lines.push(
      code
        ? `<span class="bad">exit 1</span> · CI gate G9 fails`
        : `<span class="good">no violation from ${name}</span>${value < base ? " · tightening always passes" : ""}`,
    );
    term.innerHTML = lines.join("\n");
    root.dataset.verdict = code ? "fail" : value < base ? "tight" : "same";
  };

  range(root, "tol", (l) => rustE(fromSlider(l)), (l) => {
    value = fromSlider(l);
    paint();
  });
  seg(root, "cmd", (v) => {
    cmd = v;
    paint();
  });
  paint();
}
