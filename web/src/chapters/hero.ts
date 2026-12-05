import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { census, facts, grouped } from "../data";
import { families, ridge, ridgeTone, scaleFor, VIEW } from "../figures/_ridges";
import { viridis } from "../figures/lib";
import { escape, repo } from "../layout";
import { copy, embed, icon, seg } from "../parts";

const dataDir = resolve(import.meta.dir, "../../static/data");

/** SciPy's recorded Bessel functions, drawn into the page so the hero is whole before any script runs. */
function poster() {
  const rec = JSON.parse(readFileSync(join(dataDir, "hero-jv.json"), "utf8"));
  const bytes = Buffer.from(rec.values, "base64");
  const values = new Float64Array(bytes.buffer, bytes.byteOffset, bytes.length / 8);
  const n = rec.params.length;
  const cols = rec.xs.length;
  const scale = scaleFor(values);
  let paths = "";
  for (let i = 0; i < n; i++) {
    const { line, fill } = ridge(values, i, n, cols, scale, 4);
    paths += `<g class="rg" data-i="${i}" style="--c:${viridis(ridgeTone(i, n))};--d:${(i * 0.045).toFixed(3)}s"><path class="rf" d="${fill}"/><path class="rl" pathLength="1" d="${line}"/></g>`;
  }
  return paths;
}

export const hero = () => {
  const total = census.total;
  const fam = families[0]!;
  return `
<section class="hero" aria-labelledby="hero-title" id="fig-hero" data-fig="hero">
<div class="hero-grid wrap">
<div class="hero-copy"><p class="pill"><span class="joint on" aria-hidden="true"></span>SciPy, rebuilt in Rust<i></i>${facts.crates} crates<span class="pill-more"><i></i>v${facts.version} on crates.io</span></p>
<h1 class="d1" id="hero-title"><span>SciPy’s math,</span> <span><em class="g">without the Python</em>.</span></h1>
<p class="lede">SciPy rebuilt from scratch in safe Rust: ${grouped(total.real)} of its ${grouped(total.applicable)} public functions and classes, ${grouped(total.compared)} of them checked against a live SciPy. Every dense solve tells you which algorithm ran, and why.</p>
<div class="cta"><a class="btn go" href="#surface">See what it covers${icon("down")}</a><a class="btn" href="${repo}">${icon("star")}Star on GitHub</a></div>
<p class="install-chip"><code>cargo add fsci-linalg fsci-stats</code><button type="button" class="copy" data-copy="cargo add fsci-linalg fsci-stats" aria-label="Copy the cargo command">${icon("copy")}<span>Copy</span></button></p></div>
<div class="ridges"><svg viewBox="0 0 ${VIEW.w} ${VIEW.h}" role="img" aria-label="Twenty Bessel functions J of order 0 to 19, stacked as ridges from back to front, coloured along viridis.">${poster()}</svg><p class="ridge-live"><i aria-hidden="true"></i><span data-source>SciPy 1.17.1, as recorded</span></p><div class="ridge-pin num" data-pin aria-hidden="true" hidden></div><p class="ridge-tip num" data-tip hidden></p><button type="button" class="ridge-pause" data-flow aria-pressed="false" aria-label="Pause the flowing ridges" hidden><span class="on">${icon("pause")}</span><span class="off">${icon("play")}</span></button></div>
</div>
<div class="wrap console-wrap"><div class="console">
<div class="console-pick"><p class="micro">Pick a function</p>${seg(
    "family",
    "Function",
    families.map((f) => [f.id, f.label]),
    fam.id,
  )}<p class="ridge-cap" data-cap>${escape(fam.about)}: 20 ridges of 300 points.</p></div>
<div class="console-call"><p class="micro">The same call, twice</p><p class="call"><span class="lang py"><i></i>SciPy</span><code data-py>${escape(fam.py)}</code></p><p class="call"><span class="lang rs"><i></i>Rust</span><code data-rs>${escape(fam.rs)}</code></p></div>
<div class="console-out" aria-live="polite"><p class="tally"><b data-n="gap">–</b> largest difference from SciPy 1.17.1 over <span data-n="total">6,000</span> values</p><div class="ulpbar" aria-hidden="true"><i data-bar="0"></i><i data-bar="4"></i><i data-bar="256"></i><i data-bar="more"></i></div><p class="ulpkeys"><span class="k0"><b data-k="0">–</b> same bits</span><span class="k4"><b data-k="4">–</b> ≤ 4 ulp</span><span class="k256"><b data-k="256">–</b> ≤ 256 ulp</span><span class="kmore"><b data-k="more">–</b> more</span></p><p class="engine-line" data-engine>Drawn from SciPy’s recorded values. Starting ${escape(fam.crate)}…</p></div>
</div>
<p class="console-note">The ridges drift through fractional orders and pause on whole ones, where every value sits beside SciPy 1.17.1’s, recorded when this page was built. Point at a ridge to read it. An ulp is one step between neighbouring doubles.</p>
${embed("hero", families.map(({ id, label, crate, py, rs, about }) => ({ id, label, crate, py, rs, about })))}</div>
</section>
<div class="wrap"><ul class="stats">${stats()
    .map(([n, label, note, to]) => `<li><a href="${to}"><b>${n}</b><strong>${escape(label)}</strong><span>${copy(note)}</span></a></li>`)
    .join("")}</ul></div>`;
};

const stats = (): [string, string, string, string][] => [
  [grouped(census.total.real), `of ${grouped(census.total.applicable)} SciPy names`, `Have a real Rust implementation, across ${census.modules.length} SciPy modules.`, "#map"],
  [grouped(facts.diffFiles), "differential test files", "Each starts a live SciPy, sends it the same inputs and compares.", "#diff"],
  [grouped(facts.toleranceContracts), "tolerance contracts", "Named in the tests. CI fails if any one is loosened.", "#ratchet"],
  [grouped(facts.tests), "#[test] functions", `Inline and integration tests across all ${facts.crates} crates.`, "#start"],
  ["0", "lines of unsafe", "`forbid(unsafe_code)` in every crate. No FFI to BLAS or LAPACK.", "#safety"],
];
