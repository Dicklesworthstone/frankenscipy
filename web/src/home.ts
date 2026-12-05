import { casp, renderCasp } from "./chapters/casp";
import { hero } from "./chapters/hero";
import { renderOverview } from "./chapters/overview";
import { ports, renderPorts } from "./chapters/ports";
import { proof, renderProof } from "./chapters/proof";
import { renderSafety, safety } from "./chapters/safety";
import { renderSpeed, speed } from "./chapters/speed";
import { renderStart, start } from "./chapters/start";
import { renderSurface, surface } from "./chapters/surface";
import { facts, grouped } from "./data";
import { readmeUrl, repo } from "./layout";
import { icon, title, type Chapter } from "./parts";

/** With ONLY=<chapter id>, the page holds the hero and that chapter alone (see build.ts). */
export const only = process.env.ONLY;

/** The chapters in reading order, each with its renderer. */
const parts: [Chapter, () => string][] = [
  [surface, renderSurface],
  [proof, renderProof],
  [casp, renderCasp],
  [ports, renderPorts],
  [safety, renderSafety],
  [speed, renderSpeed],
  [start, renderStart],
];
export const chapters = parts.map(([c]) => c);

export const homeNav = chapters
  .map((c) => `<a href="#${c.id}" data-spy="${c.id}" style="--chapter:${c.colour}"><span class="joint" aria-hidden="true"></span>${c.short}</a>`)
  .join("");

const close = () => `
<section class="libcta" aria-labelledby="close-title"><div class="lattice" aria-hidden="true"></div><div class="wrap"><div class="reveal">
<p class="kick"><span class="joint on" aria-hidden="true"></span>Open source · version ${facts.version}</p>
<h2 class="d2" id="close-title">${title("Read the code. *Run the tests.*")}</h2>
<p class="lede">Everything on this page can be checked from a clone: the ${grouped(facts.diffFiles)} differential tests, the ${grouped(facts.toleranceContracts)} tolerance contracts, the census of SciPy’s public names and the CASP calibration corpus. The README separates what is implemented from what is planned, and lists the places where FrankenSciPy is still slower than SciPy. Bug reports with a failing input are the most useful thing you can send.</p>
<pre class="install"><code>git clone ${repo}
cd frankenscipy
cargo test -p fsci-conformance   <span class="c"># the live-SciPy tests need SciPy 1.17.1 and NumPy 2.4.3</span></code></pre>
<div class="cta"><a class="btn go" href="${repo}">${icon("star")}Star on GitHub</a><a class="btn" href="${readmeUrl}">Read the README${icon("right")}</a><a class="btn" href="${repo}/issues">Report a bug${icon("out")}</a></div></div></div></section>`;

export function home() {
  const shown = only ? parts.filter(([c]) => c.id === only) : parts;
  if (only && !shown.length) throw Error(`ONLY=${only} names no chapter; have ${chapters.map((c) => c.id).join(", ")}`);
  // The overview links into every chapter, so a one-chapter build leaves it out.
  return hero() + (only ? "" : renderOverview()) + shown.map(([, render]) => render()).join("") + close();
}
