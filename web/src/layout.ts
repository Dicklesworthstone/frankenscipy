import { icon } from "./parts";

export const origin = "https://frankenscipy.com";
/** Where this build is served. Link previews are fetched from here; the canonical address is always `origin`. */
export const host = process.env.SITE_ORIGIN?.replace(/\/$/, "") || origin;
export const repo = "https://github.com/Dicklesworthstone/frankenscipy";
export const readmeUrl = `${repo}#readme`;
export const cratesUrl = "https://crates.io/search?q=fsci";
/** A file in the repository, as a link to it on GitHub. */
export const blob = (path: string, line?: number) => `${repo}/blob/main/${path}${line ? `#L${line}` : ""}`;

export const escape = (s: string) =>
  s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

/**
 * The mark: a matrix's brackets around a damped wave, stroked along viridis. site.js advances the
 * wave's phase as the page scrolls; without scripts it holds still.
 */
let marks = 0;
export function mark() {
  const id = `mk${marks++}`;
  // The resting wave, drawn here so the mark is complete before any script runs.
  const pts: string[] = [];
  for (let i = 0; i <= 24; i++) {
    const x = 9.5 + (21 * i) / 24;
    const y = 16 - 7.2 * Math.exp(-i / 16) * Math.cos(i * 0.62);
    pts.push(`${i ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)}`);
  }
  // The span is the brand's flex item and the drawing sits in it, so that the drawing, not being a
  // flex item, is a relayout boundary (site.css .mark svg): the wave's new path on a scroll frame
  // then lays out the drawing alone instead of the whole page.
  return `<span class="mark" aria-hidden="true"><svg viewBox="0 0 40 32"><defs><linearGradient id="${id}" x1="0" x2="1"><stop offset="0" stop-color="#3b6fb6"/><stop offset=".45" stop-color="#22a884"/><stop offset=".8" stop-color="#9ad93a"/><stop offset="1" stop-color="#fde725"/></linearGradient></defs><path class="br" d="M7.5 4.5H4v23h3.5M32.5 4.5H36v23h-3.5"/><path class="wv" data-wave stroke="url(#${id})" d="${pts.join("")}"/></svg></span>`;
}

export interface Shell {
  title: string;
  path: string;
  body: string;
  description?: string;
  /** The middle of the header: the chapters of the home page, or the site's sections. */
  nav?: string;
  head?: string;
  solid?: boolean;
  /** The id the page opens at: a chapter's own page is the whole site, scrolled to the chapter. */
  start?: string;
  share: { src: string; wide?: string; alt: string };
  /** The address a file from static/ ("/site.css") is served at. */
  version: (file: string) => string;
  /** The release on crates.io, shown in the footer. */
  release: string;
  /** What the footer says about this build: the chapters, the commit and the engine. */
  footer?: Footer;
  /**
   * The addresses of the font files the page draws with (build.ts names them by content hash),
   * preloaded in this order. A face the page needs only later, such as the Greek of a figure
   * further down, is then loaded before its first glyph is drawn, and the browser draws it at once,
   * rather than in a fallback face first and laying out the whole page again when it arrives.
   */
  fonts: readonly string[];
}

export interface Footer {
  chapters: [id: string, label: string, colour: string][];
  commit: string;
  date: string;
  /** The engine's size as sent, compressed with brotli. */
  engineKB: number;
}

export const tagline =
  "FrankenSciPy is SciPy rebuilt from scratch in safe Rust: linear algebra, sparse matrices, optimization, integration, special functions, statistics and signal processing in 19 crates, tested against a live SciPy, with a certificate on every dense solve.";

const site = (path: string) =>
  [
    ["/", "Overview"],
    [readmeUrl, "README"],
    [cratesUrl, "crates.io"],
  ]
    .map(([to, label]) => `<a href="${to}"${path === to ? ' aria-current="page"' : ""}><span class="joint" aria-hidden="true"></span>${label}</a>`)
    .join("");

export function shell(o: Shell) {
  const description = o.description ?? tagline;
  const full = o.path === "/" ? o.title : `${o.title} · FrankenSciPy`;
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><meta name="theme-color" content="#05080c"><title>${escape(full)}</title><meta name="description" content="${escape(description)}">${o.path === "/404/" ? '<meta name="robots" content="noindex">' : `<link rel="canonical" href="${origin + o.path}">`}<meta property="og:type" content="website"><meta property="og:site_name" content="FrankenSciPy"><meta property="og:title" content="${escape(full)}"><meta property="og:description" content="${escape(description)}"><meta property="og:url" content="${host + o.path}"><meta property="og:image" content="${host + o.share.src}"><meta property="og:image:type" content="image/jpeg"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta property="og:image:alt" content="${escape(o.share.alt)}"><meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="${escape(full)}"><meta name="twitter:description" content="${escape(description)}"><meta name="twitter:image" content="${host + (o.share.wide ?? o.share.src)}"><meta name="twitter:image:alt" content="${escape(o.share.alt)}"><link rel="icon" href="/icon.svg" type="image/svg+xml">${o.fonts.map((f) => `<link rel="preload" href="${f}" as="font" type="font/woff2" crossorigin>`).join("")}<link rel="stylesheet" href="${o.version("/site.css")}">${o.head ?? ""}<script type="module" src="${o.version("/site.js")}"></script></head>
<body class="${o.solid ? "solid" : ""}"${o.start ? ` data-start="${o.start}"` : ""}><a class="skip" href="#${o.start ?? "main"}">Skip to content</a><header class="top"><div class="bar"><a href="/" class="brand" aria-label="FrankenSciPy, home">${mark()}FrankenSciPy</a><nav class="chapters" aria-label="${o.nav ? "Chapters" : "Site"}">${o.nav ?? site(o.path)}</nav><div class="tools"><a class="btn sm ghost crates" href="${cratesUrl}">${icon("crate")}crates.io</a><a class="btn go sm" href="${repo}">GitHub${icon("out")}</a><details class="menu"><summary aria-label="Menu">${icon("menu")}</summary><nav aria-label="Menu">${o.nav ? o.nav + site("") : site(o.path)}<a class="btn go" href="${repo}">GitHub${icon("out")}</a></nav></details></div></div><span class="progress" aria-hidden="true"><i></i></span></header>
<main id="main">${o.body}</main>${footer(o)}</body></html>`;
}

function footer(o: Shell) {
  const f = o.footer;
  const links: [string, string][] = [
    [readmeUrl, "README"],
    [`${repo}/blob/main/CHANGELOG.md`, "Changelog"],
    [cratesUrl, "crates.io"],
    [`${repo}/issues`, "Issues"],
    [repo, "GitHub"],
  ];
  return `<footer class="end"><div class="wrap end-grid">
<div class="end-brand"><a href="/" class="brand">${mark()}FrankenSciPy</a><p>SciPy’s math in safe Rust, checked against a live SciPy. Version ${escape(o.release)} on crates.io, MIT with the OpenAI/Anthropic rider.</p></div>
${f ? `<nav class="end-col" aria-label="Chapter pages"><p class="micro">Chapters</p><ul>${f.chapters.map(([id, label, colour]) => `<li><a href="/${id}/" style="--chapter:${colour}"><span class="joint" aria-hidden="true"></span>${escape(label)}</a></li>`).join("")}</ul></nav>` : ""}
<nav class="end-col" aria-label="Project"><p class="micro">Project</p><ul>${links.map(([to, label]) => `<li><a href="${to}">${label}</a></li>`).join("")}</ul></nav>
${f ? `<div class="end-col end-build"><p class="micro">This build</p><dl><div><dt>Commit</dt><dd><a href="${repo}/commit/${f.commit}">${escape(f.commit)}</a></dd></div><div><dt>Built</dt><dd>${escape(f.date)}</dd></div><div><dt>Engine</dt><dd>${f.engineKB} KB, ten crates</dd></div><div><dt>Oracle</dt><dd>SciPy 1.17.1</dd></div></dl></div>` : ""}
</div></footer>`;
}
