/**
 * Builds the static site into out/: the home page, one page per chapter (the same document opened
 * at that chapter, with its own title and share card), the 404 page, the engine and the recorded
 * data, every asset content-hashed.
 *
 *   bun src/build.ts                 everything
 *   ONLY=casp bun src/build.ts       the hero and one chapter, for working on that chapter alone
 *   OUT_DIR=out-casp                 another output directory, so two builds don't clear each other's
 *   ENGINE_DIST=engine/dist-casp     another build of fsci-web.wasm (engine/build.sh's DIST)
 *   LIVE_DIST=engine/dist-heat       another build of the gallery's fsci-live.wasm (engine/build.sh's
 *                                    LIVE_DIST); ENGINE_DIST when unset
 */
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { brotliCompressSync, constants } from "node:zlib";
import { facts } from "./data";
import { chapters, home, homeNav, only } from "./home";
import { origin, shell, type Shell } from "./layout";
import { heldRules, icon } from "./parts";

const root = resolve(import.meta.dir, "..");
const out = resolve(root, process.env.OUT_DIR ?? "out");
rmSync(out, { recursive: true, force: true });

function emit(path: string, data: string | Uint8Array) {
  const dest = join(out, path);
  mkdirSync(dirname(dest), { recursive: true });
  writeFileSync(dest, data);
}
const hash = (data: string | Uint8Array) => Bun.hash(data).toString(16).padStart(16, "0").slice(0, 10);

/* ---------- The engines ---------- */
// Built by `bun run wasm` (engine/build.sh): fsci-web.wasm, the hero's and the chapters', and
// fsci-live.wasm, the overview's live gallery. Content-hashed so that a deploy never mixes two
// versions, and each beside a copy compressed with brotli at its highest setting, which worker.js
// serves to browsers that accept it: smaller than the compression a CDN applies on the fly, and the
// size the page reports is the size that is sent.
const engines = resolve(root, process.env.ENGINE_DIST ?? "engine/dist");
const liveEngines = process.env.LIVE_DIST ? resolve(root, process.env.LIVE_DIST) : engines;
function engine(dir: string, name: string) {
  const file = join(dir, `${name}.wasm`);
  if (!existsSync(file)) throw Error(`${file} is missing: run \`bun run wasm\` first.`);
  const bytes = readFileSync(file);
  const path = `/wasm/${name}.${hash(bytes)}.wasm`;
  emit(path, bytes);
  const br = brotliCompressSync(bytes);
  emit(`${path}.br`, br);
  return { path, bytes, br };
}
const { path: wasm, bytes: wasmBytes, br: wasmBr } = engine(engines, "fsci-web");
const live = engine(liveEngines, "fsci-live");

/* ---------- Recorded data ---------- */
// tools/record.py writes what SciPy returned for the figures' inputs; each file is fetched by name.
const dataDir = join(root, "static/data");
const data: Record<string, string> = {};
for (const file of existsSync(dataDir) ? readdirSync(dataDir).filter((f) => f.endsWith(".json")) : []) {
  const bytes = readFileSync(join(dataDir, file));
  const name = file.slice(0, -5);
  data[name] = `/data/${name}.${hash(bytes)}.json`;
  emit(data[name]!, bytes);
}

/* ---------- Styles ---------- */
// The page is rendered first, since its figures say how much room their drawings need (`hold`).
const body = home();
// The shared components, then one file per chapter, so that chapters can be written independently,
// then the room the figures hold for their drawings. The files go in order of their names without
// ".css", so that a shared file comes before its own "-<part>" files (00c-live before
// 00c-live-svd, where "00c-live.css" would sort after them, "." being above "-"): a part's rule
// then wins over the shared one it overrides at equal specificity.
const styles = join(root, "src/styles");
const css = [
  readFileSync(join(root, "static/home.css"), "utf8"),
  ...readdirSync(styles)
    .filter((f) => f.endsWith(".css"))
    .map((f) => f.slice(0, -4))
    .sort()
    .map((name) => `/* ---------- ${name}.css ---------- */\n` + readFileSync(join(styles, `${name}.css`), "utf8")),
  `/* ---------- Room held for drawings (parts.ts hold) ---------- */\n${heldRules()}`,
].join("\n");
const homeCss = `/home.${hash(css)}.css`;
emit(homeCss, css);

/* ---------- Fonts ---------- */
/**
 * The page's fonts, as static/site.css declares them: Inter and JetBrains Mono, variable, each in
 * its latin and its Greek subset (unicode-range), copied from @fontsource-variable. The home
 * and chapter pages draw with all four and preload them: on a phone the mono face's Greek is first
 * drawn only in the live gallery, long after load, and a face that arrived then would make the
 * browser lay out the whole page again (the 404 page preloads inter-latin alone). Each is served
 * under its content hash, as everything kept for a year is, so a new release of a font is a new
 * address; site.css is written out naming those addresses.
 */
const fonts = [
  ["inter-latin", "inter", "inter-latin-opsz-normal"],
  ["mono-latin", "jetbrains-mono", "jetbrains-mono-latin-wght-normal"],
  ["inter-greek", "inter", "inter-greek-opsz-normal"],
  ["mono-greek", "jetbrains-mono", "jetbrains-mono-greek-wght-normal"],
] as const;
const fontPath: Record<string, string> = {};
let siteCss = readFileSync(join(root, "static/site.css"), "utf8");
for (const [font, pkg, file] of fonts) {
  const dir = join(root, "node_modules/@fontsource-variable", pkg);
  const bytes = readFileSync(join(dir, "files", `${file}.woff2`));
  fontPath[font] = `/fonts/${font}.${hash(bytes)}.woff2`;
  emit(fontPath[font]!, bytes);
  if (!existsSync(join(out, `fonts/${pkg}-license.txt`))) emit(`fonts/${pkg}-license.txt`, readFileSync(join(dir, "LICENSE")));
  const named = `url(/fonts/${font}.woff2)`;
  if (!siteCss.includes(named)) throw Error(`static/site.css does not load ${named}`);
  siteCss = siteCss.replaceAll(named, `url(${fontPath[font]})`);
}

const versions = new Map<string, string>();
/** Files from static/ as they are served: site.css names the fonts' hashed addresses. */
const served: Record<string, string> = { "/site.css": siteCss };
/**
 * Where a page's file from static/ (site.css, site.js) is served: under /assets/, named by the hash
 * of its bytes, so that a returning reader's browser uses its copy without asking again (the
 * stylesheet holds up the first paint) and a changed file is a new address.
 */
function asset(file: string) {
  if (!versions.has(file)) {
    const bytes = served[file] ?? readFileSync(join(root, "static", file));
    const dot = file.lastIndexOf(".");
    const path = `/assets${file.slice(0, dot)}.${hash(bytes)}${file.slice(dot)}`;
    emit(path, bytes);
    versions.set(file, path);
  }
  return versions.get(file)!;
}

/* ---------- Scripts ---------- */
// Each engine runs in a worker of its own, both from client/engine-worker.ts, a classic script,
// since some browsers took years longer to start module workers. It is bundled first, so the page can be given
// its hashed name.
const workerBundle = await Bun.build({
  entrypoints: [join(root, "src/client/engine-worker.ts")],
  target: "browser",
  format: "iife",
  minify: true,
  naming: "[name]-[hash].[ext]",
});
if (!workerBundle.success || workerBundle.outputs.length !== 1) throw new AggregateError(workerBundle.logs, "The engine's worker did not bundle");
const engineWorker = `/assets/${workerBundle.outputs[0]!.path.replace(/^\.?\//, "")}`;
emit(engineWorker, new Uint8Array(await workerBundle.outputs[0]!.arrayBuffer()));

// Every module in src/figures/ with a default export draws the figure of the same name; lib.ts,
// files whose names start with an underscore, and helpers without a default export are left out.
// With ONLY set, the hero's figures and that chapter's are bundled.
const figureDir = join(root, "src/figures");
const figureNames = readdirSync(figureDir)
  .filter((f) => f.endsWith(".ts") && !f.endsWith(".test.ts") && !f.startsWith("_") && f !== "lib.ts")
  .filter((f) => /^export default /m.test(readFileSync(join(figureDir, f), "utf8")))
  .map((f) => f.slice(0, -3))
  .filter((n) => !only || n === "hero" || n.startsWith("hero-") || n.startsWith(`${only}-`))
  .sort();
const figuresModule = `export const figures = {\n${figureNames
  .map((n) => `  ${JSON.stringify(n)}: () => import(${JSON.stringify(join(figureDir, `${n}.ts`))}),`)
  .join("\n")}\n};\n`;
const bundle = await Bun.build({
  plugins: [
    {
      name: "figures",
      setup(b) {
        b.onResolve({ filter: /^virtual:figures$/ }, () => ({ path: "virtual:figures", namespace: "figures" }));
        b.onLoad({ filter: /.*/, namespace: "figures" }, () => ({ contents: figuresModule, loader: "js" }));
      },
    },
  ],
  entrypoints: [join(root, "src/client/home.ts")],
  target: "browser",
  format: "esm",
  splitting: true,
  minify: true,
  naming: { entry: "[name]-[hash].[ext]", chunk: "[name]-[hash].[ext]" },
  define: {
    FSCI_WEB_WASM: JSON.stringify(wasm),
    FSCI_LIVE_WASM: JSON.stringify(live.path),
    FSCI_ENGINE_WORKER: JSON.stringify(engineWorker),
    FSCI_DATA: JSON.stringify(data),
  },
});
if (!bundle.success) throw new AggregateError(bundle.logs, "The figures did not bundle");
let client = "";
for (const file of bundle.outputs) {
  const path = `/assets/${file.path.replace(/^\.?\//, "")}`;
  if (file.kind === "entry-point") client = path;
  emit(path, new Uint8Array(await file.arrayBuffer()));
}

/* ---------- Pages ---------- */
function share(name: string, alt: string): Shell["share"] {
  const file = (n: string) => {
    const path = `/media/share/${n}.jpg`;
    const disk = join(root, path);
    return existsSync(disk) ? `${path}?v=${hash(readFileSync(disk))}` : undefined;
  };
  return { src: file(name) ?? file("home") ?? "/media/share/home.jpg", wide: file(`${name}-wide`) ?? file("home-wide"), alt };
}
const preload = fonts.map(([name]) => fontPath[name]!);
const js = `<script>document.documentElement.classList.add("js")</script>`;
const head = `${js}<link rel="stylesheet" href="${homeCss}"><link rel="modulepreload" href="${client}"><script type="module" src="${client}" onerror="document.documentElement.classList.remove('js')"></script>`;
// The home page opens on the hero, whose first call needs fsci-web.wasm. Its worker would ask for
// the engine only once the page's scripts have run and the hero's data has come, seconds after a
// slow phone link has gone quiet while the page is laid out. So the download starts as soon as the
// document is parsed, at low priority, behind the stylesheets and fonts; the engine is kept a year
// under its hash, so the worker's own request (engine.ts) is then answered from this browser's
// cache, or joins this download if it is still under way.
const engineEarly = `<script>document.addEventListener("readystatechange",function(){document.readyState==="interactive"&&fetch(${JSON.stringify(wasm)},{priority:"low"}).then(function(r){return r.blob()}).catch(function(){})})</script>`;
const footer: Shell["footer"] = {
  chapters: chapters.map((c) => [c.id, c.label, c.colour]),
  commit: facts.commit,
  date: facts.date,
  engineKB: Math.round(wasmBr.length / 1024),
};
const page = (o: Omit<Shell, "version" | "release">) =>
  emit(`${o.path}index.html`, shell({ ...o, version: asset, release: facts.version, footer }));
const plain = (s: string) => s.replace(/\*|`/g, "").replace(/\[(.+?)\]\(.+?\)/g, "$1");
const homeAlt =
  "Nine outputs from the live gallery hung on a wall: complex Γ in domain colouring, heat on a plate, the Lorenz attractor, a Voronoi diagram, a chirp’s spectrogram, an SVD-compressed photograph, a damped-wave curve fit, a gamma-distribution fit and splines. Headline: SciPy’s math, without the Python.";
/** What each chapter's share card shows beside its headline (src/stills.ts draws them). */
const cardPicture: Record<string, string> = {
  surface: "Every public SciPy name as one square in an isometric block per module, lit where it is compared against a live SciPy.",
  proof: "Special functions as strips of 300 values each, coloured by how many digits agree with SciPy.",
  casp: "A SolveCertificate for a 64 × 64 Wilkinson matrix: the rcond estimate, the posterior, each algorithm’s expected loss, and LU failing before QR answers.",
  ports: "Nelder–Mead’s path down Rosenbrock’s valley from (−1.2, 1) to the minimum at (1, 1), iterate for iterate SciPy’s.",
  safety: "Five bad inputs to a linear solve, each drawn as its matrix and stamped with its typed error.",
  speed: "Each measured win over SciPy as a light trail on a log-scale track from SciPy’s 1× start line.",
  start: "The library crates as an isometric pile sized by lines of source, with fsci-linalg and fsci-stats lifted out and lit.",
};
page({ path: "/", share: share("home", homeAlt), title: "FrankenSciPy · SciPy’s math, without the Python", body, nav: homeNav, head: engineEarly + head, fonts: preload });
for (const c of chapters) {
  const picture = cardPicture[c.id];
  page({
    path: `/${c.id}/`,
    share: share(c.id, `${c.number} ${c.label}: ${plain(c.card?.headline ?? c.title)}${picture ? ` ${picture}` : ""}`),
    title: c.label,
    description: c.blurb,
    body,
    nav: homeNav,
    head,
    start: c.id,
    fonts: preload,
  });
}
emit(
  "404.html",
  shell({
    path: "/404/",
    share: share("home", homeAlt),
    title: "Page not found",
    body: `<section class="missing"><div class="wrap"><p class="kick"><span class="joint on" aria-hidden="true"></span>LinalgError::IncompatibleShapes</p><h1 class="d2">This page is <em class="g">out of bounds</em>.</h1><p class="lede">Nothing at this address. Nothing was changed, and the fix is one step back.</p><div class="cta"><a class="btn go" href="/">Go to the overview${icon("right")}</a></div></div></section>`,
    head: `${js}<link rel="stylesheet" href="${homeCss}">`,
    solid: true,
    fonts: [fontPath["inter-latin"]!],
    version: asset,
    release: facts.version,
    footer,
  }),
);

/* ---------- Files ---------- */
// home.css is part of the hashed stylesheet; site.css and site.js went to /assets/ under their hashes.
cpSync(join(root, "static"), out, {
  recursive: true,
  filter: (from) =>
    !from.endsWith("home.css") && ![join(root, "static", "site.css"), join(root, "static", "site.js")].includes(from) && !from.includes(`${join(root, "static", "data")}`),
});
if (existsSync(join(root, "media"))) cpSync(join(root, "media"), join(out, "media"), { recursive: true });
emit(
  "sitemap.xml",
  `<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${["/", ...chapters.map((c) => `/${c.id}/`)]
    .map((p) => `<url><loc>${origin}${p}</loc></url>`)
    .join("")}</urlset>`,
);
emit("robots.txt", `User-agent: *\nAllow: /\nSitemap: ${origin}/sitemap.xml\n`);
// Scripts, recorded data and drawings each go beside a copy compressed with brotli at its highest
// setting, which worker.js sends to browsers that accept it, as it does the engines: 6-15% smaller
// than the CDN's on-the-fly zstd. The stylesheets are left to the CDN: on a slow phone link a
// smaller home.css finishes ahead of the JetBrains Mono preload, and the first paint, which waits
// for the stylesheets and not the fonts, then sets the mono text in a fallback face first.
let textBytes = 0;
let packedBytes = 0;
for (const path of new Bun.Glob("**/*.{js,json,svg}").scanSync({ cwd: out })) {
  const bytes = readFileSync(join(out, path));
  const br = brotliCompressSync(bytes, { params: { [constants.BROTLI_PARAM_QUALITY]: constants.BROTLI_MAX_QUALITY, [constants.BROTLI_PARAM_SIZE_HINT]: bytes.length } });
  if (br.length >= bytes.length) continue;
  emit(`${path}.br`, br);
  textBytes += bytes.length;
  packedBytes += br.length;
}
// Kept for a year: only addresses whose name carries the hash of their bytes. The fonts' licence
// texts keep plain names, so /fonts/ is kept for its .woff2 files alone.
emit(
  "_headers",
  ["/assets/*", "/fonts/*.woff2", "/wasm/*", "/data/*", "/home.*"].map((p) => `${p}\n  Cache-Control: public, max-age=31536000, immutable\n`).join(""),
);
console.log(
  `Built ${out}${only ? ` (hero + ${only} only)` : ""}: engine ${wasm} (${Math.round(wasmBytes.length / 1024)} KB), gallery engine ${live.path} (${Math.round(live.bytes.length / 1024)} KB, ${Math.round(live.br.length / 1024)} KB brotli), ${Object.keys(data).length} recorded datasets, ${figureNames.length} figures, client ${client}; text ${Math.round(textBytes / 1024)} KB, ${Math.round(packedBytes / 1024)} KB brotli.`,
);
