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
import { brotliCompressSync } from "node:zlib";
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

const versions = new Map<string, string>();
/** A static file's address, with its content hash. */
function asset(file: string) {
  if (!versions.has(file)) versions.set(file, `${file}?v=${hash(readFileSync(join(root, "static", file)))}`);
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
/**
 * The page's fonts, as static/site.css declares them: Inter and JetBrains Mono, variable, each in
 * its latin and its Greek subset (unicode-range), copied from @fontsource-variable below. The home
 * and chapter pages draw with all four and preload them: on a phone the mono face's Greek is first
 * drawn only in the live gallery, long after load, and a face that arrived then would make the
 * browser lay out the whole page again (the 404 page preloads inter-latin alone).
 */
const fonts = [
  ["inter-latin", "inter", "inter-latin-opsz-normal"],
  ["mono-latin", "jetbrains-mono", "jetbrains-mono-latin-wght-normal"],
  ["inter-greek", "inter", "inter-greek-opsz-normal"],
  ["mono-greek", "jetbrains-mono", "jetbrains-mono-greek-wght-normal"],
] as const;
const preload = fonts.map(([name]) => name);
const js = `<script>document.documentElement.classList.add("js")</script>`;
const head = `${js}<link rel="stylesheet" href="${homeCss}"><link rel="modulepreload" href="${client}"><script type="module" src="${client}" onerror="document.documentElement.classList.remove('js')"></script>`;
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
page({ path: "/", share: share("home", homeAlt), title: "FrankenSciPy · SciPy’s math, without the Python", body, nav: homeNav, head, fonts: preload });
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
    version: asset,
    release: facts.version,
    footer,
  }),
);

/* ---------- Files ---------- */
cpSync(join(root, "static"), out, {
  recursive: true,
  filter: (from) => !from.endsWith("home.css") && !from.includes(`${join(root, "static", "data")}`),
});
if (existsSync(join(root, "media"))) cpSync(join(root, "media"), join(out, "media"), { recursive: true });
for (const [font, pkg, file] of fonts) {
  const dir = join(root, "node_modules/@fontsource-variable", pkg);
  emit(`fonts/${font}.woff2`, readFileSync(join(dir, "files", `${file}.woff2`)));
  if (!existsSync(join(out, `fonts/${pkg}-license.txt`))) emit(`fonts/${pkg}-license.txt`, readFileSync(join(dir, "LICENSE")));
}
emit(
  "sitemap.xml",
  `<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${["/", ...chapters.map((c) => `/${c.id}/`)]
    .map((p) => `<url><loc>${origin}${p}</loc></url>`)
    .join("")}</urlset>`,
);
emit("robots.txt", `User-agent: *\nAllow: /\nSitemap: ${origin}/sitemap.xml\n`);
emit(
  "_headers",
  ["/assets/*", "/fonts/*", "/wasm/*", "/data/*", "/home.*"].map((p) => `${p}\n  Cache-Control: public, max-age=31536000, immutable\n`).join(""),
);
console.log(
  `Built ${out}${only ? ` (hero + ${only} only)` : ""}: engine ${wasm} (${Math.round(wasmBytes.length / 1024)} KB), gallery engine ${live.path} (${Math.round(live.bytes.length / 1024)} KB, ${Math.round(live.br.length / 1024)} KB brotli), ${Object.keys(data).length} recorded datasets, ${figureNames.length} figures, client ${client}.`,
);
