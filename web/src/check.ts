/**
 * Checks a build in out/: every internal link and anchor resolves, every file the scripts and the
 * stylesheets name was written, ids are unique, each page has one h1 and a described share card,
 * and every recorded dataset was produced by the pinned SciPy.
 */
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import assert from "node:assert/strict";
import { chapters, only } from "./home";
import { host, origin } from "./layout";

const root = resolve(import.meta.dir, "..");
const out = resolve(root, process.env.OUT_DIR ?? "out");
// An ONLY=<chapter> build leaves the other chapters out, so links into them are expected to miss.
const elsewhere = new Set(
  only ? chapters.filter((c) => c.id !== only).flatMap((c) => [c.id, ...c.sections.map(([id]) => id)]) : [],
);

const pages = new Map<string, { links: Set<string>; ids: Set<string> }>();
for (const path of new Bun.Glob("**/*.html").scanSync({ cwd: out })) {
  const url = "/" + path.replace(/index\.html$/, "");
  const links = new Set<string>();
  const ids = new Set<string>();
  const cards = new Map<string, string>();
  let titles = 0;
  await new HTMLRewriter()
    .on("[id]", {
      element(el) {
        const id = el.getAttribute("id")!;
        assert(!ids.has(id), `${url} repeats #${id}`);
        ids.add(id);
      },
    })
    .on("[href], [src]", {
      element(el) {
        links.add((el.getAttribute("href") ?? el.getAttribute("src"))!);
      },
    })
    .on("meta[property], meta[name]", {
      element(el) {
        cards.set((el.getAttribute("property") ?? el.getAttribute("name"))!, el.getAttribute("content") ?? "");
      },
    })
    .on("h1", {
      element() {
        titles++;
      },
    })
    .transform(new Response(Bun.file(join(out, path))))
    .text();
  assert.equal(titles, 1, `${url} needs one h1`);
  for (const key of ["og:image", "twitter:image"]) {
    const card = cards.get(key) ?? "";
    assert(card.startsWith(host + "/media/share/"), `${url} has no ${key}`);
    assert(cards.get(`${key}:alt`), `${url} does not describe its ${key}`);
  }
  pages.set(url, { links, ids });
}

let checked = 0;
const missing: string[] = [];
for (const [from, { links }] of pages) {
  for (const link of links) {
    if (link.startsWith("data:") || link.startsWith("mailto:")) continue;
    const dest = new URL(link, origin + from);
    if (dest.origin !== origin) continue;
    if (from === "/404.html" && dest.pathname === "/404/") continue;
    const found = pages.get(dest.pathname);
    if (found && dest.hash) {
      const id = decodeURIComponent(dest.hash.slice(1));
      if (!found.ids.has(id) && !elsewhere.has(id)) missing.push(`${from} → ${dest.pathname}${dest.hash}`);
    } else if (!found && !statSync(join(out, decodeURIComponent(dest.pathname)), { throwIfNoEntry: false })?.isFile()) {
      // Share cards are drawn after the first build (bun run stills); everything else must exist.
      if (!dest.pathname.startsWith("/media/share/")) missing.push(`${from} → ${dest.pathname}`);
    }
    checked++;
  }
}
assert.deepEqual([...new Set(missing)], [], "Broken internal links");

// The scripts name files that no page links to: the engine, the worker that runs it, the recorded data.
let named = 0;
const unbuilt: string[] = [];
for (const path of new Bun.Glob("assets/*.js").scanSync({ cwd: out })) {
  for (const [ref] of readFileSync(join(out, path), "utf8").matchAll(/\/(?:assets|wasm|data)\/[\w.-]+\.(?:js|wasm|json)\b/g)) {
    if (!statSync(join(out, ref), { throwIfNoEntry: false })?.isFile()) unbuilt.push(`/${path} → ${ref}`);
    named++;
  }
}
assert.deepEqual(unbuilt, [], "Scripts name files the build did not write");
assert(named > 0, "The scripts name no engine, worker or data files");

// The stylesheets name files as well: site.css loads the fonts by their hashed names.
let styled = 0;
const unstyled: string[] = [];
for (const path of new Bun.Glob("**/*.css").scanSync({ cwd: out })) {
  for (const [, ref] of readFileSync(join(out, path), "utf8").matchAll(/url\(\s*["']?(\/[^"')?#]+)/g)) {
    if (!statSync(join(out, decodeURIComponent(ref!)), { throwIfNoEntry: false })?.isFile()) unstyled.push(`/${path} → ${ref}`);
    styled++;
  }
}
assert.deepEqual(unstyled, [], "Stylesheets name files the build did not write");
assert(styled > 0, "The stylesheets name no font files");

// Every recorded dataset says which SciPy produced it, and it is the pinned pair.
let datasets = 0;
for (const file of readdirSync(join(root, "static/data")).filter((f) => f.endsWith(".json"))) {
  const p = JSON.parse(readFileSync(join(root, "static/data", file), "utf8")).provenance;
  assert(p && p.scipy === "1.17.1" && p.numpy === "2.4.3", `${file} was not recorded with SciPy 1.17.1 / NumPy 2.4.3`);
  datasets++;
}
console.log(`Checked ${pages.size} pages, ${checked} internal references, ${named} files named by scripts, ${styled} by stylesheets and ${datasets} recorded datasets.`);
