/**
 * Golden screenshots: every part of the page photographed at 1440 and 390 px, so a change meant to
 * make the page faster can be shown to leave it looking the same. Motion is reduced, every figure is
 * mounted first, and numbers that measure this machine (milliseconds, call counts) are set to a
 * fixed value before the photographs. Profiling and checking only; nothing here ships.
 *
 *   bun src/golden.ts capture <name> [url]     → .perf/golden/<name>/<width>/<part>.png
 *   bun src/golden.ts compare <before> <after> → lists every part whose pixels or size changed
 *
 * The page prints the commit it was built from. To compare two commits, build the newer one with
 * the older one's stamp, so the photographs differ only where the page does:
 *   SITE_COMMIT=5b965b120 SITE_DATE=2026-12-04 OUT_DIR=out-golden bun src/build.ts
 *   OUT_DIR=out-golden PORT=8771 bun src/serve.ts &   then capture from http://127.0.0.1:8771/
 * Pick a port nothing else on the machine serves: a capture from someone else's server photographs
 * their page, not this one.
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium, type Page } from "playwright-core";

const root = resolve(import.meta.dir, "..");
const dir = join(root, ".perf/golden");
const argv = process.argv.slice(2);
// --setup "<js>" runs once in the page after every figure has mounted, before any photograph: a
// verification capture can put a figure into a chosen state, such as a tab the reader would pick.
const setupAt = argv.indexOf("--setup");
const setup = setupAt >= 0 ? argv.splice(setupAt, 2)[1] : undefined;
const [mode, a, b] = argv;
const WIDTHS = [1440, 390];

/** Mounts every figure, then fixes the text that depends on this machine's speed. */
async function settle(page: Page) {
  const ids = await page.$$eval("[data-fig]", (els) => els.map((e) => e.id));
  for (const id of ids) {
    await page.evaluate((x) => document.getElementById(x)!.scrollIntoView({ block: "center", behavior: "instant" }), id);
    await page.waitForSelector(`#${id}[data-ready]`, { timeout: 20_000 }).catch(() => undefined);
    // A gallery tile goes live only once its engine has answered and its first live frame is drawn
    // on screen, and it writes its comparison with SciPy after that, so it is waited for here: a
    // photograph taken earlier would catch the still or the recorded chip, by chance.
    await page
      .waitForFunction(
        (x) => {
          const f = document.getElementById(x)!;
          if (!f.querySelector(".lv-stage") || f.hasAttribute("data-failed")) return true;
          return f.hasAttribute("data-live") && !/^\s*Recorded/.test(f.querySelector(".lv-chip")?.textContent ?? "");
        },
        id,
        { timeout: 20_000 },
      )
      .catch(() => undefined);
  }
  await page.evaluate(() => scrollTo(0, 0));
  await page.waitForTimeout(1200);
  await page.evaluate(() => {
    // The header follows the scroll position; the photographs are of the page under it.
    const style = document.createElement("style");
    style.textContent = "header.top{visibility:hidden!important}*{caret-color:transparent!important}";
    document.head.append(style);
  });
  await normalize(page);
}

/**
 * Sets every timing to "#". Run again before each photograph, since a figure that reports its
 * engine's timings rewrites them on every call, and a late call can land after the first pass.
 */
async function normalize(page: Page) {
  await page.evaluate(() => {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    const nodes: Text[] = [];
    for (let n = walker.nextNode(); n; n = walker.nextNode()) nodes.push(n as Text);
    const volatile = /\d[\d,.]*(\s| )?(ms|µs)(?![a-z])|\b\d[\d,]* (engine )?calls?\b/g;
    nodes.forEach((n, i) => {
      const v = n.nodeValue ?? "";
      if (volatile.test(v)) n.nodeValue = v.replace(volatile, "# ms");
      // A number in its own element, followed by its unit: <b>393</b> µs.
      else if (/^\s*[\d,.]+\s*$/.test(v) && /^\s*(ms|µs)(?![a-z])/.test(nodes[i + 1]?.nodeValue ?? "")) n.nodeValue = "#";
      volatile.lastIndex = 0;
    });
  });
}

async function capture(name: string, url: string) {
  // A capture never writes into an older one: a stale photograph would pass for a fresh one.
  if (existsSync(join(dir, name))) throw Error(`.perf/golden/${name} exists; capture under a new name`);
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    for (const width of WIDTHS) {
      const out = join(dir, name, String(width));
      mkdirSync(out, { recursive: true });
      const page = await browser.newPage({ viewport: { width, height: 900 }, deviceScaleFactor: 1, reducedMotion: "reduce" });
      await page.goto(url, { waitUntil: "load" });
      await settle(page);
      if (setup) {
        await page.evaluate(setup);
        await page.waitForTimeout(800);
      }
      const parts = await page.$$eval("main > section, main > .overview > section, main .chapter > section, footer.end", (els) =>
        els.map((e, i) => {
          const id = e.id || (e.querySelector("[id]") as HTMLElement | null)?.id || `part${i}`;
          e.setAttribute("data-golden", `${String(i).padStart(2, "0")}-${id}`);
          return `${String(i).padStart(2, "0")}-${id}`;
        }),
      );
      for (const p of parts) {
        const el = page.locator(`[data-golden="${p}"]`);
        await el.scrollIntoViewIfNeeded();
        // A figure that runs when it first comes into view (the gauntlet) writes its timings late.
        await page.waitForTimeout(500);
        let shot: Buffer = Buffer.alloc(0);
        for (let attempt = 0; attempt < 4; attempt++) {
          await normalize(page);
          shot = await el.screenshot({ animations: "disabled" });
          const late = await el.evaluate((e) => /\d[\d,.]*\s?(ms|µs)(?![a-z])/.test((e as HTMLElement).innerText));
          if (!late) break;
          await page.waitForTimeout(400);
        }
        writeFileSync(join(out, `${p}.png`), shot);
      }
      console.log(`captured ${parts.length} parts at ${width}px into ${out}`);
      await page.close();
    }
  } finally {
    await browser.close();
  }
}

async function compare(before: string, after: string) {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const page = await browser.newPage();
  let changed = 0;
  try {
    for (const width of WIDTHS) {
      const da = join(dir, before, String(width));
      const db = join(dir, after, String(width));
      const files = new Set([...readdirSync(da), ...(existsSync(db) ? readdirSync(db) : [])]);
      for (const f of [...files].sort()) {
        if (!existsSync(join(da, f)) || !existsSync(join(db, f))) {
          console.log(`${width} ${f}: only in ${existsSync(join(da, f)) ? before : after}`);
          changed++;
          continue;
        }
        const r = await page.evaluate(
          async ([x, y]: [string, string]) => {
            const img = async (src: string) => {
              const i = new Image();
              i.src = src;
              await i.decode();
              return i;
            };
            const [p, q] = [await img(x), await img(y)];
            if (p.width !== q.width || p.height !== q.height) return { size: `${p.width}×${p.height} → ${q.width}×${q.height}`, pct: 100 };
            const c = new OffscreenCanvas(p.width, p.height);
            const g = c.getContext("2d")!;
            g.drawImage(p, 0, 0);
            const A = g.getImageData(0, 0, p.width, p.height).data;
            g.clearRect(0, 0, p.width, p.height);
            g.drawImage(q, 0, 0);
            const B = g.getImageData(0, 0, p.width, p.height).data;
            let diff = 0;
            // Where the differing pixels are, so a change can be found in the photograph.
            const box = [Infinity, Infinity, -1, -1];
            for (let k = 0; k < A.length; k += 4)
              if (Math.abs(A[k]! - B[k]!) > 24 || Math.abs(A[k + 1]! - B[k + 1]!) > 24 || Math.abs(A[k + 2]! - B[k + 2]!) > 24) {
                diff++;
                const px = (k / 4) % p.width;
                const py = Math.floor(k / 4 / p.width);
                box[0] = Math.min(box[0]!, px);
                box[1] = Math.min(box[1]!, py);
                box[2] = Math.max(box[2]!, px);
                box[3] = Math.max(box[3]!, py);
              }
            return { size: "", pct: (100 * diff) / (p.width * p.height), box: diff ? `x ${box[0]}–${box[2]}, y ${box[1]}–${box[3]}` : "" };
          },
          [`data:image/png;base64,${readFileSync(join(da, f)).toString("base64")}`, `data:image/png;base64,${readFileSync(join(db, f)).toString("base64")}`] as [string, string],
        );
        if (r.size || r.pct > 0.05) {
          changed++;
          console.log(`${width} ${f}: ${r.size || `${r.pct.toFixed(3)}% of pixels differ, ${"box" in r ? r.box : ""}`}`);
        }
      }
    }
  } finally {
    await browser.close();
  }
  console.log(changed ? `${changed} parts changed between ${before} and ${after}` : `identical: every part matches between ${before} and ${after}`);
  process.exitCode = changed ? 1 : 0;
}

if (mode === "capture" && a) await capture(a, b ?? "http://127.0.0.1:8790/");
else if (mode === "compare" && a && b) await compare(a, b);
else console.log("usage: bun src/golden.ts capture <name> [url] | compare <before> <after>");
