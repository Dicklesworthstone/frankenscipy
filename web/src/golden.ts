/**
 * Golden screenshots: every part of the page photographed at 1440 and 390 px, so a change meant to
 * make the page faster can be shown to leave it looking the same. Motion is reduced, every figure is
 * mounted first, and numbers that measure this machine (milliseconds, call counts) are set to a
 * fixed value before the photographs. Profiling and checking only; nothing here ships.
 *
 *   bun src/golden.ts capture <name> [url]     → .perf/golden/<name>/<width>/<part>.png
 *   bun src/golden.ts compare <before> <after> → lists every part whose pixels or size changed
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium, type Page } from "playwright-core";

const root = resolve(import.meta.dir, "..");
const dir = join(root, ".perf/golden");
const [mode, a, b] = process.argv.slice(2);
const WIDTHS = [1440, 390];

/** Mounts every figure, then fixes the text that depends on this machine's speed. */
async function settle(page: Page) {
  const ids = await page.$$eval("[data-fig]", (els) => els.map((e) => e.id));
  for (const id of ids) {
    await page.evaluate((x) => document.getElementById(x)!.scrollIntoView({ block: "center", behavior: "instant" }), id);
    await page.waitForSelector(`#${id}[data-ready]`, { timeout: 20_000 }).catch(() => undefined);
  }
  await page.evaluate(() => scrollTo(0, 0));
  await page.waitForTimeout(1200);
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
    // The header follows the scroll position; the photographs are of the page under it.
    const style = document.createElement("style");
    style.textContent = "header.top{visibility:hidden!important}*{caret-color:transparent!important}";
    document.head.append(style);
  });
}

async function capture(name: string, url: string) {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    for (const width of WIDTHS) {
      const out = join(dir, name, String(width));
      mkdirSync(out, { recursive: true });
      const page = await browser.newPage({ viewport: { width, height: 900 }, deviceScaleFactor: 1, reducedMotion: "reduce" });
      await page.goto(url, { waitUntil: "load" });
      await settle(page);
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
        await page.waitForTimeout(80);
        writeFileSync(join(out, `${p}.png`), await el.screenshot({ animations: "disabled" }));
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
            for (let k = 0; k < A.length; k += 4) if (Math.abs(A[k]! - B[k]!) > 24 || Math.abs(A[k + 1]! - B[k + 1]!) > 24 || Math.abs(A[k + 2]! - B[k + 2]!) > 24) diff++;
            return { size: "", pct: (100 * diff) / (p.width * p.height) };
          },
          [`data:image/png;base64,${readFileSync(join(da, f)).toString("base64")}`, `data:image/png;base64,${readFileSync(join(db, f)).toString("base64")}`] as [string, string],
        );
        if (r.size || r.pct > 0.05) {
          changed++;
          console.log(`${width} ${f}: ${r.size || `${r.pct.toFixed(3)}% of pixels differ`}`);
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
