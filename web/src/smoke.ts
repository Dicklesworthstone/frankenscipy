/**
 * Drives a running site in Chrome at several widths: every figure mounts, nothing throws or fails to
 * load, and nothing is wider than the window.
 *
 *   bun run smoke                              # the local preview, http://127.0.0.1:8787
 *   bun run smoke https://frankenscipy.com     # a deployment
 *   WIDTHS=390,1440 bun run smoke
 */
import { chromium } from "playwright-core";

const base = new URL(process.argv[2] ?? "http://127.0.0.1:8787").origin;
const widths = (process.env.WIDTHS ?? "390,768,1024,1440").split(",").map(Number);
const browser = await chromium.launch({ channel: "chrome", headless: true });
let failed = false;
try {
  for (const width of widths) {
    const page = await browser.newPage({ viewport: { width, height: 900 } });
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(`page error: ${String(e).slice(0, 200)}`));
    page.on("console", (m) => m.type() === "error" && errors.push(`console: ${m.text().slice(0, 200)}`));
    page.on("response", (r) => r.status() >= 400 && errors.push(`${r.status()} ${r.url()}`));
    await page.goto(`${base}/`, { waitUntil: "load" });
    const ids = await page.$$eval("[data-fig]", (els) => els.map((e) => e.id));
    for (const id of ids) {
      await page.evaluate((x) => document.getElementById(x)!.scrollIntoView({ block: "center", behavior: "instant" }), id);
      await page.waitForSelector(`#${id}[data-ready]`, { timeout: 20_000 }).catch(() => errors.push(`${id} did not mount`));
    }
    await page.waitForTimeout(600);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    // Anything poking past the window edge that no scrolling or clipping ancestor contains.
    const wide = await page.evaluate(() => {
      const out = new Set<string>();
      for (const el of document.querySelectorAll<HTMLElement>("main *")) {
        const r = el.getBoundingClientRect();
        if (!r.width || (r.right <= innerWidth + 1 && r.left >= -1)) continue;
        let p = el.parentElement;
        let contained = false;
        while (p && !contained) {
          contained = /auto|scroll|hidden|clip/.test(getComputedStyle(p).overflowX);
          p = p.parentElement;
        }
        if (!contained) out.add(`${el.tagName.toLowerCase()}.${String(el.className).trim().replace(/\s+/g, ".")}`.slice(0, 90));
      }
      return [...out].slice(0, 12);
    });
    const ok = !errors.length && overflow <= 0 && !wide.length;
    failed ||= !ok;
    console.log(`${ok ? "ok  " : "FAIL"} ${width}px: ${ids.length} figures mounted, overflow ${overflow}px, ${errors.length} errors`);
    for (const e of errors.slice(0, 15)) console.log(`     ${e}`);
    for (const e of wide) console.log(`     too wide: ${e}`);
    await page.close();
  }
} finally {
  await browser.close();
}
process.exit(failed ? 1 : 0);
