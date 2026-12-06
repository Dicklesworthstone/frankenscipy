/**
 * Measures how the page loads and scrolls, and changes nothing. Profiling only.
 *
 *   bun src/perf.ts [url] [--runs N] [--scroll-runs N] [--only load|scroll] [--device desktop|phone] [--trace] [--label name]
 *
 * Load: first contentful paint, largest contentful paint, layout shift, long tasks and total
 * blocking time, bytes transferred. Scroll: real compositor scroll gestures (CDP
 * Input.synthesizeScrollGesture) from top to bottom, with every animation frame's interval, long
 * animation frames attributed to the scripts that ran in them, and any layout shift on the way.
 * With --trace, one extra scroll is traced and the renderer's main-thread and raster work is summed
 * by event. The desktop runs at 1440×900 on a 2× display; the phone at 390×844, 3×, with its CPU
 * slowed 4× to stand in for a mid-range handset. Results go to .perf/<run>/ as JSON and Markdown.
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { cpus, totalmem } from "node:os";
import { join, resolve } from "node:path";
import { chromium, type BrowserContext, type CDPSession, type Page } from "playwright-core";

const root = resolve(import.meta.dir, "..");
const argv = process.argv.slice(2);
const flag = (name: string) => {
  const i = argv.indexOf(`--${name}`);
  return i < 0 ? undefined : (argv[i + 1] ?? "");
};
const has = (name: string) => argv.includes(`--${name}`);
const url = argv.find((a) => /^https?:/.test(a)) ?? "http://127.0.0.1:8790/";
const runs = Number(flag("runs") ?? 10);
const scrollRuns = Number(flag("scroll-runs") ?? 4);
const only = flag("only");
const devicesWanted = flag("device");
const label = flag("label") ?? "run";
const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
const out = join(root, ".perf", `${stamp}-${label}`);
mkdirSync(out, { recursive: true });

interface Device {
  name: string;
  viewport: { width: number; height: number };
  scale: number;
  mobile: boolean;
  cpu: number;
}
const DEVICES: Device[] = [
  { name: "desktop", viewport: { width: 1440, height: 900 }, scale: 2, mobile: false, cpu: 1 },
  { name: "phone", viewport: { width: 390, height: 844 }, scale: 3, mobile: true, cpu: 4 },
].filter((d) => !devicesWanted || d.name === devicesWanted);

/* ---------- In-page observers, installed before the page's own scripts ---------- */
const OBSERVERS = () => {
  const describe = (n: Node | null | undefined) => {
    if (!n || !(n instanceof Element)) return n ? n.nodeName : "";
    const fig = n.closest("[data-fig]") as HTMLElement | null;
    const sec = n.closest("section[id]") as HTMLElement | null;
    return `${n.tagName.toLowerCase()}${n.id ? `#${n.id}` : ""}${n.classList.length ? `.${[...n.classList].slice(0, 2).join(".")}` : ""}${fig ? ` in ${fig.dataset.fig}` : sec ? ` in #${sec.id}` : ""}`;
  };
  const p: any = ((window as any).__perf = { lt: [], loaf: [], ls: [], lcp: 0, lcpEl: "", fcp: 0, frames: [] as number[], recording: false });
  const watch = (type: string, fn: (e: any) => void) => {
    try {
      new PerformanceObserver((l) => l.getEntries().forEach(fn)).observe({ type, buffered: true });
    } catch {
      /* The browser lacks this entry type. */
    }
  };
  watch("longtask", (e) => p.lt.push([e.startTime, e.duration]));
  watch("long-animation-frame", (e) =>
    p.loaf.push({
      t: e.startTime,
      dur: e.duration,
      block: e.blockingDuration,
      style: e.styleAndLayoutStart ? e.startTime + e.duration - e.styleAndLayoutStart : 0,
      scripts: (e.scripts ?? []).map((s: any) => ({
        src: String(s.sourceURL ?? "").replace(/^.*\//, ""),
        fn: s.sourceFunctionName,
        inv: String(s.invoker ?? "").slice(0, 60),
        dur: s.duration,
        forced: s.forcedStyleAndLayoutDuration,
      })),
    }),
  );
  watch("layout-shift", (e) => p.ls.push({ t: e.startTime, v: e.value, input: e.hadRecentInput, src: (e.sources ?? []).map((s: any) => describe(s.node)) }));
  watch("largest-contentful-paint", (e) => {
    p.lcp = e.startTime;
    p.lcpEl = describe(e.element);
  });
  watch("paint", (e) => {
    if (e.name === "first-contentful-paint") p.fcp = e.startTime;
  });
  const frame = (t: number) => {
    if (p.recording) p.frames.push(t);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  // Nodes added while recording, by the figure they were added to: which figures redraw during a scroll.
  p.mut = {} as Record<string, number>;
  addEventListener("DOMContentLoaded", () =>
    new MutationObserver((list) => {
      if (!p.recording) return;
      for (const m of list) {
        if (!m.addedNodes.length) continue;
        const t = m.target as Element;
        const fig = (t.closest?.("[data-fig]") as HTMLElement | null)?.dataset.fig ?? (t.closest?.("header") ? "header" : t.nodeName);
        p.mut[fig] = (p.mut[fig] ?? 0) + m.addedNodes.length;
      }
    }).observe(document.body, { childList: true, subtree: true }),
  );
};

/* ---------- Statistics ---------- */
const pct = (xs: number[], q: number) => {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.ceil(q * s.length) - 1))]!;
};
const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);
const r1 = (v: number) => Math.round(v * 10) / 10;
const summary = (xs: number[]) => ({ n: xs.length, p50: r1(pct(xs, 0.5)), p95: r1(pct(xs, 0.95)), p99: r1(pct(xs, 0.99)), max: r1(Math.max(...xs)), mean: r1(sum(xs) / xs.length) });

async function open(context: BrowserContext, d: Device) {
  const page = await context.newPage();
  const cdp = await context.newCDPSession(page);
  await cdp.send("Network.enable");
  await cdp.send("Network.setCacheDisabled", { cacheDisabled: true });
  if (d.cpu > 1) await cdp.send("Emulation.setCPUThrottlingRate", { rate: d.cpu });
  await page.addInitScript(OBSERVERS);
  return { page, cdp };
}

/* ---------- Load ---------- */
async function load(context: BrowserContext, d: Device) {
  const { page, cdp } = await open(context, d);
  await page.goto(url, { waitUntil: "load" });
  await page.waitForTimeout(4000);
  const m = await page.evaluate(() => {
    const p = (window as any).__perf;
    const nav = performance.getEntriesByType("navigation")[0] as PerformanceNavigationTiming;
    const res = performance.getEntriesByType("resource") as PerformanceResourceTiming[];
    const kind = (n: string) => (/\.wasm/.test(n) ? "wasm" : /\.js/.test(n) ? "js" : /\.css/.test(n) ? "css" : /\.(woff2?)/.test(n) ? "font" : /\.json/.test(n) ? "data" : /\.(jpg|png|svg|webp)/.test(n) ? "image" : "other");
    const bytes: Record<string, number> = { html: nav.transferSize || nav.encodedBodySize };
    for (const r of res) bytes[kind(r.name)] = (bytes[kind(r.name)] ?? 0) + (r.transferSize || r.encodedBodySize);
    // wasmMs times the hero's engine; the gallery's, fetched later, counts only toward the bytes.
    const wasm = res.find((r) => /fsci-web\.[\w]+\.wasm/.test(r.name));
    const tbt = p.lt.filter(([t]: [number, number]) => t >= p.fcp).reduce((a: number, [, d]: [number, number]) => a + Math.max(0, d - 50), 0);
    return {
      fcp: p.fcp,
      lcp: p.lcp,
      lcpEl: p.lcpEl,
      cls: p.ls.filter((e: any) => !e.input).reduce((a: number, e: any) => a + e.v, 0),
      shifts: p.ls.map((e: any) => ({ t: Math.round(e.t), v: e.v, src: e.src })),
      longTasks: p.lt.length,
      longTaskMs: p.lt.reduce((a: number, [, d]: [number, number]) => a + d, 0),
      tbt,
      loafBlock: p.loaf.reduce((a: number, e: any) => a + e.block, 0),
      dcl: nav.domContentLoadedEventEnd,
      load: nav.loadEventEnd,
      bytes,
      wasmMs: wasm ? wasm.responseEnd - wasm.startTime : null,
      domNodes: document.getElementsByTagName("*").length,
      heapMB: (performance as any).memory ? (performance as any).memory.usedJSHeapSize / 1048576 : null,
    };
  });
  // The engine is fetched by its worker, so its Resource Timing entry is in the worker's timeline.
  for (const w of page.workers()) {
    const res = await w
      .evaluate(() => (performance.getEntriesByType("resource") as PerformanceResourceTiming[]).map((r) => ({ name: r.name, size: r.transferSize || r.encodedBodySize, ms: r.responseEnd - r.startTime })))
      .catch(() => []);
    for (const r of res.filter((r) => /\.wasm/.test(r.name))) {
      m.bytes.wasm = (m.bytes.wasm ?? 0) + r.size;
      if (/fsci-web\.[\w]+\.wasm/.test(r.name)) m.wasmMs ??= r.ms;
    }
  }
  await cdp.detach();
  await page.close();
  return m;
}

/* ---------- Scroll ---------- */
const TRACE_CATEGORIES = [
  "devtools.timeline",
  "disabled-by-default-devtools.timeline",
  "disabled-by-default-devtools.timeline.frame",
  "v8.execute",
  "toplevel",
  "disabled-by-default-v8.gc",
  // Which nodes ask for style, layout and paint work: the cause behind each Paint and Layout.
  ...(has("invalidations") ? ["disabled-by-default-devtools.timeline.invalidationTracking"] : []),
];

async function scroll(context: BrowserContext, d: Device, trace: boolean) {
  const { page, cdp } = await open(context, d);
  await page.goto(url, { waitUntil: "load" });
  await page.waitForTimeout(4000);
  const events: any[] = [];
  if (trace) {
    cdp.on("Tracing.dataCollected", (e: any) => events.push(...e.value));
    await cdp.send("Tracing.start", { transferMode: "ReportEvents", traceConfig: { includedCategories: TRACE_CATEGORIES } as any });
  }
  const t0 = await page.evaluate(() => {
    const p = (window as any).__perf;
    p.frames = [];
    p.recording = true;
    return performance.now();
  });
  // Scroll the whole page in gestures of two screens; figures mount and grow on the way down.
  for (let i = 0; i < 200; i++) {
    const done = await page.evaluate(() => scrollY + innerHeight >= document.documentElement.scrollHeight - 4);
    if (done) break;
    await cdp.send("Input.synthesizeScrollGesture", {
      x: Math.round(d.viewport.width / 2),
      y: Math.round(d.viewport.height * 0.6),
      yDistance: -Math.round(d.viewport.height * 2),
      speed: 2400,
      gestureSourceType: d.mobile ? "touch" : "mouse",
      preventFling: true,
    });
  }
  const m = await page.evaluate((t0) => {
    const p = (window as any).__perf;
    p.recording = false;
    const f: number[] = p.frames;
    const gaps = f.slice(1).map((t, i) => t - f[i]!);
    const loaf = p.loaf.filter((e: any) => e.t >= t0);
    const bySrc: Record<string, { ms: number; forced: number; n: number }> = {};
    for (const e of loaf)
      for (const s of e.scripts) {
        const k = `${s.src || "(inline)"} ${s.fn || s.inv}`;
        const b = (bySrc[k] ??= { ms: 0, forced: 0, n: 0 });
        b.ms += s.dur;
        b.forced += s.forced;
        b.n++;
      }
    return {
      seconds: (f.at(-1)! - f[0]!) / 1000,
      gaps,
      loafs: loaf.length,
      loafBlock: loaf.reduce((a: number, e: any) => a + e.block, 0),
      loafStyle: loaf.reduce((a: number, e: any) => a + e.style, 0),
      bySrc,
      longTasks: p.lt.filter(([t]: [number, number]) => t >= t0).length,
      shifts: p.ls.filter((e: any) => e.t >= t0 && !e.input).map((e: any) => ({ v: e.v, src: e.src })),
      height: document.documentElement.scrollHeight,
      mut: p.mut,
    };
  }, t0);
  let traceSummary: unknown = null;
  if (trace) {
    const ended = new Promise<void>((res) => cdp.once("Tracing.tracingComplete", () => res()));
    await cdp.send("Tracing.end");
    await ended;
    traceSummary = summarizeTrace(events);
  }
  await cdp.detach();
  await page.close();
  return { ...m, trace: traceSummary };
}

/** Sums trace events by name for the renderer's main thread, its compositor and raster threads, and the GPU. */
function summarizeTrace(events: any[]) {
  const threads = new Map<string, string>();
  const procs = new Map<number, string>();
  for (const e of events) {
    if (e.ph !== "M") continue;
    if (e.name === "thread_name") threads.set(`${e.pid}:${e.tid}`, e.args.name);
    if (e.name === "process_name") procs.set(e.pid, e.args.name);
  }
  // The renderer with the most main-thread work is the page's.
  const mainWork = new Map<number, number>();
  for (const e of events) if (e.ph === "X" && threads.get(`${e.pid}:${e.tid}`) === "CrRendererMain") mainWork.set(e.pid, (mainWork.get(e.pid) ?? 0) + (e.dur ?? 0));
  const renderer = [...mainWork].sort((a, b) => b[1] - a[1])[0]?.[0];
  const by: Record<string, Record<string, { ms: number; n: number }>> = {};
  const add = (thread: string, name: string, us: number) => {
    const t = (by[thread] ??= {});
    const b = (t[name] ??= { ms: 0, n: 0 });
    b.ms += us / 1000;
    b.n++;
  };
  for (const e of events) {
    if (e.ph !== "X" || !e.dur) continue;
    const tn = threads.get(`${e.pid}:${e.tid}`) ?? "?";
    const pn = procs.get(e.pid) ?? "";
    let thread: string;
    if (e.pid === renderer) thread = tn === "CrRendererMain" ? "main" : /Compositor$/.test(tn) ? "compositor" : /TileWorker|Raster/i.test(tn) ? "raster" : "renderer-other";
    else if (/GPU/i.test(pn) || /Viz|Gpu/i.test(tn)) thread = "gpu";
    else continue;
    let name = e.name;
    if ((name === "FunctionCall" || name === "EvaluateScript") && e.args?.data?.url) name = `${name} ${String(e.args.data.url).replace(/^.*\//, "")}`;
    add(thread, name, e.dur);
  }
  // Invalidations by kind and node: what keeps asking for style, layout or paint.
  const inv: Record<string, number> = {};
  for (const e of events) {
    if (e.pid !== renderer || !/Invalidation|Invalidate/.test(e.name)) continue;
    const d = e.args?.data ?? {};
    const node = d.nodeName ?? d.node?.nodeName ?? "";
    const k = `${e.name} ${node} ${d.reason ?? ""}`.trim();
    inv[k] = (inv[k] ?? 0) + 1;
  }
  if (Object.keys(inv).length) by.invalidations = Object.fromEntries(Object.entries(inv).map(([k, n]) => [k, { ms: n * 1000, n }]));
  const top: Record<string, [string, number, number][]> = {};
  for (const [thread, names] of Object.entries(by))
    top[thread] = Object.entries(names)
      .map(([k, v]) => [k, Math.round(v.ms * 10) / 10, v.n] as [string, number, number])
      .sort((a, b) => b[1] - a[1])
      .slice(0, 25);
  return top;
}

/* ---------- Run ---------- */
const fingerprint = {
  url,
  cpu: cpus()[0]?.model,
  cores: cpus().length,
  ramGB: Math.round(totalmem() / 2 ** 30),
  load: (await Bun.$`uptime`.text()).trim().replace(/^.*load averages?: /, ""),
  chrome: (await Bun.$`"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --version`.nothrow().text()).trim(),
  git: (await Bun.$`git -C ${root} rev-parse --short HEAD`.text()).trim(),
  dirty: (await Bun.$`git -C ${root} status --porcelain -- .`.text()).trim().split("\n").filter(Boolean).length,
  when: new Date().toISOString(),
  runs,
  scrollRuns,
};
const browser = await chromium.launch({ channel: "chrome", headless: true });
const results: Record<string, any> = { fingerprint };
let md = `# Perf ${label} (${fingerprint.when})\n\n${fingerprint.cpu}, ${fingerprint.cores} cores, ${fingerprint.ramGB} GB, load ${fingerprint.load}; ${fingerprint.chrome}; git ${fingerprint.git}${fingerprint.dirty ? ` (+${fingerprint.dirty} changed files)` : ""}; ${url}\n`;
try {
  for (const d of DEVICES) {
    const context = await browser.newContext({ viewport: d.viewport, deviceScaleFactor: d.scale, isMobile: d.mobile, hasTouch: d.mobile });
    const r: any = (results[d.name] = {});
    if (only !== "scroll") {
      const loads = [];
      for (let i = 0; i < runs; i++) loads.push(await load(context, d));
      r.load = {
        fcp: summary(loads.map((l) => l.fcp)),
        lcp: summary(loads.map((l) => l.lcp)),
        lcpEl: loads[0]!.lcpEl,
        cls: summary(loads.map((l) => l.cls * 1000)),
        tbt: summary(loads.map((l) => l.tbt)),
        longTaskMs: summary(loads.map((l) => l.longTaskMs)),
        loafBlock: summary(loads.map((l) => l.loafBlock)),
        load: summary(loads.map((l) => l.load)),
        bytes: loads[0]!.bytes,
        wasmMs: summary(loads.map((l) => l.wasmMs ?? NaN)),
        domNodes: loads[0]!.domNodes,
        heapMB: r1(loads[0]!.heapMB ?? NaN),
        shifts: loads[0]!.shifts,
      };
      const L = r.load;
      md += `\n## ${d.name}: load (${runs} runs)\n\n| metric | p50 | p95 | max |\n|---|---|---|---|\n`;
      for (const k of ["fcp", "lcp", "load", "tbt", "longTaskMs", "loafBlock", "wasmMs"]) md += `| ${k} ms | ${L[k].p50} | ${L[k].p95} | ${L[k].max} |\n`;
      md += `| CLS ×1000 | ${L.cls.p50} | ${L.cls.p95} | ${L.cls.max} |\n\nLCP element: ${L.lcpEl}. DOM nodes ${L.domNodes}, JS heap ${L.heapMB} MB. Bytes: ${Object.entries(L.bytes)
        .map(([k, v]) => `${k} ${Math.round((v as number) / 1024)} KB`)
        .join(", ")}.\n`;
      if (L.shifts.length) md += `\nLoad shifts (run 1): ${L.shifts.map((s: any) => `${s.v.toFixed(4)} @${s.t}ms ${s.src.join(" | ")}`).join("; ")}\n`;
    }
    if (only !== "load") {
      const scrolls = [];
      for (let i = 0; i < scrollRuns; i++) scrolls.push(await scroll(context, d, false));
      if (has("trace")) scrolls.push(await scroll(context, d, true));
      const gaps = scrolls.flatMap((s) => s.gaps);
      const budget = 1000 / 60;
      const janky = gaps.filter((g) => g > budget * 1.5).length;
      const bySrc: Record<string, { ms: number; forced: number; n: number }> = {};
      for (const s of scrolls)
        for (const [k, v] of Object.entries(s.bySrc as Record<string, { ms: number; forced: number; n: number }>)) {
          const b = (bySrc[k] ??= { ms: 0, forced: 0, n: 0 });
          b.ms += v.ms / scrolls.length;
          b.forced += v.forced / scrolls.length;
          b.n += v.n / scrolls.length;
        }
      const shifts = scrolls.flatMap((s) => s.shifts);
      r.scroll = {
        frames: summary(gaps),
        janky,
        jankyPct: r1((100 * janky) / gaps.length),
        over50: gaps.filter((g) => g > 50).length,
        loafsPerRun: r1(sum(scrolls.map((s) => s.loafs)) / scrolls.length),
        loafBlockPerRun: r1(sum(scrolls.map((s) => s.loafBlock)) / scrolls.length),
        loafStylePerRun: r1(sum(scrolls.map((s) => s.loafStyle)) / scrolls.length),
        longTasksPerRun: r1(sum(scrolls.map((s) => s.longTasks)) / scrolls.length),
        shiftSumPerRun: Math.round((sum(shifts.map((s) => s.v)) / scrolls.length) * 10000) / 10000,
        shiftSources: Object.entries(
          shifts.reduce((a: Record<string, number>, s) => {
            for (const k of s.src.length ? s.src : ["?"]) a[k] = (a[k] ?? 0) + s.v / scrolls.length;
            return a;
          }, {}),
        )
          .sort((a, b) => b[1] - a[1])
          .slice(0, 12),
        mutations: Object.entries(
          scrolls.reduce((a: Record<string, number>, s) => {
            for (const [k, v] of Object.entries(s.mut as Record<string, number>)) a[k] = (a[k] ?? 0) + v / scrolls.length;
            return a;
          }, {}),
        )
          .sort((a, b) => b[1] - a[1])
          .slice(0, 12)
          .map(([k, v]) => [k, Math.round(v)]),
        seconds: r1(sum(scrolls.map((s) => s.seconds)) / scrolls.length),
        height: scrolls[0]!.height,
        scripts: Object.entries(bySrc)
          .sort((a, b) => b[1].ms - a[1].ms)
          .slice(0, 15)
          .map(([k, v]) => [k, r1(v.ms), r1(v.forced), r1(v.n)]),
        trace: scrolls.at(-1)!.trace,
      };
      const S = r.scroll;
      md += `\n## ${d.name}: scroll (${scrolls.length} runs, ${S.seconds}s each, page ${S.height}px)\n\nFrame interval ms: p50 ${S.frames.p50}, p95 ${S.frames.p95}, p99 ${S.frames.p99}, max ${S.frames.max}. Janky frames (>25 ms): ${S.janky} of ${S.frames.n} (${S.jankyPct}%), over 50 ms: ${S.over50}. Per run: ${S.loafsPerRun} long animation frames, ${S.loafBlockPerRun} ms blocking, ${S.loafStylePerRun} ms style+layout in them, ${S.longTasksPerRun} long tasks; layout shift ${S.shiftSumPerRun}.\n`;
      if (S.mutations.length) md += `\nNodes added while scrolling, by figure (per run): ${S.mutations.map(([k, v]: [string, number]) => `${k} ${v}`).join(", ")}\n`;
      if (S.shiftSources.length) md += `\nShift sources (per run): ${S.shiftSources.map(([k, v]: [string, number]) => `${k} ${v.toFixed(4)}`).join("; ")}\n`;
      md += `\n| script in long frames (per run) | ms | forced style/layout ms | count |\n|---|---|---|---|\n${S.scripts.map((s: any[]) => `| ${s[0]} | ${s[1]} | ${s[2]} | ${s[3]} |`).join("\n")}\n`;
      if (S.trace) for (const [thread, rows] of Object.entries(S.trace as Record<string, [string, number, number][]>)) md += `\n### trace, ${thread}\n\n| event | ms | n |\n|---|---|---|\n${rows.map(([k, ms, n]) => `| ${k} | ${ms} | ${n} |`).join("\n")}\n`;
    }
    await context.close();
  }
} finally {
  await browser.close();
}
writeFileSync(join(out, "results.json"), JSON.stringify(results, null, 1));
writeFileSync(join(out, "summary.md"), md);
console.log(md);
console.log(`\nwrote ${out}`);
