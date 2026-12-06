/**
 * An engine's own thread. engine.ts starts one per engine, each from this script, sends it that
 * engine's address once, then one request at a time; it fetches and compiles the module, runs each
 * request through the WASI shim, and posts back what the program wrote. A long call then holds up
 * this thread, never the page's, and never the other engine's.
 */
import type { FromWorker, ToWorker } from "./engine";
import { run } from "./wasi";

const send = (m: FromWorker) => postMessage(m);
let module: WebAssembly.Module | undefined;
// Requests run one after another, in the order they arrived, as they did on the page's thread.
let queue = Promise.resolve();

/**
 * The engine was fetched from this thread, so its Resource Timing entry is in this thread's
 * timeline, which the page cannot read. It is passed on when it lands, which can be a moment
 * after the module compiles.
 */
function relay(url: string) {
  const name = new URL(url, location.href).href;
  try {
    const seen = new PerformanceObserver((list) => {
      const e = list.getEntriesByName(name)[0] as PerformanceResourceTiming | undefined;
      if (!e) return;
      seen.disconnect();
      send({ kind: "wire", wire: { encodedBodySize: e.encodedBodySize, decodedBodySize: e.decodedBodySize, transferSize: e.transferSize } });
    });
    seen.observe({ type: "resource", buffered: true });
  } catch {
    // A browser without Resource Timing here: the page shows the sizes as not reported.
  }
}

async function load(url: string) {
  relay(url);
  const started = performance.now();
  try {
    try {
      module = await WebAssembly.compileStreaming(fetch(url));
    } catch {
      // A server that sends the wrong type: compile from the bytes instead.
      module = await WebAssembly.compile(await (await fetch(url)).arrayBuffer());
    }
    send({ kind: "loaded", ms: performance.now() - started });
  } catch {
    send({ kind: "unloaded" });
  }
}

async function exec(id: number, stdin: string) {
  try {
    const r = await run(module!, stdin);
    send({ kind: "ran", id, code: r.code, stdout: new TextDecoder().decode(r.stdout), stderr: r.stderr, ms: r.ms });
  } catch {
    send({ kind: "failed", id });
  }
}

onmessage = ({ data }: MessageEvent<ToWorker>) => {
  if (data.kind === "load") void load(data.url);
  else queue = queue.then(() => exec(data.id, data.stdin));
};
