/**
 * The engines the page runs: FrankenSciPy's own crates compiled to WebAssembly (engine/, WASI
 * commands). There are two. fsci-web.wasm carries the hero's and the chapters' ops; fsci-live.wasm
 * carries the overview's live gallery (ops named `live.<tile>`), so that the gallery never grows the
 * engine the hero needs at load. Each runs in a worker of its own (engine-worker.ts, the same script
 * for both), so that a long call never holds up the page, and a gallery call never waits behind a
 * hero call or the other way round. A worker fetches and compiles its engine once, when a figure
 * first needs it; every call then runs it on one JSON request, one call after another in the order
 * they were made.
 */
import type { Run } from "./wasi";

declare const FSCI_WEB_WASM: string;
declare const FSCI_LIVE_WASM: string;
declare const FSCI_ENGINE_WORKER: string;

/** What the page sends a worker: the engine to fetch and compile, or one request to run on it. */
export type ToWorker = { kind: "load"; url: string } | { kind: "run"; id: number; stdin: string };
/** An engine's Resource Timing entry, as much of it as the engine panel reports. */
export type Wire = Pick<PerformanceResourceTiming, "encodedBodySize" | "decodedBodySize" | "transferSize">;
/** A run as the worker reports it: wasi.ts's result, with stdout already decoded. */
type Ran = Omit<Run, "stdout"> & { stdout: string };
/** What a worker sends back. */
export type FromWorker =
  | { kind: "loaded"; ms: number }
  | { kind: "unloaded" }
  | { kind: "wire"; wire: Wire }
  | ({ kind: "ran"; id: number } & Ran)
  | { kind: "failed"; id: number };

/** `web` is fsci-web.wasm, the hero's and the chapters'; `live` is fsci-live.wasm, the gallery's. */
export type EngineName = "web" | "live";

/** What one engine has done on this page. */
export interface Tally {
  calls: number;
  ms: number;
  /** Milliseconds from the first fetch to a compiled module. */
  loadMs: number;
  failures: number;
}
const tally = (): Tally => ({ calls: 0, ms: 0, loadMs: 0, failures: 0 });

/**
 * What the engines have done on this page, for the figures that report it: every call to either
 * engine in `calls`, `ms` and `failures`, and each engine's own in `web` and `live`. `loadMs` is
 * fsci-web.wasm's, the engine the safety chapter's panel describes.
 */
export const stats = { calls: 0, ms: 0, loadMs: 0, failures: 0, web: tally(), live: tally() };
const listeners = new Set<(engine: EngineName) => void>();
/** Calls back after every call to either engine, with the engine that answered. */
export const onCall = (fn: (engine: EngineName) => void) => listeners.add(fn);

/** One engine: its module's address, the worker that holds it, and the calls waiting on it. */
function engine(name: EngineName, url: string) {
  let worker: Worker | undefined;
  /** Settles when the engine is compiled in the worker, which then holds it for the page's life. */
  let module: Promise<Worker> | undefined;
  let loading: { resolve(): void; reject(): void } | undefined;
  const waiting = new Map<number, { resolve(r: Ran): void; reject(): void }>();
  let wire: Wire | undefined;
  const tell = (w: Worker, m: ToWorker) => w.postMessage(m);

  /**
   * Ends a worker whose script could not be fetched, or that threw. The load and the calls it owed
   * fail, and the next call starts another worker, as a failed download was retried before.
   */
  function stop(w: Worker) {
    w.terminate();
    if (worker !== w) return;
    worker = undefined;
    module = undefined;
    loading?.reject();
    loading = undefined;
    for (const p of waiting.values()) p.reject();
    waiting.clear();
  }

  function start() {
    const w = new Worker(FSCI_ENGINE_WORKER);
    w.onmessage = ({ data: m }: MessageEvent<FromWorker>) => {
      if (m.kind === "loaded") {
        stats[name].loadMs = m.ms;
        if (name === "web") stats.loadMs = m.ms;
        loading?.resolve();
        loading = undefined;
      } else if (m.kind === "unloaded") {
        loading?.reject();
        loading = undefined;
      } else if (m.kind === "wire") wire ??= m.wire;
      else {
        const p = waiting.get(m.id);
        waiting.delete(m.id);
        if (m.kind === "ran") p?.resolve(m);
        else p?.reject();
      }
    };
    // Each figure shows its own sentence for a failed call, so the error goes no further.
    w.onerror = (e) => {
      e.preventDefault();
      stop(w);
    };
    return w;
  }

  function load() {
    if (!module) {
      module = new Promise<Worker>((resolve, reject) => {
        const w = (worker ??= start());
        loading = { resolve: () => resolve(w), reject };
        tell(w, { kind: "load", url });
      });
      module.catch(() => (module = undefined));
    }
    return module;
  }

  /** Runs one request in the worker that holds the engine. */
  function run(w: Worker, stdin: string) {
    return new Promise<Ran>((resolve, reject) => {
      // A worker that stopped since it compiled the engine will not answer.
      if (w !== worker) return reject();
      const id = ++ids;
      waiting.set(id, { resolve, reject });
      tell(w, { kind: "run", id, stdin });
    });
  }

  return { name, url, load, run, wire: () => wire };
}

let ids = 0;
// Made on first use: the chapters import figures, and so this module, at build time, where the
// engines' addresses are not defined.
const engines: Partial<Record<EngineName, ReturnType<typeof engine>>> = {};
const get = (which: EngineName) => (engines[which] ??= engine(which, which === "live" ? FSCI_LIVE_WASM : FSCI_WEB_WASM));
/** The gallery's ops go to its own engine; every other op to the hero's. */
const route = (op: string) => get(op.startsWith("live.") ? "live" : "web");

/** Starts fetching an engine early, for a figure that is about to need it: fsci-web.wasm unless told otherwise. */
export const warm = (which: EngineName = "web") => void get(which).load();
export const engineUrl = (which: EngineName = "web") => get(which).url;
/**
 * An engine's Resource Timing entry. Its worker fetched it, so the entry is in the worker's
 * timeline rather than the page's; the worker passes it on once the browser records it.
 */
export const engineEntry = (which: EngineName = "web") => get(which).wire();

export interface Reply {
  ok: boolean;
  error?: string;
  /** Milliseconds the engine ran this request, measured around its `_start`. */
  ms: number;
  [key: string]: any;
}

/**
 * One request to the engine that carries `op`. Reply numbers are exact; non-finite values arrive
 * as "NaN", "inf" or "-inf" (see `decode`). It never rejects: an engine that could not be fetched
 * or that stopped comes back as `{ok: false, error}` with a sentence a figure can show as it is.
 */
export async function call(op: string, request: Record<string, unknown> = {}): Promise<Reply> {
  const e = route(op);
  const mine = stats[e.name];
  let r: Ran;
  try {
    r = await e.run(await e.load(), JSON.stringify({ op, ...request }));
  } catch {
    stats.failures++;
    mine.failures++;
    const offline = typeof navigator !== "undefined" && navigator.onLine === false;
    return {
      ok: false,
      ms: 0,
      error: offline
        ? "You appear to be offline, so the engine could not be downloaded. Reconnect and reload the page."
        : "The engine could not be downloaded or started in this browser. Reloading the page usually fixes it.",
    };
  }
  let reply: Reply;
  try {
    reply = JSON.parse(r.stdout);
  } catch {
    const why = r.stderr.trim().split("\n").filter(Boolean).at(-1);
    reply = { ok: false, error: why ? `The engine stopped: ${why}` : `The engine exited with code ${r.code}.`, ms: 0 };
  }
  reply.ms = r.ms;
  stats.calls++;
  stats.ms += r.ms;
  mine.calls++;
  mine.ms += r.ms;
  if (!reply.ok) {
    stats.failures++;
    mine.failures++;
  }
  for (const fn of listeners) fn(e.name);
  return reply;
}

/** A reply number back to a JavaScript number, keeping NaN and the infinities. */
export const decode = (v: unknown): number =>
  typeof v === "number" ? v : v === "NaN" ? NaN : v === "inf" ? Infinity : v === "-inf" ? -Infinity : Number(v);
export const decodeAll = (vs: unknown[]): number[] => vs.map(decode);
