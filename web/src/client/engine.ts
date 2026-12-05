/**
 * The engine the page runs: FrankenSciPy's own crates compiled to WebAssembly (engine/, a WASI
 * command). It is fetched and compiled once, when a figure first needs it; every call then runs it
 * on one JSON request.
 */
import { run } from "./wasi";

declare const FSCI_WEB_WASM: string;

let module: Promise<WebAssembly.Module> | undefined;
function load() {
  if (!module) {
    const started = performance.now();
    module = (async () => {
      let compiled: WebAssembly.Module;
      try {
        compiled = await WebAssembly.compileStreaming(fetch(FSCI_WEB_WASM));
      } catch {
        // A server that sends the wrong type: compile from the bytes instead.
        compiled = await WebAssembly.compile(await (await fetch(FSCI_WEB_WASM)).arrayBuffer());
      }
      stats.loadMs = performance.now() - started;
      return compiled;
    })();
    module.catch(() => (module = undefined));
  }
  return module;
}

/** What the engine has done on this page, for the figures that report it. */
export const stats = { calls: 0, ms: 0, loadMs: 0, failures: 0 };
const listeners = new Set<() => void>();
export const onCall = (fn: () => void) => listeners.add(fn);

/** Starts fetching the engine early, for a figure that is about to need it. */
export const warm = () => void load();
export const engineUrl = () => FSCI_WEB_WASM;

export interface Reply {
  ok: boolean;
  error?: string;
  /** Milliseconds the engine ran this request, measured around its `_start`. */
  ms: number;
  [key: string]: any;
}

/**
 * One request to the engine. Reply numbers are exact; non-finite values arrive as "NaN", "inf" or
 * "-inf" (see `decode`). It never rejects: an engine that could not be fetched or that stopped comes
 * back as `{ok: false, error}` with a sentence a figure can show as it is.
 */
export async function call(op: string, request: Record<string, unknown> = {}): Promise<Reply> {
  let r: Awaited<ReturnType<typeof run>>;
  try {
    r = await run(await load(), JSON.stringify({ op, ...request }));
  } catch {
    stats.failures++;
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
    reply = JSON.parse(new TextDecoder().decode(r.stdout));
  } catch {
    const why = r.stderr.trim().split("\n").filter(Boolean).at(-1);
    reply = { ok: false, error: why ? `The engine stopped: ${why}` : `The engine exited with code ${r.code}.`, ms: 0 };
  }
  reply.ms = r.ms;
  stats.calls++;
  stats.ms += r.ms;
  if (!reply.ok) stats.failures++;
  for (const fn of listeners) fn();
  return reply;
}

/** A reply number back to a JavaScript number, keeping NaN and the infinities. */
export const decode = (v: unknown): number =>
  typeof v === "number" ? v : v === "NaN" ? NaN : v === "inf" ? Infinity : v === "-inf" ? -Infinity : Number(v);
export const decodeAll = (vs: unknown[]): number[] => vs.map(decode);
