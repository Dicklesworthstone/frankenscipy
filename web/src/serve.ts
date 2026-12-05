/** Serves out/ the way the Worker does: directories as index.html, the 404 page for anything missing. */
import { statSync } from "node:fs";
import { join, resolve } from "node:path";

const out = resolve(import.meta.dir, "..", process.env.OUT_DIR ?? "out");
const port = Number(process.env.PORT ?? 8787);
Bun.serve({
  port,
  hostname: "127.0.0.1",
  fetch(req) {
    const url = new URL(req.url);
    let path = join(out, decodeURIComponent(url.pathname));
    if (!path.startsWith(out)) return new Response("No", { status: 400 });
    if (statSync(path, { throwIfNoEntry: false })?.isDirectory()) path = join(path, "index.html");
    const file = Bun.file(path);
    if (!statSync(path, { throwIfNoEntry: false })?.isFile()) {
      return new Response(Bun.file(join(out, "404.html")), { status: 404, headers: { "content-type": "text/html" } });
    }
    const headers: Record<string, string> = { "cache-control": "no-store" };
    if (path.endsWith(".wasm")) headers["content-type"] = "application/wasm";
    return new Response(file, { headers });
  },
});
console.log(`Serving ${out} at http://127.0.0.1:${port}/`);
