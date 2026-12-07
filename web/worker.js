// Runs before the static assets: one canonical host, and the engines (fsci-web.wasm, and the
// gallery's fsci-live.wasm), the scripts, the recorded data and the drawings sent with their type
// and their own brotli encoding.

/** The types of the text files the build stores beside a brotli copy, by extension (build.ts). */
const TEXT = new Map([
  ["js", "text/javascript; charset=utf-8"],
  ["json", "application/json"],
  ["svg", "image/svg+xml"],
]);

/**
 * _headers marks the content-hashed paths (/assets/, /wasm/, /data/ ...) immutable, and the assets
 * apply it to every answer under them, a miss included. A miss goes out as the site's other misses
 * do, to be asked for again: a missing address kept for a year by the browser or a cache would
 * stay broken after the file arrives (a deploy still going out, a reload after a failed download).
 */
function answer(response) {
  if (response.ok || response.status === 304 || !/\bimmutable\b/.test(response.headers.get("Cache-Control") ?? "")) return response;
  const miss = new Response(response.body, response);
  miss.headers.set("Cache-Control", "public, max-age=0, must-revalidate");
  return miss;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.hostname === "www.frankenscipy.com") {
      url.hostname = "frankenscipy.com";
      return Response.redirect(url.href, 308);
    }
    if (url.pathname.endsWith(".wasm")) {
      // The build stores each engine beside a copy compressed with brotli at its highest setting.
      const br = /\bbr\b/.test(request.headers.get("Accept-Encoding") ?? "");
      const headers = {
        "Content-Type": "application/wasm",
        "Cache-Control": "public, max-age=31536000, immutable",
        Vary: "Accept-Encoding",
      };
      if (br) {
        const packed = await env.ASSETS.fetch(new Request(new URL(`${url.pathname}.br`, url), request));
        if (packed.ok) {
          // Already encoded: the bytes go out as they are, marked as brotli.
          return new Response(packed.body, { headers: { ...headers, "Content-Encoding": "br" }, encodeBody: "manual" });
        }
      }
      const plain = await env.ASSETS.fetch(request);
      if (!plain.ok) return answer(plain);
      return new Response(plain.body, { headers });
    }
    // Scripts, recorded data and drawings are stored beside a brotli copy as well. The copy goes out
    // with the file's own type and the cache policy and ETag the assets give the copy (so a
    // revalidation compares like with like); without one, the plain file, compressed by the CDN.
    const type = TEXT.get(url.pathname.slice(url.pathname.lastIndexOf(".") + 1));
    if (type && /\bbr\b/.test(request.headers.get("Accept-Encoding") ?? "")) {
      const packed = await env.ASSETS.fetch(new Request(new URL(`${url.pathname}.br`, url), request));
      if (packed.ok || packed.status === 304) {
        const headers = new Headers(packed.headers);
        headers.set("Content-Type", type);
        headers.set("Content-Encoding", "br");
        headers.set("Vary", "Accept-Encoding");
        return new Response(packed.body, { status: packed.status, headers, encodeBody: "manual" });
      }
    }
    return answer(await env.ASSETS.fetch(request));
  },
};
