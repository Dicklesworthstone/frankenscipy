// Runs before the static assets: one canonical host, and the engines (fsci-web.wasm, and the
// gallery's fsci-live.wasm) sent with their type and their own brotli encoding.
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
      if (!plain.ok) return plain;
      return new Response(plain.body, { headers });
    }
    return env.ASSETS.fetch(request);
  },
};
