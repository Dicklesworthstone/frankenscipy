# frankenscipy.com

The website for FrankenSciPy. The home page makes the case for the project in seven chapters, and
most of its figures run FrankenSciPy itself: the crates are compiled to WebAssembly (`engine/`) and
called from the page, and their answers are compared with what SciPy 1.17.1 returned for the same
inputs when the page was built (`tools/`).

## Build and preview

Run these in `web/` with Bun and a Rust toolchain installed.

```sh
bun install --frozen-lockfile
bun run wasm      # engine/build.sh: the crates → engine/dist/fsci-web.wasm and fsci-live.wasm
bun run dev       # build into out/, check it, serve it at http://127.0.0.1:8787
```

`bun run build` writes static pages to `out/` and then checks every internal link, anchor and
share card, and that every recorded dataset came from the pinned SciPy. Pages read without
JavaScript; the figures need it.

`bun run record` re-records SciPy's answers. It creates `web/.oracle`, a virtual environment with
exactly SciPy 1.17.1 and NumPy 2.4.3 (the pair `fsci_runtime::scipy_incumbent` pins), and refuses
to run under any other version.

## Layout

| Path | Holds |
| --- | --- |
| `src/home.ts`, `src/chapters/` | The home page, one module per chapter, rendered to HTML at build time |
| `src/figures/<chapter>-<name>.ts` | One module per figure, `export default function mount(root)`; `lib.ts` holds shared helpers |
| `src/styles/NN-<chapter>.css` | One stylesheet per chapter, appended to `static/home.css` |
| `src/data.ts` | Facts read from the repository at build time: counts of crates, tests, diff files, tolerances, the census |
| `src/client/` | The page script: figure loading, the engine bridge, the workers that run the engines through the WASI shim (one per engine), recorded-data fetches |
| `engine/` | Two WASI commands over the real crates, each one JSON request on stdin, one reply on stdout. `fsci-web.wasm` (`src/main.rs`): one cargo feature and one module per chapter (`src/<chapter>.rs`), the engine the hero needs at load. `fsci-live.wasm` (`src/gallery.rs`): the overview's live gallery, one feature `live-<tile>` and one module per tile (`src/live/<tile>.rs`), loaded when the first tile is about to be seen. Ops named `live.<tile>` go to the second |
| `tools/rec_<chapter>.py` | What SciPy returns for each figure's inputs, written to `static/data/<name>.json` |
| `static/` | `site.css` and `site.js` (every page), `home.css` (shared components), the icon, recorded data |
| `src/stills.ts`, `media/` | `bun run stills` draws the share cards (`media/share/<id>.jpg`, 1200×630, and `<id>-wide.jpg`, 1200×600) and each chapter opener's picture (`media/art/<id>.jpg`) from recorded data and the engine, run through the same WASI shim the pages use. Build again afterwards so the pages pick up the new hashes |

## Rules the figures keep

- A figure that shows FrankenSciPy computing something calls the engine; nothing on the page is a
  mock-up of the library. Each live figure names the crates it ran (`source` in `figure()`).
- A comparison with SciPy compares the same inputs, recorded by `tools/record.sh`, and reports what
  it finds, including differences. "Bit-identical" means equal bit patterns, compared with `ulps()`.
- Claims about tests say whether the test asserts the property or measures and logs it.
- Numbers about the repository come from `src/data.ts`, never typed by hand.

## Working on one chapter alone

```sh
FEATURES=hero,casp TARGET_DIR=engine/target-casp DIST=engine/dist-casp bash engine/build.sh
ONLY=casp OUT_DIR=out-casp ENGINE_DIST=engine/dist-casp bun src/build.ts
OUT_DIR=out-casp PORT=8790 bun src/serve.ts
```

`ONLY` builds the hero and one chapter, so a chapter in progress cannot break another's build.

One tile of the overview's live gallery, without rebuilding the hero's engine (its `fsci-web.wasm`
still comes from `engine/dist`):

```sh
ONLY_LIVE=1 LIVE_FEATURES=live-heat TARGET_DIR=engine/target-heat LIVE_DIST=engine/dist-heat bash engine/build.sh
bash tools/record.sh live-heat     # static/data/live-heat.json and media/live/heat.svg
LIVE_DIST=engine/dist-heat OUT_DIR=out-heat bun src/build.ts
OUT_DIR=out-heat PORT=8788 bun src/serve.ts
```

## Publish

`bun run deploy` rebuilds the engine and the site and publishes `out/` to the Cloudflare Worker in
`wrangler.jsonc`, which serves frankenscipy.com and redirects www to it.
