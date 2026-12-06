/**
 * Tile 9 of the overview's live gallery: spatial, clusters and images, one crate per tab, all three
 * on the gallery's engine (fsci-live.wasm, op `live.space` with a `mode`):
 *
 * - Voronoi (fsci-spatial): 40 points, their Voronoi cells, Delaunay triangulation and convex hull.
 *   A tap adds a point and the diagram is solved again; the pointer, or a keyboard cursor, lights
 *   the nearest point found by the crate's KDTree. The vertices and triangles are compared with
 *   SciPy 1.17.1's Qhull on the 40 starting points.
 * - k-means (fsci-cluster): 300 points from five blobs, `kmeans2` from k of the points as starting
 *   centroids, played one Lloyd iteration at a time. The centroids are compared with SciPy's
 *   `kmeans2` from the same start, for every k the slider offers.
 * - Edges (fsci-ndimage): SciPy's `ascent` photograph smoothed by a Gaussian (`gaussian_filter1d`
 *   along each axis, as SciPy's `gaussian_filter` runs), then the gradient magnitude by `sobel`
 *   along both axes, glowing over the dimmed photograph, and `label` counting the edge regions.
 *   The magnitudes are compared with SciPy's on a grid of pixels at the recorded sigma.
 *
 * tools/rec_live_space.py records SciPy's answers and draws the still, the Voronoi tab as it opens,
 * with the layout numbers below.
 */
import { call, decodeAll, warm } from "../client/engine";
import { C, doubles, ease, fit, reduced, viridis } from "./lib";
import { addRange, addSeg, bytes, digits, floats32, frames, latest, oneAtATime, recorded, STAGE, tile, type Digits } from "./_live-common";

interface Rec {
  box: [number, number, number, number];
  voronoi: { points: string; vertices: string; triangles: number[]; ntri: number; nn: number };
  kmeans: { data: string; k: number; iter: number; init: Record<string, number[]>; centroids: Record<string, string>; steps: Record<string, number> };
  edges: { w: number; h: number; pixels: string; sigma: number; stride: number; offset: number; sample: string };
}

/**
 * The drawing's box on the 400×300 stage, the same for every tab (4:3, 4% in from each side), and
 * the Voronoi tab's colours and marks: the numbers tools/rec_live_space.py draws the still with
 * (BOX, TONE, FILL_OPACITY, POINT_R, HULL there).
 */
const BOX = { x: 16, y: 12, w: 368, h: 276 };
const TONE = [0.05, 0.89] as const;
const FILL_OPACITY = 0.76;
const POINT_R = 2.4;
const HULL = "rgb(254 240 150)";
/** The most points the Voronoi tab holds; past it a new point replaces the oldest one added. */
const MAX_POINTS = 150;
/** The edge tab's look: the photograph's brightness under the edges, the curve that lifts faint edges, and where along viridis the faintest start. */
const DIM = 0.42;
const GAMMA = 0.85;
const LOW = 0.1;
/** One Lloyd iteration on screen: the centroids glide for GLIDE ms, then hold. */
const STEP_MS = 520;
const GLIDE = 340;
const NS = "http://www.w3.org/2000/svg";

type Tab = "vor" | "km" | "edge";

/** A coordinate to two decimals, as the still writes them; quicker than toFixed in the drawing's long loops. */
const f2 = (v: number) => String(Math.round(v * 100) / 100);
const group = (n: number) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
/** Each cell's place along viridis by the rank of its area, as rec_live_space.py `cell_tones`. */
function tones(areas: ArrayLike<number>) {
  const n = areas.length;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => areas[a]! - areas[b]!);
  const t = new Float64Array(n);
  order.forEach((i, r) => (t[i] = TONE[0] + (TONE[1] * r) / Math.max(1, n - 1)));
  return t;
}
/** A cluster's colour: along viridis from blue to yellow, the dark end left out on a dark ground. */
const clusterColour = (c: number, k: number, alpha = 1) => viridis(0.3 + (0.7 * c) / Math.max(1, k - 1), alpha);

export default async function mount(root: HTMLElement) {
  const t = tile(root, "fsci-spatial");
  const stage = t.stage;
  stage.classList.add("lvx-stage");
  const chip = root.querySelector<HTMLElement>("[data-chip]")!;

  /* ---------- The drawing: one layer per tab, a shared frame, and a tag ---------- */
  const vorSvg = document.createElementNS(NS, "svg");
  vorSvg.setAttribute("viewBox", `0 0 ${STAGE.w} ${STAGE.h}`);
  vorSvg.setAttribute("class", "lvx-layer lvx-vor");
  vorSvg.setAttribute("aria-hidden", "true");
  vorSvg.innerHTML = `<defs><clipPath id="lvx-box"><rect x="${BOX.x}" y="${BOX.y}" width="${BOX.w}" height="${BOX.h}" rx="8"/></clipPath></defs><g clip-path="url(#lvx-box)"><rect x="${BOX.x}" y="${BOX.y}" width="${BOX.w}" height="${BOX.h}" fill="#03060a"/><g class="lvx-cells" stroke="#05080c" stroke-width="1.6" stroke-linejoin="round"></g><path class="lvx-tri" fill="none" stroke="#fff" stroke-opacity="0.34" stroke-width="0.75"/><path class="lvx-hull" fill="none" stroke="${HULL}" stroke-width="1.6" stroke-linejoin="round"/><g class="lvx-hot"><path class="lvx-hot-cell"/><path class="lvx-hot-line"/><circle class="lvx-hot-ring" r="6"/></g><path class="lvx-pts" fill="#fff" stroke="#05080c" stroke-width="1"/><path class="lvx-new" fill="none" stroke="#fff" stroke-width="1.4"/></g><g class="lvx-cursor"><path d="M-9 0H-3M3 0H9M0 -9V-3M0 3V9"/><circle r="1.6"/></g>`;
  const kmCanvas = document.createElement("canvas");
  kmCanvas.className = "lvx-layer lvx-km";
  kmCanvas.setAttribute("aria-hidden", "true");
  const edgeCanvas = document.createElement("canvas");
  edgeCanvas.className = "lvx-layer lvx-edge";
  edgeCanvas.setAttribute("aria-hidden", "true");
  const frame = document.createElementNS(NS, "svg");
  frame.setAttribute("viewBox", `0 0 ${STAGE.w} ${STAGE.h}`);
  frame.setAttribute("class", "lvx-frame");
  frame.setAttribute("aria-hidden", "true");
  frame.innerHTML = `<rect x="${BOX.x + 0.5}" y="${BOX.y + 0.5}" width="${BOX.w - 1}" height="${BOX.h - 1}" rx="7.5" fill="none" stroke="rgba(190,210,230,0.22)"/>`;
  const tag = document.createElement("p");
  tag.className = "lvx-tag";
  tag.setAttribute("aria-hidden", "true");
  stage.append(vorSvg, kmCanvas, edgeCanvas, frame, tag);
  const $v = <T extends Element>(sel: string) => vorSvg.querySelector<T>(sel)!;
  const cellsG = $v<SVGGElement>(".lvx-cells");
  const triPath = $v<SVGPathElement>(".lvx-tri");
  const hullPath = $v<SVGPathElement>(".lvx-hull");
  const ptsPath = $v<SVGPathElement>(".lvx-pts");
  const newPath = $v<SVGPathElement>(".lvx-new");
  const hot = $v<SVGGElement>(".lvx-hot");
  const hotCell = $v<SVGPathElement>(".lvx-hot-cell");
  const hotLine = $v<SVGPathElement>(".lvx-hot-line");
  const hotRing = $v<SVGCircleElement>(".lvx-hot-ring");
  const cursorG = $v<SVGGElement>(".lvx-cursor");
  hot.style.display = "none";

  /* ---------- The controls: the tabs, and one control for each tab ---------- */
  let tab: Tab = "vor";
  // Both bound once the recording is in: until then a control only moves the value it holds.
  let changed: (what: Tab | "tab") => void = () => {};
  let redraw: () => void = () => {};
  addSeg(
    t,
    "space",
    "Which demo",
    [
      ["vor", "Voronoi"],
      ["km", "k-means"],
      ["edge", "Edges"],
    ],
    tab,
    (v) => {
      tab = v as Tab;
      showTab();
      changed("tab");
    },
  );
  t.controls.querySelector("[data-seg]")!.classList.add("lvx-tabs");
  t.controls.insertAdjacentHTML("beforeend", `<button type="button" class="lvx-reset" disabled aria-label="Reset the points">Reset</button>`);
  const reset = t.controls.lastElementChild as HTMLButtonElement;
  // The sliders open where the recording does (rec_live_space.py K and SIGMA).
  let k = 5;
  addRange(t, { name: "k", label: "Clusters k", min: 2, max: 8, step: 1, value: k, shown: String, onInput: (v) => ((k = v), changed("km")) });
  let sigma = 1.5;
  addRange(t, {
    name: "sigma",
    label: "Gaussian sigma",
    min: 0.5,
    max: 4,
    step: 0.25,
    value: sigma,
    shown: (v) => v.toFixed(2),
    onInput: (v) => ((sigma = v), changed("edge")),
  });
  const perTab: Record<Tab, HTMLElement> = {
    vor: reset,
    km: t.controls.querySelector('[data-range="k"]')!,
    edge: t.controls.querySelector('[data-range="sigma"]')!,
  };
  // A narrow tile shows each slider's symbol alone; the input keeps its whole name. No Greek
  // letters in drawn text: the first one would fetch the fonts' Greek subset and lay out the page again.
  perTab.km.querySelector("b")!.innerHTML = `<span class="lvx-long">Clusters </span>k`;
  perTab.edge.querySelector("b")!.innerHTML = `<span class="lvx-long">Gaussian </span>sigma`;
  const layers: Record<Tab, Element> = { vor: vorSvg, km: kmCanvas, edge: edgeCanvas };
  function showTab() {
    for (const k of Object.keys(layers) as Tab[]) {
      layers[k].classList.toggle("lvx-on", k === tab);
      perTab[k].classList.toggle("lvx-off", k !== tab);
    }
    stage.dataset.tab = tab;
  }
  showTab();

  await t.near();
  warm("live");
  const rec = await recorded<Rec>("live-space");

  /* ---------- The chip: each tab's own comparison with SciPy ---------- */
  const chips: Partial<Record<Tab, { d: Digits; what: string; note: string }>> = {};
  function showChip() {
    const c = chips[tab];
    if (!c) {
      chip.className = "lv-chip";
      chip.innerHTML = `<i aria-hidden="true"></i>Recorded by SciPy 1.17.1`;
      chip.removeAttribute("title");
      return;
    }
    t.agree(c.d, c.what);
    chip.title += ` ${c.note}`;
  }
  let failed = false;
  const fail = (error?: string) => {
    failed = true;
    t.fail(error);
  };

  /* ================= Voronoi ================= */
  const start = Array.from(doubles(rec.voronoi.points));
  const N0 = start.length / 2;
  let pts = start.slice();
  interface Diagram {
    /** Each cell's corners: `counts[i]` (x, y) pairs for point i, in order, f32. */
    counts: number[];
    corners: Float32Array;
    areas: Float32Array;
    /** The cells as SVG paths and their places along viridis, made in the first frame after the reply. */
    polys: string[] | null;
    tone: Float64Array | null;
    edges: number[];
    hull: number[];
    ntri: number;
    nn: number;
    ms: number;
  }
  let vor: Diagram | null = null;
  let vorDrawn = false;
  /** The engine's exact vertices and triangles for the starting points, compared a frame after the drawing. */
  let toCompare: { triangles: number[]; vertices: unknown[] } | null = null;
  /** The point the pointer or the keyboard cursor is nearest, by the KDTree, and how far. */
  let near: { index: number; dist: number; at: [number, number] } | null = null;
  let cursor: [number, number] = [BOX.x + BOX.w / 2, BOX.y + BOX.h / 2];
  let fresh = -1;

  const freshVor = latest();
  /**
   * Solves the diagram of `pts`: "ok", "stale" when a newer request overtook it, or "failed". The
   * reply is only kept here; the frames after it make the paths, draw them, and compare.
   */
  async function solve(compare = false): Promise<"ok" | "stale" | "failed"> {
    const reply = await freshVor(call("live.space", { mode: "voronoi", points: pts, box: [BOX.x, BOX.y, BOX.w, BOX.h], compare }));
    if (!reply) return "stale";
    if (!reply.ok) {
      if (!vor) fail(reply.error);
      return "failed";
    }
    vor = {
      counts: reply.counts as number[],
      corners: floats32(reply.cells as string),
      areas: floats32(reply.areas as string),
      polys: null,
      tone: null,
      edges: reply.edges as number[],
      hull: reply.hull as number[],
      ntri: Number(reply.ntri),
      nn: Number(reply.nn),
      ms: Number(reply.ms),
    };
    if (compare) toCompare = { triangles: reply.triangles as number[], vertices: reply.vertices as unknown[] };
    vorDrawn = false;
    return "ok";
  }

  /** The comparison with SciPy's Qhull on the starting points: the same triangles, and the vertices' digits. */
  function compareVor(c: { triangles: number[]; vertices: unknown[] }) {
    const want = rec.voronoi.triangles;
    if (c.triangles.length !== want.length || c.triangles.some((v, i) => v !== want[i])) return;
    chips.vor = {
      d: digits(decodeAll(c.vertices), doubles(rec.voronoi.vertices)),
      what: "Voronoi vertex coordinates",
      note: `The Delaunay triangulation is SciPy’s too, the same ${rec.voronoi.ntri} triangles. Compared on the ${N0} starting points; points you add are solved live.`,
    };
    if (tab === "vor") showChip();
  }

  /**
   * Draws the Voronoi tab; true while there is more to do. A new diagram takes three frames, so
   * that none of them carries all the work: its paths, then the drawing, then the comparison.
   */
  function drawVor() {
    const v = vor;
    if (!v) return false;
    if (!v.polys) {
      const polys: string[] = [];
      let o = 0;
      for (const n of v.counts) {
        let d = "";
        for (let j = 0; j < n; j++, o += 2) d += `${j ? "L" : "M"}${f2(v.corners[o]!)} ${f2(v.corners[o + 1]!)}`;
        polys.push(n ? `${d}Z` : "");
      }
      v.polys = polys;
      v.tone = tones(v.areas);
      return true;
    }
    let more = false;
    if (!vorDrawn) {
      vorDrawn = true;
      let cells = "";
      v.polys.forEach((d, i) => {
        if (d) cells += `<path d="${d}" fill="${viridis(v.tone![i]!)}" fill-opacity="${FILL_OPACITY}"/>`;
      });
      cellsG.innerHTML = cells;
      let tri = "";
      for (let e = 0; e < v.edges.length; e += 2) {
        const a = v.edges[e]! * 2;
        const b = v.edges[e + 1]! * 2;
        tri += `M${f2(pts[a]!)} ${f2(pts[a + 1]!)}L${f2(pts[b]!)} ${f2(pts[b + 1]!)}`;
      }
      triPath.setAttribute("d", tri);
      hullPath.setAttribute("d", `M${v.hull.map((h) => `${f2(pts[2 * h]!)} ${f2(pts[2 * h + 1]!)}`).join("L")}Z`);
      let dots = "";
      for (let i = 0; i < pts.length; i += 2)
        dots += `M${f2(pts[i]! - POINT_R)} ${f2(pts[i + 1]!)}a${POINT_R} ${POINT_R} 0 1 0 ${2 * POINT_R} 0a${POINT_R} ${POINT_R} 0 1 0 ${-2 * POINT_R} 0`;
      ptsPath.setAttribute("d", dots);
      newPath.setAttribute("d", fresh >= 0 ? ring(pts[2 * fresh]!, pts[2 * fresh + 1]!, 5.5) : "");
      reset.disabled = pts.length === start.length && pts.every((p, i) => p === start[i]);
      more = toCompare !== null;
    } else if (toCompare) {
      compareVor(toCompare);
      toCompare = null;
    }
    if (near && near.index < pts.length / 2) {
      const [x, y] = [pts[2 * near.index]!, pts[2 * near.index + 1]!];
      hotCell.setAttribute("d", v.polys[near.index] ?? "");
      hotLine.setAttribute("d", `M${f2(near.at[0])} ${f2(near.at[1])}L${f2(x)} ${f2(y)}`);
      hotRing.setAttribute("cx", f2(x));
      hotRing.setAttribute("cy", f2(y));
      hot.style.display = "";
    } else hot.style.display = "none";
    cursorG.setAttribute("transform", `translate(${f2(cursor[0])} ${f2(cursor[1])})`);
    return more;
  }
  const ring = (x: number, y: number, r: number) => `M${f2(x - r)} ${f2(y)}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`;

  function reportVor() {
    if (!vor) {
      t.readout([
        [
          "Cells · tri",
          `${N0} · ${rec.voronoi.ntri}`,
          `SciPy’s Voronoi diagram of the ${N0} points has ${N0} cells, and its Delaunay triangulation ${rec.voronoi.ntri} triangles`,
        ],
        [
          "Mean NN",
          rec.voronoi.nn.toFixed(1),
          "The mean distance from each point to its nearest neighbour, in the drawing’s units (400 across), from SciPy’s KDTree",
        ],
        ["fsci-spatial", "–", "fsci-spatial’s Delaunay, Voronoi, ConvexHull and KDTree, timed inside the engine in this tab"],
      ]);
      return;
    }
    const n = pts.length / 2;
    t.readout([
      ["Cells · tri", `${n} · ${vor.ntri}`, `${n} Voronoi cells, one for each point, and ${vor.ntri} Delaunay triangles`],
      near
        ? [
            "Nearest",
            `#${near.index + 1} at ${near.dist.toFixed(1)}`,
            "The point nearest the pointer, and how far it is in the drawing’s units (400 across), found by fsci-spatial’s KDTree",
          ]
        : [
            "Mean NN",
            vor.nn.toFixed(1),
            "The mean distance from each point to its nearest neighbour, in the drawing’s units (400 across), from fsci-spatial’s KDTree",
          ],
      [
        "fsci-spatial",
        `${vor.ms.toFixed(2)} ms`,
        `fsci-spatial’s Delaunay, Voronoi, ConvexHull and KDTree of the ${n} points, timed inside the engine in this tab`,
      ],
    ]);
    t.describe(
      `${n} points, their Voronoi cells coloured from dark to bright by area, the ${vor.ntri} triangles of their Delaunay triangulation, and their convex hull${near ? `; point ${near.index + 1} is nearest the cursor` : ""}. Tap or press Enter to add a point; arrow keys move the cursor.`,
    );
  }

  const queryNear = oneAtATime(async (at: [number, number] | null) => {
    if (!at) {
      near = null;
      changed("vor");
      return;
    }
    const reply = await call("live.space", { mode: "nearest", points: pts, at });
    if (!reply.ok || tab !== "vor") return;
    near = { index: Number(reply.index), dist: Number(reply.dist), at };
    changed("vor");
  });

  async function add(x: number, y: number) {
    for (let i = 0; i < pts.length; i += 2) if (Math.hypot(pts[i]! - x, pts[i + 1]! - y) < 2) return;
    const before = pts.slice();
    pts.push(Math.round(x * 100) / 100, Math.round(y * 100) / 100);
    if (pts.length / 2 > MAX_POINTS) pts.splice(2 * N0, 2);
    fresh = pts.length / 2 - 1;
    const result = await solve();
    if (result === "failed") {
      pts = before;
      fresh = -1;
    }
    if (result !== "ok") return;
    near = null;
    if (matchMedia("(hover: hover)").matches) queryNear([x, y]);
    changed("vor");
  }

  /* ---- Pointing and the keyboard, on the Voronoi tab ---- */
  const toStage = (e: { clientX: number; clientY: number }): [number, number] | null => {
    const r = stage.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * STAGE.w;
    const y = ((e.clientY - r.top) / r.height) * STAGE.h;
    return x >= BOX.x && x <= BOX.x + BOX.w && y >= BOX.y && y <= BOX.y + BOX.h ? [x, y] : null;
  };
  stage.addEventListener("pointermove", (e) => {
    if (tab !== "vor" || !vor || failed || e.pointerType === "touch") return;
    const at = toStage(e);
    if (at || near) queryNear(at);
  });
  stage.addEventListener("pointerleave", () => {
    if (tab === "vor" && near) queryNear(null);
  });
  stage.addEventListener("click", (e) => {
    if (tab !== "vor" || !vor || failed) return;
    const at = toStage(e);
    if (at) void add(at[0], at[1]);
  });
  stage.addEventListener("keydown", (e) => {
    if (tab !== "vor" || !vor || failed) return;
    const step = e.shiftKey ? 24 : 6;
    const moves: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    const d = moves[e.key];
    if (d) {
      e.preventDefault();
      cursor = [Math.min(BOX.x + BOX.w - 2, Math.max(BOX.x + 2, cursor[0] + d[0])), Math.min(BOX.y + BOX.h - 2, Math.max(BOX.y + 2, cursor[1] + d[1]))];
      queryNear(cursor);
      changed("vor");
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      void add(cursor[0], cursor[1]);
    } else if ((e.key === "Backspace" || e.key === "Delete") && pts.length > start.length) {
      e.preventDefault();
      pts.splice(pts.length - 2, 2);
      fresh = -1;
      void solve().then(() => queryNear(cursor));
    }
  });
  stage.addEventListener("focus", () => {
    // Only a keyboard focus shows the cursor; a click focuses the stage too, where the pointer is.
    if (tab === "vor" && vor && stage.matches(":focus-visible")) queryNear(cursor);
  });
  stage.addEventListener("blur", () => {
    if (tab === "vor" && near) queryNear(null);
  });
  reset.addEventListener("click", () => {
    pts = start.slice();
    fresh = -1;
    near = null;
    void solve().then(() => changed("vor"));
  });

  /* ================= k-means ================= */
  const data = doubles(rec.kmeans.data);
  const npts = data.length / 2;
  interface Run {
    k: number;
    /** The centroids before each move and after the last, f32, `steps + 1` rows of k (x, y). */
    trail: Float32Array;
    /** Each point's cluster before each move, `steps` rows of the points. */
    labels: Uint8Array;
    steps: number;
    ms: number;
    /** When the animation started, by performance.now(); 0 until its first frame. */
    t0: number;
  }
  let run: Run | null = null;
  /** The step the readout last showed, and whether the run had converged then. */
  let shownStep = -1;
  let shownDone = false;
  const freshKm = latest();
  async function cluster() {
    const want = k;
    const init: number[] = [];
    for (const i of rec.kmeans.init[String(want)]!) init.push(data[2 * i]!, data[2 * i + 1]!);
    const reply = await freshKm(call("live.space", { mode: "kmeans", data: rec.kmeans.data, init, iter: rec.kmeans.iter }));
    if (!reply) return;
    if (!reply.ok) return fail(reply.error);
    run = { k: want, trail: floats32(reply.trail as string), labels: bytes(reply.labels as string), steps: Number(reply.steps), ms: Number(reply.ms), t0: 0 };
    shownStep = -1;
    chips.km = {
      d: digits(decodeAll(reply.centroids as unknown[]), doubles(rec.kmeans.centroids[String(want)]!)),
      what: "centroid coordinates",
      note: `Both start from the same ${want} points as centroids (minit='matrix') and run ${rec.kmeans.iter} iterations.`,
    };
    if (tab === "km") showChip();
    redraw();
  }
  let kmScale = 0;
  fit(kmCanvas, (w, _h, ratio) => {
    kmScale = (w * ratio) / STAGE.w;
    redraw();
  });
  /**
   * Draws the run at `now`, true while there is more to show. The points wait in grey for HOLD
   * ms; then each Lloyd step colours every point by its nearest centroid and glides the centroids
   * to the means of their points, until no point changes cluster.
   */
  const HOLD = 0.6 * STEP_MS;
  function drawKm(now: number) {
    const ctx = kmCanvas.getContext("2d");
    if (!ctx || !kmScale) return false;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, kmCanvas.width, kmCanvas.height);
    ctx.setTransform(kmScale, 0, 0, kmScale, 0, 0);
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(BOX.x, BOX.y, BOX.w, BOX.h, 8);
    ctx.fillStyle = "rgb(3 6 10 / 0.55)";
    ctx.fill();
    ctx.clip();
    const r = run;
    // `step` moves done, the next one `glide` of the way; `lab` the points' clusters, null while grey.
    let step = 0;
    let glide = 0;
    let lab: Uint8Array | null = null;
    if (r) {
      if (!r.t0) r.t0 = now;
      const time = reduced ? Infinity : now - r.t0 - HOLD;
      if (time >= 0) {
        step = Math.min(r.steps, Math.floor(time / STEP_MS));
        glide = step < r.steps ? ease((time - step * STEP_MS) / GLIDE) : 0;
        const row = Math.min(step, r.steps - 1) * npts;
        lab = r.labels.subarray(row, row + npts);
      }
    }
    const kk = r?.k ?? k;
    const cx = new Float64Array(kk);
    const cy = new Float64Array(kk);
    if (r) {
      const a = step * kk * 2;
      const b = Math.min(step + 1, r.steps) * kk * 2;
      for (let c = 0; c < kk; c++) {
        cx[c] = r.trail[a + 2 * c]! + (r.trail[b + 2 * c]! - r.trail[a + 2 * c]!) * glide;
        cy[c] = r.trail[a + 2 * c + 1]! + (r.trail[b + 2 * c + 1]! - r.trail[a + 2 * c + 1]!) * glide;
      }
    }
    // Spokes from each point to its centroid, then the points, one path per cluster.
    if (lab) {
      ctx.lineWidth = 0.6;
      for (let c = 0; c < kk; c++) {
        ctx.beginPath();
        for (let i = 0; i < npts; i++) {
          if (lab[i] !== c) continue;
          ctx.moveTo(data[2 * i]!, data[2 * i + 1]!);
          ctx.lineTo(cx[c]!, cy[c]!);
        }
        ctx.strokeStyle = clusterColour(c, kk, 0.22);
        ctx.stroke();
      }
    }
    for (let c = 0; c < (lab ? kk : 1); c++) {
      ctx.beginPath();
      for (let i = 0; i < npts; i++) {
        if (lab && lab[i] !== c) continue;
        ctx.moveTo(data[2 * i]! + 2.3, data[2 * i + 1]!);
        ctx.arc(data[2 * i]!, data[2 * i + 1]!, 2.3, 0, 2 * Math.PI);
      }
      ctx.fillStyle = lab ? clusterColour(c, kk) : C.muted;
      ctx.fill();
    }
    if (r) {
      // Each centroid's path so far, dashed, then the centroid.
      ctx.lineWidth = 1.2;
      ctx.lineJoin = "round";
      ctx.setLineDash([3, 2.5]);
      ctx.strokeStyle = "rgb(255 255 255 / 0.6)";
      ctx.beginPath();
      for (let c = 0; c < kk; c++) {
        ctx.moveTo(r.trail[2 * c]!, r.trail[2 * c + 1]!);
        for (let i = 1; i <= step; i++) ctx.lineTo(r.trail[(i * kk + c) * 2]!, r.trail[(i * kk + c) * 2 + 1]!);
        ctx.lineTo(cx[c]!, cy[c]!);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      for (let c = 0; c < kk; c++) {
        ctx.beginPath();
        ctx.arc(cx[c]!, cy[c]!, 7.2, 0, 2 * Math.PI);
        ctx.fillStyle = C.ink;
        ctx.fill();
        ctx.beginPath();
        ctx.arc(cx[c]!, cy[c]!, 5.2, 0, 2 * Math.PI);
        ctx.fillStyle = clusterColour(c, kk);
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = "#fff";
        ctx.stroke();
      }
    }
    ctx.restore();
    if (!r) return false;
    const done = step >= r.steps;
    if (step !== shownStep || done !== shownDone) {
      shownStep = step;
      shownDone = done;
      tag.textContent = done ? "Converged" : `Lloyd step ${step + 1}`;
      reportKm();
    }
    return !done;
  }
  function reportKm() {
    const r = run;
    const kk = r?.k ?? k;
    t.readout([
      [`${npts} points`, `k = ${kk}`, `${npts} points from five Gaussian blobs, in ${kk} clusters`],
      r && shownDone
        ? ["Converged in", `${r.steps} steps`, "Lloyd iterations until no point changes cluster"]
        : [
            "Lloyd step",
            r && shownStep >= 0 ? `${shownStep + 1} of ${r.steps}` : "–",
            "Each step gives every point to its nearest centroid (vq), then moves each centroid to the mean of its points",
          ],
      [
        "fsci-cluster",
        r ? `${r.ms.toFixed(2)} ms` : "–",
        `fsci-cluster’s kmeans2 of the ${npts} points, ${rec.kmeans.iter} iterations, timed inside the engine in this tab`,
      ],
    ]);
    t.describe(
      r
        ? `${npts} points in ${r.k} clusters by k-means, each cluster in its own colour with lines to its centroid, and dashed trails where the ${r.k} centroids moved over ${r.steps} Lloyd steps${shownDone ? ", now converged" : ""}.`
        : `${npts} points from five blobs, about to be clustered.`,
    );
  }

  /* ================= Edges ================= */
  const E = rec.edges;
  edgeCanvas.width = E.w;
  edgeCanvas.height = E.h;
  let edge: { mag: Uint8Array; regions: number; ms: number; sigma: number } | null = null;
  let edgeDrawn = false;
  /**
   * Made the first time the tab is shown: the photograph's pixels, and for each byte of magnitude
   * how much of the dimmed photograph stays (`keep`) and the colour laid over it (`over`, r g b).
   */
  let look: { photo: Uint8Array; keep: Float32Array; over: Float32Array; image: ImageData } | null = null;
  const edgeCall = oneAtATime(async (s: number) => {
    const compare = s === E.sigma && !chips.edge;
    const reply = await call("live.space", { mode: "edges", w: E.w, h: E.h, pixels: E.pixels, sigma: s, stride: compare ? E.stride : 0, offset: E.offset });
    if (!reply.ok) return fail(reply.error);
    edge = { mag: bytes(reply.mag as string), regions: Number(reply.regions), ms: Number(reply.ms), sigma: s };
    if (compare)
      chips.edge = {
        d: digits(doubles(reply.sample as string), doubles(E.sample)),
        what: "sampled edge magnitudes",
        note: `Sampled every ${E.stride}th row and column of the ${E.w} × ${E.h} picture at sigma = ${E.sigma}, mode 'reflect', truncate 4.`,
      };
    if (tab === "edge") showChip();
    edgeDrawn = false;
    redraw();
  });
  /** Draws the edge tab; true while there is more to do. The first time, one frame makes `look` and the next paints. */
  function drawEdge() {
    const ctx = edgeCanvas.getContext("2d");
    if (!ctx || edgeDrawn) return false;
    if (!look) {
      const keep = new Float32Array(256);
      const over = new Float32Array(768);
      for (let b = 0; b < 256; b++) {
        const a = (b / 255) ** GAMMA;
        keep[b] = (1 - a) * DIM;
        const rgb = viridis(LOW + (1 - LOW) * a).match(/\d+/g)!;
        for (let c = 0; c < 3; c++) over[3 * b + c] = Number(rgb[c]) * a;
      }
      look = { photo: bytes(E.pixels), keep, over, image: ctx.createImageData(E.w, E.h) };
      return true;
    }
    edgeDrawn = true;
    const { photo, keep, over, image } = look;
    const d = image.data;
    const mag = edge?.mag;
    for (let p = 0, q = 0; p < photo.length; p++, q += 4) {
      const g = photo[p]!;
      if (mag) {
        const b = mag[p]!;
        const stay = g * keep[b]!;
        d[q] = stay + over[3 * b]!;
        d[q + 1] = stay + over[3 * b + 1]!;
        d[q + 2] = stay + over[3 * b + 2]!;
      } else d[q] = d[q + 1] = d[q + 2] = g * DIM;
      d[q + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
    tag.textContent = edge ? "Sobel edges" : "";
    reportEdge();
    return false;
  }
  function reportEdge() {
    t.readout([
      [`${E.w}×${E.h} px`, `sigma ${(edge?.sigma ?? sigma).toFixed(2)}`, `SciPy’s ascent photograph, ${E.w} × ${E.h}, smoothed by a Gaussian of this sigma`],
      [
        "Edge regions",
        edge ? group(edge.regions) : "–",
        "Connected regions where the gradient magnitude passes a quarter of its 99.5th percentile, counted by fsci-ndimage’s label",
      ],
      [
        "fsci-ndimage",
        edge ? `${edge.ms.toFixed(1)} ms` : "–",
        "fsci-ndimage’s gaussian_filter, sobel along both axes, the gradient magnitude and label, timed inside the engine in this tab",
      ],
    ]);
    t.describe(
      edge
        ? `The photograph of people climbing stairs, dimmed, under its edges: the gradient magnitude after Gaussian smoothing with sigma ${edge.sigma}, brighter and yellower where the edges are stronger. ${edge.regions} connected edge regions.`
        : "The photograph of people climbing stairs, dimmed, waiting for its edges.",
    );
  }

  /* ================= Drawing and switching ================= */
  const hint = matchMedia("(hover: none)").matches ? "Tap to add points" : "Click to add points";
  /** The Voronoi tab takes the keyboard (a cursor and Enter) once its diagram is in; the others are pictures. */
  function stageRole() {
    const keys = tab === "vor" && !!vor && !failed;
    stage.setAttribute("role", keys ? "application" : "img");
    if (keys) stage.tabIndex = 0;
    else stage.removeAttribute("tabindex");
  }
  let liveYet = false;
  redraw = frames(root, () => {
    let more = false;
    if (tab === "vor") more = drawVor();
    else if (tab === "km") more = drawKm(performance.now());
    else more = drawEdge();
    // The still gives way once the tab showing has drawn a whole picture.
    if (!liveYet && (tab === "vor" ? vorDrawn : tab === "edge" ? edgeDrawn : kmScale > 0)) {
      liveYet = true;
      t.live();
    }
    return more;
  });
  changed = (what) => {
    if (failed) return;
    if (what === "tab") {
      showChip();
      stageRole();
      near = null;
      if (tab === "vor") {
        tag.textContent = hint;
        vorDrawn = false;
        reportVor();
      } else if (tab === "km") {
        if (!run || run.k !== k) void cluster();
        else run.t0 = 0;
        shownStep = -1;
        reportKm();
      } else {
        edgeDrawn = false;
        if (!edge || edge.sigma !== sigma) edgeCall(sigma);
        reportEdge();
      }
    } else if (what === "km" && tab === "km") {
      if (!run || run.k !== k) void cluster();
    } else if (what === "edge" && tab === "edge") edgeCall(sigma);
    else if (what === "vor" && tab === "vor") reportVor();
    redraw();
  };

  // The Voronoi tab opens; SciPy's recording fills the readout until the engine answers.
  reportVor();
  if (tab !== "vor") changed("tab");
  const solved = await solve(true);
  if (solved === "failed") {
    if (!failed) fail();
    return;
  }
  stageRole();
  if (tab === "vor") {
    tag.textContent = hint;
    showChip();
    reportVor();
  }
  redraw();
}
