/**
 * The port map as a drawn graph: on the left what SciPy 1.17.1 runs, grouped by the language its
 * wheel builds it in; on the right the Rust file that replaces it, grouped by crate; a curve for
 * each port, solid where it is ported routine by routine. Pure string building, so the page's
 * build draws it once for readers without scripts and the figure redraws it at its real width.
 */
export type Lang = "C" | "C++" | "Python" | "LAPACK";
export type Kind = "port" | "same" | "own";
export interface LinPort {
  name: string;
  /** What SciPy runs, in a word or a file name. */
  short: string;
  lang: Lang;
  kind: Kind;
  crate: string;
  /** The file inside the crate's src/. */
  file: string;
  asserted: boolean;
  measured: boolean;
}

export const LANGS: Lang[] = ["C", "C++", "Python", "LAPACK"];
export const LANG_COLOUR: Record<Lang, string> = { C: "#6f9ce8", "C++": "#3cc4d2", Python: "#f6c453", LAPACK: "#f0a45a" };
const CRATES = ["fsci-integrate", "fsci-opt", "fsci-linalg", "fsci-sparse"];

const esc = (s: string) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

export interface Drawn {
  svg: string;
  width: number;
  height: number;
  /** Row indices into the ports list, top to bottom on the left. */
  order: number[];
}

/** The graph at width W, with port `on` lit (−1 for none). */
export function drawLineage(ports: LinPort[], W: number, on = -1): Drawn {
  const narrow = W < 640;
  const LW = narrow ? 132 : Math.round(Math.min(330, Math.max(240, W * 0.31)));
  const RW = narrow ? 112 : Math.round(Math.min(270, Math.max(190, W * 0.25)));
  const RH = 28;
  const GH = 22;
  const TOP = 24;
  const ax = LW + 6;
  const bx = W - RW - 6;

  // The left column, by language; the right, by crate. Both keep the list's order inside a group.
  const place = (groups: string[], key: (p: LinPort) => string) => {
    const y: number[] = [];
    const heads: [string, number, number][] = [];
    let at = TOP;
    for (const g of groups) {
      const members = ports.map((p, i) => [p, i] as const).filter(([p]) => key(p) === g);
      if (!members.length) continue;
      heads.push([g, at, members.length]);
      at += GH;
      for (const [, i] of members) {
        y[i] = at;
        at += RH;
      }
    }
    return { y, heads, bottom: at };
  };
  const left = place(LANGS, (p) => p.lang);
  const right = place(CRATES, (p) => p.crate);
  const H = Math.max(left.bottom, right.bottom) + 4;
  const order = ports.map((_, i) => i).sort((a, b) => left.y[a]! - left.y[b]!);

  let g = `<text class="pl-col" x="0" y="11">SCIPY 1.17.1 RUNS</text><text class="pl-col" x="${W - RW + 10}" y="11">FRANKENSCIPY</text>`;
  for (const [lang, y, n] of left.heads) {
    const c = LANG_COLOUR[lang as Lang];
    g += `<text class="pl-grp" x="0" y="${y + 15}" fill="${c}">${esc(lang.toUpperCase())}</text><rect x="0" y="${y + GH}" width="2.5" height="${n * RH - 6}" rx="1.25" fill="${c}" opacity="0.7"/>`;
  }
  for (const [crate, y] of right.heads) g += `<text class="pl-grp pl-crate" x="${W - RW + 10}" y="${y + 15}">${esc(crate)}</text>`;

  // Curves first, so the labels sit on top of them.
  const curve = (i: number) => {
    const y1 = left.y[i]! + RH / 2 - 2;
    const y2 = right.y[i]! + RH / 2 - 2;
    const mx = (ax + bx) / 2;
    return `M${ax} ${y1}C${mx} ${y1} ${mx} ${y2} ${bx} ${y2}`;
  };
  let curves = "";
  let labels = "";
  ports.forEach((p, i) => {
    const c = LANG_COLOUR[p.lang];
    const state = on < 0 ? "" : i === on ? " on" : " off";
    const dash = p.kind === "own" ? ` stroke-dasharray="6 5"` : p.kind === "same" ? ` stroke-dasharray="1.5 4"` : "";
    const d = curve(i);
    curves += `<g class="pl-link${state}" data-i="${i}"><path class="pl-hit" d="${d}"/><path class="pl-curve" d="${d}" stroke="${c}"${dash}/></g>`;
    const yl = left.y[i]!;
    const yr = right.y[i]!;
    const cy1 = yl + RH / 2 - 2;
    const cy2 = yr + RH / 2 - 2;
    const marks = `${p.asserted ? `<circle class="pl-a" cx="${W - RW + 14}" cy="${yr + 21}" r="3.2"/>` : ""}${p.measured ? `<path class="pl-m" d="M${W - RW + (p.asserted ? 26 : 14)} ${yr + 17.2}l3.6 3.6-3.6 3.6-3.6-3.6z"/>` : ""}`;
    const tag = p.kind === "port" ? "" : `<text class="pl-tag ${p.kind}" x="${W - RW + 10 + (p.asserted ? 12 : 0) + (p.measured ? 12 : 0) + 4}" y="${yr + 24}">${p.kind === "own" ? "own" : "same alg."}</text>`;
    labels += `<g class="pl-row${state}" data-i="${i}"><rect class="pl-hit" x="0" y="${yl}" width="${LW + 8}" height="${RH}"/><rect class="pl-hit" x="${W - RW - 8}" y="${yr}" width="${RW + 8}" height="${RH}"/>
<text class="pl-name" x="12" y="${yl + 11}">${esc(p.name)}</text><text class="pl-from" x="12" y="${yl + 23}">${esc(p.short)}</text><circle class="pl-dot" cx="${ax}" cy="${cy1}" r="3.8" fill="${c}"/>
<circle class="pl-dot" cx="${bx}" cy="${cy2}" r="3.8" fill="${c}"/><text class="pl-file" x="${W - RW + 10}" y="${yr + 11}">${esc(p.file)}</text>${marks}${tag}</g>`;
  });
  return {
    svg: `${g}${curves}${labels}`,
    width: W,
    height: H,
    order,
  };
}
