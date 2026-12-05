/**
 * The lookup inside the module map: ranks the census's names against what a reader types, and
 * describes an answer (its status, the Rust item, the diff tests that compare it, or the census's
 * reason). surface-map.ts uses it; it draws no figure of its own, so it has no default export.
 */
import { fmt } from "./lib";
import { blobUrl, diffPath, esc, STATUS, type Row, type Symbols } from "./_surface-symbols";

/** A search over the rows: exact names first, then names that start with the query, then any that contain it. */
export function finder(s: Symbols, rows: Row[]) {
  const index = rows.map((r) => ({ r, name: r[1].toLowerCase(), path: `${s.modules[r[0]]!.module}.${r[1]}`.toLowerCase().replace(/^scipy\./, "") }));
  return (raw: string): Row[] => {
    const q = raw.trim().toLowerCase().replace(/^scipy\./, "");
    if (!q) return [];
    return index
      .map((e) => ({ e, rank: e.name === q || e.path === q ? 0 : e.name.startsWith(q) ? 1 : e.path.includes(q) ? 2 : -1 }))
      .filter((x) => x.rank >= 0)
      .sort((a, b) => a.rank - b.rank)
      .map((x) => x.e.r);
  };
}

/** One answer, as the lookup's rows and the map's card show it. */
export function describe(s: Symbols, row: Row, files = 2) {
  const st = row[2];
  const head = `<p class="lk-head"><code>${esc(s.modules[row[0]]!.module)}.<b>${esc(row[1])}</b></code><span class="lk-st ${st}">${esc(STATUS[st].short)}</span></p>`;
  if (st === "c") {
    const f = row[4];
    const links = f
      .slice(0, files)
      .map((x) => `<a class="txt" href="${blobUrl(diffPath(x))}">${esc(x.replace(/\.rs$/, ""))}</a>`)
      .join(", ");
    return `${head}<p class="lk-rs"><code>${esc(row[3])}</code></p><p class="lk-files">${f.length === 1 ? "Compared in" : `${fmt(f.length)} tests:`} ${links}${f.length > files ? `, +${fmt(f.length - files)}` : ""}</p>`;
  }
  if (st === "r") return `${head}<p class="lk-rs"><code>${esc(row[3])}</code></p><p class="lk-why">No diff test compares it yet.</p>`;
  return `${head}<p class="lk-why">${esc(row[5])}</p>`;
}
