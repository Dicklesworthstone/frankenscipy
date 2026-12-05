/**
 * The crates a user can add, read from the workspace when the site is built: what each covers in
 * SciPy (from the symbol census), which other fsci crates it pulls in (from the `[dependencies]`
 * table of its Cargo.toml, not dev-dependencies), its size and its test count.
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { census, crateList, repoRoot } from "../data";

export interface CrateCard {
  name: string;
  /** What the crate is, from its Cargo.toml description. */
  what: string;
  /** The SciPy modules whose names it implements, as the census maps them. */
  modules: string[];
  /** Other fsci crates in its [dependencies]. */
  uses: string[];
  lines: number;
  tests: number;
  /** A line for crates that implement no SciPy module of their own. */
  role?: string;
  /** Builds only on nightly Rust: it, or a crate it depends on, enables an unstable feature. */
  nightly: boolean;
  /** Its SciPy names as the census counts them: applicable, with a real implementation, and compared against a live SciPy. */
  coverage: { applicable: number; real: number; compared: number };
}

/** Most-used first: the order a reader porting SciPy code is likely to reach for them. */
const ORDER = [
  "fsci-linalg",
  "fsci-stats",
  "fsci-special",
  "fsci-opt",
  "fsci-integrate",
  "fsci-sparse",
  "fsci-signal",
  "fsci-fft",
  "fsci-interpolate",
  "fsci-spatial",
  "fsci-cluster",
  "fsci-ndimage",
  "fsci-io",
  "fsci-odr",
  "fsci-constants",
  "fsci-datasets",
  "fsci-runtime",
  "fsci-arrayapi",
];

const ROLES: Record<string, string> = {
  "fsci-runtime": "CASP, the audit ledger and the Strict and Hardened modes. Add it to pass your own `SolverPortfolio` or `AuditLedger` to a call.",
  "fsci-arrayapi": "The reference Array API backend and broadcasting rules the conformance suite checks against.",
  "fsci-datasets": "Synthetic stand-ins with the shapes of SciPy’s `ascent`, `face` and `electrocardiogram`, not SciPy’s data.",
};

function fsciDeps(name: string) {
  const toml = readFileSync(join(repoRoot, "crates", name, "Cargo.toml"), "utf8");
  const deps = toml.match(/^\[dependencies\]\n([\s\S]*?)(?=^\[|$(?![\s\S]))/m)?.[1] ?? "";
  // Both `fsci-x = { … }` and `fsci-x.workspace = true`.
  return [...deps.matchAll(/^(fsci-[a-z]+)\s*[.=]/gm)].map((m) => m[1]!).sort();
}

const byName = new Map(crateList.map((c) => [c.name, c]));
for (const name of ORDER) if (!byName.has(name)) throw Error(`${name} is no longer a crate in the workspace`);
for (const c of crateList) {
  if (c.name !== "fsci-conformance" && !ORDER.includes(c.name)) throw Error(`${c.name} is new: add it to ORDER in _start-crates.ts`);
}

/** Unstable features a crate's lib.rs enables with `#![feature(...)]`. */
function gates(name: string) {
  const lib = readFileSync(join(repoRoot, "crates", name, "src/lib.rs"), "utf8");
  return [...lib.matchAll(/^#!\[feature\(([^)]*)\)\]/gm)].flatMap((m) => m[1]!.split(",").map((f) => f.trim()));
}
const deps = new Map(crateList.map((c) => [c.name, fsciDeps(c.name)]));
/** Every fsci crate `name` pulls in, directly or through another. */
export function closure(name: string, seen = new Set<string>()) {
  for (const d of deps.get(name) ?? []) {
    if (seen.has(d)) continue;
    seen.add(d);
    closure(d, seen);
  }
  return seen;
}
/** The crates that enable an unstable feature themselves. */
export const gated = crateList.filter((c) => gates(c.name).length).map((c) => ({ name: c.name, features: gates(c.name) }));
const gatedNames = new Set(gated.map((g) => g.name));

export const cards: CrateCard[] = ORDER.map((name) => {
  const c = byName.get(name)!;
  const mods = census.modules.filter((m) => m.crate === name);
  const sum = (k: "applicable" | "real" | "compared") => mods.reduce((n, m) => n + m[k], 0);
  return {
    coverage: { applicable: sum("applicable"), real: sum("real"), compared: sum("compared") },
    name,
    what: c.description.replace(/\s+for FrankenSciPy$/, ""),
    modules: census.modules.filter((m) => m.crate === name).map((m) => m.module),
    uses: fsciDeps(name),
    lines: c.lines,
    tests: c.tests,
    role: ROLES[name],
    nightly: gatedNames.has(name) || [...closure(name)].some((d) => gatedNames.has(d)),
  };
});

/** The toolchain the repository pins in rust-toolchain.toml. */
export const toolchain = readFileSync(join(repoRoot, "rust-toolchain.toml"), "utf8").match(/^channel\s*=\s*"(.*)"/m)?.[1] ?? "nightly";

/** The conformance harness: published, but a test suite rather than something to depend on. */
export const harness = (() => {
  const c = byName.get("fsci-conformance")!;
  return { lines: c.lines, tests: c.tests };
})();

/** What `cargo add` installs by default on the page before a reader picks. */
export const STARTER = ["fsci-linalg", "fsci-stats"];
