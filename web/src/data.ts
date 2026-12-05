/**
 * Facts about the repository, read from the tree when the site is built so that no number on the
 * page is typed by hand. The counting rules follow scripts/readme_facts.py, the script CI uses to
 * check the README's own numbers.
 */
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";

export const repoRoot = resolve(import.meta.dir, "../..");
const crates = join(repoRoot, "crates");
const conformance = join(crates, "fsci-conformance");

const read = (path: string) => readFileSync(path, "utf8");
function walk(dir: string, out: string[] = []): string[] {
  if (!existsSync(dir)) return out;
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) walk(path, out);
    else if (name.endsWith(".rs")) out.push(path);
  }
  return out;
}
const TEST_ATTR = /#\[(?:[\w:]+::)?test\b/g;

export interface Crate {
  name: string;
  description: string;
  lines: number;
  tests: number;
}

/** Every crate in the workspace with its source lines (src/ only, inline tests included) and #[test] count. */
export const crateList: Crate[] = readdirSync(crates)
  .filter((name) => existsSync(join(crates, name, "Cargo.toml")))
  .sort()
  .map((name) => {
    const toml = read(join(crates, name, "Cargo.toml"));
    const description = toml.match(/^description\s*=\s*"(.*)"/m)?.[1] ?? "";
    let lines = 0;
    let tests = 0;
    for (const file of walk(join(crates, name, "src"))) {
      const text = read(file);
      lines += text.split("\n").length - (text.endsWith("\n") ? 1 : 0);
      tests += text.match(TEST_ATTR)?.length ?? 0;
    }
    for (const file of walk(join(crates, name, "tests"))) tests += read(file).match(TEST_ATTR)?.length ?? 0;
    return { name, description, lines, tests };
  });

const conformanceTests = readdirSync(join(conformance, "tests")).filter((f) => f.endsWith(".rs"));
const tolerance = JSON.parse(read(join(conformance, "fixtures/tolerance_baseline.json"))) as Record<string, Record<string, number>>;
const auditTest = read(join(conformance, "tests/audit_failclosed_property.rs"));

export interface CensusModule {
  module: string;
  crate: string;
  scipy: number;
  na: number;
  applicable: number;
  declared: number;
  real: number;
  compared: number;
  notReal: Record<string, string>;
  realNotCompared: string[];
}
const censusJson = JSON.parse(read(join(repoRoot, "docs/planning/symbol_census.json")));
/**
 * The census as tools/rec_surface.py recorded it on this tree, with symbol_census.py's own
 * functions. The committed docs/planning/symbol_census.json can trail the tree by names compared
 * since it was last regenerated, so where the two disagree only on what is compared, the page
 * counts the tree and says what the committed file says (`committedCompared`).
 */
const freshPath = resolve(import.meta.dir, "../static/data/surface-symbols.json");
const fresh = existsSync(freshPath)
  ? (JSON.parse(read(freshPath)) as {
      total: { scipy: number; real: number; compared: number };
      modules: { module: string }[];
      rows: [number, string, string, ...unknown[]][];
    })
  : undefined;
const useFresh = !!fresh && fresh.total.real === censusJson.total.real && fresh.total.scipy === censusJson.total.scipy;
const freshCompared = new Map<string, number>();
if (useFresh) for (const row of fresh!.rows) if (row[2] === "c") {
  const m = fresh!.modules[row[0]]!.module;
  freshCompared.set(m, (freshCompared.get(m) ?? 0) + 1);
}
export const census = {
  scipy: censusJson.scipy as string,
  numpy: censusJson.numpy as string,
  total: {
    ...(censusJson.total as { scipy: number; na: number; applicable: number; declared: number; real: number; compared: number }),
    ...(useFresh ? { compared: fresh!.total.compared } : {}),
  },
  /** What docs/planning/symbol_census.json says is compared, for the note where the tree has moved past it. */
  committedCompared: censusJson.total.compared as number,
  modules: Object.entries(censusJson.modules as Record<string, any>).map(
    ([module, m]): CensusModule => ({
      module,
      crate: m.crate,
      scipy: m.scipy,
      na: m.na,
      applicable: m.applicable,
      declared: m.declared,
      real: m.real,
      compared: useFresh ? (freshCompared.get(module) ?? 0) : m.compared,
      notReal: m.not_real ?? {},
      realNotCompared: m.real_not_compared ?? [],
    }),
  ),
};

function git(args: string) {
  const r = Bun.spawnSync(["git", "-C", repoRoot, ...args.split(" ")]);
  return r.stdout.toString().trim();
}

export const facts = {
  version: read(join(repoRoot, "Cargo.toml")).match(/^version\s*=\s*"(.*)"/m)?.[1] ?? "",
  crates: crateList.length,
  srcLines: crateList.reduce((n, c) => n + c.lines, 0),
  tests: crateList.reduce((n, c) => n + c.tests, 0),
  diffFiles: conformanceTests.filter((f) => f.startsWith("diff_")).length,
  conformanceFiles: conformanceTests.length,
  oracleScripts: readdirSync(join(conformance, "python_oracle")).filter((f) => f.endsWith(".py")).length,
  packets: readdirSync(join(conformance, "fixtures/artifacts")).filter((f) => f.startsWith("FSCI-P2C-")).length,
  fuzzTargets: readdirSync(join(repoRoot, "fuzz/fuzz_targets")).filter((f) => f.endsWith(".rs")).length,
  toleranceFiles: Object.keys(tolerance).length,
  toleranceContracts: Object.values(tolerance).reduce((n, v) => n + Object.keys(v).length, 0),
  auditedApis: Number(auditTest.match(/apis\.len\(\),\s*(\d+)/)?.[1] ?? 0),
  // SITE_COMMIT and SITE_DATE pin the build stamp, so golden screenshots of two commits compare
  // the page and not the stamp (src/golden.ts). Production builds leave them unset.
  commit: process.env.SITE_COMMIT ?? git("rev-parse --short=9 HEAD"),
  date: process.env.SITE_DATE ?? git("log -1 --format=%cs"),
};

/** 1234567 as "1,234,567". */
export const grouped = (n: number) => n.toLocaleString("en-US");
/** 794457 as "794,000", for counts that move every day. */
export const about = (n: number, unit = 1000) => grouped(Math.round(n / unit) * unit);
