/**
 * The crate picker: ticking tiles rewrites the `cargo add` line, the Cargo.toml lines, the fsci
 * crates Cargo builds alongside them (drawn dashed on the map) and whether nightly Rust is needed.
 * The build wrote the page for the starter pair.
 */
import { $, $$, embedded } from "./lib";

interface Data {
  minor: string;
  toolchain: string;
  crates: Record<string, { deps: string[]; nightly: boolean; about: string }>;
}

export default function mount(root: HTMLElement) {
  const data = embedded<Data>(root, "start-crates");
  const boxes = $$<HTMLInputElement>(root, "[data-pick]");
  const labels = $$<HTMLLabelElement>(root, "[data-crate]");
  const cmd = $(root, "[data-cmd]");
  const copyCmd = $<HTMLButtonElement>(root, "[data-copy-cmd]");
  const toml = $(root, "[data-toml]");
  const pulls = $(root, "[data-pulls]");
  const tc = $(root, "[data-tc]");
  const read = $(root, "[data-read]");
  const code = (n: string) => `<code>${n}</code>`;

  const update = () => {
    const picked = boxes.filter((b) => b.checked).map((b) => b.value);
    const more = new Set<string>();
    for (const n of picked) for (const d of data.crates[n]?.deps ?? []) more.add(d);
    for (const n of picked) more.delete(n);
    for (const l of labels) {
      const n = l.dataset.crate!;
      l.classList.toggle("on", picked.includes(n));
      l.classList.toggle("dep", more.has(n));
    }
    if (!picked.length) {
      cmd.textContent = "cargo add …";
      copyCmd.disabled = true;
      toml.textContent = "[dependencies]";
      pulls.textContent = "Tick a crate to start.";
      tc.textContent = "";
      return;
    }
    const line = `cargo add ${picked.join(" ")}`;
    cmd.textContent = line;
    copyCmd.dataset.copy = line;
    copyCmd.disabled = false;
    toml.textContent = `[dependencies]\n${picked.map((n) => `${n} = "${data.minor}"`).join("\n")}`;
    pulls.innerHTML = more.size ? `Also builds ${[...more].sort().map(code).join(", ")}.` : picked.length > 1 ? "None of them brings another fsci crate." : "No other fsci crate comes with it.";
    tc.innerHTML = picked.some((n) => data.crates[n]?.nightly)
      ? `Needs nightly: ${code(`rustup toolchain install ${data.toolchain}`)}, named in your ${code("rust-toolchain.toml")}.`
      : "Builds on stable Rust.";
  };
  const tell = (n: string | undefined) => {
    if (n && data.crates[n]) read.innerHTML = data.crates[n].about;
  };
  for (const b of boxes)
    b.addEventListener("change", () => {
      update();
      tell(b.value);
    });
  for (const l of labels) {
    l.addEventListener("pointerenter", () => tell(l.dataset.crate));
    l.addEventListener("focusin", () => tell(l.dataset.crate));
  }
  root.classList.add("picking");
  update();
}
