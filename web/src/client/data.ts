/** Recorded datasets (tools/record.py writes them to static/data/), fetched once each by name. */

declare const FSCI_DATA: Record<string, string>;

const cache = new Map<string, Promise<any>>();
export function recorded<T = any>(name: string): Promise<T> {
  const url = FSCI_DATA[name];
  if (!url) return Promise.reject(Error(`No recorded dataset named ${name}`));
  if (!cache.has(name)) {
    const p = fetch(url).then((r) => {
      if (!r.ok) throw Error(`${url}: ${r.status}`);
      return r.json();
    });
    p.catch(() => cache.delete(name));
    cache.set(name, p);
  }
  return cache.get(name)!;
}

export interface Provenance {
  scipy: string;
  numpy: string;
  python: string;
  machine: string;
  recorded: string;
}
