// Browser storage: model weights and the user's files live in Cache Storage (the Python worker reads them from there),
// settings and painted labels in localStorage.
import { progress, setState, status } from "./store";
import { sleep } from "./util";

export const CACHE = "pointcloud-playground-weights-v1";
export const FILES_CACHE = "pointcloud-playground-files-v1"; // the user's own 3D files (bytes)

export async function refreshStored() {
  const keys = await (await caches.open(CACHE)).keys();
  setState({ stored: new Set(keys.map((r) => r.url)) });
}

/** Stream a download into Cache Storage with progress; retried on flaky connections. Returns the byte count. */
export async function fetchToCache(url: string, label: string, cacheName = CACHE, attempts = 3): Promise<number> {
  for (let i = 0; ; i++) {
    try {
      return await fetchOnce(url, label, cacheName);
    } catch (e) {
      if (i === attempts - 1) throw new Error(`Download of ${label} failed (${e instanceof Error ? e.message : e}). Check your connection and try again.`);
      status(`Download interrupted, retrying (${i + 2}/${attempts})…`);
      await sleep(1500);
    }
  }
}

async function fetchOnce(url: string, label: string, cacheName: string) {
  const r = await fetch(url);
  if (!r.ok || !r.body) throw new Error(`HTTP ${r.status} for ${url}`);
  const total = Number(r.headers.get("content-length") || 0);
  const reader = r.body.getReader();
  const chunks: Uint8Array[] = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (total) progress(got / total);
    status(`Downloading ${label} (one time only): ${(got / 1e6).toFixed(0)}` + (total ? ` of ${(total / 1e6).toFixed(0)} MB` : " MB"));
  }
  // the length is noted so the Settings page can size the cache without reading it
  await (await caches.open(cacheName)).put(url, new Response(new Blob(chunks as BlobPart[]), { headers: { "content-length": String(got) } }));
  return got;
}

/** Hand a file the worker put in Cache Storage to the browser as a download, then drop it from storage. */
export async function saveCached(url: string, filename: string) {
  const cache = await caches.open(FILES_CACHE);
  const res = await cache.match(url);
  if (!res) throw new Error("The file to download is missing");
  const obj = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = obj;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  await cache.delete(url);
  setTimeout(() => URL.revokeObjectURL(obj), 60_000); // the browser has long started the download by then
}

export function lsGet<T>(key: string, fallback: T): T {
  try {
    const v = localStorage.getItem(key);
    return v === null ? fallback : (JSON.parse(v) as T);
  } catch {
    return fallback;
  }
}

export function lsSet(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch (e) {
    console.warn(e);
  }
}
