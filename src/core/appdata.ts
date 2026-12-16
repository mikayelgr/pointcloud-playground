// Settings page: what this app keeps in the browser (sizes per kind), and deleting it. The deletions reuse the app's
// own functions (removeModel, removeFiles…) so the page state and the workers stay in step with storage.
import { removeModel } from "./catalog";
import { compute, runOn, startedSegHelpers, stopExtraWorkers } from "./engine";
import { fileUrl, removeFiles } from "./files";
import { dropFromHelpers, kickGallery } from "./gallery";
import { CACHE, FILES_CACHE, refreshStored } from "./storage";
import { getState, setGal, setState, setTrain, status } from "./store";
import { draw, HEAD_URL, LAB_KEY, saveProj, td } from "./train";

export const LS_PREFIX = "pcp-"; // every localStorage key of the app starts with it
const CACHE_PREFIX = "pointcloud-playground-"; // every Cache Storage cache of the app (any version)
const HF_RE = /^https:\/\/huggingface\.co\/torch-pointcloud\/([^/]+)\/resolve\//;
const USER = "https://user-files.local/";
const WIPED = "pcp-wiped"; // sessionStorage: set just before the reload that follows "Delete all app data"

export type Cat = "models" | "files" | "results" | "segmenter" | "labels" | "other";
export const CATS: Cat[] = ["models", "files", "results", "segmenter", "labels", "other"];
export interface SavedModel { id: string; bytes: number; urls: string[] }
export interface Usage {
  bytes: Record<Cat, number>;
  counts: Record<Cat, number>; // models: checkpoints; files, results: entries; labels: painted files; other: entries + keys
  models: SavedModel[]; // biggest first
  estimate: { usage: number; quota: number } | null; // the browser's own count (all storage of this site)
  persisted: boolean | null; // null: the browser can't tell
}

const zero = (): Record<Cat, number> => ({ models: 0, files: 0, results: 0, segmenter: 0, labels: 0, other: 0 });

export const canCache = () => typeof caches !== "undefined";

/** Size of a stored response: its content-length when the app noted one, else its body's size. A body read from
 * Cache Storage is a handle to the data on disk, so asking its size does not load it. */
async function sizeOf(cache: Cache, req: Request): Promise<number> {
  const res = await cache.match(req);
  if (!res) return 0;
  const n = Number(res.headers.get("content-length"));
  return n > 0 ? n : (await res.blob()).size;
}

function catOf(url: string): Cat {
  if (HF_RE.test(url)) return "models";
  if (url.startsWith(USER + "f/")) return "files";
  if (url.startsWith(USER + "seg/")) return "results";
  if (url === HEAD_URL) return "segmenter";
  return "other";
}

/** Every key of this app in localStorage. */
export function appKeys(): string[] {
  const out: string[] = [];
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (k && k.startsWith(LS_PREFIX)) out.push(k);
    }
  } catch { /* storage disabled */ }
  return out;
}

export async function measure(): Promise<Usage> {
  const bytes = zero(), counts = zero();
  const models = new Map<string, SavedModel>();
  if (canCache()) {
    const known = new Map(getState().files.map((f) => [fileUrl(f.id), f.size])); // sizes noted at import: no lookup
    for (const name of (await caches.keys()).filter((n) => n.startsWith(CACHE_PREFIX))) {
      const cache = await caches.open(name);
      for (const req of await cache.keys()) {
        const cat = catOf(req.url);
        const n = (cat === "files" && known.get(req.url)) || (await sizeOf(cache, req));
        bytes[cat] += n;
        counts[cat]++;
        const m = HF_RE.exec(req.url);
        if (m) {
          const e = models.get(m[1]) ?? { id: m[1], bytes: 0, urls: [] };
          e.bytes += n;
          e.urls.push(req.url);
          models.set(m[1], e);
        }
      }
    }
  }
  counts.models = models.size;
  for (const k of appKeys()) {
    let v = "";
    try {
      v = localStorage.getItem(k) ?? "";
    } catch { /* gone meanwhile */ }
    const n = (k.length + v.length) * 2; // UTF-16
    const cat: Cat = k.startsWith(LAB_KEY) ? "labels" : "other";
    bytes[cat] += n;
    counts[cat]++;
  }
  let estimate: Usage["estimate"] = null, persisted: boolean | null = null;
  try {
    const e = await navigator.storage?.estimate?.();
    if (e && e.quota) estimate = { usage: e.usage ?? 0, quota: e.quota };
  } catch { /* not supported */ }
  try {
    persisted = navigator.storage?.persisted ? await navigator.storage.persisted() : null;
  } catch { /* not supported */ }
  return { bytes, counts, models: [...models.values()].sort((a, b) => b.bytes - a.bytes), estimate, persisted };
}

/** Ask the browser not to clear this site's storage when space runs low. It may say no (it decides, e.g. from how
 * often the site is used, or whether it is bookmarked or installed). */
export async function askPersist(): Promise<boolean> {
  return navigator.storage?.persist ? navigator.storage.persist() : false;
}

/** Something is running that a deletion would pull the rug from under. */
export const isWorking = (s = getState()) => s.busy.on || s.gal.job || !!s.importing || !!s.train.training;

const ready = () => getState().engine === "ready";
/** One op in the main worker (if it runs) and every helper; failures are harmless here. */
async function everywhere(op: string, args: object = {}) {
  if (ready()) await compute(op, args).catch((e) => console.warn(op, e));
  for (const w of startedSegHelpers()) await runOn(w, op, args).catch(() => undefined);
}

// ---- models
export async function deleteModels(list: SavedModel[]) {
  const catalog = getState().catalog;
  for (const m of list) {
    if (catalog.some((c) => c.id === m.id)) await removeModel(m.id); // storage, and the main worker's memory
    else if (m.id in getState().loaded) await unloadModel(m.id);
    const cache = await caches.open(CACHE);
    for (const url of m.urls) await cache.delete(url); // anything left (a model the catalog doesn't list)
    await dropFromHelpers(m.id);
  }
  await refreshStored();
}

/** Free a model's memory in every worker; it stays saved and loads again (no download) when next used. */
export async function unloadModel(mid: string) {
  setState((s) => {
    const loaded = { ...s.loaded };
    delete loaded[mid];
    return { loaded };
  });
  if (ready()) await compute("drop", { id: mid });
  await dropFromHelpers(mid);
}

export async function unloadAll() {
  for (const mid of Object.keys(getState().loaded)) await unloadModel(mid);
  await dropFromHelpers();
}

// ---- the user's files, gallery results, the trained segmenter, painted labels
export async function deleteAllFiles() {
  await removeFiles(getState().files.map((f) => f.id)); // storage, labels, gallery state, workers
  const cache = await caches.open(FILES_CACHE);
  for (const req of await cache.keys()) if (catOf(req.url) === "files") await cache.delete(req); // stored but never listed
}

export async function clearResults() {
  const cache = await caches.open(FILES_CACHE);
  for (const req of await cache.keys()) if (catOf(req.url) === "results") await cache.delete(req);
  setGal({ res: {}, err: {} });
  await everywhere("clear_results");
  kickGallery(); // cards that only had a result picture get their plain preview back
}

export async function deleteSegmenter() {
  await (await caches.open(FILES_CACHE)).delete(HEAD_URL);
  setState((s) => ({ proj: { ...s.proj, head: null } })); // the parts stay: train again to get a new one
  saveProj();
  await everywhere("forget_head");
}

export function deleteLabels() {
  for (const k of appKeys()) if (k.startsWith(LAB_KEY)) localStorage.removeItem(k);
  if (td.lab) { // the object open in Train: shown unpainted, nothing left to undo
    td.lab.fill(-1);
    td.undo = [];
    draw();
  }
  setTrain({ rev: getState().train.rev + 1 });
}

/** Everything: both caches (any version), every pcp- key, then a reload, which also ends the workers and empties
 * the page's memory. */
export async function wipeAll() {
  stopExtraWorkers();
  if (canCache()) for (const n of await caches.keys()) if (n.startsWith(CACHE_PREFIX)) await caches.delete(n);
  for (const k of appKeys()) localStorage.removeItem(k);
  try {
    sessionStorage.setItem(WIPED, "1");
  } catch { /* the note after the reload is skipped */ }
  status("Deleted all app data. Reloading…");
  location.reload();
}

/** True once, right after the reload that followed wipeAll. */
export function justWiped(): boolean {
  try {
    const v = sessionStorage.getItem(WIPED);
    sessionStorage.removeItem(WIPED);
    return v === "1";
  } catch {
    return false;
  }
}

export function fmtBytes(n: number): string {
  if (n < 1e3) return `${n} B`;
  if (n < 1e6) return `${(n / 1e3).toFixed(n < 1e4 ? 1 : 0)} KB`;
  if (n < 1e9) return `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB`;
  return `${(n / 1e9).toFixed(n < 1e10 ? 2 : 1)} GB`;
}
