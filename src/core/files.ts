// The user's own 3D files: kept in Cache Storage under random ids, their settings in localStorage. Import of single
// files, picked folders and dropped folders (sub-folders included), display names, category hints, removal.
import { FILE_TYPES } from "../data/consts";
import { compute, infoIn, runOn, startedSegHelpers, thumbWorkers, workQueue } from "./engine";
import { kickGallery } from "./gallery";
import { showTab, shown } from "./nav";
import { preview } from "./runner";
import { adoptImported, afterRemove, openGallery } from "./sources";
import { getPrefs } from "./settings";
import { FILES_CACHE } from "./storage";
import { getState, guard, progress, setBusy, setGal, setState, status, type Kind, type UserFile } from "./store";
import { closeObj, LAB_KEY, openObj } from "./train";
import { errText, extOf } from "./util";

const FILES_KEY = "pcp-user-files";

// filename keyword -> ShapeNetPart category (the part models must be told what the object is)
const CAT_WORDS: [string[], number][] = [
  [["airplane", "plane", "jet", "aircraft", "boeing", "airbus", "fighter"], 0], [["bag", "purse", "backpack"], 1],
  [["cap", "hat"], 2], [["car", "auto", "vehicle", "truck", "sedan"], 3], [["chair", "seat", "stool"], 4],
  [["earphone", "headphone", "headset"], 5], [["guitar", "bass", "ukulele"], 6], [["knife", "blade", "sword"], 7],
  [["lamp", "light"], 8], [["laptop", "notebook", "macbook"], 9], [["motor", "bike", "scooter"], 10],
  [["mug", "cup", "teacup"], 11], [["pistol", "gun", "revolver"], 12], [["rocket", "missile"], 13],
  [["skate", "board"], 14], [["table", "desk"], 15],
];
// ShapeNet folder names (synset ids) of the 16 ShapeNetPart categories, so a ShapeNet / ShapeNetPart folder is recognized as is
const SYNSETS: Record<string, number> = {
  "02691156": 0, "02773838": 1, "02954340": 2, "02958343": 3, "03001627": 4, "03261776": 5, "03467517": 6, "03624134": 7,
  "03636649": 8, "03642806": 9, "03790512": 10, "03797390": 11, "03948459": 12, "04099429": 13, "04225987": 14, "04379243": 15,
};

export const fileUrl = (fid: string) => "https://user-files.local/f/" + fid;
/** Where a helper worker leaves a file's gallery segmentation with one model (result key) for the export (gallery.ts). */
const RES_BASE = "https://user-files.local/seg/";
export const resUrl = (fid: string, key: string) => `${RES_BASE}${fid}/${encodeURIComponent(key)}.npz`;
export const pathOf = (f: UserFile) => (f.folder ? f.folder + "/" : "") + f.name;
export const userFile = (key: string | null) => {
  const fid = key && key.startsWith("u:") ? key.slice(2) : key;
  return getState().files.find((f) => f.id === fid) ?? null;
};
export const fileSrc = (f: UserFile) => ({ file: fileUrl(f.id), cache: FILES_CACHE, name: f.name, up: f.up, seed: 0 });

function wordHint(text: string): number | null {
  const n = text.toLowerCase();
  if (n in SYNSETS) return SYNSETS[n];
  for (const [words, i] of CAT_WORDS) if (words.some((w) => n.includes(w))) return i;
  return null;
}

/** ShapeNetPart category suggested by a file name, else by its folders (nearest first), or null. */
export function nameHint(name: string, folder = ""): number | null {
  const i = wordHint(name.includes(".") ? name.slice(0, name.lastIndexOf(".")) : name);
  if (i !== null) return i;
  for (const part of folder.split("/").filter(Boolean).reverse()) {
    const j = wordHint(part);
    if (j !== null) return j;
  }
  return null;
}

/** Display names: a unique name as is; files sharing a name get as many of their folders as it takes, then "(2)"… */
export function relabel(files: UserFile[]): UserFile[] {
  const groups = new Map<string, UserFile[]>();
  for (const f of files) groups.set(f.name, [...(groups.get(f.name) ?? []), f]);
  const label = new Map<string, string>();
  for (const same of groups.values()) {
    if (same.length === 1) {
      label.set(same[0].id, same[0].name);
      continue;
    }
    const dirs = same.map((f) => f.folder.split("/").filter(Boolean));
    const depth = Math.max(...dirs.map((d) => d.length));
    let labs: string[] | null = null;
    for (let k = 1; k <= depth && !labs; k++) {
      const cand = same.map((f, i) => [...dirs[i].slice(-k), f.name].join("/"));
      if (new Set(cand).size === cand.length) labs = cand;
    }
    if (!labs) { // the same path more than once: number them in the order they were added
      const base = same.map((f, i) => [...dirs[i], f.name].join("/"));
      const total = new Map<string, number>(), seen = new Map<string, number>();
      for (const b of base) total.set(b, (total.get(b) ?? 0) + 1);
      labs = base.map((b) => {
        seen.set(b, (seen.get(b) ?? 0) + 1);
        return total.get(b) === 1 ? b : `${b} (${seen.get(b)})`;
      });
    }
    same.forEach((f, i) => label.set(f.id, labs![i]));
  }
  return files.map((f) => (f.label === label.get(f.id) ? f : { ...f, label: label.get(f.id)! }));
}

/** [folder, files] sorted by folder, then display name. */
const collate = new Intl.Collator(undefined, { sensitivity: "base", numeric: true }).compare; // much faster than localeCompare
let groupsMemo: { list: UserFile[]; out: [string, UserFile[]][] } | null = null;

export function folderGroups(list: UserFile[]): [string, UserFile[]][] {
  if (groupsMemo?.list === list) return groupsMemo.out; // the same list (most re-renders): sorted already
  const out: [string, UserFile[]][] = [];
  const sorted = [...list].sort((a, b) => collate(a.folder, b.folder) || collate(a.label, b.label));
  groupsMemo = { list, out };
  for (const f of sorted) {
    if (!out.length || out[out.length - 1][0] !== f.folder) out.push([f.folder, []]);
    out[out.length - 1][1].push(f);
  }
  return out;
}

export function saveFilesMeta(files: UserFile[] = getState().files) {
  try {
    localStorage.setItem(FILES_KEY, JSON.stringify(files.map((f) => ({
      id: f.id, name: f.name, folder: f.folder, up: f.up, cat: f.cat, cat_set: f.catSet, info: f.info, size: f.size,
    }))));
  } catch (e) {
    console.warn(e);
  }
}

/** Change some files' settings (up axis, category…) and save. */
export function updateFiles(ids: Iterable<string>, patch: Partial<UserFile>) {
  const set = new Set(ids);
  setState((s) => ({ files: s.files.map((f) => (set.has(f.id) ? { ...f, ...patch } : f)) }));
  saveFilesMeta();
}

const newId = () => {
  try {
    return crypto.randomUUID();
  } catch { // randomUUID needs a secure context (https or localhost)
    return Date.now().toString(16) + Math.floor(Math.random() * 0xffffffff).toString(16).padStart(8, "0");
  }
};

interface SavedFile { id?: string; name: string; folder?: string; up?: "y" | "z"; cat?: number | null; cat_set?: boolean; info?: string; size?: number }

export async function loadFilesMeta() {
  let saved: SavedFile[] = [];
  try {
    saved = JSON.parse(localStorage.getItem(FILES_KEY) || "[]");
  } catch {
    saved = [];
  }
  const cache = await caches.open(FILES_CACHE);
  const keys = new Set((await cache.keys()).map((r) => r.url));
  let moved = false;
  for (const d of saved) { // files saved before ids existed were stored under their name: move them to an id
    if (d.id) continue;
    d.id = newId();
    moved = true;
    const old = "https://user-files.local/" + encodeURIComponent(d.name);
    if (keys.has(old)) {
      await cache.put(fileUrl(d.id), (await cache.match(old))!);
      await cache.delete(old);
      keys.add(fileUrl(d.id));
    }
    const lab = localStorage.getItem(LAB_KEY + d.name);
    if (lab) localStorage.setItem(LAB_KEY + d.id, lab);
    localStorage.removeItem(LAB_KEY + d.name);
  }
  const files = saved.filter((d) => keys.has(fileUrl(d.id!))).map((d): UserFile => {
    const folder = d.folder || "";
    return {
      id: d.id!, name: d.name, folder, up: d.up ?? "y", catSet: !!d.cat_set, cat: d.cat_set ? (d.cat ?? null) : nameHint(d.name, folder),
      info: d.info ?? "", size: d.size ?? 0, label: d.name,
    };
  });
  setState({ files: relabel(files) });
  if (moved) saveFilesMeta();
}

// ---- import
export type Item = [File, string]; // a file and its path inside the picked / dropped folder (its name for single files)

/** A FileList as [file, path]: copied right away, because the list is live (and empty once the input is reset). */
export function fileItems(fl: FileList): Item[] {
  return Array.from(fl, (f) => [f, f.webkitRelativePath || f.name] as Item);
}

function splitPath(path: string): [string, string] {
  const p = path.replace(/^\/+/, "");
  const i = p.lastIndexOf("/");
  return i >= 0 ? [p.slice(0, i), p.slice(i + 1)] : ["", p];
}

/** Inside a folder: hidden files, macOS metadata and non-3D files (materials, textures…) are passed over silently. */
const skipQuietly = (folder: string, name: string) => name.startsWith(".") || folder.includes("__MACOSX") || !FILE_TYPES.has(extOf(name));

/** Add picked or dropped files (see importFiles). */
export const addFiles = (items: Item[]) => importFiles(async () => items);

let importing: Promise<void> = Promise.resolve(); // one import at a time: a second drop waits for the first

/** Import files as one steady operation: the import state is set once at the start (before a dropped folder is even
 * walked) and cleared once at the end. Meanwhile only the status line and the progress bar move; the new files join
 * the lists in a single update at the end, so nothing on the page flickers file by file. */
export function importFiles(collect: () => Promise<Item[]>): Promise<void> {
  const run = importing.then(() => importNow(collect));
  importing = run.catch(() => undefined);
  return run;
}

async function importNow(collect: () => Promise<Item[]>) {
  setState({ importing: { done: 0, total: 0 } });
  setBusy(true, "Importing files…");
  progress(0);
  let added: UserFile[] = [];
  let tops: string[] = [];
  try {
    status("Looking through your files…");
    [added, tops] = await readAll(await collect());
  } finally {
    setState({ importing: null });
    setBusy(false);
    progress(null);
  }
  if (added.length) await showImported(added, tops);
}

/** Store and check every file. Returns the files that could be read (already in the state) and the top folders. */
async function readAll(items: Item[]): Promise<[UserFile[], string[]]> {
  const have = new Set(getState().files.map((f) => `${f.folder}\n${f.name}\n${f.size}`));
  const todo: [File, string, string][] = [];
  let skipped = 0, dupes = 0;
  for (const [jf, path] of items) {
    const [folder, name] = splitPath(path || jf.name);
    if (folder && skipQuietly(folder, name)) {
      skipped++;
      continue;
    }
    if (have.has(`${folder}\n${name}\n${jf.size}`)) { // the same folder imported again: keep the copy already stored
      dupes++;
      continue;
    }
    todo.push([jf, folder, name]);
  }
  const tops: string[] = [];
  const errors: string[] = [];
  const cache = await caches.open(FILES_CACHE);
  setState({ importing: { done: 0, total: todo.length } });
  // Files are checked side by side: in the compute worker and, for more than a few, in the thumbnail workers too
  // (started now; they draw the gallery's previews next). Results keep the order the files were picked in.
  const got: (UserFile | null)[] = todo.map(() => null);
  let taken = 0, finished = 0, full = false;
  const next = () => (full || taken >= todo.length ? null : taken++);
  const check = (read: (url: string, name: string) => Promise<string>) => async (n: number) => {
    const [jf, folder, name] = todo[n];
    const ext = extOf(name);
    try {
      if (!FILE_TYPES.has(ext)) {
        errors.push(`${name}: unsupported type .${ext}`);
        return;
      }
      const id = newId();
      const url = fileUrl(id);
      try {
        await cache.put(url, new Response(jf)); // a File is a Blob: stored without reading it into memory
      } catch (e) {
        errors.push(`${name}: could not be stored (${e instanceof Error ? e.message : e}); the browser's storage may be full`);
        full = true;
        return;
      }
      const big = jf.size > 100e6 ? ` (${(jf.size / 1e6).toFixed(0)} MB, this can take a while)` : "";
      status((todo.length > 1 ? `Importing ${Math.min(finished + 1, todo.length)} of ${todo.length}: ` : "Reading ") + (folder ? folder + "/" : "") + name + big + "…");
      try { // parse now, so a broken file is reported and never kept
        const info = await read(url, name);
        got[n] = { id, name, folder, up: getPrefs().up, cat: nameHint(name, folder), catSet: false, info, size: jf.size, label: name };
        if (folder && !tops.includes(folder.split("/")[0])) tops.push(folder.split("/")[0]);
      } catch (e) {
        await cache.delete(url);
        errors.push(`${name}: ${errText(e)}`);
      }
    } finally {
      finished++;
      progress(finished / todo.length);
      setState({ importing: { done: finished, total: todo.length } });
      if (finished % 25 === 0) saveFilesMeta([...getState().files, ...got.filter((f): f is UserFile => !!f)]); // a long import survives a closed tab
    }
  };
  const lanes: Promise<((n: number) => Promise<void>) | null>[] = [Promise.resolve(check(async (file, name) => (await compute("read_file", { file, cache: FILES_CACHE, name }))[0].info as string))];
  if (todo.length >= 4) {
    const pool = thumbWorkers();
    for (let i = 0; i < 3; i++) lanes.push(pool.then((ws) => (ws[i] ? check((file, name) => infoIn(ws[i], { file, cache: FILES_CACHE, name })) : null)));
  }
  await workQueue(next, lanes);
  const added = got.filter((f): f is UserFile => !!f);
  setState((s) => ({ files: relabel([...s.files, ...added]) })); // one update: the lists change once
  saveFilesMeta();
  const bits = [`Added ${added.length} file${added.length === 1 ? "" : "s"}` + (tops.length ? " from " + tops.join(", ") : "")];
  if (dupes) bits.push(`${dupes} already here`);
  if (skipped) bits.push(`${skipped} other file${skipped === 1 ? "" : "s"} skipped`);
  if (errors.length) bits.push(`${errors.length} could not be read (${errors[0]}${errors.length > 1 ? "; …" : ""})`);
  status((errors.length && !added.length ? "Error: " : "") + bits.join(" · "));
  return [getState().files.filter((f) => added.some((a) => a.id === f.id)), tops];
}

/** After an import: open what was added, from Your files (see sources.ts). Nothing is run: models run only when the
 * user asks. */
async function showImported(added: UserFile[], tops: string[]) {
  const first = added[0];
  const tab = getState().tab;
  if (tab === "train") {
    adoptImported(first.id, null);
    return openObj(first.id);
  }
  if (tops.length && tab !== "classify" && tab !== "mae") { // a folder: the gallery, ready for Segment all
    setGal({ folder: tops.length === 1 ? tops[0] : "" });
    adoptImported(first.id, "seg");
    return openGallery();
  }
  const kind: Kind = tab === "classify" || tab === "mae" || tab === "seg" ? tab : "classify";
  adoptImported(first.id, kind);
  if (kind === "seg" && getState().gal.view === "gallery") return kickGallery();
  shown.add(kind); // showTab must not show the object a second time
  showTab(kind);
  preview(kind);
}

export async function removeFiles(fids: string[]) {
  const drop = new Set(fids);
  const gone = getState().files.filter((f) => drop.has(f.id));
  if (!gone.length) return;
  const cache = await caches.open(FILES_CACHE);
  for (const req of await cache.keys()) { // the file's segmentations left by helper workers, one per model
    const id = req.url.startsWith(RES_BASE) ? req.url.slice(RES_BASE.length).split("/")[0] : "";
    if (drop.has(id)) await cache.delete(req);
  }
  for (const f of gone) {
    await cache.delete(fileUrl(f.id));
    localStorage.removeItem(LAB_KEY + f.id);
  }
  setState((s) => {
    const strip = <T,>(m: Record<string, T>) => Object.fromEntries(Object.entries(m).filter(([k]) => !drop.has(k)));
    return {
      files: relabel(s.files.filter((f) => !drop.has(f.id))),
      gal: { ...s.gal, res: strip(s.gal.res), prev: strip(s.gal.prev), err: strip(s.gal.err), sel: strip(s.gal.sel) },
    };
  });
  saveFilesMeta();
  afterRemove(drop); // a tab showing a removed file shows another one
  if (getState().train.obj && drop.has(getState().train.obj!)) closeObj();
  status("Removed " + (gone.length === 1 ? gone[0].label : `${gone.length} files`));
  if (getState().engine === "ready") for (const f of gone) await compute("forget_file", { file: fileUrl(f.id) });
  for (const w of startedSegHelpers()) for (const f of gone) void runOn(w, "forget_file", { file: fileUrl(f.id) }).catch(() => undefined);
}

// ---- dropped folders (FileSystemEntry API)
function walk(entry: FileSystemEntry, out: Item[]): Promise<void> {
  if (entry.isFile) {
    return new Promise((ok, err) => (entry as FileSystemFileEntry).file((f) => {
      out.push([f, entry.fullPath]);
      ok();
    }, err));
  }
  const reader = (entry as FileSystemDirectoryEntry).createReader();
  return (async () => {
    for (;;) { // readEntries hands out at most ~100 entries per call
      const batch = await new Promise<FileSystemEntry[]>((ok, err) => reader.readEntries(ok, err));
      if (!batch.length) break;
      for (const e of batch) await walk(e, out);
    }
  })();
}

/** A drop on the page: folders are walked (sub-folders included), plain files are added as they are. */
export function onDropTransfer(dt: DataTransfer) {
  let entries: FileSystemEntry[] = [];
  try { // entries must be taken during the event: the drop's data is gone once it returns
    entries = Array.from(dt.items).filter((it) => it.kind === "file").map((it) => it.webkitGetAsEntry()).filter((e): e is FileSystemEntry => !!e);
  } catch (e) {
    console.warn(e);
  }
  if (entries.some((e) => e.isDirectory)) { // the import state starts now, before the folder is walked
    void guard(importFiles(async () => {
      const items: Item[] = [];
      for (const e of entries) await walk(e, items);
      return items;
    }));
  } else {
    void guard(addFiles(fileItems(dt.files)));
  }
}
