// Segment tab, gallery: every user file (or one folder) as a card with a thumbnail. Segment all runs the selected part
// model on the cards on several workers at once (the compute worker plus a few helpers, see engine.ts); thumbnails are drawn side by side by a pool of thumbnail workers.
// Results are kept per file for this visit and can be downloaded as one .zip.
import { byId, ensureModel } from "./catalog";
import { compute, runOn, segHelpers, startedSegHelpers, thumbIn, thumbWorkers, workQueue, type Meta, type PyWorker } from "./engine";
import { fileSrc, fileUrl, folderGroups, pathOf, resUrl, updateFiles } from "./files";
import { preview } from "./runner";
import { CACHE, FILES_CACHE, saveCached } from "./storage";
import { SHAPENETPART } from "../data/consts";
import { getState, guard, PAL, progress, setGal, status, type GalState, type State, type UserFile } from "./store";
import { HEAD_URL, PRETRAIN } from "./train";
import { errText, plural, slug } from "./util";

export const LOOSE = ":loose"; // folder filter: files that were added one by one, not from a folder
const EXPORT_URL = "https://user-files.local/__gallery__/export.zip";
const GROUP_KEY = "pcp-gallery-group";

/** What a result was made with: it is current only while the model (or your segmenter), category and up axis match. */
export function galKey(f: UserFile, s: State = getState()) {
  const mid = s.modelOf.seg;
  if (mid === "custom") return `custom|${s.proj.head ? (s.proj.head.t ?? "") : "-"}|${f.up}`;
  return `${mid}|${f.up}|${f.cat}`;
}

export const needsCat = (f: UserFile, s: State = getState()) => s.modelOf.seg !== "custom" && f.cat === null;

export function inFolder(f: UserFile, folder: string) {
  if (folder === LOOSE) return f.folder === "";
  return !folder || f.folder === folder || f.folder.startsWith(folder + "/");
}

// Asked for by many parts of the page on every update: worked out once per change of the files or the folder filter.
let filesMemo: { files: UserFile[]; folder: string; out: UserFile[] } | null = null;

export function galleryFiles(s: State = getState()) {
  if (filesMemo && filesMemo.files === s.files && filesMemo.folder === s.gal.folder) return filesMemo.out;
  const out = folderGroups(s.files.filter((f) => inFolder(f, s.gal.folder))).flatMap(([, g]) => g);
  filesMemo = { files: s.files, folder: s.gal.folder, out };
  return out;
}

export function currentRes(f: UserFile, s: State = getState()) {
  return s.gal.res[f.id]?.[galKey(f, s)] ?? null;
}

export function currentErr(f: UserFile, s: State = getState()) {
  const e = s.gal.err[f.id];
  return e && e.key === galKey(f, s) ? e : null;
}

let countsMemo: { s: State; out: { items: UserFile[]; done: number; need: number; bad: number } } | null = null;

/** Once per state: the toolbar, the panel and the run button all ask in the same render. */
export function galCounts(s: State = getState()) {
  if (countsMemo?.s === s) return countsMemo.out;
  const out = countAll(s);
  countsMemo = { s, out };
  return out;
}

function countAll(s: State) {
  const items = galleryFiles(s);
  let done = 0, need = 0, bad = 0;
  for (const f of items) {
    const r = currentRes(f, s);
    if (r) done++;
    else if (needsCat(f, s)) need++;
    if (currentErr(f, s)) bad++;
  }
  return { items, done, need, bad };
}

/** The filter: every folder and each of its parent folders, with the number of files under it. */
export function folderOptions(files: UserFile[]): [string, string][] {
  const count = new Map<string, number>();
  let loose = 0;
  for (const f of files) {
    if (!f.folder) {
      loose++;
      continue;
    }
    const parts = f.folder.split("/");
    for (let i = 1; i <= parts.length; i++) {
      const p = parts.slice(0, i).join("/");
      count.set(p, (count.get(p) ?? 0) + 1);
    }
  }
  const opts: [string, string][] = [["", `All files (${files.length})`]];
  for (const p of [...count.keys()].sort()) opts.push([p, "  ".repeat(p.split("/").length - 1) + p.split("/").pop() + ` (${count.get(p)})`]);
  if (loose && count.size) opts.push([LOOSE, `Single files (${loose})`]);
  return opts;
}

// ---- view, grouping, selection, batch settings
export function setGalleryView(v: "single" | "gallery") {
  setGal({ view: v });
  if (v === "gallery") {
    const n = galleryFiles().length;
    status(getState().files.length ? `Gallery: ${plural(n, "file")}. Press Segment all to label them in bulk, or click one to open it in 3D.`
      : "Gallery: add a folder of 3D files to begin.");
    kickGallery();
  } else {
    preview("seg"); // the picked object, shown; it is segmented only when the user asks
  }
}

export function loadGroupPref() {
  setGal({ group: localStorage.getItem(GROUP_KEY) === "1" });
}

export function setGroup(on: boolean) {
  setGal({ group: on });
  try {
    localStorage.setItem(GROUP_KEY, on ? "1" : "0");
  } catch { /* private mode */ }
}

/** The ticked cards that are shown, or every card shown when none is ticked. */
export function batchTargets(s: State = getState()): { targets: UserFile[]; picked: boolean } {
  const items = galleryFiles(s);
  const sel = items.filter((f) => s.gal.sel[f.id]);
  return sel.length ? { targets: sel, picked: true } : { targets: items, picked: false };
}

export function applyBatch(what: "cat" | "up", value: number | "y" | "z", ids?: string[]) {
  const targets = ids ? getState().files.filter((f) => ids.includes(f.id)) : batchTargets().targets;
  if (what === "cat") updateFiles(targets.map((f) => f.id), { cat: value as number, catSet: true });
  else updateFiles(targets.map((f) => f.id), { up: value as "y" | "z" });
  if (!ids) {
    status(what === "cat" ? `${plural(targets.length, "object")} set to ${SHAPENETPART[value as number]}.`
      : `${plural(targets.length, "object")} set to ${String(value).toUpperCase()} up.`);
  }
  kickGallery();
}

export function toggleSel(fid: string, on: boolean) {
  setGal((g) => {
    const sel = { ...g.sel };
    if (on) sel[fid] = true;
    else delete sel[fid];
    return { sel };
  });
}

export function selectAllShown(on: boolean) {
  setGal({ sel: on ? Object.fromEntries(galleryFiles().map((f) => [f.id, true as const])) : {} });
}

// ---- Segment all (compute worker, one object at a time)
export function kickGallery() {
  const g = getState().gal;
  if (g.segOn && !g.job) void guard(galleryLoop());
  if (!prevOn && nextPreview()) {
    prevOn = true; // set synchronously: one pool at a time
    void guard(previewPool());
  }
}

// ---- worker results arrive in bursts (several workers at once): they are applied once per frame, in one update, so
// the gallery re-renders at most once a frame however many cards finish. What a worker has taken is tracked here,
// synchronously, so no card is handed out twice while its update waits for the next frame.
type GalFn = (g: GalState) => Partial<GalState>;
let queued: GalFn[] = [];
let flushing = false;
const segTaken = new Set<string>();
const prevTaken = new Set<string>();

function galLater(fn: GalFn) {
  queued.push(fn);
  if (flushing) return;
  flushing = true;
  if (document.hidden) setTimeout(flushGal, 250);
  else requestAnimationFrame(flushGal);
}

function flushGal() {
  flushing = false;
  if (!queued.length) return;
  const fns = queued;
  queued = [];
  setGal((g) => {
    let cur = g;
    for (const fn of fns) cur = { ...cur, ...fn(cur) };
    return cur;
  });
}

// ---- Segment all: the main compute worker and a few helper workers side by side, each on its own object
type SegJob = { mid: string; enc: string; head: number | string | null; args: Record<string, unknown> };
const helperModel = new WeakMap<PyWorker, string>(); // the model each helper holds (a stopped helper is forgotten)
const headT = (s: State) => (s.proj.head ? s.proj.head.t ?? "" : null);

/** What this run segments with; the model is downloaded (once) and loaded in the main worker first. A model that
 * can't load stops the whole run (thrown to guard), not just one card. */
async function segJob(): Promise<SegJob> {
  const s = getState();
  const mid = s.modelOf.seg;
  if (mid === "custom") {
    const h = s.proj.head;
    if (!h) {
      setGal({ segOn: false });
      throw new Error("Train your segmenter first (Train tab), or pick a pretrained part model.");
    }
    await ensureModel(PRETRAIN);
    return { mid, enc: PRETRAIN, head: headT(s), args: { mode: "custom", enc: PRETRAIN, head: HEAD_URL, cache: FILES_CACHE, names: h.names, colors: h.colors, model_name: "your segmenter" } };
  }
  await ensureModel(mid);
  return { mid, enc: mid, head: null, args: { mode: "partseg", id: mid, model_name: mid } };
}

/** A helper joins the run once it has started and loaded the model (from browser storage: no second download). */
async function helperLane(start: Promise<PyWorker>, job: SegJob) {
  const w = await start;
  const had = helperModel.get(w);
  if (had !== job.enc) {
    if (had) await runOn(w, "drop", { id: had }).catch(() => undefined); // one model per helper: they are big
    helperModel.delete(w);
    const c = byId(job.enc);
    await runOn(w, "load", { id: c.id, arch: c.arch, url: c.url, config: c.config, cache: CACHE });
    helperModel.set(w, job.enc);
  }
  setGal((g) => ({ workers: g.workers + 1 }));
  return (f: UserFile) => segmentOne(f, job, (op, a) => runOn(w, op, a), true);
}

async function galleryLoop() {
  setGal({ job: true, workers: 0 });
  try {
    while (getState().gal.segOn) {
      const job = await segJob();
      const s = getState();
      const todo = galleryFiles(s).filter((f) => !currentRes(f, s) && !currentErr(f, s) && !needsCat(f, s)).length;
      const lanes: Promise<((f: UserFile) => Promise<void>) | null>[] = [
        Promise.resolve().then(() => {
          setGal((g) => ({ workers: g.workers + 1 }));
          return (f: UserFile) => segmentOne(f, job, compute, false);
        }),
      ];
      if (todo >= 3) lanes.push(...segHelpers().map((w) => helperLane(w, job))); // a few objects: not worth starting them
      await workQueue(() => nextSeg(job), lanes);
      flushGal(); // the last results, before counting what is left
      setGal({ workers: 0 });
      const t = getState();
      if (!t.gal.segOn) break;
      if (t.modelOf.seg === job.mid && headT(t) === job.head) { // the queue ran dry with the same model: done
        finishSegmentAll();
        break;
      } // else the model changed during the run: go on with the new one
    }
  } finally {
    flushGal();
    segTaken.clear();
    const stopped = getState().gal.stopping;
    setGal({ job: false, doing: {}, workers: 0, stopping: false, ...(getState().gal.segOn ? { segOn: false, stats: null } : {}) });
    progress(null);
    if (stopped) status(`Stopped. ${plural(galCounts().done, "object")} segmented so far; press Segment all to go on.`);
    kickGallery(); // thumbnails pause during Segment all: draw the ones still missing
  }
}

/** The next card to segment, marked as taken; null when there is none, when Stop was pressed or the model changed. */
function nextSeg(job: SegJob): UserFile | null {
  const s = getState();
  if (!s.gal.segOn || s.modelOf.seg !== job.mid || headT(s) !== job.head) return null;
  const f = galleryFiles(s).find((x) => !segTaken.has(x.id) && !currentRes(x, s) && !currentErr(x, s) && !needsCat(x, s)) ?? null;
  if (f) {
    segTaken.add(f.id);
    galLater((g) => ({ doing: { ...g.doing, [f.id]: true } }));
  }
  return f;
}

type Run = (op: string, args: object) => Promise<[Meta, unknown]>;

async function segmentOne(f: UserFile, job: SegJob, run: Run, share: boolean) {
  const key = galKey(f);
  const { items, done, need } = galCounts();
  const total = items.length - need, w = getState().gal.workers;
  progress((done + 1) / Math.max(1, total));
  status(`Segmenting ${Math.min(done + 1, total)} of ${total}${w > 1 ? ` on ${w} workers` : ""}: ${pathOf(f)}…`);
  try {
    const [meta] = await run("gallery_item", { ...job.args, src: { ...fileSrc(f), cat: f.cat }, key, size: 256, ...(share ? { share: resUrl(f.id, key) } : {}) });
    galLater((g) => {
      const err = { ...g.err };
      delete err[f.id];
      return {
        res: { ...g.res, [f.id]: { ...g.res[f.id], [key]: { key, url: meta.img, parts: meta.parts, n: meta.n, category: meta.category, colors: (job.args.colors as string[]) ?? PAL } } },
        err, stats: g.stats ? { ...g.stats, n: g.stats.n + 1 } : null,
      };
    });
  } catch (e) { // this object only: note it on its card and go on with the next one
    galLater((g) => ({ err: { ...g.err, [f.id]: { key, msg: errText(e) } } }));
  } finally {
    galLater((g) => { // in the same update as the result: the card is never free and unfinished at once
      segTaken.delete(f.id);
      const doing = { ...g.doing };
      delete doing[f.id];
      return { doing };
    });
  }
}

export function segmentAll() {
  const s = getState();
  const items = galleryFiles(s);
  if (!items.length) return status("Add a folder of 3D files first (or drop one anywhere on the page).");
  if (s.modelOf.seg === "custom" && !s.proj.head) return status("Train your segmenter first (Train tab), or pick a pretrained part model.");
  const todo = items.filter((f) => !currentRes(f, s) && !needsCat(f, s));
  if (!todo.length) {
    const need = items.filter((f) => needsCat(f, s)).length;
    return status(need ? `Pick an object type for the ${plural(need, "object")} without one (Batch settings, on the right), then press Segment all.`
      : "Every object shown is segmented with this model. Download results, or pick another model.");
  }
  setGal((g) => { // a new run retries the ones that failed
    const err = { ...g.err };
    for (const f of todo) delete err[f.id];
    return { err, segOn: true, stopping: false, stats: { n: 0, t0: Date.now() } };
  });
  kickGallery();
}

function finishSegmentAll() {
  const st = getState().gal.stats ?? { n: 0, t0: Date.now() };
  const { need, bad } = galCounts();
  progress(null);
  status(`Segmented ${plural(st.n, "object")} in ${((Date.now() - st.t0) / 1000).toFixed(0)} s` + (need ? ` · ${need} need an object type` : "")
    + (bad ? ` · ${bad} failed (hover a card to see why)` : "") + ". Download results to keep them.");
  setGal({ segOn: false, stats: null });
}

export function stopGallery() {
  const g = getState().gal;
  if (!g.segOn) return;
  setGal({ segOn: false, stopping: g.job, stats: null });
  status("Stopping after the objects in progress. The ones done so far stay segmented.");
}

export async function exportGallery() {
  flushGal();
  const s = getState();
  const items = galleryFiles(s).filter((f) => currentRes(f, s)).map((f) => ({ file: fileUrl(f.id), res: resUrl(f.id, galKey(f, s)), path: pathOf(f), key: galKey(f, s) }));
  if (!items.length) return status("Nothing to download yet: press Segment all first.");
  status(`Packing ${plural(items.length, "segmented object")}…`);
  const [r] = await compute("gallery_export", { items, out: EXPORT_URL, cache: FILES_CACHE });
  const folder = s.gal.folder !== LOOSE ? s.gal.folder : "files";
  const name = "segmentation-" + (slug(folder.split("/").pop() || "") || "gallery") + ".zip";
  await saveCached(EXPORT_URL, name);
  status(`Downloaded ${name}: ${plural(r.objects, "object")} with labeled points and renders (${(r.bytes / 1e6).toFixed(1)} MB).`);
}

/** Settings: unload a model (or every model) from the helper workers, to free memory. */
export async function dropFromHelpers(mid?: string) {
  for (const w of startedSegHelpers()) {
    const had = helperModel.get(w);
    if (!had || (mid && had !== mid)) continue;
    helperModel.delete(w);
    await runOn(w, "drop", { id: had }).catch(() => undefined);
  }
}

// ---- thumbnails, in parallel (a pool of thumbnail workers; the compute worker if none could start)
let prevOn = false;

/** Thumbnails are being drawn or Segment all runs: the extra workers are in use (Settings won't stop them). */
export const galleryWorking = () => prevOn || getState().gal.job;

function nextPreview(): UserFile | null {
  const s = getState();
  if (s.gal.view !== "gallery" || s.tab !== "seg" || s.gal.segOn) return null; // Segment all gets the cores (and draws its own pictures)
  return galleryFiles(s).find((f) => {
    if (prevTaken.has(f.id) || currentRes(f, s)) return false;
    const p = s.gal.prev[f.id];
    return !p || p.up !== f.up;
  }) ?? null;
}

async function previewPool() {
  try {
    const ws = await thumbWorkers();
    await Promise.all((ws.length ? ws : [null]).map((w) => previewRunner(w)));
  } finally {
    prevOn = false;
  }
  if (nextPreview()) kickGallery(); // new cards turned up while the last ones finished
}

/** One worker's share: take the next blank card, draw its thumbnail, repeat until none is left. */
async function previewRunner(w: PyWorker | null) {
  for (;;) {
    const f = nextPreview();
    if (!f) return;
    prevTaken.add(f.id);
    galLater((g) => ({ pending: { ...g.pending, [f.id]: true } }));
    const src = { ...fileSrc(f), cat: f.cat };
    let entry: { up: "y" | "z"; url: string | null; err?: string };
    try {
      const url = w ? await thumbIn(w, src, 256) : (await compute("gallery_item", { mode: "preview", src, size: 256 }))[0].img as string;
      entry = { up: f.up, url };
    } catch (e) {
      entry = { up: f.up, url: null, err: errText(e) };
    }
    galLater((g) => {
      prevTaken.delete(f.id);
      const pending = { ...g.pending };
      delete pending[f.id];
      return { pending, prev: { ...g.prev, [f.id]: entry } };
    });
  }
}

export function setGalFolder(folder: string) {
  setGal({ folder });
  kickGallery();
}
