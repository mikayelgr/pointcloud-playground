// The model catalog (live from the Hugging Face API), downloads into browser storage, and loading models into the worker.
import { RUNNABLE } from "../data/consts";
import { META } from "../data/meta";
import { compute } from "./engine";
import { CACHE, fetchToCache, refreshStored } from "./storage";
import { getState, progress, setBusy, setState, status, type Kind, type Model } from "./store";
import { ARCH_NAME, familyOfName } from "../data/site";
export { ARCH_NAME } from "../data/site";

const HF = "https://huggingface.co/torch-pointcloud/";
export const HF_PAGE = HF;
const KIND: Record<string, Kind> = { classification: "classify", pretraining: "mae", "part-segmentation": "seg" };
export const TASK_NAME: Record<string, string> = {
  classification: "Recognize objects", pretraining: "Self-supervised (MAE)", "part-segmentation": "Segment parts",
  detection: "3D detection", "semantic-segmentation": "Scene segmentation", registration: "Registration",
  "instance-segmentation": "Instance segmentation", other: "Other",
};
const DATASET_NAME: Record<string, string> = {
  pretrain: "ShapeNet (self-supervised)", modelnet40: "ModelNet40", "modelnet40-1024": "ModelNet40", "modelnet40-2048": "ModelNet40 (2k pts)",
  "modelnet40-8k": "ModelNet40 (8k pts)", shapenet55: "ShapeNet-55", shapenet: "ShapeNet", shapenetpart: "ShapeNetPart",
  "scanobjectnn-objbg": "ScanObjectNN (with background)", "scanobjectnn-objonly": "ScanObjectNN (object only)",
  "scanobjectnn-hardest": "ScanObjectNN (hardest)",
};
const SIZE_MB: Record<string, number> = { pretraining: 116, "part-segmentation": 108 };

export const dsName = (ds: string) => DATASET_NAME[ds] ?? ds;
export const family = (c: Model) => familyOfName(c.name);
/** What runs here, counted honestly: distinct networks and families; checkpoints are the same network trained on other data. */
export function runCounts(catalog: Model[]) {
  const run = catalog.filter((c) => c.runnable);
  const byKind = (k: Kind) => run.filter((c) => c.kind === k).length;
  return {
    checkpoints: run.length, nets: new Set(run.map((c) => c.name)).size, fams: [...new Set(run.map(family))].sort(),
    byKind: { classify: byKind("classify"), seg: byKind("seg"), mae: byKind("mae") } as Record<Kind, number>,
  };
}
/** The tab a runnable model opens in. */
export const TAB_NAME: Record<Kind, string> = { classify: "Recognize", mae: "Complete", seg: "Segment" };
export const sizeTxt = (c: Model) => (c.known ? "" : "~") + (c.mb >= 10 ? `${c.mb.toFixed(0)} MB` : `${c.mb.toFixed(1)} MB`);

function taskOf(tags: string[], ds: string) {
  if (tags.includes("self-supervised")) return "pretraining";
  if (tags.includes("instance-segmentation")) return "instance-segmentation";
  if (tags.includes("segmentation")) return ds.startsWith("shapenetpart") ? "part-segmentation" : "semantic-segmentation";
  if (tags.includes("object-detection")) return "detection";
  for (const t of ["classification", "registration"]) if (tags.includes(t)) return t;
  return "other";
}

/** Short headline metric from the checkpoint's config (overall accuracy or part mIoU): [value, what it means]. */
export function scoreOf(mid: string): [string, string] {
  const m = META[mid]?.metrics ?? {};
  if (m.OA !== undefined) return [`${m.OA.toFixed(1)}%`, "accuracy on its test set"];
  if (m.ins_mIoU !== undefined) return [m.ins_mIoU.toFixed(1), "mIoU (part overlap, 100 = perfect)"];
  return ["", ""];
}

function parse(m: { id: string; tags?: string[] }): Model {
  const mid = m.id.split("/")[1];
  const tags = m.tags ?? [];
  const arch = mid.split(".")[0];
  let ds = mid.includes(".") ? mid.split(".")[1] : "";
  if (!ds) ds = (tags.find((t) => t.startsWith("dataset:")) ?? "").slice(8);
  const task = taskOf(tags, ds);
  return {
    id: mid, arch, name: ARCH_NAME[arch] ?? arch, task, dataset: ds, runnable: RUNNABLE.has(arch + "|" + task), kind: KIND[task],
    mb: META[mid]?.mb ?? SIZE_MB[task] ?? 88, known: mid in META,
    url: HF + mid + "/resolve/main/model.safetensors", config: HF + mid + "/resolve/main/config.json",
  };
}

export function byId(mid: string): Model {
  const c = getState().catalog.find((x) => x.id === mid);
  if (!c) throw new Error(`No model selected (or unknown model “${mid}”). Pick one in the model list.`);
  return c;
}

export async function loadCatalog() {
  status("Fetching the list of models from Hugging Face…");
  const r = await fetch("https://huggingface.co/api/models?author=torch-pointcloud&limit=500&expand%5B%5D=tags");
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const items = ((await r.json()) as { id: string; tags?: string[] }[]).map(parse);
  items.sort((a, b) => Number(!a.runnable) - Number(!b.runnable) || a.name.localeCompare(b.name) || a.task.localeCompare(b.task) || a.dataset.localeCompare(b.dataset));
  setState({ catalog: items });
  try {
    await refreshStored();
  } catch (e) { // storage disabled (private mode…): models still run, they just download each visit
    console.warn(e);
  }
}

export async function download(mid: string) {
  const c = byId(mid);
  setBusy(true, "Downloading model…");
  let got = 0;
  try {
    got = await fetchToCache(c.url, c.name);
    await fetchToCache(c.config, c.name + " config");
    await refreshStored();
  } finally {
    setBusy(false);
    progress(null);
  }
  status(`Saved ${c.name} in your browser (${(got / 1e6).toFixed(0)} MB). It won't be downloaded again.`);
}

const inflight = new Map<string, Promise<void>>();

/** Download (once) and build a model in the worker; concurrent callers share one load. */
export async function ensureModel(mid: string) {
  if (mid in getState().loaded) return;
  let p = inflight.get(mid);
  if (!p) {
    p = loadModel(mid).finally(() => inflight.delete(mid));
    inflight.set(mid, p);
  }
  await p;
}

async function loadModel(mid: string) {
  const c = byId(mid);
  if (!getState().stored.has(c.url)) await download(mid);
  setBusy(true, "Loading model…");
  status(`Loading ${c.name} into memory…`);
  progress(1);
  try {
    const [meta] = await compute("load", { id: mid, arch: c.arch, url: c.url, config: c.config, cache: CACHE });
    setState((s) => ({ loaded: { ...s.loaded, [mid]: meta.params as number } }));
  } finally {
    setBusy(false);
    progress(null);
  }
}

export async function removeModel(mid: string) {
  const c = byId(mid);
  const cc = await caches.open(CACHE);
  await cc.delete(c.url);
  await cc.delete(c.config);
  if (mid in getState().loaded) {
    setState((s) => {
      const loaded = { ...s.loaded };
      delete loaded[mid];
      return { loaded };
    });
    await compute("drop", { id: mid });
  }
  await refreshStored();
  status("Removed " + c.name + " from browser storage");
}
