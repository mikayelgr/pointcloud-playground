// The three demos (Recognize, Complete, Segment one object). Models run (and download) only when the user presses the
// run button: picking an object, a file or a setting only shows the object ("preview", no model needed). One job at a
// time: a request made while one runs is done right after it, and only the latest one (no double runs from quick clicks).
import { byId, ensureModel } from "./catalog";
import { compute } from "./engine";
import { fileUrl, userFile } from "./files";
import { kickGallery } from "./gallery";
import { FILES_CACHE } from "./storage";
import { getState, guard, setBusy, setView, status, type Kind, type UserFile } from "./store";
import { HEAD_URL, PRETRAIN } from "./train";
import { cap, nice, sleep } from "./util";

type Job = { kind: Kind; run: boolean };
const work: { on: boolean; next: Job | null } = { on: false, next: null };

function enqueue(job: Job) {
  if (work.on) {
    work.next = job;
    return;
  }
  work.on = true; // set synchronously: two clicks in the same tick must not start two runs
  void guard(drive(job));
}

/** Run the demo: the user pressed its button (this may download the model, once). */
export const request = (kind: Kind) => enqueue({ kind, run: true });

/** Show the picked object without running any model (a new object, file, variation or up axis). */
export const preview = (kind: Kind) => enqueue({ kind, run: false });

/** Something the result depends on changed (model, category, mask): keep the result, but mark it out of date. */
export function markStale(kind: Kind) {
  if (getState().view[kind].panel) setView(kind, { stale: true });
}

async function drive(job: Job | null) {
  try {
    while (job) {
      work.next = null;
      await (job.run ? RUNNERS[job.kind]() : showObject(job.kind));
      job = work.next;
    }
  } finally {
    work.on = false;
  }
}

const PROMPT: Record<Kind, string> = {
  classify: "Press Recognize to let the model name it",
  mae: "Press Rebuild to hide patches and let the model fill them in",
  seg: "Press Segment to label its parts",
};

async function showObject(kind: Kind) {
  if (kind === "seg" && getState().gal.view === "gallery") return kickGallery();
  const src = source(kind);
  setBusy(true, "Loading object…");
  try {
    const [meta, fig] = await compute("preview", { src });
    setView(kind, { fig, big: what(src, meta.label), note: "", small: PROMPT[kind], panel: null, stale: false });
    status(`${what(src, meta.label)}. ${PROMPT[kind]}.`);
  } finally {
    setBusy(false);
  }
}

async function catalogReady() {
  while (!getState().catalog.length) {
    if (getState().catalogFailed) throw new Error("The model list could not be loaded. Please reload when you are online.");
    await sleep(100);
  }
}

/** What the worker should run on: a preset shape, the bunny scan or one of the user's files. */
export function source(kind: Kind): Record<string, unknown> {
  const s = getState();
  const v = s.shapeOf[kind];
  if (v.startsWith("u:")) {
    const f = userFile(v);
    if (!f) throw new Error("That file was removed. Pick another object.");
    return { file: fileUrl(f.id), cache: FILES_CACHE, name: f.name, up: f.up, cat: f.cat, seed: s.seeds[kind] - 1 };
  }
  if (v === "__bunny") return { bunny: 1 };
  return { shape: v, seed: s.seeds[kind] };
}

const what = (src: Record<string, unknown>, label: string) => ("shape" in src ? nice(label) : label);

async function runClassify() {
  await catalogReady();
  const mid = getState().modelOf.classify;
  const c = byId(mid);
  await ensureModel(mid);
  setBusy(true, "Recognizing…");
  try {
    const src = source("classify");
    status(`${c.name} is looking at the ${"file" in src ? "file" : "object"}…`);
    const [r, fig] = await compute("classify", { id: mid, src });
    const [best, p] = r.top[0] as [string, number];
    setView("classify", { fig, big: cap(best.replace(/_/g, " ")), note: `${(p * 100).toFixed(0)}%`, small: `${c.name} · ${r.dt.toFixed(1)} s`,
      panel: { type: "classify", r, modelName: c.name }, stale: false });
    status(`${what(src, r.label)}: ${best.replace(/_/g, " ")} (${(p * 100).toFixed(0)}% sure) · ${r.dt.toFixed(1)} s`);
  } finally {
    setBusy(false);
  }
}

async function runMae() {
  await catalogReady();
  const s = getState();
  const mid = s.modelOf.mae;
  await ensureModel(mid);
  setBusy(true, "Rebuilding…");
  try {
    const src = source("mae");
    status("Hiding patches and asking the decoder to fill them in…");
    const [r, fig] = await compute("reconstruct", { id: mid, src, ratio: s.maskRatio, kind: s.maskKind, seed: s.seeds.mae });
    setView("mae", { fig, big: `${r.hidden} of ${r.total} patches rebuilt`, note: "",
      small: `error ${r.err.toFixed(2)} · ${(r.base / Math.max(r.err, 1e-9)).toFixed(0)}× better than a lazy guess`, panel: { type: "mae", r }, stale: false });
    status(`${what(src, r.label)}: reconstruction error ${r.err.toFixed(2)} vs ${r.base.toFixed(2)} for a lazy guess · ${r.dt.toFixed(1)} s`);
  } finally {
    setBusy(false);
  }
}

/** A user file with no category yet: show the object and let the user say what it is. Nothing is assumed. */
async function askCategory(f: UserFile, src: Record<string, unknown>) {
  status(`What is ${f.label}? Pick its category to segment it.`);
  setBusy(true, "Loading…");
  try {
    const [, fig] = await compute("preview", { src });
    setView("seg", { fig, big: `What is ${f.name}?`, note: "", small: "Pick its category on the right, then it gets segmented",
      panel: { type: "ask", fileId: f.id }, stale: false });
  } finally {
    setBusy(false);
  }
}

async function runSeg() {
  if (getState().gal.view === "gallery") return kickGallery(); // the gallery segments only with Segment all
  await catalogReady();
  const mid = getState().modelOf.seg;
  if (mid === "custom") return runCustomSeg();
  const c = byId(mid);
  const src = source("seg");
  const f = "file" in src ? userFile(getState().shapeOf.seg) : null;
  if (f && f.cat === null) return askCategory(f, src);
  await ensureModel(mid);
  setBusy(true, "Segmenting…");
  try {
    status(`${c.name} is labeling every point…`);
    const [r, fig] = await compute("partseg", { id: mid, src });
    const found = (r.parts as [string, number][]).filter(([, k]) => k > 0).length;
    const nparts = `${found} part${found === 1 ? "" : "s"} found`;
    setView("seg", { fig, big: (r.user ? r.label : r.category) + ": " + nparts, note: "",
      small: (r.user ? `segmented as a ${String(r.category).toLowerCase()} · ` : "") + `${c.name} · ${r.dt.toFixed(1)} s`,
      panel: { type: "seg", r, modelName: c.name, fileId: f?.id ?? null }, stale: false });
    status(`${what(src, r.label)}: ${nparts} · ${r.dt.toFixed(1)} s`);
  } finally {
    setBusy(false);
  }
}

async function runCustomSeg() {
  const h = getState().proj.head;
  if (!h) throw new Error("Train your segmenter first (Train tab).");
  const src = source("seg");
  await ensureModel(PRETRAIN);
  setBusy(true, "Segmenting…");
  try {
    status("Your segmenter is labeling every point…");
    const [r, fig] = await compute("custom_seg", { src, enc: PRETRAIN, head: HEAD_URL, cache: FILES_CACHE, names: h.names, colors: h.colors });
    const found = (r.parts as [string, number][]).filter(([, k]) => k > 0).length;
    setView("seg", { fig, big: `${what(src, r.label)}: ${found} part${found === 1 ? "" : "s"} found`, note: "",
      small: `your segmenter · ${r.dt.toFixed(1)} s`, panel: { type: "custom", r, head: h }, stale: false });
    status(`${what(src, r.label)}: ${found} parts found · ${r.dt.toFixed(1)} s`);
  } finally {
    setBusy(false);
  }
}

const RUNNERS: Record<Kind, () => Promise<void>> = { classify: runClassify, mae: runMae, seg: runSeg };
