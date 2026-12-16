// Train your own segmenter. The user paints parts on their own files (2048 fixed points per object); the compute worker
// trains a small head on frozen Point-MAE features (py/segtrain.py). Labels: localStorage, one compact string per file.
// The trained head: Cache Storage. Painting is imperative (Plotly events on the Train view), so the points, labels and
// undo history live here; the store's train.rev is bumped whenever they change, so the panels re-render.
import { ensureModel } from "./catalog";
import { compute } from "./engine";
import { fileSrc, userFile } from "./files";
import { P, loadPlotly } from "./plot";
import { FILES_CACHE, saveCached } from "./storage";
import { getState, PAL, progress, setBusy, setState, setTrain, status, type TrainState } from "./store";
import { slug } from "./util";

export const PRETRAIN = "point-mae-base.pretrain.yatian-pang";
export const HEAD_URL = "https://user-files.local/__segmenter__/head.pkl";
const EXPORT_URL = "https://user-files.local/__segmenter__/export.pkl";
const PROJ_KEY = "pcp-segmenter-v1";
export const LAB_KEY = "pcp-seglab:";
export const UNPAINTED = "#3a4352";
export const MAX_PARTS = 8;
const LOCKED = new Set(["brush", "lasso"]);
export const HINT: Record<TrainState["mode"], string> = {
  view: "View: drag to rotate, scroll to zoom. Pick Brush or Lasso to paint; the view locks while you paint.",
  brush: "Brush, view locked: click or drag over the object to paint the points facing you. Use View to turn it.",
  lasso: "Lasso, view locked: draw around the points you want to paint. Use View to turn it.",
};

type Vis = { front: number[]; back: number[]; x: number[]; y: number[]; W: number; H: number };
export const td: {
  pts: number[][] | null; lab: number[] | null; undo: [number, number][][]; vis: Vis | null; cam: unknown; div: HTMLDivElement | null;
  wired: boolean; radius: number;
} = { pts: null, lab: null, undo: [], vis: null, cam: null, div: null, wired: false, radius: 0.08 };
const stroke = { down: false, open: false, last: [0, 0] as [number, number], dirty: false };

const bump = () => setTrain({ rev: getState().train.rev + 1 });

// ---- project (parts + trained head) and labels
export function loadProj() {
  try {
    const d = JSON.parse(localStorage.getItem(PROJ_KEY) || "null");
    if (d && d.parts) setState({ proj: { parts: d.parts, head: d.head ?? null } });
  } catch (e) {
    console.warn(e);
  }
}

export function saveProj() {
  try {
    localStorage.setItem(PROJ_KEY, JSON.stringify(getState().proj));
  } catch (e) {
    console.warn(e);
  }
}

export function getLabels(fid: string): number[] | null {
  const s = localStorage.getItem(LAB_KEY + fid);
  return s ? Array.from(s, (ch) => (ch === "." ? -1 : ch.charCodeAt(0) - 97)) : null;
}

function putLabels(fid: string, lab: number[]) {
  try {
    localStorage.setItem(LAB_KEY + fid, lab.map((v) => (v < 0 ? "." : String.fromCharCode(97 + v))).join(""));
  } catch (e) {
    status("Error: Could not save the labels (" + (e instanceof Error ? e.message : e) + ")");
  }
}

export function painted(fid: string) {
  const s = localStorage.getItem(LAB_KEY + fid);
  return s ? s.length - s.split(".").length + 1 : 0;
}

export function partColor(i: number) {
  const parts = getState().proj.parts;
  return i < 0 || i >= parts.length ? UNPAINTED : parts[i].color;
}

export function counts(lab: number[]) {
  const c = new Array(getState().proj.parts.length + 1).fill(0);
  for (const v of lab) c[v >= 0 ? v : c.length - 1]++;
  return c; // last = unpainted
}

// ---- the Train view
export function registerTrainPlot(div: HTMLDivElement | null) {
  if (td.div && td.div !== div) td.wired = false;
  td.div = div;
  if (div && td.pts) draw();
}

function layout3d() {
  const ax = { visible: false, range: [-1.05, 1.05], showspikes: false };
  return {
    paper_bgcolor: "rgba(0,0,0,0)", margin: { l: 0, r: 0, t: 0, b: 0 }, showlegend: false, autosize: true, hovermode: false,
    uirevision: getState().train.obj || "none",
    scene: { xaxis: ax, yaxis: ax, zaxis: ax, aspectmode: "cube", bgcolor: "rgba(0,0,0,0)", dragmode: "orbit",
      camera: td.cam || { eye: { x: 1.45, y: 1.15, z: 0.85 } } },
  };
}

/* eslint-disable @typescript-eslint/no-explicit-any */
export function draw() {
  const div = td.div, pts = td.pts, lab = td.lab;
  if (!div || !pts || !lab) return;
  const mode = getState().train.mode;
  let traces: any[], lay: any, cfg: any;
  if (LOCKED.has(mode) && td.vis) {
    // locked: the frozen view, same points at the same pixels as the 3D view (op_project); nothing can move it.
    // The back side is dimmed and can't be painted. SVG scatter: Plotly's WebGL lasso breaks on these traces.
    const { front, back, x, y, W, H } = td.vis;
    traces = [
      { type: "scatter", mode: "markers", x: back.map((i) => x[i]), y: back.map((i) => y[i]), hoverinfo: "skip",
        marker: { size: 3, color: back.map((i) => partColor(lab[i])), opacity: 0.2 },
        selected: { marker: { opacity: 0.2 } }, unselected: { marker: { opacity: 0.2 } } },
      { type: "scatter", mode: "markers", x: front.map((i) => x[i]), y: front.map((i) => y[i]),
        hoverinfo: "none", // "skip" would also exclude these points from the lasso
        marker: { size: 4, color: front.map((i) => partColor(lab[i])) },
        selected: { marker: { opacity: 1 } }, unselected: { marker: { opacity: 1 } } },
    ];
    lay = { paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", margin: { l: 0, r: 0, t: 0, b: 0 }, showlegend: false, autosize: true,
      dragmode: mode === "lasso" ? "lasso" : false, hovermode: mode === "lasso" ? "closest" : false, // the lasso needs hover data
      selections: [], xaxis: { visible: false, fixedrange: true, range: [0, W] }, yaxis: { visible: false, fixedrange: true, range: [H, 0] },
      datarevision: td.undo.length };
    cfg = { displayModeBar: false, scrollZoom: false, doubleClick: false, responsive: false };
  } else {
    traces = [{ type: "scatter3d", mode: "markers", x: pts.map((p) => p[0]), y: pts.map((p) => -p[2]), z: pts.map((p) => p[1]),
      hoverinfo: "skip", marker: { size: 3.2, color: lab.map(partColor) } }];
    lay = layout3d();
    cfg = { responsive: true, displaylogo: false, scrollZoom: true, modeBarButtonsToRemove: ["toImage", "orbitRotation", "tableRotation", "hoverClosest3d"] };
  }
  void P().react(div, traces, lay, cfg);
  if (!td.wired) {
    td.wired = true;
    (div as any).on("plotly_selected", onLasso);
    div.addEventListener("pointerdown", onBrushDown);
    div.addEventListener("pointermove", onBrushMove);
    window.addEventListener("pointerup", onBrushUp);
    window.addEventListener("pointercancel", onBrushUp);
  }
}

/** Fast repaint while brushing: only the colors change. */
function recolor() {
  const lab = td.lab!;
  if (getState().train.mode === "brush" && td.vis) {
    void P().restyle(td.div!, { "marker.color": [td.vis.back.map((i) => partColor(lab[i])), td.vis.front.map((i) => partColor(lab[i]))] } as any, [0, 1]);
  } else draw();
}
/* eslint-enable @typescript-eslint/no-explicit-any */

/** Set (point, label) pairs. One undo step, or (merge, during a brush stroke) added to the stroke's step. */
function paintValues(pairs: [number, number][], merge = false) {
  const lab = td.lab;
  if (!lab) return 0;
  const changed = pairs.filter(([i, v]) => lab[i] !== v).map(([i, v]) => [i, lab[i], v] as const);
  if (!changed.length) return 0;
  if (merge && stroke.open && td.undo.length) td.undo[td.undo.length - 1].push(...changed.map(([i, old]) => [i, old] as [number, number]));
  else {
    td.undo.push(changed.map(([i, old]) => [i, old]));
    td.undo.splice(0, Math.max(0, td.undo.length - 40));
    stroke.open = merge;
  }
  for (const [i, , v] of changed) lab[i] = v;
  if (stroke.down) { // mid-stroke: just repaint; save and update the panels when the stroke ends
    stroke.dirty = true;
    recolor();
  } else {
    putLabels(getState().train.obj!, lab);
    recolor();
    bump();
  }
  return changed.length;
}

const paint = (idxs: number[], part: number) => paintValues(idxs.map((i) => [i, part]));

function brushAt(x: number, y: number) { // paint around the visible point nearest the pointer (within 14 px)
  const { front, x: px, y: py } = td.vis!;
  let best = -1, bd = 14 * 14;
  for (const i of front) {
    const d = (px[i] - x) ** 2 + (py[i] - y) ** 2;
    if (d < bd) [best, bd] = [i, d];
  }
  if (best < 0) return;
  const pts = td.pts!, p = pts[best], r2 = td.radius ** 2, part = getState().train.part;
  paintValues(front.filter((j) => (pts[j][0] - p[0]) ** 2 + (pts[j][1] - p[1]) ** 2 + (pts[j][2] - p[2]) ** 2 <= r2).map((j) => [j, part]), true);
}

function pointerXY(ev: PointerEvent): [number, number] {
  const rect = td.div!.getBoundingClientRect();
  return [ev.clientX - rect.left, ev.clientY - rect.top];
}

function onBrushDown(ev: PointerEvent) {
  if (getState().train.mode !== "brush" || !td.vis || ev.button !== 0) return;
  ev.preventDefault();
  Object.assign(stroke, { down: true, open: false, dirty: false });
  stroke.last = pointerXY(ev);
  brushAt(...stroke.last);
}

function onBrushMove(ev: PointerEvent) {
  if (!stroke.down || getState().train.mode !== "brush") return;
  const [x, y] = pointerXY(ev);
  if ((x - stroke.last[0]) ** 2 + (y - stroke.last[1]) ** 2 < 16) return; // every 4 px
  stroke.last = [x, y];
  brushAt(x, y);
}

function onBrushUp() {
  if (!stroke.down) return;
  Object.assign(stroke, { down: false, open: false });
  if (stroke.dirty && td.lab) {
    stroke.dirty = false;
    putLabels(getState().train.obj!, td.lab);
    bump();
  }
}

function onLasso(ev: { points: { pointIndex: number; curveNumber: number }[] } | undefined) {
  if (getState().train.mode !== "lasso" || !ev || !td.vis) return;
  const front = td.vis.front;
  const sel = ev.points.filter((p) => p.curveNumber === 1).map((p) => front[p.pointIndex]); // trace 1 = points facing you
  if (sel.length) paint(sel, getState().train.part);
  else draw(); // clear the lasso outline
}

// ---- objects and modes
export async function openObj(fid: string) {
  const f = userFile(fid);
  if (!f) return;
  setBusy(true, "Opening…");
  status(`Opening ${f.label}…`);
  let pts: number[][];
  try {
    await loadPlotly();
    pts = (await compute("label_view", { src: fileSrc(f) }))[0].pts;
  } finally {
    setBusy(false);
  }
  const lab = getLabels(fid);
  Object.assign(td, { pts, lab: lab && lab.length === pts.length ? lab : new Array(pts.length).fill(-1), undo: [], vis: null, cam: null });
  setTrain({ obj: fid, mode: "view" });
  draw();
  bump();
  status(`${f.label}. ${HINT.view}`);
}

export function closeObj() {
  Object.assign(td, { pts: null, lab: null, vis: null, undo: [] });
  if (td.div) {
    P().purge(td.div);
    td.wired = false; // purge drops the plot's event handlers
  }
  setTrain({ obj: null, mode: "view" });
  bump();
}

/** Freeze what the 3D view shows right now: the screen pixel of every point and which ones face the camera. */
async function lockView() {
  /* eslint-disable @typescript-eslint/no-explicit-any */
  const gd = td.div as any;
  const scene = gd._fullLayout.scene;
  td.cam = JSON.parse(JSON.stringify(scene.camera)); // restored when going back to View
  const cp = scene._scene.glplot.cameraParams;
  const W = gd.clientWidth, H = gd.clientHeight;
  const [meta] = await compute("project", {
    src: fileSrc(userFile(getState().train.obj)!), view: Array.from(cp.view), projection: Array.from(cp.projection),
    model: Array.from(cp.model), scale: Array.from(scene._scene.dataScale), width: W, height: H,
  });
  /* eslint-enable @typescript-eslint/no-explicit-any */
  const vis = meta.vis as number[];
  td.vis = { front: vis.flatMap((v, i) => (v ? [i] : [])), back: vis.flatMap((v, i) => (v ? [] : [i])), x: meta.x, y: meta.y, W, H };
}

export async function setMode(mode: TrainState["mode"]) {
  const cur = getState().train.mode;
  if (!td.pts || mode === cur) return;
  if (LOCKED.has(mode) && cur === "view") await lockView(); // from View: freeze the current view (Brush <-> Lasso keep it)
  if (mode === "view") td.vis = null;
  setTrain({ mode });
  draw();
  status(HINT[mode]);
}

/** The stage changed size while locked: unfreeze, let Plotly lay out the 3D view at the new size, freeze again. */
export async function relock() {
  const mode = getState().train.mode;
  if (!LOCKED.has(mode) || !td.pts) return;
  td.vis = null;
  setTrain({ mode: "view" });
  draw();
  await new Promise((r) => setTimeout(r, 150));
  await lockView();
  setTrain({ mode });
  draw();
}

// ---- parts
export function selectPart(i: number) {
  setTrain({ part: i });
}

export function renamePart(i: number, name: string) {
  setState((s) => ({ proj: { ...s.proj, parts: s.proj.parts.map((p, j) => (j === i ? { ...p, name: name.trim() || `Part ${i + 1}` } : p)) } }));
  saveProj();
}

export function addPart() {
  const parts = getState().proj.parts;
  if (parts.length >= MAX_PARTS) return;
  const used = parts.map((p) => p.color);
  const color = PAL.find((c) => !used.includes(c))!;
  setState((s) => ({ proj: { ...s.proj, parts: [...parts, { name: `Part ${parts.length + 1}`, color }] } }));
  setTrain({ part: parts.length });
  saveProj();
}

export function removePart(i: number) {
  const parts = getState().proj.parts;
  if (parts.length <= 2) return status("A segmenter needs at least two parts.");
  setState((s) => ({ proj: { ...s.proj, parts: parts.filter((_, j) => j !== i) } }));
  for (const f of getState().files) { // shift every file's labels: the removed part becomes unpainted
    const lab = getLabels(f.id);
    if (lab) putLabels(f.id, lab.map((v) => (v === i ? -1 : v > i ? v - 1 : v)));
  }
  const obj = getState().train.obj;
  if (td.lab && obj) td.lab = getLabels(obj) ?? td.lab;
  td.undo = [];
  setTrain({ part: Math.min(getState().train.part, parts.length - 2) });
  saveProj();
  draw();
  bump();
}

// ---- edits
export function undo() {
  const step = td.undo.pop();
  if (!step || !td.lab) return;
  for (const [i, v] of step) td.lab[i] = v;
  putLabels(getState().train.obj!, td.lab);
  draw();
  bump();
}

export function fillRest() {
  const part = getState().train.part;
  if (!td.lab || part < 0) return;
  paint(td.lab.flatMap((v, i) => (v < 0 ? [i] : [])), part);
}

export function clearObj() {
  if (td.lab) paint(td.lab.map((_, i) => i), -1);
}

/** Let the current segmenter paint the unpainted points of this object; the user then fixes the mistakes. */
export async function prepaint() {
  const obj = getState().train.obj;
  const h = getState().proj.head;
  if (!td.lab || !obj) return;
  if (!h) return status("Train a segmenter first; then it can pre-paint new objects for you.");
  await ensureModel(PRETRAIN);
  setBusy(true, "Pre-painting…");
  status(`Pre-painting ${userFile(obj)!.label} with your segmenter…`);
  let pred: number[];
  try {
    pred = (await compute("custom_seg", { src: fileSrc(userFile(obj)!), enc: PRETRAIN, head: HEAD_URL, cache: FILES_CACHE,
      names: h.names, colors: h.colors, labels: true }))[0].labels;
  } finally {
    setBusy(false);
  }
  const nNow = getState().proj.parts.length;
  const k = paintValues(td.lab.flatMap((v, i) => (v < 0 && pred[i] < nNow ? [[i, pred[i]] as [number, number]] : []))); // keeps your paint
  status(`Pre-painted ${k} points. Fix any mistakes with the brush or lasso (Undo reverts the pre-paint).`);
}

const setTraining = (phase: string | null, detail = "") => setTrain({ training: phase ? { phase, detail } : null });

export async function runTraining() {
  const { proj, files } = getState();
  const names = proj.parts.map((p) => p.name);
  const objs = files.filter((f) => painted(f.id) > 0);
  const used = new Set<number>();
  for (const f of objs) for (const v of getLabels(f.id) ?? []) if (v >= 0) used.add(v);
  if (used.size < 2) return status("Paint at least two different parts first (they can be on different objects).");
  try {
    setTraining("Getting Point-MAE ready…");
    await ensureModel(PRETRAIN);
    setBusy(true, "Training…");
    setTraining("Loading the training library…", "scikit-learn, about 30 MB the first time, then from the browser cache");
    status("Preparing training…");
    await compute("train_start", { n_parts: names.length });
    for (let k = 0; k < objs.length; k++) {
      const f = objs[k];
      setTraining(`Reading your objects (${k + 1}/${objs.length})`, f.label);
      status(`Point-MAE is describing every point of ${f.label}…`);
      progress(((k + 1) / (objs.length + 1)) * 0.4);
      await compute("train_add", { src: fileSrc(f), labels: getLabels(f.id), obj: k, enc: PRETRAIN });
    }
    const [split] = await compute("train_prepare", {});
    let best = -1, since = 0, last: Record<string, number | null> | null = null;
    const maxEpochs = 30;
    for (let ep = 0; ep < maxEpochs; ep++) {
      const [r] = await compute("train_step", { epochs: 1 });
      last = r;
      const val = r.val_acc as number | null;
      const score = val ?? (r.train_acc as number);
      if (score > best + 0.002) [best, since] = [score, 0];
      else since++;
      progress(0.4 + (0.6 * (ep + 1)) / maxEpochs);
      setTraining(`Training: epoch ${r.epoch}`, `held-out points correct: ${((val ?? 0) * 100).toFixed(1)}% (best ${(best * 100).toFixed(1)}%) · `
        + `${split.train} training points · ${split.split}`);
      status(`Training your segmenter: epoch ${r.epoch} · ${(score * 100).toFixed(1)}% correct on held-out points`);
      if (since >= 4 && ep >= 5) break; // stopped improving
    }
    await compute("train_finish", { url: HEAD_URL, cache: FILES_CACHE });
    setState((s) => ({ proj: { ...s.proj, head: { names, colors: s.proj.parts.map((p) => p.color), val: (last?.val_acc as number | null) ?? null,
      split: split.split, objects: objs.length, points: split.train, t: Date.now() } } }));
    saveProj();
    status("Your segmenter is trained. Try Pre-paint on a new object, or use it in the Segment tab.");
  } finally {
    setBusy(false);
    setTraining(null);
    progress(null);
  }
}

/** Save the trained segmenter as a file: the worker packs head + metadata, the browser downloads it. */
export async function exportHead() {
  const h = getState().proj.head;
  if (!h) return;
  setBusy(true, "Packing…");
  status("Packing your segmenter…");
  try {
    const meta = { parts: h.names, colors: h.colors, val_acc: h.val, split: h.split, objects: h.objects, points: h.points };
    const [r] = await compute("export_head", { head: HEAD_URL, out: EXPORT_URL, cache: FILES_CACHE, enc: PRETRAIN, meta });
    const name = "segmenter-" + h.names.map((n) => slug(n) || "part").join("-").slice(0, 60) + ".pkl";
    await saveCached(EXPORT_URL, name);
    status(`Downloaded ${name} (${(r.bytes / 1e6).toFixed(1)} MB). Load it in Python with pickle (needs scikit-learn).`);
  } finally {
    setBusy(false);
  }
}
