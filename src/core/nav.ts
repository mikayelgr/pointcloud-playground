// Hash routes: #/ (Home), #/recognize, #/complete, #/segment, #/train, #/models, #/weights, #/credits, #/settings.
// The tabs are plain links, so back/forward, reload, bookmarks and "open in new tab" land on the right tab.
import { kickGallery } from "./gallery";
import { preview } from "./runner";
import { markStale } from "./runner";
import { getState, initialTab, setState, type Kind, type Tab } from "./store";

export const ROUTES: Record<Tab, string> = {
  hub: "", classify: "recognize", mae: "complete", seg: "segment", train: "train", library: "models", inspect: "weights", credits: "credits", settings: "settings",
};
// Per-tab title and meta description (for the browser tab, history, bookmarks and crawlers that run JS). Home keeps the
// ones written in index.html.
const PAGES: Record<Exclude<Tab, "hub">, [string, string]> = {
  classify: ["Recognize 3D objects with PointNet, DGCNN and more",
    "Classify a 3D point cloud into ModelNet40 or ScanObjectNN categories with pretrained networks running in your browser, and see the critical points behind the answer."],
  mae: ["Complete 3D shapes with Point-MAE",
    "Hide most of a 3D shape and watch a masked autoencoder (Point-MAE) rebuild the missing patches, right in your browser."],
  seg: ["Segment 3D objects into parts",
    "Label every point of a 3D object with its part (wing, seat, leg…) using ShapeNetPart models, or segment whole folders of .obj files and export a ZIP. Runs in your browser."],
  train: ["Train your own 3D part segmenter",
    "Paint parts on your own 3D files and train a segmenter on Point-MAE features, entirely in your browser. Nothing is uploaded."],
  library: ["Pretrained point cloud models",
    "Browse the torch-pointcloud checkpoints by family, task and dataset: PointNet, PointNet++, DGCNN, PCT, PointMLP, PointNeXt, Point-MAE, ACT, PCP-MAE, Point-BERT."],
  inspect: ["Inspect model weights",
    "Every tensor of a loaded point cloud model: name, shape, type and parameter count."],
  credits: ["Credits and references",
    "The papers, datasets, open-source software and services Point Cloud Playground is built on, with links and licenses."],
  settings: ["Settings and storage",
    "See and delete what Point Cloud Playground keeps in your browser (models, your files, results), and set its preferences."],
};
let home: [string, string] | null = null;
function setMeta(t: Tab) {
  const meta = document.querySelector<HTMLMetaElement>('meta[name="description"]');
  home ??= [document.title, meta?.content ?? ""];
  const [title, desc] = t === "hub" ? home : [PAGES[t][0] + " · Point Cloud Playground", PAGES[t][1]];
  document.title = title;
  if (meta) meta.content = desc;
}
const DEMOS = new Set<Tab>(["classify", "mae", "seg"]);

export const shown = new Set<Kind>(); // demo tabs opened once: the first opening shows the object (no model is run)

export const tabFromHash = initialTab;

export function showTab(t: Tab) {
  if (DEMOS.has(t) && !shown.has(t as Kind)) {
    shown.add(t as Kind);
    preview(t as Kind);
  }
  setState({ tab: t });
  setMeta(t);
  if (tabFromHash() !== t) location.hash = "/" + ROUTES[t];
  if (t === "seg" && getState().gal.view === "gallery") setTimeout(kickGallery, 0);
}

export function onRoute() {
  const t = tabFromHash();
  if (t !== getState().tab) showTab(t);
}

/** Open a demo with a given model selected. Nothing runs (or downloads) until its button is pressed. */
export function go(kind: Kind, mid: string) {
  setState((s) => ({ modelOf: { ...s.modelOf, [kind]: mid } }));
  markStale(kind);
  showTab(kind);
}
