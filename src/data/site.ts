// Facts about the site that several places quote (the page's own text, index.html's description, structured data and
// no-JavaScript content, filled in at build time by vite.config.ts): derived from the app's data, never typed by hand.
// Pure data: imported by the build config as well as by the app.
import { FILE_TYPES, RUNNABLE } from "./consts";
import { META } from "./meta";

/** Display names of the torch-pointcloud architectures. */
export const ARCH_NAME: Record<string, string> = {
  "point-mae-base": "Point-MAE", act: "ACT", "pcp-mae": "PCP-MAE", "point-bert-base": "Point-BERT",
  pointnet: "PointNet", pointnet2: "PointNet++", "pointnet2-ssg": "PointNet++ SSG", "pointnet2-msg": "PointNet++ MSG",
  dgcnn: "DGCNN", pct: "PCT", "pointmlp-base": "PointMLP", "pointmlp-elite": "PointMLP-elite",
  "pointnext-sm": "PointNeXt-S", "pointnext-sm-c64": "PointNeXt-S C64", "pointnext-sm-c160": "PointNeXt-S C160",
  "pointgpt-s": "PointGPT-S", "pointgpt-b": "PointGPT-B", "pointgpt-l": "PointGPT-L", recon: "ReCon",
  "point-m2ae-base": "Point-M2AE", "point-mamba-base": "PointMamba", curvenet: "CurveNet", pvcnn: "PVCNN",
  "pointconv-density-base": "PointConv", "octformer-base": "OctFormer", geotransformer: "GeoTransformer",
  predator: "Predator", regtr: "RegTR", "point-transformer-v3": "Point Transformer V3",
};

/** A model's family from its display name: "PointNet++ SSG" -> "PointNet++", "PointMLP-elite" -> "PointMLP". */
export const familyOfName = (name: string) => name.replace("-elite", "").split(" ")[0];

/** The task of a bundled checkpoint id ("arch.dataset.author"), as the live catalog would tag it. */
const taskOfId = (id: string) => {
  const ds = id.split(".")[1] ?? "";
  return ds === "pretrain" ? "pretraining" : ds.startsWith("shapenetpart") ? "part-segmentation" : "classification";
};

/** Checkpoints that run in the page (the bundled metadata, filtered by what the engine can run). */
export const RUN_IDS = Object.keys(META).filter((id) => RUNNABLE.has(id.split(".")[0] + "|" + taskOfId(id)));

/** Their families, in the order the engine lists its architectures. */
export const RUN_FAMILIES = [...new Set([...RUNNABLE].map((k) => k.split("|")[0])
  .filter((a) => RUN_IDS.some((id) => id.split(".")[0] === a))
  .map((a) => familyOfName(ARCH_NAME[a] ?? a)))];

/** File types the import accepts, the familiar mesh formats first. */
const FIRST = ["obj", "ply", "stl", "off", "glb", "gltf"];
export const FILE_EXTS = [...FIRST.filter((e) => FILE_TYPES.has(e)), ...[...FILE_TYPES].filter((e) => !FIRST.includes(e)).sort()];

/** "a, b and c" */
export const prose = (xs: string[]) => (xs.length < 2 ? xs.join("") : xs.slice(0, -1).join(", ") + " and " + xs[xs.length - 1]);
/** ".obj .ply .stl …" (short: the first n, then "…") */
export const extList = (n?: number) => FILE_EXTS.slice(0, n).map((e) => "." + e).join(" ") + (n && n < FILE_EXTS.length ? " …" : "");
