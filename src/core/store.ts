// One small global store (no library): the async logic in src/core updates it, components subscribe to slices of it.
import { useSyncExternalStore } from "react";

export type Kind = "classify" | "mae" | "seg";
export type Tab = "hub" | Kind | "train" | "library" | "inspect" | "credits" | "settings";
export type Up = "y" | "z";
/** Where a demo tab takes its object from: the built-in examples or the user's own files (core/sources.ts). */
export type Source = "examples" | "files";

export interface UserFile {
  id: string; // random: the name is only a label, two files may share one
  name: string;
  folder: string; // path inside the folder it was imported from; "" for files added one by one
  up: Up;
  cat: number | null; // ShapeNetPart category, null until known
  catSet: boolean; // picked by the user (not guessed from a name)
  info: string;
  size: number;
  label: string; // display name, unique among the files
}

export interface Model {
  id: string; arch: string; name: string; task: string; dataset: string; runnable: boolean; kind?: Kind;
  mb: number; known: boolean; url: string; config: string;
}

export interface Part { name: string; color: string }
export interface Head { names: string[]; colors: string[]; val: number | null; split: string; objects: number; points: number; t?: number }

/* eslint-disable @typescript-eslint/no-explicit-any */
export type Traces = any[];
export type Panel =
  | { type: "classify"; r: any; modelName: string }
  | { type: "mae"; r: any }
  | { type: "seg"; r: any; modelName: string; fileId: string | null }
  | { type: "ask"; fileId: string }
  | { type: "custom"; r: any; head: Head };
/* eslint-enable @typescript-eslint/no-explicit-any */
// note: dim text after big. stale: the settings changed since this result (it stays until the user runs again).
export interface DemoView { fig: Traces | null; big: string; note: string; small: string; panel: Panel | null; stale: boolean }

export interface GalRes { key: string; url: string; parts: [string, number][]; n: number; category: string | null; colors: string[] }
export interface GalState {
  view: "single" | "gallery";
  folder: string; // filter: "" all, a folder path (with its sub-folders), or LOOSE
  group: boolean; // headings per folder (off: one flat grid)
  sel: Record<string, true>; // ticked cards
  res: Record<string, Record<string, GalRes>>; // file id -> result key (model, type, up axis) -> result: switching models keeps every result
  prev: Record<string, { up: Up; url: string | null; err?: string }>;
  err: Record<string, { key: string; msg: string }>;
  doing: Record<string, true>; // the cards being segmented (one per worker)
  workers: number; // workers taking part in the running Segment all
  pending: Record<string, true>; // cards whose thumbnail is being drawn
  job: boolean; // the Segment all loop is running
  segOn: boolean; // Segment all is wanted (false once Stop is pressed)
  stopping: boolean;
  stats: { n: number; t0: number } | null;
}

export interface TrainState {
  obj: string | null;
  mode: "view" | "brush" | "lasso";
  part: number; // -1 = eraser
  training: { phase: string; detail: string } | null;
  rev: number; // bumped whenever the painted labels change (the labels themselves live in core/train.ts)
}

export interface State {
  tab: Tab;
  engine: "starting" | "ready" | "failed";
  engineError: string;
  catalog: Model[];
  catalogFailed: boolean;
  stored: Set<string>;
  loaded: Record<string, number>; // model id -> parameter count
  status: string;
  progress: number | null;
  busy: { on: boolean; label: string };
  dragging: boolean;
  files: UserFile[];
  src: Record<Kind, Source>; // the Examples | Your files switch of each demo tab
  shapeOf: Record<Kind, string>; // a preset shape name, "__bunny" or "u:<file id>"
  seeds: Record<Kind, number>;
  modelOf: Record<Kind, string>;
  maskKind: "random" | "block" | "top";
  maskRatio: number;
  view: Record<Kind, DemoView>;
  proj: { parts: Part[]; head: Head | null };
  train: TrainState;
  gal: GalState;
  fq: Record<Kind, string>; // filter text of each sidebar's file list
  folded: Record<string, boolean>; // sidebar file groups collapsed by the user
  inspect: string;
  importing: { done: number; total: number } | null; // files being imported (one import at a time)
}

export const PAL = ["#4e9cf5", "#f28b3c", "#3ccfa6", "#e5c04b", "#e2629a", "#9c8cf2", "#8bd450", "#f06a6a"];
export const DEFAULT: Record<Kind, string> = {
  classify: "dgcnn.modelnet40-1024.an-tao", mae: "point-mae-base.pretrain.yatian-pang", seg: "pointnext-sm.shapenetpart.openpoints",
};
export const FIRST_SHAPE: Record<Kind, string> = { classify: "chair", mae: "airplane", seg: "chair" };
const emptyView = (): DemoView => ({ fig: null, big: "", note: "", small: "", panel: null, stale: false });

// The tab in the address, read before the first render: a reload or a link never shows Home first (no flash).
const ROUTE_TAB: Record<string, Tab> = {
  "": "hub", recognize: "classify", complete: "mae", segment: "seg", train: "train", models: "library", weights: "inspect", credits: "credits", settings: "settings",
};
export const initialTab = (): Tab =>
  ROUTE_TAB[(location.hash || "").replace(/^#/, "").replace(/^\/+|\/+$/g, "").split("/")[0].split("?")[0].toLowerCase()] ?? "hub";

let state: State = {
  tab: initialTab(),
  engine: "starting",
  engineError: "",
  catalog: [],
  catalogFailed: false,
  stored: new Set(),
  loaded: {},
  status: "Starting…",
  progress: null,
  busy: { on: false, label: "" },
  dragging: false,
  files: [],
  src: { classify: "examples", mae: "examples", seg: "examples" },
  shapeOf: { ...FIRST_SHAPE },
  seeds: { classify: 1, mae: 1, seg: 1 },
  modelOf: { ...DEFAULT },
  maskKind: "random",
  maskRatio: 0.6,
  view: { classify: emptyView(), mae: emptyView(), seg: emptyView() },
  proj: { parts: [{ name: "Part 1", color: PAL[0] }, { name: "Part 2", color: PAL[1] }], head: null },
  train: { obj: null, mode: "view", part: 0, training: null, rev: 0 },
  gal: {
    view: "single", folder: "", group: false, sel: {}, res: {}, prev: {}, err: {}, doing: {}, workers: 0, pending: {}, job: false,
    segOn: false, stopping: false, stats: null,
  },
  fq: { classify: "", mae: "", seg: "" },
  folded: {},
  inspect: "",
  importing: null,
};

const subs = new Set<() => void>();

export const getState = () => state;

export function setState(patch: Partial<State> | ((s: State) => Partial<State>)) {
  const p = typeof patch === "function" ? patch(state) : patch;
  state = { ...state, ...p };
  for (const f of subs) f();
}

export function setGal(patch: Partial<GalState> | ((g: GalState) => Partial<GalState>)) {
  setState((s) => ({ gal: { ...s.gal, ...(typeof patch === "function" ? patch(s.gal) : patch) } }));
}

export function setTrain(patch: Partial<TrainState>) {
  setState((s) => ({ train: { ...s.train, ...patch } }));
}

export function setView(kind: Kind, v: Partial<DemoView>) {
  setState((s) => ({ view: { ...s.view, [kind]: { ...s.view[kind], ...v } } }));
}

function subscribe(f: () => void) {
  subs.add(f);
  return () => subs.delete(f);
}

/** Subscribe a component to one slice of the state. The selector must return something stored, not a new object. */
export function useStore<T>(sel: (s: State) => T): T {
  return useSyncExternalStore(subscribe, () => sel(state));
}

// ---- status line, progress bar, busy state (the run buttons say what is going on)
export function status(msg: string) {
  setState({ status: msg });
}

export function progress(frac: number | null) {
  setState({ progress: frac === null ? null : Math.max(0.02, Math.min(1, frac)) });
}

export function setBusy(on: boolean, label = "Working…") {
  setState({ busy: { on, label: on ? label : "" } });
}

/** Run an async action; any error is shown in the status line instead of failing silently. */
export async function guard(p: Promise<unknown>) {
  try {
    await p;
  } catch (e) {
    progress(null);
    setBusy(false);
    status("Error: " + (e instanceof Error ? e.message : String(e)));
    console.error(e);
  }
}
