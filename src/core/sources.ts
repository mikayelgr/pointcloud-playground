// The Object step of each demo tab: a switch between the built-in examples and the user's own files. Each tab keeps
// its choice and the last object picked from each source (in localStorage too), so switching back and forth restores
// what was picked. Switching only shows the object (a preview): no model runs and nothing is downloaded.
// Invariant: src[kind] says where shapeOf[kind] comes from; "files" with no file picked only while there are no files.
import { SHAPES } from "../data/consts";
import { folderGroups, userFile } from "./files";
import { setGalleryView } from "./gallery";
import { shown, showTab } from "./nav";
import { preview } from "./runner";
import { FIRST_SHAPE, getState, setState, type Kind, type Source } from "./store";

const KEY = "pcp-objects";
const KINDS: Kind[] = ["classify", "mae", "seg"];

const mem = {
  chosen: {} as Partial<Record<Kind, Source>>, // set by the switch (or an import into that tab); else see defaultSrc
  ex: { ...FIRST_SHAPE } as Record<Kind, string>, // last example picked
  file: { classify: null, mae: null, seg: null } as Record<Kind, string | null>, // last file picked (id)
  gallery: false, // Segment was in gallery view when it left Your files: going back reopens the gallery
};

export const isExample = (kind: Kind, v: string) =>
  v === "__bunny" ? kind !== "seg" : Object.hasOwn(SHAPES, v) && (kind !== "seg" || SHAPES[v].snp !== null);

function save() {
  try {
    localStorage.setItem(KEY, JSON.stringify({ src: mem.chosen, ex: mem.ex, file: mem.file }));
  } catch { /* private mode: kept for this visit */ }
}

/** Until the user picks a side: your files once there are some, else the examples. */
const defaultSrc = (kind: Kind): Source => mem.chosen[kind] ?? (getState().files.length ? "files" : "examples");

/** What a tab shows from a source: its last pick there (if still valid), else the first one; null: no files. */
function target(kind: Kind, src: Source): string | null {
  if (src === "examples") return isExample(kind, mem.ex[kind]) ? mem.ex[kind] : FIRST_SHAPE[kind];
  const id = (mem.file[kind] && userFile(mem.file[kind]) ? mem.file[kind] : null) ?? folderGroups(getState().files)[0]?.[1][0]?.id ?? null;
  return id ? "u:" + id : null;
}

/** At start, once the files are known: every tab's source and object as left on the last visit. Shows nothing. */
export function loadSources() {
  try {
    const d = JSON.parse(localStorage.getItem(KEY) || "null");
    for (const k of KINDS) {
      if (d?.src?.[k] === "examples" || d?.src?.[k] === "files") mem.chosen[k] = d.src[k];
      if (typeof d?.ex?.[k] === "string" && d.ex[k] !== "__bunny") mem.ex[k] = d.ex[k]; // the bunny downloads: never on load
      if (typeof d?.file?.[k] === "string") mem.file[k] = d.file[k];
    }
  } catch { /* nothing saved */ }
  const before = getState().shapeOf;
  const src = {} as Record<Kind, Source>, shapeOf = {} as Record<Kind, string>;
  for (const k of KINDS) {
    src[k] = defaultSrc(k);
    shapeOf[k] = target(k, src[k]) ?? target(k, "examples")!;
  }
  setState({ src, shapeOf });
  redraw(KINDS.filter((k) => shown.has(k) && shapeOf[k] !== before[k])); // a tab opened meanwhile (normally none)
}

/** Pick an object (an example, "__bunny" or "u:<file id>"): the tab's source follows it, and it is remembered. */
export function choose(kind: Kind, v: string) {
  const src: Source = v.startsWith("u:") ? "files" : "examples";
  if (src === "files") mem.file[kind] = v.slice(2);
  else mem.ex[kind] = v;
  if (getState().src[kind] !== src) mem.chosen[kind] = src;
  save();
  setState((s) => ({ shapeOf: { ...s.shapeOf, [kind]: v }, src: { ...s.src, [kind]: src } }));
}

/** The switch: show the tab's last pick from that source (a preview only). In Segment the gallery is your files, so
 * Examples brings back the single view, and Your files reopens the gallery if it was open (or `gallery` asks for it). */
export function setSource(kind: Kind, to: Source, gallery?: boolean) {
  const s = getState();
  const from = s.src[kind];
  mem.chosen[kind] = to;
  save();
  const inGallery = kind === "seg" && s.gal.view === "gallery";
  const wantGallery = kind === "seg" && to === "files" && (gallery ?? (from === to ? inGallery : mem.gallery));
  if (from === to) {
    if (wantGallery && !inGallery) setGalleryView("gallery");
    return;
  }
  if (kind === "seg") mem.gallery = inGallery;
  const v = target(kind, to);
  setState((st) => ({ src: { ...st.src, [kind]: to }, shapeOf: v ? { ...st.shapeOf, [kind]: v } : st.shapeOf }));
  if (wantGallery) return setGalleryView("gallery");
  if (inGallery) return setGalleryView("single"); // shows the object
  if (v && v !== s.shapeOf[kind]) preview(kind);
}

/** All your files as a grid in Segment, from anywhere (Home, a sidebar, an imported folder). */
export function openGallery() {
  shown.add("seg"); // the gallery shows; the single view is drawn when the user goes back to it
  setSource("seg", "files", true);
  showTab("seg");
}

/** Tabs other than the current one show a changed object when they are opened next (the current one is shown now). */
function redraw(changed: Kind[]) {
  const tab = getState().tab;
  for (const k of changed) {
    if (k !== tab) shown.delete(k);
    else preview(k);
  }
}

/** After an import: every demo tab remembers the first new file as its pick among your files. The tab it was
 * imported into (`into`) switches to Your files, and every tab showing your files (or that never chose) shows it.
 * `into` itself is not shown here: the caller opens it. */
export function adoptImported(fid: string, into: Kind | null) {
  if (into) mem.chosen[into] = "files";
  const s = getState();
  const src = { ...s.src }, shapeOf = { ...s.shapeOf }, seeds = { ...s.seeds };
  const changed: Kind[] = [];
  for (const k of KINDS) {
    mem.file[k] = fid;
    if (defaultSrc(k) !== "files") continue;
    src[k] = "files";
    if (shapeOf[k] !== "u:" + fid) {
      shapeOf[k] = "u:" + fid;
      seeds[k] = 1;
      if (k !== into) changed.push(k);
    }
  }
  save();
  setState({ src, shapeOf, seeds });
  redraw(changed);
}

/** After files are removed (they are already gone from the state): a tab showing one of them moves to another of
 * your files or, with none left, to its example (a tab that never chose goes back to Examples). */
export function afterRemove(gone: Set<string>) {
  const s = getState();
  const src = { ...s.src }, shapeOf = { ...s.shapeOf };
  const changed: Kind[] = [];
  for (const k of KINDS) {
    if (mem.file[k] && gone.has(mem.file[k]!)) mem.file[k] = null;
    src[k] = defaultSrc(k);
    const cur = shapeOf[k];
    const v = cur.startsWith("u:") && (gone.has(cur.slice(2)) || src[k] === "examples") ? target(k, src[k]) ?? target(k, "examples")! : cur;
    if (v !== cur) {
      shapeOf[k] = v;
      changed.push(k);
    }
  }
  save();
  setState({ src, shapeOf });
  redraw(changed);
}
