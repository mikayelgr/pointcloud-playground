import { useEffect, useMemo, useRef, useState } from "react";
import { SHAPE_ORDER, SHAPENETPART, SHAPES } from "../data/consts";
import { extList } from "../data/site";
import { dsName, scoreOf, sizeTxt } from "../core/catalog";
import { pathOf, removeFiles, updateFiles, userFile } from "../core/files";
import { galCounts, segmentAll, setGalleryView, stopGallery } from "../core/gallery";
import { markStale, preview, request } from "../core/runner";
import { choose, openGallery, setSource } from "../core/sources";
import { painted, PRETRAIN } from "../core/train";
import { DEFAULT, FIRST_SHAPE, getState, guard, setState, useStore, type Kind, type Model, type Source, type State, type UserFile } from "../core/store";
import { nice, plural } from "../core/util";
import { AddFiles, CatSelect } from "./common";

// ---------------------------------------------------------------- model
/** Every model that runs in this tab, always visible: the current one on top, and a list of all of them (grouped by
 * network, one row per training dataset) one click away. */
export function ModelPicker({ kind }: { kind: Kind }) {
  const catalog = useStore((s) => s.catalog);
  const stored = useStore((s) => s.stored);
  const loaded = useStore((s) => s.loaded);
  const head = useStore((s) => s.proj.head);
  const value = useStore((s) => s.modelOf[kind]);
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const listRef = useRef<HTMLDivElement>(null);
  const all = useMemo(() => catalog.filter((c) => c.runnable && c.kind === kind), [catalog, kind]);
  const ids = new Set(all.map((c) => c.id));
  if (kind === "seg" && head) ids.add("custom");
  const cur = ids.has(value) ? value : DEFAULT[kind];
  const ql = q.trim().toLowerCase();
  const groups = useMemo(() => { // one group per network (Point-MAE, DGCNN…), in catalog order
    const out = new Map<string, Model[]>();
    for (const c of all) {
      if (ql && !`${c.name} ${dsName(c.dataset)} ${c.id}`.toLowerCase().includes(ql)) continue;
      out.set(c.name, [...(out.get(c.name) ?? []), c]);
    }
    return [...out.entries()];
  }, [all, ql]);
  const pick = (mid: string) => {
    setOpen(false);
    setQ("");
    if (mid === getState().modelOf[kind]) return;
    setState((s) => ({ modelOf: { ...s.modelOf, [kind]: mid } }));
    markStale(kind);
  };
  useEffect(() => { // opening the list: bring the current model into view
    if (open) listRef.current?.querySelector<HTMLElement>(".mrow.on")?.scrollIntoView({ block: "nearest" });
  }, [open]);
  const onKey = (ev: React.KeyboardEvent) => { // arrows move between rows, Escape closes
    if (ev.key === "Escape") {
      setOpen(false);
      return;
    }
    if (ev.key !== "ArrowDown" && ev.key !== "ArrowUp") return;
    const rows = [...(listRef.current?.querySelectorAll<HTMLElement>(".mrow") ?? [])];
    if (!rows.length) return;
    ev.preventDefault();
    const i = rows.indexOf(document.activeElement as HTMLElement);
    rows[Math.max(0, Math.min(rows.length - 1, i < 0 ? 0 : i + (ev.key === "ArrowDown" ? 1 : -1)))].focus();
  };
  const c = catalog.find((x) => x.id === cur);
  const state = (m: Model) => (m.id in loaded ? <span className="ok-t">in memory</span> : stored.has(m.url) ? <span className="ok-t">saved</span> : sizeTxt(m));
  const count = all.length + (kind === "seg" && head ? 1 : 0);
  return (
    <div className={"mpick" + (open ? " open" : "")} onKeyDown={onKey}>
      <button className="mcur" aria-expanded={open} aria-controls={`${kind}-models`} onClick={() => setOpen(!open)}
        title={open ? "Close the list" : `Choose one of the ${count} models that run here`}>
        <span className="mcur-t">
          {cur === "custom" && head ? <><b>My segmenter</b><small>{head.names.length} parts · trained on {head.objects} object{head.objects === 1 ? "" : "s"}</small></>
            : c ? <><b>{c.name}</b><small>{dsName(c.dataset)}{scoreOf(c.id)[0] ? " · " + scoreOf(c.id)[0] : ""}</small></>
              : <><b>{catalog.length ? "Choose a model" : "Loading the model list…"}</b><small>&nbsp;</small></>}
        </span>
        <span className="mcur-n">{count ? `${count} models` : ""}<i className="car" /></span>
      </button>
      {open && (
        <div className="mlist" id={`${kind}-models`} ref={listRef} role="listbox" aria-label="Models">
          {all.length > 6 && <input className="mq" autoFocus placeholder={`Search ${all.length} models…`} value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search models" />}
          {kind === "seg" && head && !ql && (
            <div className="mgrp"><div className="mgh">Yours</div>
              <button className={"mrow" + (cur === "custom" ? " on" : "")} role="option" aria-selected={cur === "custom"} onClick={() => pick("custom")}>
                <span className="ds">My segmenter · {head.names.length} parts</span><span className="st ok-t">saved</span>
              </button>
            </div>
          )}
          {groups.map(([name, g]) => (
            <div className="mgrp" key={name}>
              <div className="mgh">{name}<span>{g.length > 1 ? `${g.length} trained versions` : ""}</span></div>
              {g.map((m) => {
                const [sc] = scoreOf(m.id);
                return (
                  <button key={m.id} className={"mrow" + (m.id === cur ? " on" : "")} role="option" aria-selected={m.id === cur} onClick={() => pick(m.id)} title={m.id}>
                    <span className="ds">{dsName(m.dataset)}</span>{sc && <span className="sc">{sc}</span>}<span className="st">{state(m)}</span>
                  </button>
                );
              })}
            </div>
          ))}
          {!groups.length && <p className="mute fnone">{catalog.length ? "No model matches." : "Loading the model list…"}</p>}
        </div>
      )}
      {!open && <ModelInfo kind={kind} mid={cur} />}
    </div>
  );
}

function ModelInfo({ kind, mid }: { kind: Kind; mid: string }) {
  const catalog = useStore((s) => s.catalog);
  const stored = useStore((s) => s.stored);
  const loaded = useStore((s) => s.loaded);
  const head = useStore((s) => s.proj.head);
  if (kind === "seg" && mid === "custom" && head) {
    return <div className="minfo">Trained by you in the Train tab: <b>{head.names.join(", ")}</b><br /><span className="ok-t">● saved in your browser</span> · works on any object</div>;
  }
  const c = catalog.find((x) => x.id === mid);
  if (!c) return <div className="minfo">{catalog.length ? "" : "Loading the model list…"}</div>;
  const [sc, what] = scoreOf(mid);
  return (
    <div className="minfo">
      Trained on <b>{dsName(c.dataset)}</b>{sc && <> · <b>{sc}</b> {what}</>}<br />
      {mid in loaded ? <><span className="ok-t">● in memory</span> · {(loaded[mid] / 1e6).toFixed(1)}M parameters</>
        : stored.has(c.url) ? <span className="ok-t">● saved in your browser</span> : `downloads ${sizeTxt(c)} once, then stays in your browser`}
    </div>
  );
}

// ---------------------------------------------------------------- objects
/** Picking an object shows it; a model runs on it only when the user presses the run button. */
function pickShape(kind: Kind, v: string) {
  choose(kind, v);
  if (kind === "seg" && getState().gal.view === "gallery") setGalleryView("single"); // picking one object: show it in 3D
  else preview(kind);
}

export function newVariation(kind: Kind) {
  if (getState().shapeOf[kind] === "__bunny") choose(kind, FIRST_SHAPE[kind]); // a scan has no variations
  setState((s) => ({ seeds: { ...s.seeds, [kind]: s.seeds[kind] + 1 } })); // presets: new proportions; files: a new surface sampling
  preview(kind);
}

/** "Your files" is picked but there is no file to show (none added yet): nothing to run, the stage says what to do. */
export const noFileSel = (kind: Kind) => (s: State) => s.src[kind] === "files" && !s.shapeOf[kind].startsWith("u:");

const SOURCES: [Source, string, string][] = [
  ["examples", "Examples", "Built-in example objects"],
  ["files", "Your files", "Your own 3D files, kept in this browser"],
];

/** Examples | Your files: a radio group (arrow keys move and pick). Switching shows that side's last pick; nothing runs. */
function SourceSwitch({ kind }: { kind: Kind }) {
  const src = useStore((s) => s.src[kind]);
  const n = useStore((s) => s.files.length);
  const ref = useRef<HTMLDivElement>(null);
  const onKey = (ev: React.KeyboardEvent) => {
    const i = SOURCES.findIndex(([v]) => v === src), last = SOURCES.length - 1;
    const j = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: last }[ev.key];
    if (j === undefined) return;
    ev.preventDefault();
    const k = (j + SOURCES.length) % SOURCES.length;
    setSource(kind, SOURCES[k][0]);
    ref.current?.querySelectorAll<HTMLElement>("[role=radio]")[k]?.focus();
  };
  return (
    <div className="seg-ctl srcsw" role="radiogroup" aria-label="Show objects from" ref={ref} onKeyDown={onKey}>
      {SOURCES.map(([v, l, t]) => (
        <button key={v} role="radio" aria-checked={src === v} tabIndex={src === v ? 0 : -1} className={src === v ? "on" : ""} title={t}
          onClick={() => setSource(kind, v)}>
          {l}{v === "files" && n > 0 && <span className="n"> · {n}</span>}
        </button>
      ))}
    </div>
  );
}

export function ObjectPicker({ kind }: { kind: Kind }) {
  const src = useStore((s) => s.src[kind]);
  return (
    <>
      <SourceSwitch kind={kind} />
      <div className="objpane">{src === "examples" ? <Examples kind={kind} /> : <YourFiles kind={kind} />}</div>
    </>
  );
}

function Examples({ kind }: { kind: Kind }) {
  const cur = useStore((s) => s.shapeOf[kind]);
  return (
    <>
      <div className="tiles" role="group" aria-label="Example objects">
        {SHAPE_ORDER.filter((n) => kind !== "seg" || SHAPES[n].snp !== null).map((n) => (
          <button key={n} className={"tile" + (cur === n ? " on" : "")} aria-pressed={cur === n} onClick={() => pickShape(kind, n)}>{nice(n)}</button>
        ))}
        {kind !== "seg" && (
          <button className={"tile wide" + (cur === "__bunny" ? " on" : "")} aria-pressed={cur === "__bunny"} title="A real laser scan, downloaded from GitHub when you pick it"
            onClick={() => pickShape(kind, "__bunny")}>
            Real scan: Stanford bunny
          </button>
        )}
      </div>
      <div className="exfoot">
        <small>Generated in your browser.</small>
        <button className="link" title="Same kind of object, new random proportions" onClick={() => newVariation(kind)}>↻ Vary this shape</button>
      </div>
    </>
  );
}

function YourFiles({ kind }: { kind: Kind }) {
  const n = useStore((s) => s.files.length);
  if (!n) {
    return (
      <div className="fempty">
        <b>No files yet</b>
        <p>Add your own 3D objects ({extList(4)}) or a whole folder of them, or drop them anywhere on this page.</p>
        <AddFiles />
        <small>They are read on your computer and kept in this browser. Nothing is uploaded.</small>
      </div>
    );
  }
  return (
    <>
      <FilesPanel kind={kind} />
      <UFileCard kind={kind} />
      <AddFiles />
    </>
  );
}

/** Sidebar groups: the first two folder levels ("Data/chairs"); deeper folders show inside the row instead. */
const groupKey = (folder: string) => folder.split("/").filter(Boolean).slice(0, 2).join("/");

function FilesPanel({ kind }: { kind: Kind }) {
  const files = useStore((s) => s.files);
  const cur = useStore((s) => s.shapeOf[kind]);
  const q = useStore((s) => s.fq[kind]);
  const folded = useStore((s) => s.folded);
  const many = files.length > 8;
  const query = many ? q.toLowerCase() : "";
  const groups = useMemo(() => {
    const out = new Map<string, UserFile[]>();
    const sorted = [...files].sort((a, b) => a.folder.localeCompare(b.folder) || a.name.toLowerCase().localeCompare(b.name.toLowerCase()));
    for (const f of sorted) {
      if (query && !pathOf(f).toLowerCase().includes(query)) continue;
      const k = groupKey(f.folder);
      out.set(k, [...(out.get(k) ?? []), f]);
    }
    return [...out.entries()];
  }, [files, query]);
  if (!files.length) return null;
  const multi = groups.length > 1 || (groups.length === 1 && groups[0][0] !== "");
  return (
    <div className="fpanel">
      <div className="fhead">
        <span>{plural(files.length, "file")}</span>
        <button className="link" title={kind === "seg" ? "All your files as thumbnails, segmented in bulk" : "All your files as thumbnails in the Segment tab, segmented in bulk"}
          onClick={openGallery}>Gallery →</button>
      </div>
      {many && <input className="fq" type="search" placeholder="Filter files…" aria-label="Filter your files" value={q}
        onChange={(e) => setState((s) => ({ fq: { ...s.fq, [kind]: e.target.value } }))} />}
      <div className="flist">
        {groups.map(([k, g]) => {
          const hasCur = g.some((f) => cur === "u:" + f.id);
          const closed = (folded[k] ?? (files.length > 12 && !hasCur)) && !query;
          return (
            <div key={k || "-"}>
              {multi && (
                <button className={"fgrp" + (closed ? " closed" : "")} title={k || "Files added one by one"}
                  onClick={() => setState((s) => ({ folded: { ...s.folded, [k]: !closed } }))}>
                  <i className="car" /><span className="nm">{k || "Single files"}</span><span className="n">{g.length}</span>
                </button>
              )}
              {!closed && g.map((f) => {
                const rest = k ? f.folder.slice(k.length).replace(/^\/+/, "") : f.folder;
                return (
                  <button key={f.id} className={"frow" + (cur === "u:" + f.id ? " on" : "") + (multi ? " in" : "")} title={pathOf(f)}
                    onClick={() => pickShape(kind, "u:" + f.id)}>
                    {rest && <span className="dir">{rest}/</span>}<span className="nm">{f.folder ? f.name : f.label}</span>
                  </button>
                );
              })}
            </div>
          );
        })}
        {!groups.length && <p className="mute small fnone">No file matches “{q}”.</p>}
      </div>
    </div>
  );
}

/** Settings card for the selected user file: up axis, category (segmentation), remove. */
function UFileCard({ kind }: { kind: Kind }) {
  const cur = useStore((s) => s.shapeOf[kind]);
  useStore((s) => s.files); // re-render when the file changes
  const f = cur.startsWith("u:") ? userFile(cur) : null;
  if (!f) return null;
  const change = (patch: Partial<UserFile>) => { // a new up axis changes the picture; a new category only the result
    updateFiles([f.id], patch);
    if (patch.up) preview(kind);
    else markStale(kind);
  };
  return (
    <div className="ufile">
      <div className="nm">{f.label}</div>
      {f.info && <small>{f.info}</small>}
      <div className="lbl">Orientation</div>
      <div className="seg-ctl" role="group" aria-label="Orientation">
        {(["y", "z"] as const).map((a) => (
          <button key={a} className={f.up === a ? "on" : ""} aria-pressed={f.up === a} onClick={() => f.up !== a && change({ up: a })}>{a.toUpperCase()} is up</button>
        ))}
      </div>
      {kind === "seg" && (
        <>
          <div className="lbl">Object type</div>
          <CatSelect value={f.cat} placeholder="Choose…" onChange={(i) => change({ cat: i, catSet: true })} />
          <small>{f.cat === null ? "Needed by the pretrained part models: they" : "Pretrained part models"} only know these {SHAPENETPART.length} types.</small>
        </>
      )}
      <div className="row2">
        <button className="link" title="Same file, a new random sampling of its surface" onClick={() => newVariation(kind)}>↻ Resample</button>
        <button className="link rm" title="Remove this file from this browser" onClick={() => {
          if (!painted(f.id) || confirm(`Remove ${f.label} and the parts you painted on it in the Train tab?`)) void guard(removeFiles([f.id]));
        }}>Remove</button>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- the run button says what is going on
export function RunButton({ kind }: { kind: Kind }) {
  const busy = useStore((s) => s.busy);
  const gallery = useStore((s) => kind === "seg" && s.gal.view === "gallery");
  const gal = useStore((s) => s.gal);
  useStore((s) => s.files);
  useStore((s) => s.modelOf.seg);
  const spin = <i className="spin" />;
  if (gallery) {
    const { items, done, need } = galCounts();
    const left = items.length - done - need;
    if (gal.segOn) return <button className="act running stop" onClick={stopGallery}>{spin}Stop segmenting · {done}/{items.length - need}</button>;
    if (gal.job) return <button className="act running" disabled>{spin}Stopping after this object…</button>;
    if (left > 0) return (
      <button className="act" disabled={busy.on} onClick={segmentAll} title={need ? `${need} without an object type are skipped: set their type above the gallery` : undefined}>
        Segment all ({left}){need ? <span className="dl-note"> · {need} skipped, no type</span> : null}
      </button>
    );
    if (need) return <button className="act" disabled={busy.on} onClick={segmentAll}>{need} need an object type</button>;
    return <button className="act" disabled>{items.length ? "All segmented ✓" : "Segment all"}</button>;
  }
  if (busy.on) return <button className="act running" disabled>{spin}{busy.label}</button>;
  return <RunIdle kind={kind} />;
}

const VERB: Record<Kind, string> = { classify: "Recognize", mae: "Rebuild", seg: "Segment" };

/** Says what pressing it does, and what it downloads the first time: nothing is downloaded or run without it. */
function RunIdle({ kind }: { kind: Kind }) {
  const v = useStore((s) => s.view[kind]);
  const mid = useStore((s) => s.modelOf[kind]);
  const catalog = useStore((s) => s.catalog);
  const stored = useStore((s) => s.stored);
  const loaded = useStore((s) => s.loaded);
  const need = mid === "custom" ? PRETRAIN : mid;
  const c = catalog.find((x) => x.id === need);
  const dl = c && !stored.has(c.url) && !(need in loaded) ? sizeTxt(c) : "";
  const again = !!v.panel && !v.stale && v.panel.type !== "ask";
  const noFile = useStore(noFileSel(kind));
  if (noFile) return <button className="act primary" disabled title="Add a 3D file under Your files, or switch to Examples">{VERB[kind]}<span className="dl-note"> · add a file first</span></button>;
  return (
    <button className={"act" + (again ? "" : " primary")} onClick={() => request(kind)}
      title={dl ? `Downloads ${c!.name} (${dl}) once; it then stays in your browser` : undefined}>
      {again ? "Run again" : VERB[kind]}{dl && <span className="dl-note"> · {dl} download</span>}
    </button>
  );
}
