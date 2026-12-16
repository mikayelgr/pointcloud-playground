import { memo, useMemo, useState } from "react";
import { SHAPENETPART } from "../data/consts";
import { folderGroups, pathOf, removeFiles, updateFiles } from "../core/files";
import {
  applyBatch, batchTargets, currentErr, currentRes, exportGallery, folderOptions, galCounts, galleryFiles, needsCat, segmentAll,
  selectAllShown, setGalFolder, setGalleryView, setGroup, stopGallery, toggleSel,
} from "../core/gallery";
import { choose, setSource } from "../core/sources";
import { getState, guard, useStore, type GalRes, type GalState, type State, type UserFile } from "../core/store";
import { plural } from "../core/util";
import { AddFiles, Busy, CatSelect } from "./common";

/** The Segment stage: a toolbar (Single | Gallery …), then the 3D view (children) or the gallery grid. */
/** The state the gallery reads. Each part is its own subscription, so status-line and progress updates elsewhere
 * don't re-render hundreds of cards. Callers then read the snapshot with getState(). */
function useGalleryState() {
  useStore((s) => s.files);
  useStore((s) => s.gal);
  useStore((s) => s.modelOf.seg);
  useStore((s) => s.shapeOf.seg);
  useStore((s) => s.proj.head);
  useStore((s) => s.catalog);
  return getState();
}

export function GalleryStage({ children }: { children: React.ReactNode }) {
  const { gal: g, files } = useGalleryState();
  const gallery = g.view === "gallery";
  const exampleSrc = useStore((s) => s.src.seg === "examples");
  const opts = useMemo(() => folderOptions(files), [files]);
  const { items, done, need, bad } = galCounts();
  const total = items.length - need;
  return (
    <div className={"stage has-bar" + (gallery ? " view-gallery" : "") + (g.segOn ? " g-running" : "")}>
      <div className="tbar">
        <div className="seg-ctl" id="s-view">
          <button className={gallery ? "" : "on"} title="One object in 3D" onClick={() => gallery && setGalleryView("single")}>Single</button>
          <button className={gallery ? "on" : ""} title="All your files as a grid of thumbnails: segment them in bulk (shows Your files on the left)" onClick={() => !gallery && setSource("seg", "files", true)}>Gallery</button>
        </div>
        {exampleSrc && <span className="gcount">Gallery: your own files, segmented in bulk</span>}
        {gallery && opts.length > 1 && (
          <select className="gsel" aria-label="Folder shown in the gallery" value={opts.some(([v]) => v === g.folder) ? g.folder : ""} onChange={(e) => setGalFolder(e.target.value)}>
            {opts.map(([v, t]) => <option key={v} value={v}>{t}</option>)}
          </select>
        )}
        {gallery && (
          <label className="gchk" title="Show the cards under one heading per folder, with a type, up axis and Remove for each folder">
            <input type="checkbox" checked={g.group} onChange={(e) => setGroup(e.target.checked)} /> Group by folder
          </label>
        )}
        <span className="grow" />
        {gallery && items.length > 0 && (
          <span className="gcount">
            {g.segOn ? <><i className="spin" />Segmenting {Math.min(done + 1, total)} of {total}…{g.workers > 1 && <span className="tag info" style={{ marginLeft: 8 }} title="Objects are segmented side by side, one per worker">{g.workers} workers</span>}</>
              : g.job ? <><i className="spin" />Stopping…</>
                : `${done} of ${items.length} segmented with this model` + (need ? ` · ${need} need a type` : "") + (bad ? ` · ${bad} failed` : "")}
          </span>
        )}
        {gallery && g.segOn && <button className="tool stopbtn" onClick={stopGallery} title="Stop after the objects in progress">Stop</button>}
        {gallery && !g.segOn && items.length > 0 && <button className="tool" onClick={segmentAll} disabled={g.job || done + need >= items.length}>Segment all</button>}
        {gallery && <button className="tool" title="A .zip with one labeled .ply per segmented object (in its folders), all colored renders side by side in one folder, a summary.csv and parts.json"
          disabled={!done} onClick={() => void guard(exportGallery())}>Download results</button>}
      </div>
      {gallery ? <Grid /> : children}
      <Busy />
    </div>
  );
}

function Grid() {
  const s = useGalleryState();
  const files = s.files;
  if (!files.length) {
    return (
      <div className="gallery"><div className="gempty"><div>
        <b>No files yet</b>
        <p className="mute">Add a folder of .obj models (sub-folders included) or a few files, or drop them anywhere on the page. Then segment them all at once.</p>
        <AddFiles />
      </div></div></div>
    );
  }
  const items = galleryFiles(s);
  if (!s.gal.group) return <div className="gallery"><NeedType items={items} s={s} /><div className="ggrid">{items.map((f) => <Card key={f.id} {...cardProps(f, s)} />)}</div></div>;
  const custom = s.modelOf.seg === "custom";
  return (
    <div className="gallery">
      <NeedType items={items} s={s} />
      {folderGroups(items).map(([folder, group]) => {
        const cats = new Set(group.map((f) => f.cat));
        const one = cats.size === 1 ? [...cats][0] : null;
        const ups = new Set(group.map((f) => f.up));
        const ids = group.map((f) => f.id);
        return (
          <div key={folder || "-"}>
            <div className="ghead">
              <b title={folder || "Single files"}>{folder || "Single files"}</b><span>{plural(group.length, "object")}</span>
              {!custom && <CatSelect value={one} placeholder={cats.size > 1 ? "Type: mixed" : "Set type…"} onChange={(i) => applyBatch("cat", i, ids)} label="Type of every object in this folder" />}
              <div className="seg-ctl" title="Up axis of every object in this folder">
                {(["y", "z"] as const).map((a) => (
                  <button key={a} className={ups.size === 1 && ups.has(a) ? "on" : ""} onClick={() => applyBatch("up", a, ids)}>{a.toUpperCase()} up</button>
                ))}
              </div>
              <button className="link rm" onClick={() => {
                if (confirm(`Remove the ${plural(group.length, "file")} in ${folder || "the single files"} from this browser (and any paint on them)?`)) void guard(removeFiles(ids));
              }}>Remove</button>
            </div>
            <div className="ggrid">{group.map((f) => <Card key={f.id} {...cardProps(f, s)} />)}</div>
          </div>
        );
      })}
    </div>
  );
}

/** A card's type picker: a small button until it is used, so a gallery of untyped objects isn't hundreds of 16-option
 * selects (slow to build and to update). */
function TypePick({ fid }: { fid: string }) {
  const [open, setOpen] = useState(false);
  if (!open) return <button className="gtype" onClick={(e) => { e.stopPropagation(); setOpen(true); }}>Set type…</button>;
  return (
    <span onClick={(e) => e.stopPropagation()}>
      <CatSelect value={null} placeholder="What is it?" label="Object type" onChange={(i) => updateFiles([fid], { cat: i, catSet: true })} />
    </span>
  );
}

/** Pretrained part models must know what each object is: files without a type are skipped by Segment all. Say so
 * plainly above the grid, with one picker that sets the type of all of them (or the cards marked "type?" one by one). */
function NeedType({ items, s }: { items: UserFile[]; s: State }) {
  const untyped = items.filter((f) => needsCat(f, s));
  if (!untyped.length) return null;
  const ids = untyped.map((f) => f.id);
  const all = untyped.length === items.length;
  return (
    <div className="gneed" role="status">
      <span className="gbadge warn">type?</span>
      <p>
        <b>{all ? `None of the ${plural(items.length, "object")} has` : `${untyped.length} of ${items.length} objects have`} no object type yet</b>, so Segment all
        {all ? " can't start" : " skips them"}: the pretrained part models need to know what each object is. Set it for {untyped.length === 1 ? "it" : `all ${untyped.length}`} here,
        on each card marked <b>type?</b>, or pick <b>My segmenter</b>, which needs none.
      </p>
      <CatSelect value={null} placeholder={`Set type for ${untyped.length === 1 ? "it" : `all ${untyped.length}`}…`} label="Object type for every object without one" onChange={(i) => applyBatch("cat", i, ids)} />
    </div>
  );
}

function openInSingle(fid: string) {
  choose("seg", "u:" + fid);
  setGalleryView("single");
}

/** Everything one card shows, as plain props: a card re-renders only when its own props change (React.memo), so a
 * result for one object doesn't redraw hundreds of others. */
type CardProps = {
  f: UserFile; r: GalRes | null; e: { key: string; msg: string } | null; p: GalState["prev"][string] | undefined;
  doing: boolean; picked: boolean; on: boolean; showDir: boolean; need: boolean; catName: string;
};

function cardProps(f: UserFile, s: State): CardProps {
  const g = s.gal;
  return {
    f, r: currentRes(f, s), e: currentErr(f, s), p: g.prev[f.id], doing: !!(g.doing[f.id] || g.pending[f.id]), picked: !!g.sel[f.id],
    on: s.shapeOf.seg === "u:" + f.id, showDir: !g.group, need: needsCat(f, s),
    catName: s.modelOf.seg === "custom" || f.cat === null ? "" : SHAPENETPART[f.cat] + " · ",
  };
}

const Card = memo(function Card({ f, r, e, p, doing, picked, on, showDir, need, catName }: CardProps) {
  const img = r ? r.url : p && p.up === f.up ? p.url : null;
  let badge: React.ReactNode = null, sub: React.ReactNode;
  if (r) {
    const found = r.parts.filter(([, k]) => k > 0).length;
    badge = <span className="gbadge ok">{plural(found, "part")}</span>;
    sub = (
      <>
        <small>{r.category ?? "your parts"}</small>
        <div className="gsw">{r.parts.map(([n, k], i) => k > 0 && <i key={i} style={{ flex: k, background: r.colors[i % r.colors.length] }} title={`${n} ${((k * 100) / Math.max(1, r.n)).toFixed(0)}%`} />)}</div>
      </>
    );
  } else if (e) {
    badge = <span className="gbadge err">failed</span>;
    sub = <small title={e.msg}>{e.msg}</small>;
  } else if (need) {
    badge = <span className="gbadge warn">type?</span>;
    sub = <TypePick fid={f.id} />;
  } else if (p?.err) {
    sub = <small title={p.err}>could not be read</small>;
  } else {
    sub = <small>{catName}not segmented yet</small>;
  }
  const cls = "gcard" + (doing ? " doing" : "") + (on ? " on" : "") + (picked ? " sel" : "");
  return (
    <div className={cls} title={pathOf(f)} role="button" tabIndex={0} aria-label={`Open ${f.label} in 3D`}
      onClick={(ev) => {
        if ((ev.target as HTMLElement).closest("select,input,label")) return;
        openInSingle(f.id);
      }}
      onKeyDown={(ev) => {
        if (ev.target !== ev.currentTarget || (ev.key !== "Enter" && ev.key !== " ")) return;
        ev.preventDefault();
        openInSingle(f.id);
      }}>
      <div className="gimg">
        {img ? <img src={img} alt="" loading="lazy" decoding="async" /> : <i className="gwait" />}
        {badge}
        <input type="checkbox" className="gcheck" checked={picked} title="Select for batch settings" aria-label="Select" onChange={(ev) => toggleSel(f.id, ev.target.checked)} />
      </div>
      <div className="gtxt">
        <span className="nm">{f.label}</span>
        {showDir && f.folder && <small className="gdir">{f.folder}</small>}
        {sub}
      </div>
    </div>
  );
});

/** Right panel in gallery view: progress, batch settings (type, up axis), how it works. */
export function GalleryPanel() {
  const s = useGalleryState();
  const { items, done, need, bad } = galCounts(s);
  const custom = s.modelOf.seg === "custom";
  const cats = new Map<string, number>();
  for (const f of items) {
    const r = currentRes(f, s);
    if (r) cats.set(r.category ?? "Your parts", (cats.get(r.category ?? "Your parts") ?? 0) + 1);
  }
  const model = custom ? "your segmenter" : s.catalog.find((c) => c.id === s.modelOf.seg)?.name ?? "–";
  const st = s.gal.stats;
  return (
    <div className="gsum">
      <h4>Gallery</h4>
      <div className="kv">
        <span>Objects shown</span><b>{items.length}</b><span>Segmented</span><b>{done}</b>
        {need > 0 && <><span>Need a type</span><b>{need}</b></>}
        {bad > 0 && <><span>Failed</span><b>{bad}</b></>}
        <span>Model</span><b>{model}</b>
      </div>
      {cats.size > 0 && (<><h4>Segmented as</h4><div className="kv">{[...cats].sort().map(([c, k]) => <span key={c} style={{ display: "contents" }}><span>{c}</span><b>{k}</b></span>)}</div></>)}
      {s.gal.segOn && st && (
        <div className="trainbox"><b>Segmenting…</b>{st.n > 0 && <><br />{st.n} done this run · {((Date.now() - st.t0) / 1000 / st.n).toFixed(1)} s per object</>}</div>
      )}
      <Batch />
      <div className="explain">
        <p><b>Segment all</b> labels every object shown with the selected model, one after the other. Pick a folder at the top to work on part of your files. Stop at any time; finished objects stay done.</p>
        {custom ? <p>Your own segmenter needs no object type: it labels every object with your parts.</p>
          : <p>Pretrained part models must be told what each object is: set it for many at once under <b>Batch settings</b>, per folder with <b>Group by folder</b>, or per object on its card. Folder names like <b>chair</b> or ShapeNet ids like <b>03001627</b> are recognized on import.</p>}
        <p>Click a card to open it in 3D. <b>Download results</b> saves a .zip with one labeled .ply per object under <b>labels/</b> (in your folder structure), every colored render (.png) side by side in one plain <b>renders/</b> folder, a summary.csv and parts.json.</p>
      </div>
    </div>
  );
}

function Batch() {
  const s = useGalleryState();
  const { targets, picked } = batchTargets(s);
  if (!targets.length) return null;
  const n = targets.length;
  const cats = new Set(targets.map((f) => f.cat));
  const ups = new Set(targets.map((f) => f.up));
  const custom = s.modelOf.seg === "custom";
  return (
    <div className="gbatch">
      <h4>Batch settings</h4>
      <p className="ask">Apply to <b>{picked ? `${plural(n, "selected object")}` : `all ${plural(n, "object")} shown`}</b>. {!picked && "Tick cards to choose a few; "}the folder filter at the top narrows it too.</p>
      <div className="row2">
        <button className="link" onClick={() => selectAllShown(true)}>Select all shown</button>
        {picked && <button className="link" onClick={() => selectAllShown(false)}>Clear selection</button>}
      </div>
      <div className="lbl">Object type</div>
      <CatSelect value={cats.size === 1 ? [...cats][0] : null} placeholder={cats.size > 1 ? "Mixed: set one for all…" : "Choose…"}
        onChange={(i) => applyBatch("cat", i)} label="Object type for the batch" />
      <small>{custom ? "Your segmenter doesn't use it; the pretrained part models do." : "Pretrained part models only know these 16 types."}</small>
      <div className="lbl">Orientation</div>
      <div className="seg-ctl">
        {(["y", "z"] as const).map((a) => <button key={a} className={ups.size === 1 && ups.has(a) ? "on" : ""} onClick={() => applyBatch("up", a)}>{a.toUpperCase()} is up</button>)}
      </div>
    </div>
  );
}
