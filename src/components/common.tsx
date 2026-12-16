import { useEffect, useRef } from "react";
import { extList } from "../data/site";
import { SHAPENETPART } from "../data/consts";
import { addFiles, fileItems } from "../core/files";
import { CONFIG, LAYOUT, loadPlotly } from "../core/plot";
import { guard, useStore, type Tab, type Traces } from "../core/store";

const ACCEPT = ".obj,.ply,.stl,.off,.glb,.gltf,.npy,.npz,.xyz,.pcd,.txt,.csv,.pts";

function pick(el: HTMLInputElement) {
  if (el.files?.length) {
    void guard(addFiles(fileItems(el.files)));
    el.value = ""; // lets the same file or folder be picked again (the list was copied above)
  }
}

/** "Add 3D files" and "Add a folder" (sub-folders included). While an import runs, one steady line says how far it is. */
export function AddFiles() {
  const dir = useRef<HTMLInputElement>(null);
  const imp = useStore((s) => s.importing);
  useEffect(() => {
    dir.current?.setAttribute("webkitdirectory", "");
  }, []);
  return (
    <div className={"adds" + (imp ? " importing" : "")} aria-busy={!!imp}>
      {imp && (
        <div className="impnote" role="status"><i className="spin" />
          {imp.total ? `Importing ${imp.done} of ${imp.total}…` : "Looking through your files…"}
          <span className="impbar"><i style={{ width: `${imp.total ? (imp.done * 100) / imp.total : 0}%` }} /></span>
        </div>
      )}
      <label className="drop">＋ Add 3D files<small>{extList(5)}</small>
        <input type="file" multiple accept={ACCEPT} onChange={(e) => pick(e.currentTarget)} />
      </label>
      <label className="drop">＋ Add a folder<small>sub-folders included</small>
        <input ref={dir} type="file" multiple onChange={(e) => pick(e.currentTarget)} />
      </label>
    </div>
  );
}

/** The 16 ShapeNetPart categories as buttons (the part models only know these). */
export function CatPicker({ cur, onPick }: { cur: number | null; onPick: (i: number) => void }) {
  return (
    <div className="cats">
      {SHAPENETPART.map((n, i) => (
        <button key={n} className={"cat" + (i === cur ? " on" : "")} onClick={() => onPick(i)}>{n}</button>
      ))}
    </div>
  );
}

export function CatSelect({ value, onChange, placeholder, label }: { value: number | null; onChange: (i: number) => void; placeholder: string; label?: string }) {
  return (
    <select aria-label={label ?? "Object type"} value={value === null ? "" : String(value)} onChange={(e) => e.target.value !== "" && onChange(Number(e.target.value))}>
      {value === null && <option value="" disabled>{placeholder}</option>}
      {SHAPENETPART.map((n, i) => <option key={n} value={i}>{n}</option>)}
    </select>
  );
}

/** One labeled share bar (top guesses, parts). */
export function Bar({ label, value, pct, color, top, swatch }: { label: string; value: string; pct: number; color?: string; top?: boolean; swatch?: string }) {
  return (
    <div className={"pred" + (top ? " top" : "")}>
      <div className="lab">
        <span>{swatch && <i className="swatch" style={{ background: swatch }} />}{label}</span>
        <span>{value}</span>
      </div>
      <div className="bar"><i style={{ width: `${Math.max(pct, 0.5).toFixed(1)}%`, background: color }} /></div>
    </div>
  );
}

/** A 3D view of Plotly traces; the camera is kept between runs. Its tab stays laid out while hidden, so it never re-lays out on show. */
export function Plot({ fig, id }: { fig: Traces | null; tab: Tab; id?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!fig || !ref.current) return;
    const div = ref.current;
    void loadPlotly().then((P) => P.react(div, fig, structuredClone(LAYOUT) as never, CONFIG as never));
  }, [fig]);
  return <div className="plot" id={id} ref={ref} />;
}

export function Busy() {
  const label = useStore((s) => s.status);
  return <div className="busy"><i className="spin" /><span className="busy-msg">{label}</span></div>;
}

export const REPO_URL = "https://github.com/mikayelgr/pointcloud-playground";

/** The GitHub mark (Octocat silhouette), drawn inline so the page loads no external image or font. */
export function GitHubMark() {
  return (
    <svg className="gh-mark" viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path fill="currentColor" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" /></svg>
  );
}

/** Page footer: who made it, and where the source lives. `compact` is for the fill-height pages (Models, Weights). */
export function SiteFooter({ compact }: { compact?: boolean }) {
  return (
    <footer className={"site-foot" + (compact ? " compact" : "")}>
      <p>Vibecoded in <span role="img" aria-label="Armenia">🇦🇲</span> by <a href="https://github.com/mikayelgr" target="_blank" rel="noopener">mikayelgr</a></p>
      <a className="site-foot-gh" href={REPO_URL} target="_blank" rel="noopener"><GitHubMark />Source code on GitHub</a>
    </footer>
  );
}
