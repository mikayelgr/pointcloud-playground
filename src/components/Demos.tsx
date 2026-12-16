import { updateFiles, userFile } from "../core/files";
import { markStale, request } from "../core/runner";
import { PAL, setState, useStore, type Kind, type Panel } from "../core/store";
import { cap } from "../core/util";
import { Bar, Busy, CatPicker, Plot } from "./common";
import { ModelPicker, ObjectPicker, RunButton } from "./DemoSide";
import { GalleryPanel, GalleryStage } from "./Gallery";

function Empty({ verb }: { verb: string }) {
  return (
    <div className="rempty">
      <span className="rempty-ic" aria-hidden="true"><i /><i /><i /></span>
      <b>No result yet</b>
      <p>Pick a model and an object on the left, then press <b>{verb}</b>. The result appears here.</p>
      <small>The model downloads the first time you press it, then stays in your browser.</small>
    </div>
  );
}

/** The result on screen was made with other settings: it stays, with a note, until the user runs again. */
function Stale({ kind }: { kind: Kind }) {
  const v = useStore((s) => s.view[kind]);
  if (!v.stale || !v.panel) return null;
  return <div className="verdict info" role="status">Settings changed since this result. Press the button below to update it.</div>;
}

function Headline({ kind }: { kind: Kind }) {
  const v = useStore((s) => s.view[kind]);
  if (!v.big) return null;
  return (
    <div className="headline">
      <div className="big">{v.big}{v.note && <span style={{ opacity: 0.6, fontWeight: 500 }}> {v.note}</span>}</div>
      {v.small && <div className="small2">{v.small}</div>}
    </div>
  );
}

function Side({ kind, title, blurb, children }: { kind: Kind; title: string; blurb: string; children?: React.ReactNode }) {
  return (
    <aside className="side">
      <div className="side-head"><h2>{title}</h2><p>{blurb}</p></div>
      <div className="group"><div className="step"><b>1</b>Model</div><ModelPicker kind={kind} /></div>
      {children}
      <div className="group">
        <div className="step"><b>{children ? 3 : 2}</b>Object</div>
        <ObjectPicker kind={kind} />
      </div>
      <div className="side-foot"><RunButton kind={kind} /></div>
    </aside>
  );
}

// ---------------------------------------------------------------- Recognize
export function Recognize() {
  const v = useStore((s) => s.view.classify);
  return (
    <>
      <Side kind="classify" title="Recognize" blurb="Pick an object; the model says what it is." />
      <div className="stage"><Plot fig={v.fig} tab="classify" /><Headline kind="classify" /><Busy /></div>
      <aside className="result"><Stale kind="classify" />{v.panel?.type === "classify" ? <ClassifyPanel panel={v.panel} /> : <Empty verb="Recognize" />}</aside>
    </>
  );
}

function ClassifyPanel({ panel }: { panel: Extract<Panel, { type: "classify" }> }) {
  const r = panel.r;
  const best = r.top[0][0] as string;
  let verdict: React.ReactNode = null;
  if (r.expect) {
    const e = String(r.expect).replace(/_/g, " ");
    verdict = best === r.expect ? <div className="verdict good">Correct: this is a {e}.</div> : <div className="verdict bad">Wrong: this is a {e}. Try Vary, or another model.</div>;
  } else if (!r.user && !r.real && r.n_classes === 15) {
    verdict = <div className="verdict info">This model only knows 15 indoor objects (ScanObjectNN) and none of them is a {r.label}, so it can only make its best guess.</div>;
  }
  return (
    <>
      {verdict}
      <h4>Top 5 guesses</h4>
      {(r.top as [string, number][]).map(([name, p], j) => <Bar key={name} top={j === 0} label={name.replace(/_/g, " ")} value={`${(p * 100).toFixed(1)}%`} pct={p * 100} />)}
      {(r.critical !== null || r.centers !== null) && (
        <div className="explain">
          {r.critical !== null && <p><b>Bright points</b> are the {r.critical} “critical points” that win the network's max-pool. They alone decide the answer; the dark ones could be deleted without changing it.</p>}
          {r.centers !== null && <p><b>Orange dots</b> are the {r.centers} {r.patches ? "patch centers: the transformer sees one token per patch." : "points its deepest layer is centered on."}</p>}
          <p>Drag to rotate, scroll to zoom.</p>
        </div>
      )}
    </>
  );
}

// ---------------------------------------------------------------- Complete
export function Complete() {
  const v = useStore((s) => s.view.mae);
  const kind = useStore((s) => s.maskKind);
  const ratio = useStore((s) => s.maskRatio);
  return (
    <>
      <Side kind="mae" title="Complete" blurb="Hide patches; the model rebuilds them.">
        <div className="group">
          <div className="step"><b>2</b>What to hide</div>
          <div className="seg-ctl">
            {([["random", "Random"], ["block", "One chunk"], ["top", "Top half"]] as const).map(([k, l]) => (
              <button key={k} className={kind === k ? "on" : ""} onClick={() => { setState({ maskKind: k }); markStale("mae"); }}>{l}</button>
            ))}
          </div>
          <label className="slider"><span>Hide <b>{Math.round(ratio * 100)}%</b> of the patches</span>
            <input type="range" min="0.1" max="0.9" step="0.05" value={ratio}
              onChange={(e) => { setState({ maskRatio: Number(e.target.value) }); markStale("mae"); }} />
          </label>
        </div>
      </Side>
      <div className="stage">
        <Plot fig={v.fig} tab="mae" /><Headline kind="mae" />
        <div className="legend"><span><i style={{ background: "#4e9cf5" }} />seen by the model</span><span><i style={{ background: "#f28b3c" }} />reconstruction</span><span><i style={{ background: "#5d6673" }} />hidden truth</span></div>
        <Busy />
      </div>
      <aside className="result"><Stale kind="mae" />{v.panel?.type === "mae" ? <MaePanel r={v.panel.r} /> : <Empty verb="Rebuild" />}</aside>
    </>
  );
}

function MaePanel({ r }: { r: Record<string, number> }) {
  return (
    <>
      <h4>How good is the guess?</h4>
      <div className="kv"><span>Hidden patches</span><b>{r.hidden} of {r.total}</b><span>Model error</span><b>{r.err.toFixed(2)}</b><span>Lazy guess error</span><b>{r.base.toFixed(2)}</b></div>
      <div className="bar" style={{ marginTop: 10 }} title="model error relative to a lazy guess"><i style={{ width: `${Math.min(100, (r.err / r.base) * 100).toFixed(1)}%`, background: "var(--orange)" }} /></div>
      <div className="explain">
        <p>Error is the Chamfer distance ×1000 between the hidden patches and the model's guess. Lower is better.</p>
        <p>The “lazy guess” puts every hidden point at its patch center: it knows where the patch is, but not its shape.</p>
        <p>Try <b>Top half</b> with 70%: the model has to invent a whole chair back from the legs and seat.</p>
      </div>
    </>
  );
}

// ---------------------------------------------------------------- Segment
export function Segment() {
  const v = useStore((s) => s.view.seg);
  const gallery = useStore((s) => s.gal.view === "gallery");
  return (
    <>
      <Side kind="seg" title="Segment" blurb="Every point gets a part label." />
      <GalleryStage><Plot fig={v.fig} tab="seg" id="s-plot" /><Headline kind="seg" /></GalleryStage>
      <aside className="result">{gallery ? <GalleryPanel /> : <><Stale kind="seg" /><SegPanel panel={v.panel} /></>}</aside>
    </>
  );
}

/** asked: the user pressed Segment and we were waiting for the category, so go on; otherwise just note the change. */
function pickCat(fid: string, i: number, asked: boolean) {
  updateFiles([fid], { cat: i, catSet: true });
  if (asked) request("seg");
  else markStale("seg");
}

function SegPanel({ panel }: { panel: Panel | null }) {
  useStore((s) => s.files);
  if (!panel) return <Empty verb="Segment" />;
  if (panel.type === "ask") {
    return (
      <>
        <h4>What is this object?</h4>
        <p className="ask">Part models are trained on 16 kinds of object and must be told which one they are looking at, because the parts differ (wings and tail for an airplane, seat and legs for a chair). Pick the closest:</p>
        <CatPicker cur={null} onPick={(i) => pickCat(panel.fileId, i, true)} />
      </>
    );
  }
  if (panel.type === "custom") {
    const { r, head: h } = panel;
    return (
      <>
        <h4>Your parts</h4>
        {(r.parts as [string, number][]).map(([name, k], i) => {
          const share = (k / Math.max(r.n, 1)) * 100, col = h.colors[i % h.colors.length];
          return <Bar key={name + i} label={name} value={`${share.toFixed(0)}%`} pct={share} color={col} swatch={col} />;
        })}
        <div className="explain">
          <p>Segmented by the model you trained in the Train tab on {h.objects} painted object{h.objects === 1 ? "" : "s"}. In the check after training it got {h.val !== null ? (h.val * 100).toFixed(1) + "%" : "–"} of points right ({h.split}).</p>
          <p>It only knows objects that look and are oriented like the ones you painted: a model trained on upright objects will mislabel one lying on its side (use the Y/Z-up switch).</p>
          <p>Wrong somewhere? Add this object in the Train tab, fix the paint and train again.</p>
        </div>
      </>
    );
  }
  if (panel.type !== "seg") return <p className="mute">Results appear here.</p>;
  const { r } = panel;
  const f = panel.fileId ? userFile(panel.fileId) : null;
  const cat = String(r.category);
  return (
    <>
      <h4>{r.user ? `Parts, read as a ${cat.toLowerCase()}` : `Parts of a ${cat.toLowerCase()}`}</h4>
      {(r.parts as [string, number][]).map(([name, k], i) => {
        const share = (k / Math.max(r.n, 1)) * 100;
        return <Bar key={name + i} label={name} value={`${share.toFixed(0)}%`} pct={share} color={PAL[i % 8]} swatch={PAL[i % 8]} />;
      })}
      {f && (
        <>
          <h4>Segmented as</h4>
          <p className="ask">{cap(cat)} ({f.catSet ? "your choice" : "guessed from its file or folder name"}). Something else? Pick it:</p>
          <CatPicker cur={f.cat} onPick={(i) => pickCat(f.id, i, false)} />
        </>
      )}
      <div className="explain"><p>The bars show the share of points given each label. The model is told the category ({cat}) and then labels all {r.n} points.</p></div>
    </>
  );
}
