import { useEffect, useRef } from "react";
import { removeFiles, userFile } from "../core/files";
import { go } from "../core/nav";
import { guard, useStore } from "../core/store";
import {
  addPart, clearObj, counts, exportHead, fillRest, MAX_PARTS, openObj, painted, prepaint, registerTrainPlot, relock, removePart, renamePart,
  runTraining, selectPart, setMode, td, undo,
} from "../core/train";
import { AddFiles, Bar, Busy } from "./common";

export function Train() {
  return (
    <>
      <aside className="side">
        <div className="side-head"><h2>Train a segmenter</h2><p>Paint the parts you care about on your own objects; Point-MAE learns them.</p></div>
        <div className="group"><Parts /></div>
        <div className="group"><div className="step"><b>2</b>Objects to paint</div><Objects /><AddFiles /></div>
        <div className="side-foot"><TrainButton /></div>
      </aside>
      <TrainStage />
      <aside className="result"><TrainPanel /></aside>
    </>
  );
}

function TrainButton() {
  const training = useStore((s) => s.train.training);
  const busy = useStore((s) => s.busy.on);
  const head = useStore((s) => s.proj.head);
  if (training) return <button className="act primary running" disabled><i className="spin" />Training…</button>;
  return <button className="act primary" disabled={busy} onClick={() => void guard(runTraining())}>{head ? "Train again" : "Train segmenter"}</button>;
}

function Parts() {
  const parts = useStore((s) => s.proj.parts);
  const cur = useStore((s) => s.train.part);
  return (
    <>
      <div className="step"><b>1</b>Parts{parts.length < MAX_PARTS && <button className="link" onClick={addPart}>＋ Add part</button>}</div>
      <div>
        {parts.map((p, i) => (
          <div key={i} className={"prow" + (cur === i ? " on" : "")} onClick={() => selectPart(i)}>
            <i className="sw" style={{ background: p.color }} />
            <input defaultValue={p.name} key={p.name} aria-label="Part name" onBlur={(e) => renamePart(i, e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()} />
            <button className="x" title="Remove this part (its paint is cleared)" onClick={(e) => { e.stopPropagation(); removePart(i); }}>×</button>
          </div>
        ))}
        <div className={"prow erase" + (cur === -1 ? " on" : "")} onClick={() => selectPart(-1)}><i className="sw" /><span>Eraser</span></div>
      </div>
    </>
  );
}

function Objects() {
  const files = useStore((s) => s.files);
  const obj = useStore((s) => s.train.obj);
  useStore((s) => s.train.rev);
  if (!files.length) return <p className="mute small">No files yet. Drop your .obj files, or a folder of them, anywhere on this page.</p>;
  return (
    <div id="t-objs">
      {files.map((f) => {
        const k = painted(f.id), pct = Math.round((k * 100) / 2048);
        return (
          <div key={f.id} className={"orow" + (obj === f.id ? " on" : "")} title={f.folder ? f.folder + "/" + f.name : f.name}
            onClick={() => obj !== f.id && void guard(openObj(f.id))}>
            <span className="nm">{f.label}</span>
            <span className={"pc" + (pct >= 90 ? " done" : "")}>{k ? (pct ? `${pct}%` : "<1%") : "–"}</span>
            <button className="x" title="Remove this file and its paint from the project" onClick={(e) => {
              e.stopPropagation();
              if (!painted(f.id) || confirm(`Remove ${f.label} and the paint on it?`)) void guard(removeFiles([f.id]));
            }}>×</button>
          </div>
        );
      })}
    </div>
  );
}

function TrainStage() {
  const ref = useRef<HTMLDivElement>(null);
  const mode = useStore((s) => s.train.mode);
  useEffect(() => {
    registerTrainPlot(ref.current);
    return () => registerTrainPlot(null);
  }, []);
  useEffect(() => { // the stage changed size while locked: re-freeze at the new size
    let t = 0;
    const onResize = () => {
      clearTimeout(t);
      t = window.setTimeout(() => void guard(relock()), 250);
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);
  return (
    <div className={"stage has-bar mode-" + mode}>
      <div className="tbar">
        <div className="seg-ctl">
          {([["view", "View", "Rotate and zoom to inspect the object"], ["brush", "Brush", "Click or drag to paint; the view is locked"],
            ["lasso", "Lasso", "Draw around points to paint them; the view is locked"]] as const).map(([m, l, t]) => (
            <button key={m} className={mode === m ? "on" : ""} title={t} onClick={() => void guard(setMode(m))}>{l}</button>
          ))}
        </div>
        <label className="size" style={{ visibility: mode === "brush" ? "visible" : "hidden" }}>Size
          <input type="range" min="0.02" max="0.35" step="0.01" defaultValue={td.radius} onChange={(e) => (td.radius = Number(e.target.value))} />
        </label>
        <span className="grow" />
        <button className="tool" title="Undo the last paint" onClick={undo}>Undo</button>
        <button className="tool" title="Paint every unpainted point with the selected part" onClick={fillRest}>Fill rest</button>
        <button className="tool" title="Remove all paint from this object" onClick={clearObj}>Clear</button>
      </div>
      <div className="plot" id="t-plot" ref={ref} />
      <Busy />
    </div>
  );
}

function TrainPanel() {
  const obj = useStore((s) => s.train.obj);
  const parts = useStore((s) => s.proj.parts);
  const head = useStore((s) => s.proj.head);
  const tr = useStore((s) => s.train.training);
  useStore((s) => s.train.rev);
  const f = obj ? userFile(obj) : null;
  const lab = td.lab;
  const c = lab ? counts(lab) : null;
  return (
    <>
      {f && lab && c && (
        <>
          <h4>{f.label}</h4>
          {parts.map((p, i) => {
            const share = (c[i] * 100) / lab.length;
            return <Bar key={i} label={p.name} value={`${share.toFixed(0)}%`} pct={share} color={p.color} swatch={p.color} />;
          })}
          <p className="mute small">{((c[c.length - 1] * 100) / lab.length).toFixed(0)}% not painted yet. Unpainted points are simply not used for training.</p>
        </>
      )}
      <h4>Segmenter</h4>
      {tr ? (
        <div className="trainbox"><b>{tr.phase}</b>{tr.detail && <><br />{tr.detail}</>}</div>
      ) : head ? (
        <>
          <div className="trainbox ok"><b>Trained</b> on {head.objects} object{head.objects === 1 ? "" : "s"}: <b>{head.val !== null ? (head.val * 100).toFixed(1) + "%" : "–"}</b> of held-out points correct<br /><small>{head.split}</small></div>
          {parts.map((p) => p.name).join("\n") !== head.names.join("\n") && <p className="ask">Parts changed since training: train again to use them.</p>}
          <div className="btnrow">
            <button className="act" disabled={!lab} onClick={() => void guard(prepaint())}>Pre-paint this object</button>
            <button className="act" onClick={() => go("seg", "custom")}>Open in Segment</button>
          </div>
          <button className="act dl" title="One .pkl file: the trained head, its part names and colors, and how its features are computed" onClick={() => void guard(exportHead())}>Download segmenter</button>
        </>
      ) : (
        <p className="ask">Paint at least two parts on one or more objects, then press <b>Train segmenter</b>. Training happens in this browser tab and takes about a minute.</p>
      )}
      <div className="explain">
        <p><b>View</b>: drag to rotate, scroll to zoom. Turn the object to the side you want to paint.</p>
        <p><b>Brush</b>: the view locks; click or drag to paint the points facing you within the brush size.</p>
        <p><b>Lasso</b>: the view locks; draw around points to paint them. Points on the far side are dimmed and never painted.</p>
        <p>Fastest workflow: paint two or three objects fully, train, then press <b>Pre-paint this object</b> on the next one and only fix the mistakes. Retrain as you go.</p>
        <p>How it works: the pretrained Point-MAE encoder stays frozen and describes every point; a small network learns your parts from those descriptions.</p>
      </div>
    </>
  );
}
