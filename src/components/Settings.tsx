import { useCallback, useEffect, useRef, useState } from "react";
import {
  askPersist, canCache, CATS, clearResults, deleteAllFiles, deleteLabels, deleteModels, deleteSegmenter, fmtBytes, isWorking,
  justWiped, measure, unloadAll, unloadModel, wipeAll, type Cat, type SavedModel, type Usage,
} from "../core/appdata";
import { dsName } from "../core/catalog";
import { autoBudget, extraWorkers, stopExtraWorkers } from "../core/engine";
import { galleryWorking, setGalleryView, setGroup } from "../core/gallery";
import { showTab } from "../core/nav";
import { resetPrefs, setPrefs, usePrefs, type Count } from "../core/settings";
import { status, useStore } from "../core/store";
import { errText, plural } from "../core/util";
import { PageHead } from "./Pages";
import { SiteFooter } from "./common";

const CAT_INFO: Record<Cat, [string, string]> = {
  models: ["Models", "downloaded weights and configs"],
  files: ["Your files", "3D files you imported"],
  results: ["Segmentation results", "gallery results kept for the export"],
  segmenter: ["Your segmenter", "the head you trained"],
  labels: ["Paint", "labels painted in Train"],
  other: ["Other", "file list, preferences, scratch files"],
};

/** A destructive button that asks once, inline: the question, then "yes" or Cancel (Escape cancels too). */
function Confirm({ label, question, yes, onYes, disabled, title }: {
  label: string; question: string; yes: string; onYes: () => void; disabled?: boolean; title?: string;
}) {
  const [open, setOpen] = useState(false);
  const yesRef = useRef<HTMLButtonElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const back = useRef(false);
  useEffect(() => {
    if (open) yesRef.current?.focus();
    else if (back.current) {
      back.current = false;
      trigger.current?.focus();
    }
  }, [open]);
  if (!open || disabled) {
    return <button ref={trigger} className="act danger" disabled={disabled} title={title} onClick={() => setOpen(true)}>{label}</button>;
  }
  const cancel = () => {
    back.current = true;
    setOpen(false);
  };
  return (
    <span className="set-confirm" role="group" aria-label={question} onKeyDown={(e) => e.key === "Escape" && cancel()}>
      <span>{question}</span>
      <button ref={yesRef} className="act danger solid" onClick={() => { setOpen(false); onYes(); }}>{yes}</button>
      <button className="act" onClick={cancel}>Cancel</button>
    </span>
  );
}

function CountPick({ id, value, auto, onPick }: { id: string; value: Count; auto: number; onPick: (c: Count) => void }) {
  const opts: [Count, string][] = [["auto", `Auto (${auto})`], [0, "0"], [1, "1"], [2, "2"], [3, "3"]];
  return (
    <div className="seg-ctl set-pick" role="group" aria-labelledby={id}>
      {opts.map(([v, l]) => <button key={String(v)} className={value === v ? "on" : ""} aria-pressed={value === v} onClick={() => onPick(v)}>{l}</button>)}
    </div>
  );
}

export function Settings() {
  const active = useStore((s) => s.tab === "settings");
  const catalog = useStore((s) => s.catalog);
  const stored = useStore((s) => s.stored);
  const loaded = useStore((s) => s.loaded);
  const files = useStore((s) => s.files);
  const head = useStore((s) => s.proj.head);
  const resN = useStore((s) => s.gal.res);
  const group = useStore((s) => s.gal.group);
  const working = useStore((s) => isWorking(s));
  const prefs = usePrefs((p) => p);
  const [usage, setUsage] = useState<Usage | null>(null);
  const [measuring, setMeasuring] = useState(false);
  const [doing, setDoing] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [typed, setTyped] = useState("");
  const [, setTick] = useState(0);

  const refresh = useCallback(() => {
    setMeasuring(true);
    measure().then(setUsage, (e) => setNote("Error: could not read the storage (" + errText(e) + ")")).finally(() => setMeasuring(false));
    setTick((t) => t + 1);
  }, []);
  useEffect(() => {
    if (justWiped()) setNote("All app data was deleted. The page started fresh.");
  }, []);
  useEffect(() => { // on open, and whenever what is stored changes while it is open
    if (active && canCache()) refresh();
  }, [active, stored, files, head, resN, refresh]);

  const run = (key: string, fn: () => Promise<unknown> | void, done: string) => {
    setDoing(key);
    setNote("");
    void (async () => {
      try {
        await fn();
        setNote(done);
        status(done);
      } catch (e) {
        setNote("Error: " + errText(e));
        status("Error: " + errText(e));
      } finally {
        setDoing(null);
        refresh();
      }
    })();
  };
  const busy = working || doing !== null;
  const why = busy ? "Wait until the running task finishes" : undefined;
  const b = usage?.bytes, c = usage?.counts;
  const total = b ? CATS.reduce((a, k) => a + b[k], 0) : 0;
  const name = (id: string) => {
    const m = catalog.find((x) => x.id === id);
    return m ? [m.name, dsName(m.dataset)] : [id, ""];
  };
  const workers = extraWorkers();
  const nLabels = c?.labels ?? 0;
  const loadedIds = Object.keys(loaded);

  return (
    <div className="page-inner settings">
      <PageHead kicker="Settings" title="Settings and storage" stats={usage ? [
        [fmtBytes(total), " kept by this app"],
        ...(usage.estimate ? [[fmtBytes(usage.estimate.quota), " the browser allows", "info"] as [string, string, string]] : []),
        [usage.persisted ? "Persistent" : "Best effort", " storage", usage.persisted ? "ok" : ""],
      ] : undefined}>
        Everything this playground keeps stays in this browser: models, your files, results and preferences. See what takes space, delete what you don't need, or start over.
      </PageHead>
      <p className="set-note" role="status" aria-live="polite">{note}</p>

      <section className="set-card" aria-labelledby="set-storage">
        <div className="set-h">
          <h2 id="set-storage">Storage</h2>
          <button className="act" onClick={refresh} disabled={measuring || !canCache()}>{measuring ? "Measuring…" : "Refresh"}</button>
        </div>
        {!canCache() ? <p className="mute">This browser offers no Cache Storage here (it needs https or localhost), so nothing is saved between visits.</p> : (
          <>
            {usage?.estimate && (
              <p className="set-total">
                <b>{fmtBytes(usage.estimate.usage)}</b> used by this site of <b>{fmtBytes(usage.estimate.quota)}</b> the browser allows
                ({Math.max(0.1, (usage.estimate.usage * 100) / usage.estimate.quota).toFixed(1)}%). The browser's count includes its own bookkeeping, so it is usually a bit more than the parts below.
              </p>
            )}
            <div className="set-stack" aria-hidden="true">
              {b && total > 0 && CATS.map((k) => b[k] > 0 && <i key={k} className={"c-" + k} style={{ flexGrow: b[k] }} />)}
            </div>
            <ul className="set-break">
              {CATS.map((k) => (
                <li key={k}>
                  <i className={"sw c-" + k} aria-hidden="true" />
                  <span><b>{CAT_INFO[k][0]}</b> <small>{CAT_INFO[k][1]}</small></span>
                  <span className="num">{b ? fmtBytes(b[k]) : "…"}</span>
                </li>
              ))}
            </ul>
            <div className="set-row">
              <div>
                <b>Keep my data (persistent storage)</b>
                <p>{usage?.persisted ? "On: the browser won't clear this site's data on its own when disk space runs low. Only you can (here, or in the browser's site settings)."
                  : "Off: when disk space runs low, the browser may clear this site's data, models and files included. You can ask it to keep them; it decides (often from how much you use the site, or whether it is bookmarked or installed)."}</p>
              </div>
              {usage?.persisted ? <span className="tag ok">On</span>
                : <button className="act" disabled={usage?.persisted === null}
                  onClick={() => run("persist", async () => {
                    if (!(await askPersist())) throw new Error("The browser declined for now. It may agree later, e.g. once the site is bookmarked or installed.");
                  }, "The browser will keep this site's data.")}>Ask to keep my data</button>}
            </div>
            <p className="set-fine">
              Not counted, and not removable from here: Pyodide (Python for the browser) and its packages, which come from jsDelivr and PyPI, and the page's own code
              sit in the browser's ordinary download cache. A page can't clear that cache; clear this site's cached files in your browser's settings if you want them gone.
            </p>
          </>
        )}
      </section>

      <section className="set-card" aria-labelledby="set-data">
        <div className="set-h"><h2 id="set-data">Manage data</h2></div>
        <h3 className="set-sub">Downloaded models {usage && <small>{plural(usage.models.length, "model")} · {fmtBytes(b!.models)}</small>}</h3>
        {usage && !usage.models.length && <p className="mute">No models saved. A model downloads the first time you run it, then stays here.</p>}
        {usage && usage.models.length > 0 && (
          <ul className="set-list">
            {usage.models.map((m: SavedModel) => {
              const [n, ds] = name(m.id);
              return (
                <li key={m.id}>
                  <span className="set-li"><b>{n}</b><small>{[ds, fmtBytes(m.bytes)].filter(Boolean).join(" · ")}</small></span>
                  {m.id in loaded && <span className="tag ok">in memory</span>}
                  <Confirm label="Delete" question={`Delete ${n}?`} yes="Delete" disabled={busy} title={why}
                    onYes={() => run("m:" + m.id, () => deleteModels([m]), `Deleted ${n} (${fmtBytes(m.bytes)}). It downloads again if you run it.`)} />
                </li>
              );
            })}
          </ul>
        )}
        {usage && usage.models.length > 1 && (
          <div className="set-acts">
            <Confirm label="Delete all models" question={`Delete all ${usage.models.length} models (${fmtBytes(b!.models)})?`} yes="Delete all" disabled={busy} title={why}
              onYes={() => run("models", () => deleteModels(usage.models), "Deleted every saved model.")} />
          </div>
        )}

        <div className="set-row">
          <div>
            <b>Your files</b>
            <p>{plural(files.length, "file")} · {b ? fmtBytes(b.files) : "…"}. Deleting them also deletes their paint and gallery results.
              To remove single files or folders, use the file list in a task's sidebar or the <button className="link" onClick={() => { showTab("seg"); setGalleryView("gallery"); }}>Segment gallery</button>.</p>
          </div>
          <Confirm label="Delete all files" question={`Delete all ${plural(files.length, "file")}?`} yes="Delete all" disabled={busy || !(files.length || c?.files)} title={why}
            onYes={() => run("files", deleteAllFiles, "Deleted all your files.")} />
        </div>
        <div className="set-row">
          <div>
            <b>Gallery segmentation results</b>
            <p>{c ? `${plural(c.results, "saved result")} · ${fmtBytes(b!.results)}` : "…"}, plus the results shown in the gallery this visit. Your files stay; Segment all makes them again.</p>
          </div>
          <Confirm label="Clear results" question="Clear every segmentation result?" yes="Clear" disabled={busy || !(c?.results || Object.keys(resN).length)} title={why}
            onYes={() => run("results", clearResults, "Cleared the gallery segmentation results.")} />
        </div>
        <div className="set-row">
          <div>
            <b>Your segmenter</b>
            <p>{head ? `Trained on ${plural(head.objects, "object")}, ${head.names.length} parts · ${b ? fmtBytes(b.segmenter) : "…"}. Your parts and paint stay, so you can train it again.` : "None trained yet."}</p>
          </div>
          <Confirm label="Delete segmenter" question="Delete your trained segmenter?" yes="Delete" disabled={busy || !(head || c?.segmenter)} title={why}
            onYes={() => run("head", deleteSegmenter, "Deleted your segmenter.")} />
        </div>
        <div className="set-row">
          <div>
            <b>Painted labels</b>
            <p>{c ? `Paint on ${plural(nLabels, "file")} · ${fmtBytes(b!.labels)}` : "…"}. The files themselves stay.</p>
          </div>
          <Confirm label="Delete paint" question={`Delete the paint on ${plural(nLabels, "file")}?`} yes="Delete" disabled={busy || !nLabels} title={why}
            onYes={() => run("labels", deleteLabels, "Deleted all painted labels.")} />
        </div>
      </section>

      <section className="set-card" aria-labelledby="set-mem">
        <div className="set-h"><h2 id="set-mem">Memory</h2></div>
        <p className="set-fine">Unloading frees memory without deleting anything: a saved model loads again (no download) the next time it is used. Reload the page to free all of it.</p>
        <h3 className="set-sub">Models in memory <small>{loadedIds.length}</small></h3>
        {!loadedIds.length ? <p className="mute">None. Models load when you run them.</p> : (
          <ul className="set-list">
            {loadedIds.map((id) => {
              const [n, ds] = name(id);
              return (
                <li key={id}>
                  <span className="set-li"><b>{n}</b><small>{[ds, `${(loaded[id] / 1e6).toFixed(1)} M parameters`].filter(Boolean).join(" · ")}</small></span>
                  <button className="act" disabled={busy} title={why} onClick={() => run("u:" + id, () => unloadModel(id), `Unloaded ${n} from memory.`)}>Unload</button>
                </li>
              );
            })}
          </ul>
        )}
        {loadedIds.length > 1 && <div className="set-acts"><button className="act" disabled={busy} title={why} onClick={() => run("unload", unloadAll, "Unloaded every model.")}>Unload all</button></div>}
        <div className="set-row">
          <div>
            <b>Background workers</b>
            <p>Running now: {plural(workers.thumbs, "thumbnail worker")} and {plural(workers.helpers, "Segment all helper")}. Each is a whole Python (about 100 MB, more with a model in it).
              Stopped workers start again when needed, with the counts set below.</p>
          </div>
          <button className="act" disabled={busy || galleryWorking() || !(workers.thumbs + workers.helpers)} title={why}
            onClick={() => run("workers", () => stopExtraWorkers(), "Stopped the background workers.")}>Stop them</button>
        </div>
      </section>

      <section className="set-card" aria-labelledby="set-prefs">
        <div className="set-h">
          <h2 id="set-prefs">Preferences</h2>
          <button className="act" onClick={() => { resetPrefs(); setGroup(false); setNote("Preferences reset to their defaults."); }}>Reset to defaults</button>
        </div>
        <div className="set-row">
          <div>
            <b id="p-thumbs">Thumbnail workers</b>
            <p>Draw the gallery previews and check imported files side by side. Auto picks {autoBudget.thumbs()} for this device ({navigator.hardwareConcurrency || "?"} cores). 0 uses the main engine (slower).</p>
          </div>
          <CountPick id="p-thumbs" value={prefs.thumbs} auto={autoBudget.thumbs()} onPick={(v) => setPrefs({ thumbs: v })} />
        </div>
        <div className="set-row">
          <div>
            <b id="p-helpers">Segment all helpers</b>
            <p>Extra engines that segment gallery objects in parallel, each with its own copy of the model: about 100 MB of memory more per helper. Auto picks {autoBudget.helpers()} here.</p>
          </div>
          <CountPick id="p-helpers" value={prefs.helpers} auto={autoBudget.helpers()} onPick={(v) => setPrefs({ helpers: v })} />
        </div>
        <p className="set-fine">Worker counts apply to workers started from now on. Already running ones keep going: stop them under Memory, or reload, to apply a new count now.</p>
        <div className="set-row">
          <div>
            <b id="p-up">Up axis of new files</b>
            <p>Most tools export Y up; CAD files and many scans are Z up. You can still change it per file.</p>
          </div>
          <div className="seg-ctl set-pick" role="group" aria-labelledby="p-up">
            {(["y", "z"] as const).map((u) => <button key={u} className={prefs.up === u ? "on" : ""} aria-pressed={prefs.up === u} onClick={() => setPrefs({ up: u })}>{u.toUpperCase()} up</button>)}
          </div>
        </div>
        <div className="set-row">
          <div>
            <b>Gallery</b>
            <p>Show the Segment gallery in groups, one per folder (the same switch as in the gallery).</p>
          </div>
          <label className="switch"><input type="checkbox" checked={group} onChange={(e) => setGroup(e.target.checked)} /><i />Group by folder</label>
        </div>
      </section>

      <section className="set-card set-danger" aria-labelledby="set-wipe">
        <div className="set-h"><h2 id="set-wipe">Delete all app data</h2></div>
        <p>Deletes every model, file, result, your segmenter, all paint and every preference this app keeps in this browser, then reloads the page empty. This can't be undone.</p>
        <div className="set-wipe">
          <label htmlFor="wipe-in">Type <b>DELETE</b> to confirm</label>
          <input id="wipe-in" type="text" value={typed} onChange={(e) => setTyped(e.target.value)} autoComplete="off" spellCheck={false} />
          <button className="act danger solid" disabled={typed.trim() !== "DELETE" || busy} title={why}
            onClick={() => run("wipe", wipeAll, "Deleted all app data. Reloading…")}>Delete everything</button>
        </div>
      </section>
      <SiteFooter />
    </div>
  );
}
