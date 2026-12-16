import { useEffect, useMemo } from "react";
import { Complete, Recognize, Segment } from "./components/Demos";
import { Credits, Home, Models, Weights } from "./components/Pages";
import { Settings } from "./components/Settings";
import { GitHubMark, REPO_URL } from "./components/common";
import { Train } from "./components/Train";
import { loadCatalog, runCounts } from "./core/catalog";
import { startEngine } from "./core/engine";
import { loadFilesMeta, onDropTransfer } from "./core/files";
import { loadGroupPref } from "./core/gallery";
import { onRoute, ROUTES, showTab, tabFromHash } from "./core/nav";
import { getState, setState, status, useStore, type Tab } from "./core/store";
import { loadPlotly } from "./core/plot";
import { extList } from "./data/site";
import { loadSources } from "./core/sources";
import { loadProj } from "./core/train";

const NAV: [Tab, string][] = [
  ["hub", "Home"], ["classify", "Recognize"], ["mae", "Complete"], ["seg", "Segment"], ["train", "Train"],
  ["library", "Models"], ["inspect", "Weights"], ["credits", "Credits"],
];
const APPS = new Set<Tab>(["classify", "mae", "seg", "train"]);

let booted = false;
async function boot() {
  if (booted) return;
  booted = true;
  loadProj();
  loadGroupPref();
  startEngine();
  try { // the files first (a quick look in browser storage): each tab then opens on the object it showed last time
    await loadFilesMeta();
  } catch (e) { // storage disabled (private mode…): files still work for this visit
    console.warn(e);
  }
  loadSources();
  showTab(tabFromHash());
  try {
    await loadCatalog();
    status("Ready. Pick a task to begin; models download once and stay in your browser.");
    prefetchPlotly();
  } catch (e) {
    setState({ catalogFailed: true });
    status(`Error: Could not load the model list from Hugging Face (${e instanceof Error ? e.message : e}). Check your internet connection and reload.`);
  }
}

/** Fetch the 3D viewer's code while the page is idle, so the first 3D view opens without a wait. Only page code:
 * no model is downloaded until the user asks for one. */
function prefetchPlotly() {
  const go = () => void loadPlotly().catch(() => undefined);
  if ("requestIdleCallback" in window) requestIdleCallback(go, { timeout: 4000 });
  else setTimeout(go, 1500);
}

// ---- dropping files or folders anywhere on the page
let depth = 0;
const hasFiles = (ev: DragEvent) => !!ev.dataTransfer && Array.from(ev.dataTransfer.types).includes("Files");
function onDrag(ev: DragEvent) {
  if (!hasFiles(ev)) return;
  ev.preventDefault(); // without this the browser would open the file instead of handing it to the page
  if (ev.type === "dragenter") depth++;
  else if (ev.type === "dragleave") depth = Math.max(0, depth - 1);
  const on = depth > 0 || ev.type === "dragover";
  if (getState().dragging !== on) setState({ dragging: on });
}
function onDrop(ev: DragEvent) {
  depth = 0;
  setState({ dragging: false });
  if (!hasFiles(ev)) return;
  ev.preventDefault();
  onDropTransfer(ev.dataTransfer!);
}

function Pill() {
  const engine = useStore((s) => s.engine);
  const catalog = useStore((s) => s.catalog);
  const { checkpoints, nets, byKind } = useMemo(() => runCounts(catalog), [catalog]);
  // the text shortens on narrow screens (.pill-x hides, then .pill-t is visually hidden but still read out)
  if (engine === "failed") return <span className="pill bad" role="status" title="Engine failed"><i className="pd" /><span className="pill-t">Engine failed</span></span>;
  if (engine === "starting") return <span className="pill wait" role="status" title="Starting the Python engine…"><i className="pd" /><span className="pill-t">Starting<span className="pill-x"> the Python engine</span>…</span></span>;
  return (
    <span className="pill ok" role="status" title={checkpoints
      ? `${checkpoints} models run here: ${byKind.classify} in Recognize · ${byKind.seg} in Segment · ${byKind.mae} in Complete. ${nets} different networks, several trained on more than one dataset.` : "Ready"}>
      <i className="pd" /><span className="pill-t">Ready{checkpoints ? <span className="pill-x"> · {checkpoints} models run here</span> : null}</span>
    </span>
  );
}

export default function App() {
  const tab = useStore((s) => s.tab);
  const busy = useStore((s) => s.busy.on);
  const dragging = useStore((s) => s.dragging);
  const prog = useStore((s) => s.progress);
  const msg = useStore((s) => s.status);
  useEffect(() => {
    void boot();
    window.addEventListener("hashchange", onRoute);
    for (const t of ["dragenter", "dragover", "dragleave"]) window.addEventListener(t, onDrag as EventListener);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("hashchange", onRoute);
      for (const t of ["dragenter", "dragover", "dragleave"]) window.removeEventListener(t, onDrag as EventListener);
      window.removeEventListener("drop", onDrop);
    };
  }, []);
  useEffect(() => { // body state is "working", never "busy": .busy is the stage chip and would match <body> too
    document.body.classList.toggle("working", busy);
  }, [busy]);
  useEffect(() => {
    document.body.classList.toggle("dragging", dragging);
  }, [dragging]);
  useEffect(() => { // phones scroll the window, not the section: a new tab starts at its top (a no-op on desktop)
    if (window.scrollY) window.scrollTo(0, 0);
  }, [tab]);
  const section = (t: Tab, el: React.ReactNode) => (
    <section id={t} className={(APPS.has(t) ? "app" : "page") + (tab === t ? " on" : "")}>{el}</section>
  );
  return (
    <>
      <div id="progress" className={prog !== null ? "on" : ""}><i style={{ width: `${((prog ?? 0) * 100).toFixed(0)}%` }} /></div>
      <div id="dropzone"><div><b>Drop your 3D files or folders</b><small>{extList()} · sub-folders included · they never leave your computer</small></div></div>
      <div className="shell">
        <header className="top">
          <a className="brand" href="#/" title="Home">
            <svg className="logo" viewBox="0 0 32 32" aria-hidden="true"><g fill="currentColor"><circle cx="9" cy="10" r="2.2" /><circle cx="17" cy="6" r="1.6" /><circle cx="24" cy="11" r="2.4" /><circle cx="13" cy="17" r="1.8" /><circle cx="21" cy="19" r="2" /><circle cx="8" cy="23" r="1.5" /><circle cx="16" cy="26" r="2.3" /><circle cx="26" cy="25" r="1.4" /></g></svg>
            <b>Point Cloud Playground</b>
          </a>
          <nav aria-label="Sections">{NAV.map(([t, l]) => <a key={t} href={"#/" + ROUTES[t]} className={"t-" + t + (tab === t ? " on" : "")} aria-current={tab === t ? "page" : undefined}>{l}</a>)}</nav>
          <div className="top-r">
            <Pill />
            <a className="gh-link" href={REPO_URL} target="_blank" rel="noopener" aria-label="Source code on GitHub" title="Source code on GitHub"><GitHubMark /></a>
            <a className={"gh-link set-link" + (tab === "settings" ? " on" : "")} href={"#/" + ROUTES.settings} aria-label="Settings and storage" title="Settings and storage"
              aria-current={tab === "settings" ? "page" : undefined}>
              <svg className="gh-mark" viewBox="0 0 24 24" aria-hidden="true" focusable="false"><g fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z" /></g></svg>
            </a>
          </div>
        </header>
        <main>
          {section("hub", <Home />)}
          {section("classify", <Recognize />)}
          {section("mae", <Complete />)}
          {section("seg", <Segment />)}
          {section("train", <Train />)}
          {section("library", <Models />)}
          {section("inspect", <Weights />)}
          {section("credits", <Credits />)}
          {section("settings", <Settings />)}
        </main>
        <div id="status" role="status" aria-live="polite">{msg}</div>
      </div>
    </>
  );
}
