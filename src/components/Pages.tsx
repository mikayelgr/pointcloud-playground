import { useEffect, useMemo, useState } from "react";
import { FILE_EXTS, prose } from "../data/site";
import { ARCH_NAME, byId, download, dsName, HF_PAGE, runCounts, TAB_NAME, removeModel, scoreOf, sizeTxt, TASK_NAME } from "../core/catalog";
import { classifyScene, heroScene, maeScene, PART_HEX, segScene, trainScene, type Cloud, type Scene } from "../core/art";
import { compute } from "../core/engine";
import { openGallery } from "../core/sources";
import { go, showTab } from "../core/nav";
import { DEFAULT, guard, setState, useStore, type Kind } from "../core/store";
import { PointArt } from "./PointArt";
import { REPO_URL, SiteFooter } from "./common";

// ---------------------------------------------------------------- Home
type CardKind = Kind | "train";
const CARDS: { kind: CardKind; scene: () => Scene; tag: string; title: string; text: string; chip?: string }[] = [
  { kind: "classify", scene: classifyScene, tag: "Recognize", chip: "airplane · 98%", title: "Name any object",
    text: "The network picks one of 40 categories, and lights up the few points that decided its answer." },
  { kind: "mae", scene: maeScene, tag: "Complete", title: "Fill in what's missing",
    text: "Hide up to 90% of a shape. A masked autoencoder (Point-MAE) imagines the missing pieces back." },
  { kind: "seg", scene: segScene, tag: "Segment", title: "Split it into parts",
    text: "Every point gets a part: shade or pole, wing or tail, seat or leg. Drop a folder and segment it all in the gallery." },
  { kind: "train", scene: trainScene, tag: "Train", title: "Teach it your own parts",
    text: "Paint parts on your own models, train a segmenter on top of Point-MAE right here, and let it paint new ones." },
];

const Icon = ({ d }: { d: string }) => <svg viewBox="0 0 24 24" aria-hidden="true"><path d={d} /></svg>;
const ICONS = {
  models: "M4 5h16M4 12h16M4 19h10", weights: "M5 3v18M12 3v18M19 3v18M3 8h4M10 15h4M17 6h4",
  files: "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z", shield: "M12 3l7 3v6c0 4.5-3 7.7-7 9-4-1.3-7-4.5-7-9V6z",
  bolt: "M13 3L5 14h6l-1 7 8-11h-6z", down: "M12 4v11M7 10l5 5 5-5M5 20h14",
};

export function Home() {
  const catalog = useStore((s) => s.catalog);
  const catalogFailed = useStore((s) => s.catalogFailed);
  const stored = useStore((s) => s.stored);
  const files = useStore((s) => s.files);
  const head = useStore((s) => s.proj.head);
  const active = useStore((s) => s.tab === "hub");
  const [shape, setShape] = useState<Cloud | null>(null);
  const meta = (k: CardKind): [string, boolean] => {
    if (k === "train") return [head ? `Your segmenter · ${head.names.length} parts` : files.length ? `${files.length} file${files.length === 1 ? "" : "s"} ready to paint` : "Bring your own .obj files", !!head];
    const c = catalog.find((x) => x.id === DEFAULT[k]);
    if (!c) return ["", false];
    const saved = stored.has(c.url);
    return [`${c.name} · ${saved ? "saved, ready to run" : sizeTxt(c) + " download, once"}`, saved];
  };
  const { checkpoints, nets, fams, byKind } = runCounts(catalog);
  const open = (k: CardKind) => (k === "train" ? showTab("train") : go(k, DEFAULT[k]));
  const n = (v: number) => (catalog.length ? v : "–");
  return (
    <div className="home">
      <section className="hero" aria-labelledby="home-title">
        <div className="wrap hero-in">
        <div className="hero-copy">
          <span className="eyebrow"><i />Runs entirely in your browser</span>
          <h1 id="home-title">What can a neural network <em>see</em> in a cloud of 3D points?</h1>
          <p className="lede">Recognize, complete and segment 3D objects with published research models, or train your own. They download once and run on your computer. Your files never leave it.</p>
          <div className="cta">
            <button className="act primary big" onClick={() => open("classify")}>Start with Recognize <span aria-hidden="true">→</span></button>
            <button className="act ghost big" onClick={openGallery}>Segment a folder</button>
          </div>
          <dl className="stats">
            <div title={`${n(byKind.classify)} in Recognize · ${n(byKind.seg)} in Segment · ${n(byKind.mae)} in Complete`}><dt>{n(checkpoints)}</dt><dd>models run here</dd></div>
            <div title={fams.join(", ")}><dt>{n(nets)}</dt><dd>networks, {n(fams.length)} families</dd></div>
            <div><dt>{catalog.length || "–"}</dt><dd>checkpoints to browse</dd></div>
            <div><dt>0</dt><dd>bytes uploaded</dd></div>
          </dl>
        </div>
        <div className="hero-art">
          <div className="orbit" aria-hidden="true" />
          <PointArt scene={heroScene} active={active} fps={45} zoom={0.86} size={1.35} onLabel={setShape} />
          {shape && (
            <div className="hero-cap" aria-hidden="true">
              <b>{shape.name}</b>
              {shape.parts.map((p, i) => <span key={p}><i style={{ background: PART_HEX[i] }} />{p}</span>)}
            </div>
          )}
        </div>
        </div>
      </section>

      <section className="band" aria-labelledby="home-try"><div className="wrap">
      <div className="sec-h"><div><span className="kicker">Try it</span><h2 id="home-try">Four things to try</h2></div><p>Each one opens with an example object, or with your own files once you add some. Nothing downloads until you press its button.</p></div>
      <div className="cards">
        {CARDS.map((c) => {
          const [m, ok] = meta(c.kind);
          return (
            <article className={"card t-" + c.kind} key={c.kind} onClick={() => open(c.kind)}>
              <div className="art">
                <PointArt scene={c.scene} active={active} fps={30} zoom={0.9} size={1.1} />
                <span className="art-tag">{c.tag}</span>
                {c.chip && <span className="art-chip">{c.chip}</span>}
              </div>
              <div className="card-b">
                <h3>{c.title}</h3>
                <p>{c.text}</p>
                <div className="card-f">
                  <span className={"meta" + (ok ? " ok" : "")}>{m}</span>
                  <button className="open" onClick={(e) => { e.stopPropagation(); open(c.kind); }} aria-label={`Open ${c.tag}`}>Open <span aria-hidden="true">→</span></button>
                </div>
              </div>
            </article>
          );
        })}
      </div>
      </div></section>

      <section className="band alt" aria-labelledby="home-how"><div className="wrap">
      <div className="sec-h"><div><span className="kicker">Under the hood</span><h2 id="home-how">How it works</h2></div><p>No server runs the models: your browser does.</p></div>
      <ol className="how3">
        <li><div className="how-h"><span className="hic"><Icon d={ICONS.down} /></span><span className="hn">01</span></div><h3>Downloads once</h3><p>Press run and the model's weights come from Hugging Face into your browser's storage. After that they load instantly, offline too.</p></li>
        <li><div className="how-h"><span className="hic"><Icon d={ICONS.bolt} /></span><span className="hn">02</span></div><h3>Runs on your machine</h3><p>Python runs in WebAssembly in the background; every layer is a numpy port checked against the original checkpoint.</p></li>
        <li><div className="how-h"><span className="hic"><Icon d={ICONS.shield} /></span><span className="hn">03</span></div><h3>Stays private</h3><p>Drop {prose(FILE_EXTS.slice(0, 4).map((e) => "." + e))} files (or {FILE_EXTS.length - 4} other kinds), or whole folders, anywhere on the page. They're read locally and kept only in this browser.</p></li>
      </ol>
      </div></section>

      <section className="band" aria-labelledby="home-more"><div className="wrap">
      <div className="sec-h"><div><span className="kicker">Explore</span><h2 id="home-more">Go deeper</h2></div></div>
      <div className="more">
        <a href="#/models"><span className="hic"><Icon d={ICONS.models} /></span><span><b>Model library</b><small>All {catalog.length ? `${catalog.length} ` : ""}torch-pointcloud checkpoints, by family, task and dataset. {checkpoints ? `${checkpoints} run here.` : ""}</small></span><i>→</i></a>
        <a href="#/weights"><span className="hic"><Icon d={ICONS.weights} /></span><span><b>Inside the weights</b><small>Every tensor of a loaded model: name, shape, type and size.</small></span><i>→</i></a>
        <a href="#/train"><span className="hic"><Icon d={ICONS.files} /></span><span><b>Your files</b><small>{files.length
          ? `${files.length} saved here: ${files.slice(0, 3).map((f) => f.label).join(", ")}${files.length > 3 ? ` and ${files.length - 3} more` : ""}.`
          : "None yet. Drop files or folders anywhere on the page."}</small></span><i>→</i></a>
      </div>
      </div></section>
      <footer className="hfoot"><div className="wrap">
      <p className="foot">{catalogFailed ? "The model list could not be loaded. The demos need a model, so please reload when you are online."
        : nets ? `${checkpoints} of the ${catalog.length} torch-pointcloud checkpoints run here: ${nets} networks from ${fams.length} families (${fams.join(", ")}), several trained on more than one dataset.` : ""}
        {" "}Built on open research and open-source software: see <a href="#/credits">credits and references</a>.</p>
      <SiteFooter />
      </div></footer>
    </div>
  );
}

// ---------------------------------------------------------------- Models
const TASK_KIND: Record<string, string> = { classification: "classify", pretraining: "mae", "part-segmentation": "seg" };

export function PageHead({ kicker, title, children, stats }: { kicker: string; title: string; children: React.ReactNode; stats?: [React.ReactNode, string, string?][] }) {
  return (
    <header className="phead">
      <span className="kicker">{kicker}</span>
      <h1>{title}</h1>
      <p>{children}</p>
      {stats && <div className="chips">{stats.map(([v, l, c], i) => <span key={i} className={"chip " + (c ?? "")}><b>{v}</b>{l}</span>)}</div>}
    </header>
  );
}

export function Models() {
  const catalog = useStore((s) => s.catalog);
  const stored = useStore((s) => s.stored);
  const loaded = useStore((s) => s.loaded);
  const [q, setQ] = useState("");
  const [arch, setArch] = useState("");
  const [task, setTask] = useState("");
  const [only, setOnly] = useState(true);
  const archs = useMemo(() => [...new Set(catalog.map((c) => c.arch))].sort((a, b) => (ARCH_NAME[a] ?? a).toLowerCase().localeCompare((ARCH_NAME[b] ?? b).toLowerCase())), [catalog]);
  const tasks = useMemo(() => {
    const n = new Map<string, number>();
    for (const c of catalog) if (!only || c.runnable) n.set(c.task, (n.get(c.task) ?? 0) + 1);
    return [...n].sort((a, b) => b[1] - a[1]);
  }, [catalog, only]);
  const ql = q.toLowerCase();
  const rows = catalog.filter((c) => (!ql || c.id.toLowerCase().includes(ql) || dsName(c.dataset).toLowerCase().includes(ql) || c.name.toLowerCase().includes(ql))
    && (!arch || c.arch === arch) && (!task || c.task === task) && (!only || c.runnable));
  const { checkpoints: nr, nets } = runCounts(catalog);
  const nSaved = catalog.filter((c) => stored.has(c.url)).length;
  return (
    <div className="page-inner fill">
      <PageHead kicker="Library" title="Models" stats={catalog.length ? [
        [catalog.length, "checkpoints"], [nr, "run here", "ok"], [nets, "networks"], [nSaved, "saved in this browser", "info"], [Object.keys(loaded).length, "in memory"],
      ] : undefined}>
        Every pretrained checkpoint published by torch-pointcloud. {nr || "Some"} run in this page, in the tab shown on their row;
        the rest (mostly indoor and outdoor scene models) can be saved but not run yet.
      </PageHead>
      <div className="filters2">
        <label className="search"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="6.5" /><path d="M16 16l4.5 4.5" /></svg>
          <input placeholder="Search name or dataset…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search models" /></label>
        <div className="tchips" role="group" aria-label="Task">
          <button className={task ? "" : "on"} onClick={() => setTask("")}>All tasks</button>
          {tasks.map(([t, n]) => <button key={t} className={(task === t ? "on " : "") + "k-" + (TASK_KIND[t] ?? "x")} onClick={() => setTask(task === t ? "" : t)}>{TASK_NAME[t] ?? t}<small>{n}</small></button>)}
        </div>
        <select value={arch} onChange={(e) => setArch(e.target.value)} aria-label="Architecture"><option value="">All architectures</option>{archs.map((a) => <option key={a} value={a}>{ARCH_NAME[a] ?? a}</option>)}</select>
        <label className="switch"><input type="checkbox" checked={only} onChange={(e) => setOnly(e.target.checked)} /><i />Runs here only</label>
        <span className="mute nshown">{rows.length} shown</span>
      </div>
      <div className="scroll">
        <table className="t-models">
          <colgroup><col style={{ width: "30%" }} /><col /><col /><col style={{ width: 80 }} /><col style={{ width: 84 }} /><col style={{ width: 170 }} /><col style={{ width: 168 }} /></colgroup>
          <thead><tr><th>Model</th><th>Task</th><th>Trained on</th><th>Score</th><th>Size</th><th>Status</th><th /></tr></thead>
          <tbody>
            {rows.map((c) => {
              const [sc, what] = scoreOf(c.id);
              const saved = stored.has(c.url);
              return (
                <tr key={c.id} className={c.runnable ? "" : "dimrow"}>
                  <td><a href={HF_PAGE + c.id} target="_blank" rel="noopener"><b>{c.name}</b></a><small>{c.id}</small></td>
                  <td><span className={"tdot k-" + (TASK_KIND[c.task] ?? "x")} />{TASK_NAME[c.task] ?? c.task}</td>
                  <td>{dsName(c.dataset)}</td>
                  <td className="num" title={what}>{sc || "–"}</td>
                  <td className="num">{sizeTxt(c)}</td>
                  <td>
                    {c.runnable && c.kind ? <span className="tag ok" title={`Open it in the ${TAB_NAME[c.kind]} tab`}>runs in {TAB_NAME[c.kind]}</span> : <span className="tag">not ported yet</span>}
                    {c.id in loaded ? <span className="tag ok">in memory</span> : saved && <span className="tag info">saved</span>}
                  </td>
                  <td className="acts">
                    {c.runnable ? <button className="act primary" title={`Open in ${TAB_NAME[c.kind!]} with this model selected`} onClick={() => go(c.kind!, c.id)}>Open</button>
                      : !saved && <button className="act" onClick={() => void guard(download(c.id))}>Save</button>}
                    {saved && <button className="act danger" title="Delete from browser storage" onClick={() => void guard(removeModel(c.id))}>Delete</button>}
                  </td>
                </tr>
              );
            })}
            {!rows.length && <tr><td colSpan={7} className="mute">{catalog.length ? "No models match." : "Loading the model list…"}</td></tr>}
          </tbody>
        </table>
      </div>
      <SiteFooter compact />
    </div>
  );
}

// ---------------------------------------------------------------- Weights
export function Weights() {
  const loaded = useStore((s) => s.loaded);
  const cur = useStore((s) => s.inspect);
  const ids = Object.keys(loaded);
  const mid = ids.includes(cur) ? cur : ids[ids.length - 1] ?? "";
  const [data, setData] = useState<{ mid: string; rows: string[][]; summary: string } | null>(null);
  const [q, setQ] = useState("");
  useEffect(() => {
    if (!mid || data?.mid === mid) return;
    void guard(compute("tensors", { id: mid }).then(([m]) => setData({ mid, rows: m.rows, summary: m.summary })));
  }, [mid, data]);
  const name = (id: string) => {
    try {
      const c = byId(id);
      return `${c.name} · ${dsName(c.dataset)}`;
    } catch {
      return id;
    }
  };
  const rows = data?.mid === mid ? data.rows : null;
  const nums = rows?.map((r) => Number(r[3].replace(/,/g, ""))) ?? [];
  const max = Math.max(1, ...nums), tot = nums.reduce((a, b) => a + b, 0) || 1;
  const ql = q.toLowerCase();
  return (
    <div className="page-inner fill">
      <PageHead kicker="Inspect" title="Inside the weights" stats={rows ? data!.summary.split(" · ").map((t) => [t.split(" ")[0], " " + t.split(" ").slice(1).join(" ")] as [string, string]) : undefined}>
        Every tensor of a loaded checkpoint, exactly as it is stored on Hugging Face, with its share of the parameters.
      </PageHead>
      {!mid ? (
        <div className="empty2">
          <span className="hic big"><Icon d={ICONS.weights} /></span>
          <b>No model loaded yet</b>
          <p>Run any demo once and its model shows up here. Nothing is downloaded until you do.</p>
          <div className="cta"><button className="act primary" onClick={() => go("classify", DEFAULT.classify)}>Open Recognize</button><a className="act ghost" href="#/models">Browse the library</a></div>
        </div>
      ) : (
        <>
          <div className="filters2">
            <select className="wsel" value={mid} onChange={(e) => setState({ inspect: e.target.value })} aria-label="Model">{ids.map((id) => <option key={id} value={id}>{name(id)}</option>)}</select>
            <label className="search"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="6.5" /><path d="M16 16l4.5 4.5" /></svg>
              <input placeholder="Filter tensors…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filter tensors" /></label>
          </div>
          <div className="scroll">
            <table className="t-weights">
              <colgroup><col /><col style={{ width: 190 }} /><col style={{ width: 80 }} /><col style={{ width: 120 }} /><col style={{ width: 170 }} /></colgroup>
              <thead><tr><th>Tensor</th><th>Shape</th><th>Type</th><th>Parameters</th><th>Share</th></tr></thead>
              <tbody>
                {rows ? rows.map(([k, sh, d, p], i) => (!ql || k.toLowerCase().includes(ql)) && (
                  <tr key={k}>
                    <td className="mono">{k}</td><td className="num mono">{sh}</td><td>{d}</td><td className="num">{p}</td>
                    <td><span className="share" title={`${((nums[i] * 100) / tot).toFixed(2)}% of all values`}><i style={{ width: `${Math.max(1.5, (nums[i] * 100) / max)}%` }} /></span></td>
                  </tr>
                )) : <tr><td colSpan={5} className="mute">Reading the checkpoint…</td></tr>}
              </tbody>
            </table>
          </div>
        </>
      )}
      <SiteFooter compact />
    </div>
  );
}

// ---------------------------------------------------------------- Credits
const A = ({ href, children }: { href: string; children: React.ReactNode }) => <a href={href} target="_blank" rel="noopener">{children}</a>;
const ARCHS: [string, string, string, string, string?][] = [ // name, authors, venue, arXiv id, note
  ["PointNet", "Qi, Su, Mo, Guibas", "CVPR 2017", "1612.00593"],
  ["PointNet++", "Qi, Yi, Su, Guibas", "NeurIPS 2017", "1706.02413"],
  ["DGCNN", "Wang, Sun, Liu, Sarma, Bronstein, Solomon", "ACM TOG 2019", "1801.07829"],
  ["PCT", "Guo, Cai, Liu, Mu, Martin, Hu", "CVM 2021", "2012.09688", "Point Cloud Transformer"],
  ["PointMLP", "Ma, Qin, You, Ran, Fu", "ICLR 2022", "2202.07123"],
  ["PointNeXt", "Qian, Li, Peng, Mai, Hammoud, Elhoseiny, Ghanem", "NeurIPS 2022", "2206.04670"],
  ["Point-BERT", "Yu, Tang, Rao, Huang, Zhou, Lu", "CVPR 2022", "2111.14819"],
  ["Point-MAE", "Pang, Wang, Tay, Liu, Tian, Yuan", "ECCV 2022", "2203.06604", "Its pretrained encoder is what the Train tab builds on."],
  ["ACT", "Dong et al.", "ICLR 2023", "2212.08320", "Autoencoders as Cross-Modal Teachers"],
  ["PCP-MAE", "Zhang et al.", "NeurIPS 2024", "2408.08753"],
];
const DATA: [string, string, string, string?][] = [
  ["ModelNet40", "Wu et al., 3D ShapeNets", "CVPR 2015", "1406.5670"],
  ["ScanObjectNN", "Uy, Pham, Hua, Nguyen, Yeung", "ICCV 2019", "1908.04616"],
  ["ShapeNet", "Chang et al.", "2015", "1512.03012"],
  ["ShapeNetPart", "Yi et al., A Scalable Active Framework for Region Annotation in 3D Shape Collections", "SIGGRAPH Asia 2016"],
];
const SOFT: [string, string, string, string][] = [
  ["React", "https://react.dev", "MIT", "the interface"], ["Vite", "https://vite.dev", "MIT", "the build"],
  ["TypeScript", "https://www.typescriptlang.org", "Apache-2.0", "the page code"], ["Pyodide", "https://pyodide.org", "MPL-2.0", "CPython in WebAssembly"],
  ["NumPy", "https://numpy.org", "BSD-3", "every forward pass"], ["scikit-learn", "https://scikit-learn.org", "BSD-3", "your segmenter's head"],
  ["trimesh", "https://trimesh.org", "MIT", "reading 3D files"], ["safetensors", "https://github.com/huggingface/safetensors", "Apache-2.0", "loading weights"],
  ["Plotly.js", "https://plotly.com/javascript/", "MIT", "the 3D views"],
];

export function Credits() {
  const nAll = useStore((s) => s.catalog.length);
  return (
    <div className="page-inner credits2">
      <PageHead kicker="Thanks" title="Credits and references">
        This playground stands on open research and open-source software. Everything below is used as published; the network code here is a numpy re-implementation that loads the original weights.
      </PageHead>
      <div className="feature">
        <div><b>torch-pointcloud on Hugging Face</b><p>The {nAll ? `${nAll} ` : ""}checkpoints under Models, converted to safetensors from the original authors' releases and tagged MIT. Each model card links its paper and original code.</p></div>
        <a className="act ghost" href="https://huggingface.co/torch-pointcloud" target="_blank" rel="noopener">Open on Hugging Face <span aria-hidden="true">→</span></a>
      </div>
      <h2>Architectures</h2>
      <div className="refs">
        {ARCHS.map(([n, au, v, ax, note]) => (
          <a className="ref" key={n} href={`https://arxiv.org/abs/${ax}`} target="_blank" rel="noopener">
            <span className="ref-h"><b>{n}</b><span className="venue">{v}</span></span>
            <small>{au}</small>
            {note && <small className="note">{note}</small>}
            <span className="ax">arXiv:{ax}</span>
          </a>
        ))}
      </div>
      <h2>Datasets the models were trained on</h2>
      <div className="refs">
        {DATA.map(([n, au, v, ax]) => {
          const body = <><span className="ref-h"><b>{n}</b><span className="venue">{v}</span></span><small>{au}</small>{ax && <span className="ax">arXiv:{ax}</span>}</>;
          return ax ? <a className="ref" key={n} href={`https://arxiv.org/abs/${ax}`} target="_blank" rel="noopener">{body}</a> : <div className="ref" key={n}>{body}</div>;
        })}
      </div>
      <h2>3D example data</h2>
      <ul className="plain">
        <li>Stanford bunny: <A href="https://graphics.stanford.edu/data/3Dscanrep/">The Stanford 3D Scanning Repository</A>, loaded from Alec Jacobson's <A href="https://github.com/alecjacobson/common-3d-test-models">common-3d-test-models</A>.</li>
        <li>The other example objects, and the point clouds on the home page, are generated procedurally in the browser.</li>
      </ul>
      <h2>Software</h2>
      <div className="soft">
        {SOFT.map(([n, href, lic, what]) => <a key={n} href={href} target="_blank" rel="noopener"><b>{n}</b><small>{what}</small><span className="lic">{lic}</span></a>)}
      </div>
      <h2>Services</h2>
      <ul className="plain">
        <li><A href="https://huggingface.co">Hugging Face</A> hosts the checkpoints; the model list comes from its public API.</li>
        <li><A href="https://www.jsdelivr.com">jsDelivr</A> serves Pyodide; <A href="https://pypi.org">PyPI</A> serves the trimesh package.</li>
        <li><A href="https://vercel.com/docs/analytics">Vercel Web Analytics</A> counts page views on the hosted site (no cookies). Your files and models never leave the browser.</li>
      </ul>
      <p className="foot">The source code is on <A href={REPO_URL}>GitHub</A>. If something here is missing or wrong, please <A href={`${REPO_URL}/issues`}>open an issue</A>.</p>
      <SiteFooter />
    </div>
  );
}
