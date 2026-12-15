"""Playground UI. Runs on the page thread in MicroPython (PyScript `mpy`), which starts in a fraction of a second.

All number crunching (models, meshes, point clouds) lives in py/worker.py, a Pyodide Web Worker, so the page stays
responsive while a model runs: this file never imports numpy. It owns the UI, the downloads (with progress) and
browser storage: model weights and the user's files are saved in Cache Storage, where the worker reads them directly.
Written for MicroPython: no str.title / '{:,}' formatting / numpy here.
"""
import asyncio
import json

import js
from js import caches, document, localStorage, window
from pyscript import workers
from pyscript.ffi import create_proxy

from meta import META
from uidata import FILE_TYPES, RUNNABLE, SHAPE_ORDER, SHAPENETPART, SHAPES

HF = "https://huggingface.co/torch-pointcloud/"
CACHE = "pointcloud-playground-weights-v1"
FILES_CACHE = "pointcloud-playground-files-v1"  # the user's own 3D files (bytes); their settings live in localStorage
FILES_KEY = "pcp-user-files"
KIND = {"classification": "classify", "pretraining": "mae", "part-segmentation": "seg"}
# small, fast, accurate defaults so the first click is quick
DEFAULT = {"classify": "dgcnn.modelnet40-1024.an-tao", "mae": "point-mae-base.pretrain.yatian-pang",
           "seg": "pointnext-sm.shapenetpart.openpoints"}
SELECT = {"classify": "c-model", "mae": "m-model", "seg": "s-model"}
PREFIX = {"classify": "c", "mae": "m", "seg": "s"}
FIRST_SHAPE = {"classify": "chair", "mae": "airplane", "seg": "chair"}
ARCH_NAME = {"point-mae-base": "Point-MAE", "act": "ACT", "pcp-mae": "PCP-MAE", "point-bert-base": "Point-BERT",
             "pointnet": "PointNet", "pointnet2": "PointNet++", "pointnet2-ssg": "PointNet++ SSG", "pointnet2-msg": "PointNet++ MSG",
             "dgcnn": "DGCNN", "pct": "PCT", "pointmlp-base": "PointMLP", "pointmlp-elite": "PointMLP-elite",
             "pointnext-sm": "PointNeXt-S", "pointnext-sm-c64": "PointNeXt-S C64", "pointnext-sm-c160": "PointNeXt-S C160",
             "pointgpt-s": "PointGPT-S", "pointgpt-b": "PointGPT-B", "pointgpt-l": "PointGPT-L", "recon": "ReCon",
             "point-m2ae-base": "Point-M2AE", "point-mamba-base": "PointMamba", "curvenet": "CurveNet", "pvcnn": "PVCNN",
             "pointconv-density-base": "PointConv", "octformer-base": "OctFormer", "geotransformer": "GeoTransformer",
             "predator": "Predator", "regtr": "RegTR", "point-transformer-v3": "Point Transformer V3"}
TASK_NAME = {"classification": "Recognize objects", "pretraining": "Self-supervised (MAE)", "part-segmentation": "Segment parts",
             "detection": "3D detection", "semantic-segmentation": "Scene segmentation", "registration": "Registration",
             "instance-segmentation": "Instance segmentation", "other": "Other"}
DATASET_NAME = {"pretrain": "ShapeNet (self-supervised)", "modelnet40": "ModelNet40", "modelnet40-1024": "ModelNet40", "modelnet40-2048": "ModelNet40 (2k pts)",
                "modelnet40-8k": "ModelNet40 (8k pts)", "shapenet55": "ShapeNet-55", "shapenet": "ShapeNet",
                "shapenetpart": "ShapeNetPart", "scanobjectnn-objbg": "ScanObjectNN (with background)",
                "scanobjectnn-objonly": "ScanObjectNN (object only)", "scanobjectnn-hardest": "ScanObjectNN (hardest)"}
SIZE_MB = {"pretraining": 116, "part-segmentation": 108}
PAL = ["#4e9cf5", "#f28b3c", "#3ccfa6", "#e5c04b", "#e2629a", "#9c8cf2", "#8bd450", "#f06a6a"]
# filename keyword -> ShapeNetPart category (the part models must be told what the object is)
CAT_WORDS = [(("airplane", "plane", "jet", "aircraft", "boeing", "airbus", "fighter"), 0), (("bag", "purse", "backpack"), 1),
             (("cap", "hat"), 2), (("car", "auto", "vehicle", "truck", "sedan"), 3), (("chair", "seat", "stool"), 4),
             (("earphone", "headphone", "headset"), 5), (("guitar", "bass", "ukulele"), 6), (("knife", "blade", "sword"), 7),
             (("lamp", "light"), 8), (("laptop", "notebook", "macbook"), 9), (("motor", "bike", "scooter"), 10),
             (("mug", "cup", "teacup"), 11), (("pistol", "gun", "revolver"), 12), (("rocket", "missile"), 13),
             (("skate", "board"), 14), (("table", "desk"), 15)]

catalog, stored = [], set()
loaded = {}  # model id -> parameter count (the model itself lives in the worker)
seeds = {"classify": 1, "mae": 1, "seg": 1}
shape_of = dict(FIRST_SHAPE)
mask_kind = {"v": "random"}
files = []  # the user's own files: dict(name, up "y"|"z", cat (ShapeNetPart index, or None until the user picks one), info)
work = {"on": False, "next": None}
inflight = {}
engine = {"w": None, "error": None}
byid = document.getElementById


# ------------------------------------------------------------------------------------------ small helpers
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def cap(s):
    return s[:1].upper() + s[1:]


def nice(s):
    return " ".join(cap(w) for w in s.replace("_", " ").split(" "))


def ext_of(name):
    parts = name.lower().split(".")
    return parts[-1] if len(parts) > 1 else ""


def status(msg):
    byid("status").innerText = msg
    for e in document.querySelectorAll(".busy-msg"):
        e.innerText = msg


def progress(frac=None):
    bar = byid("progress")
    if frac is None:
        bar.classList.remove("on")
        return
    bar.classList.add("on")
    bar.firstElementChild.style.width = "{:.0f}%".format(max(0.02, min(1, frac)) * 100)


def run_task(coro):
    asyncio.create_task(guard(coro))


async def guard(coro):
    try:
        await coro
    except Exception as e:  # show every error to the user instead of failing silently
        progress(None)
        set_busy(False)
        status("Error: " + str(e))
        window.console.error(str(e))


def set_busy(on):
    document.body.classList.toggle("working", bool(on))  # not "busy": the .busy CSS rule styles the stage chip
    for b in document.querySelectorAll("button.act"):
        b.disabled = bool(on)


# ------------------------------------------------------------------------------------------ the compute worker
async def start_engine():
    pill = byid("pill")
    try:
        w = await workers["compute"]
        await w.ping()
        engine["w"] = w
        pill.classList.remove("wait")
        pill.classList.add("ok")
        pill.innerText = "● Ready"
        if catalog:
            pill.innerText = "● Ready · {} models run here".format(sum(1 for c in catalog if c["runnable"]))
    except Exception as e:
        engine["error"] = str(e)
        pill.innerText = "Engine failed"
        status("Error: The Python engine could not start (" + str(e) + "). Please reload the page.")


async def compute(op, args):
    """Run one operation in the worker. Returns (meta dict, JS traces or None); raises on error."""
    if engine["w"] is None:
        status("Starting the Python engine (the first visit downloads it, after that it comes from the browser cache)…")
        while engine["w"] is None:
            if engine["error"]:
                raise RuntimeError("The Python engine could not start: " + engine["error"])
            await asyncio.sleep(0.1)
    res = await engine["w"].run_op(op, json.dumps(args))
    meta = json.loads(res.meta)
    if "error" in meta:
        raise RuntimeError(meta["error"])
    return meta, res.fig


# ------------------------------------------------------------------------------------------ browser storage
async def refresh_stored():
    stored.clear()
    for r in await (await caches.open(CACHE)).keys():
        stored.add(r.url)


async def fetch_to_cache(url, label, cache_name=CACHE, attempts=3):
    for i in range(attempts):
        try:
            return await _fetch_to_cache(url, label, cache_name)
        except Exception as e:  # flaky connections: retry before giving up
            if i == attempts - 1:
                raise RuntimeError("Download of " + label + " failed (" + str(e) + "). Check your connection and try again.")
            status("Download interrupted, retrying ({}/{})…".format(i + 2, attempts))
            await asyncio.sleep(1.5)


async def _fetch_to_cache(url, label, cache_name):
    """Stream a download into Cache Storage, showing progress. The bytes stay in JS (a Blob) the whole time."""
    r = await js.fetch(url)
    if not r.ok:
        raise RuntimeError("HTTP {} for {}".format(r.status, url))
    total = int(r.headers.get("content-length") or 0)
    reader = r.body.getReader()
    chunks, got = js.Array.new(), 0
    while True:
        res = await reader.read()
        if res.done:
            break
        chunks.push(res.value)
        got += res.value.length
        if total:
            progress(got / total)
        status("Downloading {} (one time only): {:.0f}".format(label, got / 1e6) + (" of {:.0f} MB".format(total / 1e6) if total else " MB"))
    await (await caches.open(cache_name)).put(url, js.Response.new(js.Blob.new(chunks)))
    return got


# ------------------------------------------------------------------------------------------ catalog
def task_of(tags, ds):
    """Map Hugging Face tags (+ dataset) to a task."""
    if "self-supervised" in tags:
        return "pretraining"
    if "instance-segmentation" in tags:
        return "instance-segmentation"
    if "segmentation" in tags:
        return "part-segmentation" if ds.startswith("shapenetpart") else "semantic-segmentation"
    if "object-detection" in tags:
        return "detection"
    for t in ("classification", "registration"):
        if t in tags:
            return t
    return "other"


def score_of(mid):
    """Short headline metric from the checkpoint's config (overall accuracy or part mIoU)."""
    m = META[mid][1] if mid in META else {}
    if "OA" in m:
        return "{:.1f}%".format(m["OA"]), "accuracy on its test set"
    if "ins_mIoU" in m:
        return "{:.1f}".format(m["ins_mIoU"]), "mIoU (part overlap, 100 = perfect)"
    return "", ""


def parse(m):
    mid = m["id"].split("/")[1]
    tags = m.get("tags", [])
    arch = mid.split(".")[0]
    ds = mid.split(".")[1] if "." in mid else ""
    if not ds:
        for t in tags:
            if t.startswith("dataset:"):
                ds = t[8:]
                break
    task = task_of(tags, ds)
    mb = META[mid][0] if mid in META else SIZE_MB.get(task, 88)
    return {"id": mid, "arch": arch, "name": ARCH_NAME.get(arch, arch), "task": task, "dataset": ds,
            "runnable": (arch, task) in RUNNABLE, "kind": KIND.get(task), "mb": mb, "known": mid in META,
            "url": HF + mid + "/resolve/main/model.safetensors", "config": HF + mid + "/resolve/main/config.json"}


def by_id(mid):
    for c in catalog:
        if c["id"] == mid:
            return c
    raise LookupError("No model selected (or unknown model “" + str(mid) + "”). Pick one in the model list.")


def family(c):
    return c["name"].replace("-elite", "").split(" ")[0]


def ds_name(ds):
    return DATASET_NAME.get(ds, ds)


def size_txt(c):
    mb = c["mb"]
    return ("" if c["known"] else "~") + ("{:.0f} MB".format(mb) if mb >= 10 else "{:.1f} MB".format(mb))


async def load_catalog():
    status("Fetching the list of models from Hugging Face…")
    r = await js.fetch("https://huggingface.co/api/models?author=torch-pointcloud&limit=500&expand%5B%5D=tags")
    if not r.ok:
        raise RuntimeError("HTTP {}".format(r.status))
    items = [parse(m) for m in json.loads(await r.text())]
    items.sort(key=lambda c: (not c["runnable"], c["name"], c["task"], c["dataset"]))
    catalog[:] = items
    archs = sorted({c["arch"] for c in catalog}, key=lambda a: ARCH_NAME.get(a, a).lower())
    byid("f-arch").innerHTML = '<option value="">All architectures</option>' + "".join(
        '<option value="' + esc(a) + '">' + esc(ARCH_NAME.get(a, a)) + "</option>" for a in archs)
    byid("f-task").innerHTML = '<option value="">All tasks</option>' + "".join(
        '<option value="' + esc(t) + '">' + esc(TASK_NAME.get(t, t)) + "</option>" for t in sorted({c["task"] for c in catalog}))
    try:
        await refresh_stored()
    except Exception as e:  # storage disabled (private mode…): models still run, they just download each visit
        window.console.warn(str(e))
    refresh_all()


def refresh_all():
    render_hub()
    fill_model_selects()
    render_home()


def render_home():
    for kind in ("classify", "mae", "seg"):
        try:
            c = by_id(DEFAULT[kind])
        except LookupError:
            continue
        sc, _ = score_of(c["id"])
        state = "ready to go" if c["url"] in stored else size_txt(c) + " one-time download"
        byid("meta-" + kind).innerText = c["name"] + " · " + state + (
            " · " + sc + (" accurate" if "%" in sc else " mIoU") if sc else "")
    run = [c for c in catalog if c["runnable"]]
    fams = sorted({family(c) for c in run})
    byid("hub-stats").innerText = ("{} of the {} torch-pointcloud models run here, from {} families: ".format(len(run), len(catalog), len(fams))
                                   + ", ".join(fams) + ". The full list is in the model library.")


# ------------------------------------------------------------------------------------------ library
def render_hub(*_):
    q, a, t, only = byid("q").value.lower(), byid("f-arch").value, byid("f-task").value, byid("f-run").checked
    html = []
    shown = 0
    for c in catalog:
        if q and q not in c["id"].lower() and q not in ds_name(c["dataset"]).lower() and q not in c["name"].lower():
            continue
        if (a and c["arch"] != a) or (t and c["task"] != t) or (only and not c["runnable"]):
            continue
        shown += 1
        tags = '<span class="tag ok">runs here</span>' if c["runnable"] else '<span class="tag">not ported yet</span>'
        if c["id"] in loaded:
            tags += '<span class="tag ok">in memory</span>'
        elif c["url"] in stored:
            tags += '<span class="tag info">saved</span>'
        if c["runnable"]:
            btn = '<button class="act primary" data-use-id="' + c["id"] + '">Open</button>'
        else:
            btn = "" if c["url"] in stored else '<button class="act" data-dl="' + c["id"] + '">Save</button>'
        if c["url"] in stored:
            btn += '<button class="act danger" data-rm="' + c["id"] + '" title="Delete from browser storage">Delete</button>'
        sc, what = score_of(c["id"])
        html.append('<tr><td><a href="' + HF + c["id"] + '" target="_blank" rel="noopener"><b>' + esc(c["name"]) + "</b></a><br><small>"
                    + esc(c["id"]) + "</small></td><td>" + esc(TASK_NAME.get(c["task"], c["task"])) + "</td><td>" + esc(ds_name(c["dataset"]))
                    + '</td><td class="num" title="' + esc(what) + '">' + (sc or "–") + '</td><td class="num">' + size_txt(c)
                    + "</td><td>" + tags + '</td><td class="acts">' + btn + "</td></tr>")
    byid("hub-body").innerHTML = "".join(html) or '<tr><td colspan="7" class="mute">No models match.</td></tr>'
    nr = sum(1 for c in catalog if c["runnable"])
    byid("hub-count").innerText = "· {} shown".format(shown)
    byid("hub-note").innerText = ("All {} pretrained checkpoints published by torch-pointcloud. {} run in this page; ".format(len(catalog), nr)
                                  + "the rest (mostly indoor and outdoor scene models) can be saved into your browser but not run yet. "
                                  "Untick the box to see them.")


async def download(mid):
    c = by_id(mid)
    set_busy(True)
    try:
        got = await fetch_to_cache(c["url"], c["name"])
        await fetch_to_cache(c["config"], c["name"] + " config")
        await refresh_stored()
    finally:
        set_busy(False)
        progress(None)
    refresh_all()
    status("Saved {} in your browser ({:.0f} MB). It won't be downloaded again.".format(c["name"], got / 1e6))


async def ensure_model(mid):
    """Download (once) and build a model in the worker; concurrent callers share one load."""
    if mid in loaded:
        return
    if mid not in inflight:
        inflight[mid] = asyncio.create_task(_load_model(mid))
    try:
        await inflight[mid]
    finally:
        inflight.pop(mid, None)


async def _load_model(mid):
    c = by_id(mid)
    if c["url"] not in stored:
        await download(mid)
    set_busy(True)
    status("Loading " + c["name"] + " into memory…")
    progress(1)
    try:
        meta, _ = await compute("load", {"id": mid, "arch": c["arch"], "url": c["url"], "config": c["config"], "cache": CACHE})
        loaded[mid] = meta["params"]
    finally:
        set_busy(False)
        progress(None)
    refresh_all()
    fill_inspect()


async def remove(mid):
    c = by_id(mid)
    cc = await caches.open(CACHE)
    await cc.delete(c["url"])
    await cc.delete(c["config"])
    if mid in loaded:
        loaded.pop(mid)
        await compute("drop", {"id": mid})
    await refresh_stored()
    refresh_all()
    fill_inspect()
    status("Removed " + c["name"] + " from browser storage")


def on_hub_click(ev):
    t = ev.target.closest("button")
    if t is None:
        return
    v = t.getAttribute("data-use-id")
    if v:
        go(by_id(v)["kind"], v)
        return
    v = t.getAttribute("data-dl")
    if v:
        run_task(download(v))
    v = t.getAttribute("data-rm")
    if v:
        run_task(remove(v))


def on_card_click(ev):
    t = ev.target.closest("button") or ev.target
    k = t.getAttribute("data-use")
    if k:
        go(k, DEFAULT[k])
    g = t.getAttribute("data-goto")
    if g:
        ev.preventDefault()
        show_tab(g)


def go(kind, mid):
    shown.add(kind)  # this call runs it: show_tab must not start a second run
    show_tab(kind)
    if catalog:
        byid(SELECT[kind]).value = mid
        model_info(kind)
    request(kind)


# ------------------------------------------------------------------------------------------ pickers
def fill_model_selects():
    for kind, sel in SELECT.items():
        el = byid(sel)
        keep = el.value
        groups, order = {}, []
        for c in catalog:
            if c["runnable"] and c["kind"] == kind:
                f = family(c)
                if f not in groups:
                    groups[f] = []
                    order.append(f)
                groups[f].append(c)
        html = []
        ids = set()
        for fam in order:
            html.append('<optgroup label="' + esc(fam) + '">')
            for c in groups[fam]:
                sc, _ = score_of(c["id"])
                ids.add(c["id"])
                html.append('<option value="' + c["id"] + '">' + esc(c["name"]) + " · "
                            + esc(ds_name(c["dataset"])) + (" · " + sc if sc else "") + " · " + ("saved" if c["url"] in stored else size_txt(c)) + "</option>")
            html.append("</optgroup>")
        if kind == "seg" and proj["head"]:
            h = proj["head"]
            ids.add("custom")
            html.insert(0, '<optgroup label="Yours"><option value="custom">My segmenter · {} parts · trained on {} object{}</option></optgroup>'
                        .format(len(h["names"]), h["objects"], "" if h["objects"] == 1 else "s"))
        el.innerHTML = "".join(html)
        el.value = keep if keep in ids else DEFAULT[kind]
        model_info(kind)


def model_info(kind):
    mid = byid(SELECT[kind]).value
    if mid == "custom" and proj["head"]:
        h = proj["head"]
        byid(PREFIX[kind] + "-info").innerHTML = ("Trained by you in the Train tab: <b>" + esc(", ".join(h["names"])) + "</b><br>"
                                                 + '<span class="ok-t">● saved in your browser</span> · works on any object')
        return
    try:
        c = by_id(mid)
    except LookupError:
        byid(PREFIX[kind] + "-info").innerHTML = "Loading the model list…" if not catalog else ""
        return
    sc, what = score_of(mid)
    if mid in loaded:
        state = '<span class="ok-t">● in memory</span> · {:.1f}M parameters'.format(loaded[mid] / 1e6)
    elif c["url"] in stored:
        state = '<span class="ok-t">● saved in your browser</span>'
    else:
        state = "downloads " + size_txt(c) + " once, then stays in your browser"
    byid(PREFIX[kind] + "-info").innerHTML = ("Trained on <b>" + esc(ds_name(c["dataset"])) + "</b>"
                                            + (" · <b>" + sc + "</b> " + esc(what) if sc else "") + "<br>" + state)


def fill_inspect():
    el = byid("i-model")
    keep = el.value
    el.innerHTML = "".join('<option value="' + mid + '">' + esc(by_id(mid)["name"]) + " · " + esc(ds_name(by_id(mid)["dataset"]))
                           + "</option>" for mid in loaded)
    if keep in loaded:
        el.value = keep
    run_task(render_inspect())


async def render_inspect(*_):
    mid = byid("i-model").value
    if not mid or mid not in loaded:
        byid("i-body").innerHTML = '<tr><td colspan="4" class="mute">Run any demo first; every model you load shows up here.</td></tr>'
        byid("i-sum").innerText = ""
        return
    meta, _ = await compute("tensors", {"id": mid})
    byid("i-body").innerHTML = "".join('<tr><td>' + esc(k) + '</td><td class="num">' + esc(s) + "</td><td>" + esc(d)
                                       + '</td><td class="num">' + p + "</td></tr>" for k, s, d, p in meta["rows"])
    byid("i-sum").innerText = meta["summary"]


def render_tiles(kind):
    html = []
    cur = shape_of[kind]
    if files:
        html.append('<div class="tiles-h">Your files</div>')
        for f in files:
            on = " on" if cur == "u:" + f["id"] else ""
            html.append('<button class="tile wide' + on + '" data-shape="u:' + f["id"] + '" title="' + esc(f["name"])
                        + '">' + esc(label_of(f)) + "</button>")
        html.append('<div class="tiles-h">Examples</div>')
    for name in SHAPE_ORDER:
        if kind == "seg" and SHAPES[name][2] is None:
            continue
        on = " on" if cur == name else ""
        html.append('<button class="tile' + on + '" data-shape="' + name + '">' + nice(name) + "</button>")
    if kind != "seg":
        on = " on" if cur == "__bunny" else ""
        html.append('<button class="tile wide' + on + '" data-shape="__bunny" title="A real laser scan, downloaded from GitHub">'
                    "Real scan: Stanford bunny</button>")
    byid(PREFIX[kind] + "-shapes").innerHTML = "".join(html)
    render_ufile(kind)


def user_file(key):
    """A user file by its id ("u:<id>" as stored in shape_of, or the bare id)."""
    fid = key[2:] if key and key.startswith("u:") else key
    for f in files:
        if f["id"] == fid:
            return f
    return None


def label_of(f):
    """Display name; files that share a name get "(2)", "(3)"… in the order they were added."""
    same = [x for x in files if x["name"] == f["name"]]
    return f["name"] if len(same) < 2 else "{} ({})".format(f["name"], same.index(f) + 1)


def render_ufile(kind):
    """Settings card for the selected user file: up axis, category (segmentation), remove."""
    f = user_file(shape_of[kind]) if shape_of[kind].startswith("u:") else None
    box = byid(PREFIX[kind] + "-ufile")
    if f is None:
        box.innerHTML = ""
        return
    info = f.get("info") or ""
    up = "".join('<button data-up="' + a + '" class="' + ("on" if f["up"] == a else "") + '">' + lab + "</button>"
                 for a, lab in (("y", "Y is up"), ("z", "Z is up")))
    cat = ""
    if kind == "seg":
        opts = ('<option value="" disabled selected>Choose…</option>' if f["cat"] is None else "") + "".join(
            '<option value="' + str(i) + '"' + (" selected" if f["cat"] == i else "") + ">" + n + "</option>"
            for i, n in enumerate(SHAPENETPART))
        cat = ('<div class="lbl">What is it?</div><select data-cat="1">' + opts + "</select>"
               "<small>Part models only know these 16 categories.</small>")
    box.innerHTML = ('<div class="nm">' + esc(label_of(f)) + "</div>" + ("<small>" + esc(info) + "</small>" if info else "")
                     + '<div class="lbl">Orientation</div><div class="seg-ctl">' + up + "</div>" + cat
                     + '<div class="row2"><small>Saved in this browser</small><button class="link rm" data-rm-file="1">Remove</button></div>')


def on_ufile(kind):
    def h(ev):
        f = user_file(shape_of[kind])
        if f is None:
            return
        t = ev.target
        if ev.type == "change" and t.getAttribute("data-cat"):
            f["cat"] = int(t.value)
            f["cat_set"] = True
        elif ev.type == "click":
            b = t.closest("button")
            if b is None:
                return
            if b.getAttribute("data-up"):
                if f["up"] == b.getAttribute("data-up"):
                    return
                f["up"] = b.getAttribute("data-up")
            elif b.getAttribute("data-rm-file"):
                run_task(remove_file(f["id"]))
                return
            else:
                return
        else:
            return
        save_files_meta()
        render_ufile(kind)
        request(kind)
    return h


def on_tile(kind):
    def h(ev):
        t = ev.target.closest("button")
        if t is None or not t.getAttribute("data-shape"):
            return
        shape_of[kind] = t.getAttribute("data-shape")
        render_tiles(kind)
        request(kind)
    return h


def source(kind):
    """What the worker should run on: a preset shape, the bunny scan or one of the user's files."""
    v = shape_of[kind]
    if v.startswith("u:"):
        f = user_file(v)
        if f is None:
            raise LookupError("That file was removed. Pick another object.")
        return {"file": file_url(f["id"]), "cache": FILES_CACHE, "name": f["name"], "up": f["up"], "cat": f["cat"],
                "seed": seeds[kind] - 1}
    if v == "__bunny":
        return {"bunny": 1}
    return {"shape": v, "seed": seeds[kind]}


# ------------------------------------------------------------------------------------------ plotting
LAYOUT = None


def plot(div, traces):
    global LAYOUT
    if LAYOUT is None:
        ax = {"visible": False, "range": [-1.05, 1.05]}
        LAYOUT = js.JSON.parse(json.dumps({
            "paper_bgcolor": "rgba(0,0,0,0)", "margin": {"l": 0, "r": 0, "t": 0, "b": 0}, "showlegend": False, "autosize": True,
            "uirevision": "keep",  # keep the user's camera between runs
            "scene": {"xaxis": ax, "yaxis": ax, "zaxis": ax, "aspectmode": "cube", "bgcolor": "rgba(0,0,0,0)",
                      "camera": {"eye": {"x": 1.45, "y": 1.15, "z": 0.85}}},
            "config": {"responsive": True, "displaylogo": False, "modeBarButtonsToRemove": ["toImage", "orbitRotation", "tableRotation"]}}))
    window.Plotly.react(div, traces, LAYOUT, LAYOUT.config)


def headline(kind, big, small=""):
    byid(PREFIX[kind] + "-head").innerHTML = '<div class="big">' + big + "</div>" + ('<div class="small2">' + small + "</div>" if small else "")


# ------------------------------------------------------------------------------------------ tasks
def request(kind):
    """Run a demo; if one is already running, run the latest request right after it (no double runs)."""
    if work["on"]:
        work["next"] = kind
        return
    work["on"] = True  # set synchronously: two clicks in the same tick must not start two runs
    run_task(_drive(kind))


async def _drive(kind):
    try:
        while kind:
            work["next"] = None
            await RUNNERS[kind]()
            kind = work["next"]
    finally:
        work["on"] = False


def what(src, label):
    return label if "shape" not in src else nice(label)


async def run_classify(*_):
    while not catalog:
        await asyncio.sleep(0.1)
    mid = byid("c-model").value
    c = by_id(mid)
    await ensure_model(mid)
    set_busy(True)
    try:
        src = source("classify")
        status(c["name"] + " is looking at the " + ("file" if "file" in src else "object") + "…")
        r, fig = await compute("classify", {"id": mid, "src": src})
        best, conf = r["top"][0][0], r["top"][0][1] * 100
        expect = r["expect"]
        verdict = ""
        if expect:
            e = esc(expect.replace("_", " "))
            verdict = ('<div class="verdict good">Correct: this is a ' + e + ".</div>" if best == expect else
                       '<div class="verdict bad">Wrong: this is a ' + e + ". Try Vary, or another model.</div>")
        elif not r["user"] and not r["real"] and r["n_classes"] == 15:
            verdict = ('<div class="verdict info">This model only knows 15 indoor objects (ScanObjectNN) and none of them is a '
                       + esc(r["label"]) + ", so it can only make its best guess.</div>")
        explain = []
        if r["critical"] is not None:
            explain.append("<p><b>Bright points</b> are the {} “critical points” that win the network's max-pool. ".format(r["critical"])
                           + "They alone decide the answer; the dark ones could be deleted without changing it.</p>")
        if r["centers"] is not None:
            explain.append("<p><b>Orange dots</b> are the {} ".format(r["centers"]) + (
                "patch centers: the transformer sees one token per patch.</p>" if r["patches"] else "points its deepest layer is centered on.</p>"))
        plot("c-plot", fig)
        headline("classify", esc(cap(best.replace("_", " "))) + " <span style='opacity:.6;font-weight:500'>{:.0f}%</span>".format(conf),
                 esc(c["name"]) + " · {:.1f} s".format(r["dt"]))
        bars = []
        for j, (name, p) in enumerate(r["top"]):
            bars.append('<div class="pred' + (" top" if j == 0 else "") + '"><div class="lab"><span>' + esc(name.replace("_", " "))
                        + "</span><span>{:.1f}%</span></div>".format(p * 100)
                        + '<div class="bar"><i style="width:{:.1f}%"></i></div></div>'.format(max(p * 100, 0.5)))
        byid("c-out").innerHTML = (verdict + "<h4>Top 5 guesses</h4>" + "".join(bars)
                                   + ('<div class="explain">' + "".join(explain) + "<p>Drag to rotate, scroll to zoom.</p></div>" if explain else ""))
        status(what(src, r["label"]) + ": " + best.replace("_", " ") + " ({:.0f}% sure) · {:.1f} s".format(conf, r["dt"]))
    finally:
        set_busy(False)
        model_info("classify")


async def run_mae(*_):
    while not catalog:
        await asyncio.sleep(0.1)
    mid = byid("m-model").value
    await ensure_model(mid)
    set_busy(True)
    try:
        src = source("mae")
        status("Hiding patches and asking the decoder to fill them in…")
        r, fig = await compute("reconstruct", {"id": mid, "src": src, "ratio": float(byid("m-ratio").value),
                                               "kind": mask_kind["v"], "seed": seeds["mae"]})
        plot("m-plot", fig)
        err, base, hid, tot = r["err"], r["base"], r["hidden"], r["total"]
        headline("mae", "{} of {} patches rebuilt".format(hid, tot),
                 "error {:.2f} · {:.0f}× better than a lazy guess".format(err, base / max(err, 1e-9)))
        byid("m-out").innerHTML = (
            '<h4>How good is the guess?</h4><div class="kv"><span>Hidden patches</span><b>{} of {}</b>'.format(hid, tot)
            + "<span>Model error</span><b>{:.2f}</b><span>Lazy guess error</span><b>{:.2f}</b></div>".format(err, base)
            + '<div class="bar" style="margin-top:10px" title="model error relative to a lazy guess"><i style="width:{:.1f}%;background:var(--orange)"></i></div>'.format(min(100, err / base * 100))
            + '<div class="explain"><p>Error is the Chamfer distance ×1000 between the hidden patches and the model\'s guess. Lower is better.</p>'
            "<p>The “lazy guess” puts every hidden point at its patch center: it knows where the patch is, but not its shape.</p>"
            "<p>Try <b>Top half</b> with 70%: the model has to invent a whole chair back from the legs and seat.</p></div>")
        status(what(src, r["label"]) + ": reconstruction error {:.2f} vs {:.2f} for a lazy guess · {:.1f} s".format(err, base, r["dt"]))
    finally:
        set_busy(False)
        model_info("mae")


def cat_picker(cur):
    """The 16 ShapeNetPart categories as buttons (the part models only know these)."""
    return '<div class="cats">' + "".join(
        '<button class="cat' + (" on" if i == cur else "") + '" data-pick-cat="' + str(i) + '">' + esc(n) + "</button>"
        for i, n in enumerate(SHAPENETPART)) + "</div>"


async def ask_category(f, src):
    """A user file with no category yet: show the object and let the user say what it is. Nothing is assumed."""
    status("What is " + label_of(f) + "? Pick its category to segment it.")
    set_busy(True)
    try:
        _, fig = await compute("preview", {"src": src})
    finally:
        set_busy(False)
    plot("s-plot", fig)
    headline("seg", "What is " + esc(f["name"]) + "?", "Pick its category on the right, then it gets segmented")
    byid("s-out").innerHTML = ("<h4>What is this object?</h4>"
                               '<p class="ask">Part models are trained on 16 kinds of object and must be told which one they are '
                               "looking at, because the parts differ (wings and tail for an airplane, seat and legs for a chair). "
                               "Pick the closest:</p>" + cat_picker(None))


def on_pick_cat(ev):
    b = ev.target.closest("button")
    if b is None or b.getAttribute("data-pick-cat") is None:
        return
    f = user_file(shape_of["seg"])
    if f is None:
        return
    f["cat"] = int(b.getAttribute("data-pick-cat"))
    f["cat_set"] = True
    save_files_meta()
    render_ufile("seg")
    request("seg")


async def run_seg(*_):
    while not catalog:
        await asyncio.sleep(0.1)
    mid = byid("s-model").value
    if mid == "custom":
        await run_custom_seg()
        return
    c = by_id(mid)
    src = source("seg")
    f = user_file(shape_of["seg"]) if "file" in src else None
    if f is not None and f["cat"] is None:  # (the custom segmenter is handled above: it needs no category)
        await ask_category(f, src)
        return
    await ensure_model(mid)
    set_busy(True)
    try:
        status(c["name"] + " is labeling every point…")
        r, fig = await compute("partseg", {"id": mid, "src": src})
        plot("s-plot", fig)
        cat, n = r["category"], r["n"]
        found = sum(1 for _, k in r["parts"] if k > 0)
        nparts = "{} part{} found".format(found, "" if found == 1 else "s")
        note = ""
        if r["user"]:  # the user's file: say what it was treated as, and how to change that
            headline("seg", esc(r["label"]) + ": " + nparts,
                     "segmented as a " + esc(cat.lower()) + " · " + esc(c["name"]) + " · {:.1f} s".format(r["dt"]))
            why = "your choice" if f.get("cat_set") else "guessed from the file name"
            note = ("<h4>Segmented as</h4>" + '<p class="ask">' + esc(cat) + " (" + why + "). Something else? Pick it:</p>"
                    + cat_picker(f["cat"]))
        else:
            headline("seg", esc(cat) + ": " + nparts, esc(c["name"]) + " · {:.1f} s".format(r["dt"]))
        rows = []
        for i, (name, k) in enumerate(r["parts"]):
            share = k / max(n, 1) * 100
            rows.append('<div class="pred"><div class="lab"><span><i class="swatch" style="background:' + PAL[i % 8] + '"></i>' + esc(name)
                        + "</span><span>{:.0f}%</span></div>".format(share)
                        + '<div class="bar"><i style="width:{:.1f}%;background:'.format(share) + PAL[i % 8] + '"></i></div></div>')
        heading = ("Parts, read as a " + esc(cat.lower())) if r["user"] else ("Parts of a " + esc(cat.lower()))
        byid("s-out").innerHTML = ("<h4>" + heading + "</h4>" + "".join(rows) + note
                                   + '<div class="explain"><p>The bars show the share of points given each label. The model is told the category ('
                                   + esc(cat) + ") and then labels all {} points.</p></div>".format(n))
        status(what(src, r["label"]) + ": " + nparts + " · {:.1f} s".format(r["dt"]))
    finally:
        set_busy(False)
        model_info("seg")


RUNNERS = {"classify": run_classify, "mae": run_mae, "seg": run_seg}


# ------------------------------------------------------------------------------------------ train your own segmenter
# The user paints parts on their own files (2048 fixed points per object); the worker trains a small head on frozen
# Point-MAE features (py/segtrain.py). Labels: localStorage, one compact string per file. Trained head: Cache Storage.
PRETRAIN = "point-mae-base.pretrain.yatian-pang"
PROJ_KEY = "pcp-segmenter-v1"
LAB_KEY = "pcp-seglab:"
HEAD_URL = "https://user-files.local/__segmenter__/head.pkl"
UNPAINTED = "#3a4352"
MAX_PARTS = 8
proj = {"parts": [{"name": "Part 1", "color": PAL[0]}, {"name": "Part 2", "color": PAL[1]}], "head": None}
tstate = {"obj": None, "pts": None, "lab": None, "part": 0, "mode": "brush", "undo": [], "vis": None, "cam": None,
          "training": None, "wired": False}


def save_proj():
    try:
        localStorage.setItem(PROJ_KEY, json.dumps(proj))
    except Exception as e:
        window.console.warn(str(e))


def load_proj():
    try:
        d = json.loads(localStorage.getItem(PROJ_KEY) or "null")
        if d and d.get("parts"):
            proj["parts"], proj["head"] = d["parts"], d.get("head")
    except Exception as e:
        window.console.warn(str(e))


def enc_labels(lab):
    return "".join("." if v < 0 else chr(97 + v) for v in lab)


def get_labels(fid):
    s = localStorage.getItem(LAB_KEY + fid)
    return None if not s else [-1 if ch == "." else ord(ch) - 97 for ch in s]


def put_labels(fid, lab):
    try:
        localStorage.setItem(LAB_KEY + fid, enc_labels(lab))
    except Exception as e:
        status("Error: Could not save the labels (" + str(e) + ")")


def painted(fid):
    s = localStorage.getItem(LAB_KEY + fid)
    return 0 if not s else len(s) - s.count(".")


def file_src(f):
    return {"file": file_url(f["id"]), "cache": FILES_CACHE, "name": f["name"], "up": f["up"], "seed": 0}


def part_color(i):
    return UNPAINTED if i < 0 or i >= len(proj["parts"]) else proj["parts"][i]["color"]


def render_parts():
    rows = []
    for i, p in enumerate(proj["parts"]):
        rows.append('<div class="prow' + (" on" if tstate["part"] == i else "") + '" data-part="' + str(i) + '"><i class="sw" style="background:'
                    + p["color"] + '"></i><input value="' + esc(p["name"]) + '" data-name="' + str(i) + '" aria-label="Part name">'
                    + '<button class="x" data-rmpart="' + str(i) + '" title="Remove this part (its paint is cleared)">×</button></div>')
    rows.append('<div class="prow erase' + (" on" if tstate["part"] == -1 else "") + '" data-part="-1"><i class="sw"></i><span>Eraser</span></div>')
    byid("t-parts").innerHTML = "".join(rows)
    byid("t-addpart").style.visibility = "visible" if len(proj["parts"]) < MAX_PARTS else "hidden"


def render_objs():
    update_hub()
    if not files:
        byid("t-objs").innerHTML = '<p class="mute small">No files yet. Drop your .obj files anywhere on this page.</p>'
        return
    rows = []
    for f in files:
        k = painted(f["id"])
        pct = round(k * 100 / 2048)  # same rounding as the panel on the right
        rows.append('<div class="orow' + (" on" if tstate["obj"] == f["id"] else "") + '" data-obj="' + f["id"] + '" title="' + esc(f["name"])
                    + '"><span class="nm">' + esc(label_of(f)) + '</span><span class="pc' + (" done" if pct >= 90 else "") + '">'
                    + (("{}%".format(pct) if pct else "<1%") if k else "–") + '</span><button class="x" data-rmobj="' + f["id"]
                    + '" title="Remove this file and its paint from the project">×</button></div>')
    byid("t-objs").innerHTML = "".join(rows)


def update_hub():
    """The Train card and the "Your files" box on Home reflect what is stored in this browser."""
    h = proj["head"]
    n = len(files)
    nf = "{} file{} saved".format(n, "" if n == 1 else "s") if n else "No files yet"
    byid("meta-train").innerText = ("Your segmenter · {} parts · trained on {} objects".format(len(h["names"]), h["objects"]) if h
                                    else "Not trained yet") + " · " + nf
    if n:
        byid("hub-files").innerText = (nf + " in this browser: " + ", ".join(label_of(f) for f in files[:4])
                                       + (" and {} more".format(n - 4) if n > 4 else "") + ". Remove them from any tab, or add more by dropping them anywhere.")


def counts(lab):
    c = [0] * (len(proj["parts"]) + 1)
    for v in lab:
        c[v if v >= 0 else -1] += 1
    return c


def render_tout():
    html = []
    lab = tstate["lab"]
    if lab is not None:
        c = counts(lab)
        n = len(lab)
        html.append("<h4>" + esc(label_of(user_file(tstate["obj"]))) + "</h4>")
        for i, p in enumerate(proj["parts"]):
            share = c[i] * 100 / n
            html.append('<div class="pred"><div class="lab"><span><i class="swatch" style="background:' + p["color"] + '"></i>' + esc(p["name"])
                        + "</span><span>{:.0f}%</span></div>".format(share)
                        + '<div class="bar"><i style="width:{:.1f}%;background:'.format(share) + p["color"] + '"></i></div></div>')
        html.append('<p class="mute small">{:.0f}% not painted yet. Unpainted points are simply not used for training.</p>'.format(c[-1] * 100 / n))
    tr = tstate["training"]
    html.append("<h4>Segmenter</h4>")
    if tr:
        html.append('<div class="trainbox"><b>' + esc(tr["phase"]) + "</b>" + ("<br>" + tr["detail"] if tr.get("detail") else "") + "</div>")
    elif proj["head"]:
        h = proj["head"]
        stale = [p["name"] for p in proj["parts"]] != h["names"]
        acc = "{:.1f}%".format(h["val"] * 100) if h.get("val") is not None else "–"
        html.append('<div class="trainbox ok"><b>Trained</b> on {} object{}: <b>{}</b> of held-out points correct'.format(
            h["objects"], "" if h["objects"] == 1 else "s", acc) + "<br><small>" + esc(h["split"]) + "</small></div>"
            + ('<p class="ask">Parts changed since training: train again to use them.</p>' if stale else "")
            + '<div class="btnrow"><button class="act" data-prepaint="1"' + ("" if lab is not None else " disabled") + '>Pre-paint this object</button>'
            '<button class="act" data-goseg="1">Open in Segment</button></div>'
            '<button class="act dl" data-export="1" title="One .pkl file: the trained head, its part names and colors, and how its '
            'features are computed">Download segmenter</button>')
    else:
        html.append('<p class="ask">Paint at least two parts on one or more objects, then press <b>Train segmenter</b>. '
                    "Training happens in this browser tab and takes about a minute.</p>")
    html.append('<div class="explain"><p><b>View</b>: drag to rotate, scroll to zoom. Turn the object to the side you want to paint.</p>'
                "<p><b>Brush</b>: the view locks; click or drag to paint the points facing you within the brush size.</p>"
                "<p><b>Lasso</b>: the view locks; draw around points to paint them. Points on the far side are dimmed and never painted.</p>"
                "<p>Fastest workflow: paint two or three objects fully, train, then press <b>Pre-paint this object</b> on the next one and only fix "
                "the mistakes. Retrain as you go.</p>"
                "<p>How it works: the pretrained Point-MAE encoder stays frozen and describes every point; a small network learns your "
                "parts from those descriptions.</p></div>")
    byid("t-out").innerHTML = "".join(html)
    update_hub()


LOCKED = ("brush", "lasso")
HINT = {"view": "View: drag to rotate, scroll to zoom. Pick Brush or Lasso to paint; the view locks while you paint.",
        "brush": "Brush, view locked: click or drag over the object to paint the points facing you. Use View to turn it.",
        "lasso": "Lasso, view locked: draw around the points you want to paint. Use View to turn it."}
stroke = {"down": False, "open": False, "last": None, "dirty": False}


def train_layout3d():
    ax = {"visible": False, "range": [-1.05, 1.05], "showspikes": False}
    return {"paper_bgcolor": "rgba(0,0,0,0)", "margin": {"l": 0, "r": 0, "t": 0, "b": 0}, "showlegend": False, "autosize": True,
            "hovermode": False, "uirevision": tstate["obj"] or "none",
            "scene": {"xaxis": ax, "yaxis": ax, "zaxis": ax, "aspectmode": "cube", "bgcolor": "rgba(0,0,0,0)", "dragmode": "orbit",
                      "camera": tstate["cam"] or {"eye": {"x": 1.45, "y": 1.15, "z": 0.85}}}}


def js_of(o):
    return js.JSON.parse(json.dumps(o))


def draw_train():
    pts, lab = tstate["pts"], tstate["lab"]
    if pts is None:
        return
    mode = tstate["mode"]
    byid("t-wrap").className = "stage has-bar mode-" + mode
    if mode in LOCKED and tstate["vis"] is not None:
        # locked: the frozen view, same points at the same pixels as the 3D view (op_project); nothing can move it.
        # The back side is dimmed and can't be painted. SVG scatter: Plotly's WebGL lasso breaks on these traces.
        front, back, px, py, W, H = tstate["vis"]
        trace = [{"type": "scatter", "mode": "markers", "x": [px[i] for i in back], "y": [py[i] for i in back], "hoverinfo": "skip",
                  "marker": {"size": 3, "color": [part_color(lab[i]) for i in back], "opacity": 0.2},
                  "selected": {"marker": {"opacity": 0.2}}, "unselected": {"marker": {"opacity": 0.2}}},
                 {"type": "scatter", "mode": "markers", "x": [px[i] for i in front], "y": [py[i] for i in front],
                  "hoverinfo": "none",  # "skip" would also exclude these points from the lasso
                  "marker": {"size": 4, "color": [part_color(lab[i]) for i in front]},
                  "selected": {"marker": {"opacity": 1}}, "unselected": {"marker": {"opacity": 1}}}]
        lay = {"paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)", "margin": {"l": 0, "r": 0, "t": 0, "b": 0},
               "showlegend": False, "autosize": True, "dragmode": "lasso" if mode == "lasso" else False,
               "hovermode": "closest" if mode == "lasso" else False,  # Plotly's lasso needs hover data; no tooltip is shown
               "selections": [], "xaxis": {"visible": False, "fixedrange": True, "range": [0, W]},
               "yaxis": {"visible": False, "fixedrange": True, "range": [H, 0]}, "datarevision": len(tstate["undo"])}
        cfg = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False, "responsive": False}
    else:
        trace = [{"type": "scatter3d", "mode": "markers", "x": [p[0] for p in pts], "y": [-p[2] for p in pts], "z": [p[1] for p in pts],
                  "hoverinfo": "skip", "marker": {"size": 3.2, "color": [part_color(v) for v in lab]}}]
        lay = train_layout3d()
        cfg = {"responsive": True, "displaylogo": False, "scrollZoom": True,
               "modeBarButtonsToRemove": ["toImage", "orbitRotation", "tableRotation", "hoverClosest3d"]}
    window.Plotly.react("t-plot", js_of(trace), js_of(lay), js_of(cfg))
    if not tstate["wired"]:
        tstate["wired"] = True
        gd = byid("t-plot")
        gd.on("plotly_selected", create_proxy(on_train_lasso))
        gd.addEventListener("pointerdown", create_proxy(on_brush_down))
        gd.addEventListener("pointermove", create_proxy(on_brush_move))
        window.addEventListener("pointerup", create_proxy(on_brush_up))
        window.addEventListener("pointercancel", create_proxy(on_brush_up))


def recolor():
    """Fast repaint while brushing: only the colors change."""
    lab = tstate["lab"]
    if tstate["mode"] == "brush" and tstate["vis"] is not None:
        front, back = tstate["vis"][0], tstate["vis"][1]
        window.Plotly.restyle("t-plot", js_of({"marker.color": [[part_color(lab[i]) for i in back], [part_color(lab[i]) for i in front]]}),
                              js_of([0, 1]))
    else:
        draw_train()


def paint(idxs, part):
    return paint_values([(i, part) for i in idxs])


def paint_values(pairs, merge=False):
    """Set (point, label) pairs. One undo step, or (merge=True, during a brush stroke) added to the stroke's step."""
    lab = tstate["lab"]
    changed = [(i, lab[i], v) for i, v in pairs if lab[i] != v]
    if not changed:
        return 0
    if merge and stroke["open"] and tstate["undo"]:
        tstate["undo"][-1].extend([(i, old) for i, old, _ in changed])
    else:
        tstate["undo"].append([(i, old) for i, old, _ in changed])
        del tstate["undo"][:-40]
        stroke["open"] = merge
    for i, _, v in changed:
        lab[i] = v
    if stroke["down"]:  # mid-stroke: just repaint; save and update the panels when the stroke ends
        stroke["dirty"] = True
        recolor()
    else:
        put_labels(tstate["obj"], lab)
        recolor()
        render_tout()
        render_objs()
    return len(changed)


def brush_at_pixel(x, y):
    """Paint around the visible point nearest the pointer (within 14 px)."""
    front, _, px, py, _, _ = tstate["vis"]
    best, bd = -1, 14.0 * 14.0
    for i in front:
        d = (px[i] - x) ** 2 + (py[i] - y) ** 2
        if d < bd:
            best, bd = i, d
    if best < 0:
        return
    pts = tstate["pts"]
    p = pts[best]
    r = float(byid("t-radius").value)
    r2 = r * r
    paint_values([(j, tstate["part"]) for j in front
                  if (pts[j][0] - p[0]) ** 2 + (pts[j][1] - p[1]) ** 2 + (pts[j][2] - p[2]) ** 2 <= r2], merge=True)


def pointer_xy(ev):
    rect = byid("t-plot").getBoundingClientRect()
    return ev.clientX - rect.left, ev.clientY - rect.top


def on_brush_down(ev):
    if tstate["mode"] != "brush" or tstate["vis"] is None or ev.button != 0:
        return
    ev.preventDefault()
    stroke.update(down=True, open=False, dirty=False)
    x, y = pointer_xy(ev)
    stroke["last"] = (x, y)
    brush_at_pixel(x, y)


def on_brush_move(ev):
    if not stroke["down"] or tstate["mode"] != "brush":
        return
    x, y = pointer_xy(ev)
    lx, ly = stroke["last"]
    if (x - lx) ** 2 + (y - ly) ** 2 < 16:  # every 4 px
        return
    stroke["last"] = (x, y)
    brush_at_pixel(x, y)


def on_brush_up(ev):
    if not stroke["down"]:
        return
    stroke.update(down=False, open=False)
    if stroke["dirty"] and tstate["lab"] is not None:
        stroke["dirty"] = False
        put_labels(tstate["obj"], tstate["lab"])
        render_tout()
        render_objs()


def on_train_lasso(ev):
    if tstate["mode"] != "lasso" or ev is None or tstate["vis"] is None:
        return
    front = tstate["vis"][0]
    sel = [front[int(p.pointIndex)] for p in ev.points if int(p.curveNumber) == 1]  # trace 1 = points facing you
    if sel:
        paint(sel, tstate["part"])
    else:
        draw_train()  # clear the lasso outline


async def open_obj(fid):
    f = user_file(fid)
    if f is None:
        return
    set_busy(True)
    status("Opening " + label_of(f) + "…")
    try:
        meta, _ = await compute("label_view", {"src": file_src(f)})
    finally:
        set_busy(False)
    tstate.update(obj=fid, pts=meta["pts"], undo=[], vis=None, cam=None, mode="view")
    lab = get_labels(fid)
    tstate["lab"] = lab if lab is not None and len(lab) == len(meta["pts"]) else [-1] * len(meta["pts"])
    set_mode_buttons()
    draw_train()
    render_objs()
    render_tout()
    status(label_of(f) + ". " + HINT["view"])


def set_mode_buttons():
    for b in document.querySelectorAll("#t-mode button"):
        b.classList.toggle("on", b.getAttribute("data-mode") == tstate["mode"])
    byid("t-size").style.visibility = "visible" if tstate["mode"] == "brush" else "hidden"  # keeps its space: nothing shifts


async def lock_view():
    """Freeze what the 3D view shows right now: the screen pixel of every point and which ones face the camera."""
    gd = byid("t-plot")
    scene = gd._fullLayout.scene
    tstate["cam"] = json.loads(js.JSON.stringify(scene.camera))  # restored when going back to View
    cp = scene._scene.glplot.cameraParams
    arr = lambda v: json.loads(js.JSON.stringify(js.Array["from"](v)))
    W, H = gd.clientWidth, gd.clientHeight
    meta, _ = await compute("project", {"src": file_src(user_file(tstate["obj"])), "view": arr(cp.view), "projection": arr(cp.projection),
                                        "model": arr(cp.model), "scale": arr(scene._scene.dataScale), "width": W, "height": H})
    front = [i for i, v in enumerate(meta["vis"]) if v]
    back = [i for i, v in enumerate(meta["vis"]) if not v]
    tstate["vis"] = (front, back, meta["x"], meta["y"], W, H)


async def set_mode(mode):
    if tstate["pts"] is None or mode == tstate["mode"]:
        return
    if mode in LOCKED and tstate["mode"] == "view":  # from View: freeze the current view (Brush <-> Lasso keep it)
        await lock_view()
    if mode == "view":
        tstate["vis"] = None
    tstate["mode"] = mode
    set_mode_buttons()
    draw_train()
    status(HINT[mode])


async def relock():
    """The stage changed size while locked: unfreeze, let Plotly lay out the 3D view at the new size, freeze again."""
    mode = tstate["mode"]
    if mode not in LOCKED or tstate["pts"] is None:
        return
    tstate.update(mode="view", vis=None)
    draw_train()
    await asyncio.sleep(0.15)
    await lock_view()
    tstate["mode"] = mode
    draw_train()


resize_job = {"n": 0}


def on_resize(_):
    resize_job["n"] += 1
    n = resize_job["n"]

    async def later():
        await asyncio.sleep(0.25)
        if n == resize_job["n"]:
            await relock()
    run_task(later())


def on_tmode(ev):
    b = ev.target.closest("button")
    if b is not None and b.getAttribute("data-mode"):
        run_task(set_mode(b.getAttribute("data-mode")))


def on_tparts(ev):
    t = ev.target
    rm = t.closest("button")
    if rm is not None and rm.getAttribute("data-rmpart") is not None:
        remove_part(int(rm.getAttribute("data-rmpart")))
        return
    row = t.closest(".prow")
    if row is not None:
        tstate["part"] = int(row.getAttribute("data-part"))
        for r in document.querySelectorAll("#t-parts .prow"):
            r.classList.toggle("on", r.getAttribute("data-part") == str(tstate["part"]))


def on_tparts_rename(ev):
    t = ev.target
    if t.getAttribute("data-name") is not None:
        i = int(t.getAttribute("data-name"))
        proj["parts"][i]["name"] = t.value.strip() or "Part {}".format(i + 1)
        save_proj()
        render_tout()


def add_part(_):
    if len(proj["parts"]) >= MAX_PARTS:
        return
    used = [p["color"] for p in proj["parts"]]
    color = [c for c in PAL if c not in used][0]
    proj["parts"].append({"name": "Part {}".format(len(proj["parts"]) + 1), "color": color})
    tstate["part"] = len(proj["parts"]) - 1
    save_proj()
    render_parts()
    render_tout()


def remove_part(i):
    if len(proj["parts"]) <= 2:
        status("A segmenter needs at least two parts.")
        return
    del proj["parts"][i]
    for f in files:  # shift every file's labels: the removed part becomes unpainted
        lab = get_labels(f["id"])
        if lab is not None:
            put_labels(f["id"], [-1 if v == i else v - 1 if v > i else v for v in lab])
    if tstate["lab"] is not None:
        tstate["lab"] = get_labels(tstate["obj"]) or tstate["lab"]
    tstate["part"] = min(tstate["part"], len(proj["parts"]) - 1)
    tstate["undo"] = []
    save_proj()
    render_parts()
    render_objs()
    render_tout()
    draw_train()


def on_tobjs(ev):
    rm = ev.target.closest("[data-rmobj]")
    if rm is not None:
        f = user_file(rm.getAttribute("data-rmobj"))
        if f is not None and (not painted(f["id"]) or window.confirm("Remove " + label_of(f) + " and the paint on it?")):
            run_task(remove_file(f["id"]))
        return
    row = ev.target.closest("[data-obj]")
    if row is not None and row.getAttribute("data-obj") != tstate["obj"]:
        run_task(open_obj(row.getAttribute("data-obj")))


def undo(_):
    if not tstate["undo"]:
        return
    for i, v in tstate["undo"].pop():
        tstate["lab"][i] = v
    put_labels(tstate["obj"], tstate["lab"])
    draw_train()
    render_tout()
    render_objs()


def fill_rest(_):
    if tstate["lab"] is None or tstate["part"] < 0:
        return
    paint([i for i, v in enumerate(tstate["lab"]) if v < 0], tstate["part"])


def clear_obj(_):
    if tstate["lab"] is not None:
        paint(list(range(len(tstate["lab"]))), -1)


async def prepaint():
    """Let the current segmenter paint the unpainted points of this object; the user then fixes the mistakes."""
    if tstate["lab"] is None:
        return
    h = proj["head"]
    if not h:
        status("Train a segmenter first; then it can pre-paint new objects for you.")
        return
    await ensure_model(PRETRAIN)
    set_busy(True)
    status("Pre-painting " + label_of(user_file(tstate["obj"])) + " with your segmenter…")
    try:
        meta, _ = await compute("custom_seg", {"src": file_src(user_file(tstate["obj"])), "enc": PRETRAIN, "head": HEAD_URL,
                                               "cache": FILES_CACHE, "names": h["names"], "colors": h["colors"], "labels": True})
    finally:
        set_busy(False)
    n_now, pred = len(proj["parts"]), meta["labels"]
    k = paint_values([(i, pred[i]) for i, v in enumerate(tstate["lab"]) if v < 0 and pred[i] < n_now])  # keeps your own paint
    status("Pre-painted {} points. Fix any mistakes with the brush or lasso (Undo reverts the pre-paint).".format(k))


def set_training(phase, detail=""):
    tstate["training"] = {"phase": phase, "detail": detail} if phase else None
    render_tout()


async def run_training():
    names = [p["name"] for p in proj["parts"]]
    objs = [f for f in files if painted(f["id"]) > 0]
    used = set()
    for f in objs:
        for v in get_labels(f["id"]) or []:
            if v >= 0:
                used.add(v)
    if len(used) < 2:
        status("Paint at least two different parts first (they can be on different objects).")
        return
    byid("t-train").disabled = True
    try:
        set_training("Getting Point-MAE ready…")
        await ensure_model(PRETRAIN)
        set_busy(True)
        set_training("Loading the training library…", "scikit-learn, about 30 MB the first time, then from the browser cache")
        status("Preparing training…")
        await compute("train_start", {"n_parts": len(names)})
        for k, f in enumerate(objs):
            set_training("Reading your objects ({}/{})".format(k + 1, len(objs)), esc(label_of(f)))
            status("Point-MAE is describing every point of " + label_of(f) + "…")
            progress((k + 1) / (len(objs) + 1) * 0.4)
            await compute("train_add", {"src": file_src(f), "labels": get_labels(f["id"]), "obj": k, "enc": PRETRAIN})
        split, _ = await compute("train_prepare", {})
        best, since, last, max_epochs = -1.0, 0, None, 30
        for ep in range(max_epochs):
            r, _ = await compute("train_step", {"epochs": 1})
            last = r
            val = r["val_acc"]
            score = val if val is not None else r["train_acc"]
            if score > best + 0.002:
                best, since = score, 0
            else:
                since += 1
            progress(0.4 + 0.6 * (ep + 1) / max_epochs)
            set_training("Training: epoch {}".format(r["epoch"]),
                         "held-out points correct: <b>{:.1f}%</b> (best {:.1f}%)".format((val if val is not None else 0) * 100, best * 100)
                         + "<br><small>{} training points · {}</small>".format(split["train"], esc(split["split"])))
            status("Training your segmenter: epoch {} · {:.1f}% correct on held-out points".format(r["epoch"], score * 100))
            if since >= 4 and ep >= 5:  # stopped improving
                break
        await compute("train_finish", {"url": HEAD_URL, "cache": FILES_CACHE})
        proj["head"] = {"names": names, "colors": [p["color"] for p in proj["parts"]], "val": last["val_acc"],
                        "split": split["split"], "objects": len(objs), "points": split["train"]}
        save_proj()
        fill_model_selects()
        status("Your segmenter is trained. Try Pre-paint on a new object, or use it in the Segment tab.")
    finally:
        set_training(None)
        set_busy(False)
        progress(None)
        byid("t-train").disabled = False


def on_tout(ev):
    b = ev.target.closest("button")
    if b is None:
        return
    if b.getAttribute("data-goseg"):
        go("seg", "custom")
    elif b.getAttribute("data-prepaint"):
        run_task(prepaint())
    elif b.getAttribute("data-export"):
        run_task(export_head())


EXPORT_URL = "https://user-files.local/__segmenter__/export.pkl"


async def revoke_later(url):
    await asyncio.sleep(60)  # the browser has long started the download by then
    window.URL.revokeObjectURL(url)


async def export_head():
    """Save the trained segmenter as a file: the worker packs head + metadata, the browser downloads it."""
    h = proj["head"]
    if not h:
        return
    set_busy(True)
    status("Packing your segmenter…")
    try:
        meta = {k: h[k] for k in ("names", "colors", "val", "split", "objects", "points") if k in h}
        meta["val_acc"] = meta.pop("val", None)
        meta["parts"] = meta.pop("names")
        r, _ = await compute("export_head", {"head": HEAD_URL, "out": EXPORT_URL, "cache": FILES_CACHE, "enc": PRETRAIN, "meta": meta})
        res = await (await caches.open(FILES_CACHE)).match(EXPORT_URL)
        url = window.URL.createObjectURL(await res.blob())
        a = document.createElement("a")
        a.href = url
        a.download = "segmenter-" + "-".join("".join(ch for ch in n.lower() if ch.isalpha() or ch.isdigit()) or "part" for n in h["names"])[:60] + ".pkl"
        document.body.appendChild(a)
        a.click()
        a.remove()
        await (await caches.open(FILES_CACHE)).delete(EXPORT_URL)
        run_task(revoke_later(url))
        status("Downloaded {} ({:.1f} MB). Load it in Python with pickle (needs scikit-learn).".format(a.download, r["bytes"] / 1e6))
    finally:
        set_busy(False)


async def run_custom_seg():
    h = proj["head"]
    if not h:
        raise LookupError("Train your segmenter first (Train tab).")
    src = source("seg")
    await ensure_model(PRETRAIN)
    set_busy(True)
    try:
        status("Your segmenter is labeling every point…")
        r, fig = await compute("custom_seg", {"src": src, "enc": PRETRAIN, "head": HEAD_URL, "cache": FILES_CACHE,
                                              "names": h["names"], "colors": h["colors"]})
        plot("s-plot", fig)
        n = r["n"]
        found = sum(1 for _, k in r["parts"] if k > 0)
        headline("seg", esc(what(src, r["label"])) + ": {} part{} found".format(found, "" if found == 1 else "s"),
                 "your segmenter · {:.1f} s".format(r["dt"]))
        rows = []
        for i, (name, k) in enumerate(r["parts"]):
            share = k / max(n, 1) * 100
            col = h["colors"][i % len(h["colors"])]
            rows.append('<div class="pred"><div class="lab"><span><i class="swatch" style="background:' + col + '"></i>' + esc(name)
                        + "</span><span>{:.0f}%</span></div>".format(share)
                        + '<div class="bar"><i style="width:{:.1f}%;background:'.format(share) + col + '"></i></div></div>')
        acc = "{:.1f}%".format(h["val"] * 100) if h.get("val") is not None else "–"
        byid("s-out").innerHTML = ("<h4>Your parts</h4>" + "".join(rows)
                                   + '<div class="explain"><p>Segmented by the model you trained in the Train tab on {} painted object{}. '
                                   .format(h["objects"], "" if h["objects"] == 1 else "s")
                                   + "In the check after training it got " + acc + " of points right (" + esc(h["split"]) + ").</p>"
                                   "<p>It only knows objects that look and are oriented like the ones you painted: a model trained on "
                                   "upright objects will mislabel one lying on its side (use the Y/Z-up switch).</p>"
                                   "<p>Wrong somewhere? Add this object in the Train tab, fix the paint and train again.</p></div>")
        status(what(src, r["label"]) + ": {} parts found · {:.1f} s".format(found, r["dt"]))
    finally:
        set_busy(False)
        model_info("seg")


def wire_train():
    on("t-parts", "click", on_tparts)
    on("t-parts", "change", on_tparts_rename)
    on("t-addpart", "click", add_part)
    on("t-objs", "click", on_tobjs)
    on("t-mode", "click", on_tmode)
    on("t-undo", "click", undo)
    on("t-fill", "click", fill_rest)
    on("t-clear", "click", clear_obj)
    on("t-train", "click", lambda e: run_task(run_training()))
    on("t-out", "click", on_tout)
    on("t-file", "change", on_file_input("t"))
    window.addEventListener("resize", create_proxy(on_resize))




# ------------------------------------------------------------------------------------------ wiring
# Hash routes: #/ (Home), #/recognize, #/complete, #/segment, #/train, #/models, #/weights. The tabs and the
# brand are plain links, so back/forward, reload, bookmarks and "open in new tab" all land on the right tab.
ROUTES = {"hub": "", "classify": "recognize", "mae": "complete", "seg": "segment", "train": "train",
          "library": "models", "inspect": "weights", "credits": "credits"}
TAB_OF = {v: k for k, v in ROUTES.items()}
TITLES = {"hub": "", "classify": "Recognize", "mae": "Complete", "seg": "Segment", "train": "Train",
          "library": "Models", "inspect": "Weights", "credits": "Credits"}


def tab_from_hash():
    h = str(window.location.hash or "").lstrip("#").strip("/").split("/")[0].split("?")[0].lower()
    return TAB_OF.get(h, "hub")


shown = set()  # demo tabs that have run once; any way of opening one (nav, link, address) starts it the first time


def show_tab(t):
    if t in PREFIX and t not in shown:
        shown.add(t)
        request(t)
    for b in document.querySelectorAll("#tabs [data-tab]"):
        b.classList.toggle("on", b.getAttribute("data-tab") == t)
    for s in document.querySelectorAll("main > section"):
        s.classList.toggle("on", s.id == t)
    document.title = (TITLES[t] + " · " if TITLES[t] else "") + "Point Cloud Playground"
    if tab_from_hash() != t:  # shown from code (a card, a button): record it in the address bar and history
        window.location.hash = "/" + ROUTES[t]


def on_route(_):
    t = tab_from_hash()
    if t != current_tab():
        show_tab(t)


def new_variation(kind):
    def h(_):
        seeds[kind] += 1  # presets: new random proportions; meshes: a new random surface sampling
        if shape_of[kind] == "__bunny":
            shape_of[kind] = FIRST_SHAPE[kind]
            render_tiles(kind)
        request(kind)
    return h


def on_kind(ev):
    t = ev.target.closest("button")
    if t is None or not t.getAttribute("data-kind"):
        return
    mask_kind["v"] = t.getAttribute("data-kind")
    for b in document.querySelectorAll("#m-kinds button"):
        b.classList.toggle("on", b.getAttribute("data-kind") == mask_kind["v"])
    request("mae")


# ------------------------------------------------------------------------------------------ user files
def name_hint(name):
    """ShapeNetPart category suggested by a file name, or None."""
    n = name.lower()
    for words, i in CAT_WORDS:
        for w in words:
            if w in n:
                return i
    return None


def guess_cat(name, saved=None):
    """Category of a user file: the user's own pick, else a hint from the file name, else None (the user is asked)."""
    if saved and saved.get("cat_set"):
        return saved.get("cat")
    return name_hint(name)


def save_files_meta():
    try:
        localStorage.setItem(FILES_KEY, json.dumps([{"id": f["id"], "name": f["name"], "up": f["up"], "cat": f["cat"], "cat_set": bool(f.get("cat_set")), "info": f.get("info") or ""}
                                                    for f in files]))
    except Exception as e:
        window.console.warn(str(e))


def new_id():
    """Random id for a stored file: its name is only a label, so two files may share one."""
    try:
        return str(window.crypto.randomUUID())
    except Exception:  # randomUUID needs a secure context (https or localhost)
        return "{:x}{:08x}".format(int(js.Date.now()), int(js.Math.random() * 0xFFFFFFFF))


def file_url(fid):
    return "https://user-files.local/f/" + fid


async def load_files_meta():
    try:
        saved = json.loads(localStorage.getItem(FILES_KEY) or "[]")
    except Exception:
        saved = []
    cache = await caches.open(FILES_CACHE)
    keys = set()
    for r in await cache.keys():
        keys.add(r.url)
    moved = False
    for d in saved:  # files saved before ids existed were stored under their name: move them to an id
        if d.get("id"):
            continue
        d["id"], moved = new_id(), True
        old = "https://user-files.local/" + window.encodeURIComponent(d["name"])
        if old in keys:
            await cache.put(file_url(d["id"]), await cache.match(old))
            await cache.delete(old)
            keys.add(file_url(d["id"]))
        lab = localStorage.getItem(LAB_KEY + d["name"])
        if lab:
            localStorage.setItem(LAB_KEY + d["id"], lab)
        localStorage.removeItem(LAB_KEY + d["name"])
    files[:] = [{"id": d["id"], "name": d["name"], "up": d.get("up", "y"), "cat": guess_cat(d["name"], d), "cat_set": bool(d.get("cat_set")),
                 "info": d.get("info", "")} for d in saved if file_url(d["id"]) in keys]
    if moved:
        save_files_meta()
    for k in PREFIX:
        render_tiles(k)
    render_objs()


async def add_files(js_files):
    """Keep dropped / picked files in browser storage, check the worker can read them, select the first one and run."""
    picked = [js_files.item(i) for i in range(js_files.length)]  # FileList is live: copy it before awaiting
    first = None
    for jf in picked:
        name, ext = jf.name, ext_of(jf.name)
        if ext not in FILE_TYPES:
            status("Error: " + name + ": unsupported type ." + ext + ". Use .obj .ply .stl .off .glb .gltf .xyz .npy .pcd")
            continue
        if jf.size > 150e6:
            status("Error: {} is {:.0f} MB; please use a file under 150 MB".format(name, jf.size / 1e6))
            continue
        fid = new_id()
        url = file_url(fid)
        cache = await caches.open(FILES_CACHE)
        await cache.put(url, js.Response.new(jf))  # a File is a Blob: stored without copying it into Python
        set_busy(True)
        status("Reading " + name + "…")
        try:  # parse now, so a broken file is reported immediately and never kept
            meta, _ = await compute("read_file", {"file": url, "cache": FILES_CACHE, "name": name})
        except Exception as e:
            await cache.delete(url)
            status("Error: Could not read " + name + ": " + str(e))
            continue
        finally:
            set_busy(False)
        f = {"id": fid, "name": name, "up": "y", "cat": guess_cat(name), "info": meta["info"]}
        files.append(f)
        first = first or f
    save_files_meta()
    if first is None:
        return
    tab = current_tab()
    render_objs()
    if tab == "train":
        await open_obj(first["id"])
        return
    kind = tab if tab in PREFIX else "classify"
    for k in PREFIX:
        shape_of[k] = "u:" + first["id"]
        seeds[k] = 1
        render_tiles(k)
    shown.add(kind)
    show_tab(kind)
    request(kind)


async def remove_file(fid):
    f = user_file(fid)
    if f is None:
        return
    label = label_of(f)
    files[:] = [x for x in files if x["id"] != fid]
    await (await caches.open(FILES_CACHE)).delete(file_url(fid))
    save_files_meta()
    for k in PREFIX:
        if shape_of[k] == "u:" + fid:
            shape_of[k] = FIRST_SHAPE[k]
        render_tiles(k)
    localStorage.removeItem(LAB_KEY + fid)
    if tstate["obj"] == fid:
        tstate.update(obj=None, pts=None, lab=None, vis=None)
        window.Plotly.purge("t-plot")
        tstate["wired"] = False  # purge drops the plot's event handlers
    render_objs()
    render_tout()
    status("Removed " + label)
    if engine["w"] is not None:
        await compute("forget_file", {"file": file_url(fid)})


def current_tab():
    for s in document.querySelectorAll("main > section"):
        if s.classList.contains("on"):
            return s.id
    return "hub"


def on_file_input(pfx):
    def h(_):
        el = byid(pfx + "-file")
        if el.files.length:
            run_task(add_files(el.files))
            # clearing it lets the same file be picked again; add_files copied the list synchronously above
    return h


drag = {"depth": 0}


def has_files(ev):
    dt = ev.dataTransfer
    return dt is not None and bool(dt.types.includes("Files"))


def on_drag(ev):
    if not has_files(ev):
        return
    ev.preventDefault()  # without this the browser would open the file instead of handing it to the page
    if ev.type == "dragenter":
        drag["depth"] += 1
    elif ev.type == "dragleave":
        drag["depth"] = max(0, drag["depth"] - 1)
    document.body.classList.toggle("dragging", drag["depth"] > 0 or ev.type == "dragover")


def on_drop(ev):
    drag["depth"] = 0
    document.body.classList.remove("dragging")
    if not has_files(ev):
        return
    ev.preventDefault()
    run_task(add_files(ev.dataTransfer.files))


def on(el_id, ev, fn):
    byid(el_id).addEventListener(ev, create_proxy(fn))


def on_ratio(_):
    byid("m-ratio-v").innerText = "{}%".format(round(float(byid("m-ratio").value) * 100))


def wire():
    window.addEventListener("hashchange", create_proxy(on_route))
    on("hub-body", "click", on_hub_click)
    on("hub", "click", on_card_click)
    for i in ("q", "f-arch", "f-task", "f-run"):
        on(i, "input", render_hub)
    for kind, p in PREFIX.items():
        on(p + "-run", "click", (lambda k: lambda e: request(k))(kind))
        on(p + "-new", "click", new_variation(kind))
        on(p + "-shapes", "click", on_tile(kind))
        on(SELECT[kind], "change", (lambda k: lambda e: (model_info(k), request(k)))(kind))
        on(p + "-file", "change", on_file_input(p))
        on(p + "-ufile", "click", on_ufile(kind))
        on(p + "-ufile", "change", on_ufile(kind))
    on("m-kinds", "click", on_kind)
    on("s-out", "click", on_pick_cat)
    on("m-ratio", "input", on_ratio)
    on("m-ratio", "change", lambda e: request("mae"))
    on("i-model", "change", lambda e: run_task(render_inspect()))
    wire_train()
    for ev in ("dragenter", "dragover", "dragleave"):
        window.addEventListener(ev, create_proxy(on_drag))
    window.addEventListener("drop", create_proxy(on_drop))


async def boot():
    load_proj()
    wire()
    show_tab(tab_from_hash())
    render_parts()
    render_objs()
    render_tout()
    for k in PREFIX:
        render_tiles(k)
        model_info(k)
    fill_inspect()
    document.body.classList.add("ready")  # the UI is usable now; the compute engine keeps loading in the background
    run_task(start_engine())
    try:
        await load_files_meta()
    except Exception as e:  # storage disabled (private mode…): files still work for this visit
        window.console.warn(str(e))
    try:
        await load_catalog()
        if engine["w"] is not None:
            byid("pill").innerText = "● Ready · {} models run here".format(sum(1 for c in catalog if c["runnable"]))
        status("Ready. Pick a task to begin; models download once and stay in your browser.")
    except Exception as e:
        status("Error: Could not load the model list from Hugging Face (" + str(e) + "). Check your internet connection and reload.")
        byid("hub-stats").innerText = "The model list could not be loaded. The demos need a model, so please reload when you are online."


run_task(boot())
