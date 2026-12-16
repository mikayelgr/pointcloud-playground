"""Compute engine: runs in a background Web Worker (Pyodide + numpy, started by src/core/py.worker.ts), so the page
never freezes.

The page (React, src/) owns the UI, the downloads and browser storage. It calls `run_op(op, args_json)` and gets back
a JS object {meta: JSON string, fig: Plotly traces or null}. The traces are converted to JS here, so the big point
arrays go straight to Plotly. Weights and the user's files are read here directly from Cache Storage (the page stored
them there), so no large buffers cross between threads.
"""
import json
import time

import numpy as np
from js import URL, Blob, Object, Response, caches
from pyodide.ffi import to_js
from pyodide.http import pyfetch

import gallery
import nets
import pointmae
import segtrain
import shapes

SONN_OF = {"chair": "chair", "table": "table", "sofa": "sofa", "bed": "bed", "bookshelf": "shelf", "monitor": "display"}
PAL = ["#4e9cf5", "#f28b3c", "#3ccfa6", "#e5c04b", "#e2629a", "#9c8cf2", "#8bd450", "#f06a6a"]
HEAT = [[0, "#1e2a3b"], [0.45, "#3f7fd0"], [0.8, "#8cc4ff"], [1, "#ffd166"]]
DEPTH = [[0, "#2f5f9e"], [1, "#9fd0ff"]]

models = {}  # model id -> built model (kept for the whole visit)
parsed = {}  # (file url, seed) -> read_file() result, most recent last (bounded: a folder may hold hundreds of files)
PARSED_CACHE = 48
bunny = {}
views = {}  # source key -> the fixed 2048 points an object is labeled / segmented on
feats = {}  # source key -> frozen Point-MAE features of those points (float16), most recent last
train = {"trainer": None, "head": None, "head_url": None}
results = {}  # (file url, result key) -> a gallery segmentation of that file with one model (points, labels, names / colors), for export
thumbs = {}  # (file url, "preview" | "seg|<result key>") -> blob: URL of that gallery thumbnail
FEAT_CACHE = 40


# ------------------------------------------------------------------------------------------ storage
async def cached_bytes(cache_name, url):
    r = await (await caches.open(cache_name)).match(url)
    if r is None:
        raise LookupError(f"{url.rsplit('/', 1)[-1]} is not in browser storage")
    return bytes((await r.arrayBuffer()).to_py())


# ------------------------------------------------------------------------------------------ inputs
async def points_of(src):
    """src: {"shape", "seed"} | {"file": url, "name", "up", "cat", "seed"} | {"bunny": 1}  ->  (points, info dict)"""
    if "file" in src:
        key = (src["file"], src["seed"])
        r = parsed.pop(key, None)
        if r is None:
            r = shapes.read_file(src["name"], await cached_bytes(src["cache"], src["file"]), seed=src["seed"])
        parsed[key] = r  # (re)insert as most recent
        while len(parsed) > PARSED_CACHE:
            parsed.pop(next(iter(parsed)))
        pts, nrm = r["points"], r["normals"]
        if src.get("up") == "z":
            pts = shapes.z_to_y_up(pts)
            nrm = shapes.z_to_y_up(nrm) if nrm is not None else None
        return pts, {"normals": nrm, "modelnet": None, "snp": src.get("cat"), "user": True, "label": src["name"]}
    if "bunny" in src:
        if "pts" not in bunny:
            r = await pyfetch(shapes.REMOTE_BASE + shapes.REMOTE["Stanford bunny"])
            bunny["pts"] = shapes.load_file("bunny.obj", await r.bytes())
        return bunny["pts"], {"normals": None, "modelnet": None, "snp": None, "user": False, "label": "Stanford bunny", "real": True}
    name = src["shape"]
    g = shapes.generate(name, seed=src["seed"])
    return g["points"], {"normals": g["normals"], "modelnet": g["modelnet"], "snp": shapes.GENERATORS[name][3],
                         "user": False, "label": name}


# ------------------------------------------------------------------------------------------ plot traces
def cloud(p, color, name, size=2.4, opacity=1.0, scale=None):
    """One scatter3d trace. Plot axes: x right, y into the screen, z up (data is y-up)."""
    p = np.round(np.asarray(p, np.float64), 4)
    marker = {"size": size, "color": color, "opacity": opacity}
    if scale:
        marker.update(colorscale=scale, cmin=0, cmax=1)
    return {"type": "scatter3d", "mode": "markers", "x": p[:, 0].tolist(), "y": (-p[:, 2]).tolist(), "z": p[:, 1].tolist(),
            "name": name, "marker": marker, "hoverinfo": "name"}


def shaded(p, name="input", size=2.6):
    """Plain cloud with a soft height gradient so the shape reads well in 3D."""
    h = p[:, 1]
    v = (h - h.min()) / max(float(np.ptp(h)), 1e-6)
    return cloud(p, np.round(v, 3).tolist(), name, size, scale=DEPTH)


# ------------------------------------------------------------------------------------------ operations
async def op_load(a):
    """Build a model from the weights the page saved in Cache Storage."""
    mid = a["id"]
    if mid not in models:
        data = await cached_bytes(a["cache"], a["url"])
        cfg = json.loads(await cached_bytes(a["cache"], a["config"]))
        build = nets.build if a["arch"] in nets.FAMILIES else pointmae.PointMAE.from_bytes
        models[mid] = build(data, cfg, mid)
        models[mid].raw = data
    return {"params": int(models[mid].n_params)}, None


async def op_drop(a):
    models.pop(a["id"], None)
    return {}, None


async def op_read_file(a):
    """Parse a user file once (seed 0) so a broken file is reported before it is kept."""
    key = (a["file"], 0)
    parsed.pop(key, None)
    for k in [k for k in parsed if k[0] == a["file"]]:
        parsed.pop(k)
    parsed[key] = shapes.read_file(a["name"], await cached_bytes(a["cache"], a["file"]), seed=0)
    return {"info": parsed[key]["info"]}, None


async def op_forget_file(a):
    for k in [k for k in parsed if k[0] == a["file"]]:
        parsed.pop(k)
    for k in [k for k in results if k[0] == a["file"]]:
        results.pop(k)
    for k in [k for k in thumbs if k[0] == a["file"]]:
        URL.revokeObjectURL(thumbs.pop(k))
    for k in [k for k in views if json.loads(k).get("file") == a["file"]]:
        views.pop(k)
        feats.pop(k, None)
    return {}, None


def model(a):
    if a["id"] not in models:
        raise LookupError("The model is not loaded yet")
    return models[a["id"]]


async def op_classify(a):
    m = model(a)
    pts, g = await points_of(a["src"])
    t0 = time.time()
    r = m.classify(pts, normals=g["normals"]) if isinstance(m, nets.Net) else m.classify(pts)
    dt = time.time() - t0
    top = np.argsort(-r["probs"])[:5]
    nc = len(r["classes"])
    expect = g["modelnet"] if nc == 40 else SONN_OF.get(g["modelnet"]) if nc == 15 else None
    centers = r["enc"]["grp"]["centers"] if "enc" in r else r.get("centers")
    sal = r.get("saliency")
    if sal is not None:  # max-pool networks: color every point by how many feature channels it wins
        v = np.sqrt(sal / max(float(sal.max()), 1.0))
        traces = [cloud(r["points"], np.round(v, 3).tolist(), "input", 3, scale=HEAT)]
    else:
        traces = [shaded(r["points"])]
    if centers is not None:
        traces.append(cloud(centers, "#f28b3c", "centers", 4))
    meta = {"top": [[r["classes"][i], float(r["probs"][i])] for i in top], "n_classes": nc, "expect": expect,
            "user": g["user"], "real": g.get("real", False), "label": g["label"],
            "critical": int((sal > 0).sum()) if sal is not None else None,
            "centers": int(len(centers)) if centers is not None else None, "patches": "enc" in r, "dt": dt}
    return meta, traces


async def op_reconstruct(a):
    m = model(a)
    pts, g = await points_of(a["src"])
    t0 = time.time()
    r = m.reconstruct(pts, float(a["ratio"]), a["kind"], seed=a["seed"])
    grp = r["grp"]
    vis = (grp["neigh"][r["vis"]] + grp["centers"][r["vis"]][:, None]).reshape(-1, 3)
    gt = (grp["neigh"][r["msk"]] + grp["centers"][r["msk"]][:, None]).reshape(-1, 3)
    traces = [cloud(vis, "#4e9cf5", "what the model sees"), cloud(gt, "#5d6673", "hidden truth", 1.8, 0.35),
              cloud(r["recon"].reshape(-1, 3), "#f28b3c", "reconstruction", 2.8)]
    err = float(r["cd"].mean() * 1000)
    base = float(pointmae.chamfer_l2(np.zeros_like(r["recon"]), grp["neigh"][r["msk"]]).mean() * 1000)
    meta = {"hidden": int(len(r["msk"])), "total": int(len(grp["centers"])), "err": err, "base": base,
            "label": g["label"], "dt": time.time() - t0}
    return meta, traces


async def partseg_of(a):
    m = model(a)
    pts, g = await points_of(a["src"])
    cat = g["snp"]
    if cat is None:
        raise ValueError("Part models only know the 16 ShapeNetPart categories; pick another object")
    t0 = time.time()
    r = m.partseg(pts, cat, normals=g["normals"]) if isinstance(m, nets.Net) else m.partseg(pts, cat)
    return r, g, cat, time.time() - t0


async def op_partseg(a):
    r, g, cat, dt = await partseg_of(a)
    traces = [cloud(r["points"][r["labels"] == i], PAL[i % 8], n, 3) for i, n in enumerate(r["parts"])]
    cnt = np.bincount(r["labels"], minlength=len(r["parts"]))
    meta = {"category": pointmae.SHAPENETPART[cat][0], "parts": [[n, int(cnt[i])] for i, n in enumerate(r["parts"])],
            "n": int(len(r["labels"])), "label": g["label"], "user": g["user"], "dt": dt}
    return meta, [t for t in traces if t["x"]]


preview_points = gallery.preview_points  # same density as the part models' input, same framing as a result


async def op_preview(a):
    """Just the object, unlabeled (shown while the user picks a category)."""
    pts, g = await points_of(a["src"])
    return {"label": g["label"]}, [shaded(preview_points(pts))]


async def op_tensors(a):
    """The checkpoint's safetensors header: every tensor's name, shape and dtype."""
    raw = model(a).raw
    n = int.from_bytes(raw[:8], "little")
    h = json.loads(raw[8:8 + n])
    rows, total = [], 0
    for k, v in h.items():
        if k == "__metadata__":
            continue
        p = int(np.prod(v["shape"])) if v["shape"] else 1
        total += p
        rows.append([k, " × ".join(map(str, v["shape"])) or "scalar", v["dtype"], f"{p:,}"])
    return {"rows": rows, "summary": f"{len(rows)} tensors · {total:,} values · {len(raw) / 1e6:.1f} MB"}, None


# ------------------------------------------------------------------------------------------ custom segmenter
def src_key(src):
    return json.dumps({k: v for k, v in src.items() if k != "cat"}, sort_keys=True)


async def view_of(src):
    k = src_key(src)
    if k not in views:
        pts, _ = await points_of(src)
        views[k] = segtrain.view_points(pts)
    return views[k]


async def feats_of(enc_id, src, keep=True):
    """keep=False (bulk runs): use the cached features if there are any, but don't push the training objects out."""
    k = src_key(src)
    if k in feats:
        f = feats.pop(k)
    else:
        f = segtrain.point_features(model({"id": enc_id}), await view_of(src)).astype(np.float16)
        if not keep:
            return f
    feats[k] = f  # (re)insert as most recent
    while len(feats) > FEAT_CACHE:
        feats.pop(next(iter(feats)))
    return f


async def ensure_sklearn():
    try:
        import sklearn  # noqa: F401
    except ImportError:  # first use only: scikit-learn + scipy (~30 MB) come from the Pyodide CDN, then the browser cache
        # Pyodide's own loader, not micropip: on return visits PyScript restores packages from its cache without
        # ever loading micropip, so `import micropip` fails there.
        import pyodide_js
        try:
            await pyodide_js.loadPackage("scikit-learn")
            import sklearn  # noqa: F401
        except Exception:
            await pyodide_js.loadPackage("micropip")
            import micropip
            await micropip.install("scikit-learn")


async def op_label_view(a):
    pts = await view_of(a["src"])
    return {"pts": np.round(pts, 4).tolist()}, None


async def op_project(a):
    """Screen pixels of every point exactly as Plotly's 3D view draws them (its own view / projection / model matrices),
    and which points face the camera (screen-space z-buffer). The lasso view redraws the points at these pixels, so
    switching from rotating to lasso moves nothing on screen."""
    pts = await view_of(a["src"])
    X = np.stack([pts[:, 0], -pts[:, 2], pts[:, 1]], 1).astype(np.float64) * np.asarray(a["scale"], float)  # plot axes
    m4 = lambda v: np.asarray(v, float).reshape(4, 4).T  # WebGL matrices are column-major
    mvp = m4(a["projection"]) @ m4(a["view"]) @ m4(a["model"])
    h = np.c_[X, np.ones(len(X))] @ mvp.T
    w = h[:, 3]
    px = (h[:, 0] / w + 1) / 2 * a["width"]
    py = (1 - h[:, 1] / w) / 2 * a["height"]
    cell = 7.0  # px
    key = (np.floor(px / cell).astype(np.int64) + 10000) * 100000 + (np.floor(py / cell).astype(np.int64) + 10000)
    order = np.argsort(key, kind="stable")
    ks, ws = key[order], w[order]
    starts = np.r_[0, np.where(np.diff(ks))[0] + 1]
    near = np.minimum.reduceat(ws, starts)  # nearest depth in each screen cell
    near_of = np.empty_like(w)
    near_of[order] = np.repeat(near, np.diff(np.r_[starts, len(ks)]))
    vis = w <= near_of + 0.06  # within a thin shell of the nearest surface
    return {"x": np.round(px, 1).tolist(), "y": np.round(py, 1).tolist(), "vis": vis.astype(int).tolist()}, None


async def op_train_start(a):
    await ensure_sklearn()
    train["trainer"] = segtrain.Trainer(int(a["n_parts"]))
    return {}, None


async def op_train_add(a):
    lab = np.asarray(a["labels"], np.int64)
    f = await feats_of(a["enc"], a["src"])
    train["trainer"].add(f.astype(np.float32), lab, int(a["obj"]))
    return {"points": int((lab >= 0).sum())}, None


async def op_train_prepare(a):
    return train["trainer"].prepare(), None


async def op_train_step(a):
    return train["trainer"].step(int(a.get("epochs", 1))), None


async def op_train_finish(a):
    head = train["trainer"].head()
    data = head.to_bytes()
    await (await caches.open(a["cache"])).put(a["url"], Response.new(to_js(data)))
    train.update(trainer=None, head=head, head_url=a["url"])
    return {"bytes": len(data)}, None


async def op_export_head(a):
    """The trained head plus everything needed to reuse it, as one pickle for the user to download."""
    import pickle
    await ensure_sklearn()  # unpickling the scaler and the MLP needs scikit-learn
    d = pickle.loads(await cached_bytes(a["cache"], a["head"]))
    d.update(a["meta"])
    import sklearn
    d.update(format="pointcloud-playground segmenter", version=1, encoder=a["enc"], sklearn_version=sklearn.__version__,
             features={"points": segtrain.N_POINTS, "groups": segtrain.N_GROUPS, "group_size": segtrain.GROUP_SIZE,
                       "encoder_layers": list(segtrain.FETCH), "dims": 3 * 384 + 3, "smooth_k": segtrain.SMOOTH_K,
                       "about": "points: centered, scaled to the unit sphere, FPS-resampled to 2048; per point: the frozen "
                                "encoder's layer-normed tokens from the listed blocks, 3-NN interpolated from patch centers, then xyz. "
                                "labels = clf.predict(scaler.transform(features)), then averaged over smooth_k neighbours."})
    data = pickle.dumps(d)
    await (await caches.open(a["cache"])).put(a["out"], Response.new(to_js(data)))
    return {"bytes": len(data)}, None


async def head_of(a):
    if train["head"] is None or train["head_url"] != a["head"]:
        await ensure_sklearn()
        train["head"] = segtrain.Head.from_bytes(await cached_bytes(a["cache"], a["head"]))
        train["head_url"] = a["head"]
    return train["head"]


async def op_custom_seg(a):
    """Segment with the user's trained head. With "labels": true, also return the per-point labels (pre-labeling)."""
    head = await head_of(a)
    pts = await view_of(a["src"])
    t0 = time.time()
    lab, _ = head.predict(pts, await feats_of(a["enc"], a["src"]))
    dt = time.time() - t0
    names, colors = a["names"], a["colors"]
    cnt = np.bincount(lab, minlength=len(names))
    meta = {"parts": [[n, int(cnt[i])] for i, n in enumerate(names)], "n": int(len(lab)), "dt": dt,
            "label": (await points_of(a["src"]))[1]["label"]}
    if a.get("labels"):
        meta["labels"] = lab.tolist()
        return meta, None
    traces = [cloud(pts[lab == i], colors[i % len(colors)], n, 3) for i, n in enumerate(names)]
    return meta, [t for t in traces if t["x"]]


# ------------------------------------------------------------------------------------------ gallery (bulk)
def thumb_url(file, kind, png):
    """A blob: URL for a PNG. Made here, so the image bytes never pass through the page's Python; the page's <img> can
    load it (same origin) for as long as this worker lives. The file's previous thumbnail of the same kind is released."""
    old = thumbs.pop((file, kind), None)
    if old:
        URL.revokeObjectURL(old)
    url = URL.createObjectURL(Blob.new(to_js([to_js(png)]), to_js({"type": "image/png"}, dict_converter=Object.fromEntries)))
    thumbs[(file, kind)] = url
    return url


async def op_gallery_item(a):
    """One gallery card: a PNG thumbnail (as a blob: URL, meta["img"]) and a short summary.
    mode "preview": the object as is; "partseg": a pretrained part model; "custom": the user's segmenter.
    Segmentations are kept per file for op_gallery_export."""
    src, mode, size = a["src"], a["mode"], int(a.get("size", 224))
    if mode == "preview":
        pts, g = await points_of(src)
        return {"label": g["label"], "img": thumb_url(src["file"], "preview", gallery.thumb_plain(preview_points(pts), size))}, None
    if mode == "partseg":
        r, g, cat, dt = await partseg_of(a)
        pts, lab, names, colors, category = r["points"], r["labels"], list(r["parts"]), PAL, pointmae.SHAPENETPART[cat][0]
    else:
        head = await head_of(a)
        pts = await view_of(src)
        t0 = time.time()
        lab, _ = head.predict(pts, await feats_of(a["enc"], src, keep=False))
        dt, names, colors, category = time.time() - t0, a["names"], a["colors"], None
    lab = np.asarray(lab, np.int64)
    cnt = np.bincount(lab, minlength=len(names))
    # one result per file and model (the key): switching models in the gallery and back finds every earlier result
    res = {"key": a["key"], "pts": np.asarray(pts, np.float32), "labels": lab.astype(np.int16), "names": names,
           "colors": list(colors), "category": category, "model": a.get("model_name", "")}
    results[(src["file"], a["key"])] = res
    if a.get("share"):  # a helper worker: leave the result in Cache Storage, where the exporting worker finds it
        await (await caches.open(src["cache"])).put(a["share"], Response.new(to_js(gallery.pack_result(res))))
    meta = {"parts": [[n, int(cnt[i])] for i, n in enumerate(names)], "n": int(len(lab)), "category": category, "dt": dt,
            "img": thumb_url(src["file"], "seg|" + a["key"], gallery.thumb_parts(pts, lab, colors, size))}
    return meta, None


async def op_gallery_export(a):
    """Zip every requested result (one labeled PLY per object, summary.csv, parts.json) into Cache Storage. Results
    made by helper workers (Segment all runs on several workers) are read from Cache Storage, where they left them."""
    items = [dict(it, fid=it["file"]) for it in a["items"]]
    store = await caches.open(a["cache"])
    for it in items:
        if (it["fid"], it["key"]) not in results and it.get("res"):
            resp = await store.match(it["res"])
            if resp is not None:
                got = gallery.unpack_result(bytes((await resp.arrayBuffer()).to_py()))
                if got["key"] == it["key"]:
                    results[(it["fid"], it["key"])] = got
    chosen = {it["fid"]: results[(it["fid"], it["key"])] for it in items if (it["fid"], it["key"]) in results}
    data, n = gallery.export_zip(items, chosen)
    if not n:
        raise LookupError("Nothing to export: segment the gallery first")
    await (await caches.open(a["cache"])).put(a["out"], Response.new(to_js(data)))
    return {"bytes": len(data), "objects": n}, None


async def op_clear_results(a):
    """Settings: forget every gallery segmentation and its thumbnail (the plain previews stay)."""
    results.clear()
    for k in [k for k in thumbs if k[1].startswith("seg|")]:
        URL.revokeObjectURL(thumbs.pop(k))
    return {}, None


async def op_forget_head(a):
    """Settings: the trained segmenter was deleted; a new one is read from storage when there is one."""
    train.update(head=None, head_url=None)
    return {}, None


OPS = {"load": op_load, "drop": op_drop, "read_file": op_read_file, "forget_file": op_forget_file, "classify": op_classify,
       "reconstruct": op_reconstruct, "partseg": op_partseg, "preview": op_preview, "tensors": op_tensors,
       "label_view": op_label_view, "project": op_project, "train_start": op_train_start, "train_add": op_train_add,
       "train_prepare": op_train_prepare, "train_step": op_train_step, "train_finish": op_train_finish, "export_head": op_export_head,
       "custom_seg": op_custom_seg, "gallery_item": op_gallery_item, "gallery_export": op_gallery_export,
       "clear_results": op_clear_results, "forget_head": op_forget_head}


async def run_op(op, args_json):
    """The one function the page calls. Never raises: errors come back as {"error": "..."} in meta."""
    try:
        meta, fig = await OPS[op](json.loads(args_json))
    except Exception as e:
        meta, fig = {"error": f"{type(e).__name__}: {e}"}, None
    return to_js({"meta": json.dumps(meta), "fig": fig}, dict_converter=Object.fromEntries)


async def ping():
    return "ready"


__export__ = ["run_op", "ping"]
