"""Thumbnail worker: makes gallery preview images, several of these running side by side (Pyodide workers started by
src/core/engine.ts only when the gallery needs them), so a folder of files gets its thumbnails in parallel while the compute worker stays free for
the models. Each one reads a file straight from Cache Storage, samples it, draws it (gallery.py) and hands back a
blob: URL that the page's <img> can load (same origin) for as long as this worker lives.
"""
import json

from js import URL, Blob, Object, caches
from pyodide.ffi import to_js

import gallery
import shapes

made = {}  # file url -> its latest thumbnail URL from this worker (released when replaced)


async def thumb(args_json):
    """args: {"src": {"file", "cache", "name", "up"}, "size"} -> JSON {"img": blob url} or {"error": "..."}. Never raises."""
    try:
        a = json.loads(args_json)
        src = a["src"]
        r = await (await caches.open(src["cache"])).match(src["file"])
        if r is None:
            raise LookupError(src["name"] + " is not in browser storage")
        pts = shapes.read_file(src["name"], bytes((await r.arrayBuffer()).to_py()), n=4096, seed=0)["points"]
        if src.get("up") == "z":
            pts = shapes.z_to_y_up(pts)
        png = gallery.thumb_plain(gallery.preview_points(pts), int(a.get("size", 256)))
        old = made.pop(src["file"], None)
        if old:
            URL.revokeObjectURL(old)
        url = URL.createObjectURL(Blob.new(to_js([to_js(png)]), to_js({"type": "image/png"}, dict_converter=Object.fromEntries)))
        made[src["file"]] = url
        return json.dumps({"img": url})
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


async def info(args_json):
    """args: {"src": {"file", "cache", "name"}} -> JSON {"info": summary line} or {"error": "..."}: checks, during an
    import, that a file can be read (side by side with the other thumbnail workers). Never raises."""
    try:
        src = json.loads(args_json)["src"]
        r = await (await caches.open(src["cache"])).match(src["file"])
        if r is None:
            raise LookupError(src["name"] + " is not in browser storage")
        return json.dumps({"info": shapes.read_file(src["name"], bytes((await r.arrayBuffer()).to_py()), seed=0)["info"]})
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


async def ping():
    return "ready"


__export__ = ["thumb", "info", "ping"]
