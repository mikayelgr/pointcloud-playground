"""Gallery helpers for the compute worker: small point-cloud thumbnails as PNG, and the export of bulk results.

Thumbnails are drawn here with numpy (no WebGL): a gallery may hold hundreds of objects, and browsers allow only a
handful of live WebGL contexts, so every card is a plain PNG image. The camera matches the 3D view's default camera.
"""
import io
import json
import struct
import zipfile
import zlib

import numpy as np

EYE = np.array([1.45, 1.15, 0.85])  # Plotly's default eye in plot axes (x right, y into the screen, z up)
DEPTH_RGB = (np.array([0x2f, 0x5f, 0x9e]), np.array([0x9f, 0xd0, 0xff]))  # same gradient as the 3D view's plain cloud


def preview_points(pts, n=2048):
    """At most n points (a fixed random subset), centered and scaled into the unit sphere: how a result is framed."""
    pts = np.asarray(pts, np.float64)
    if len(pts) > n:
        pts = pts[np.random.default_rng(0).choice(len(pts), n, replace=False)]
    pts = pts - pts.mean(0)
    return pts / max(float(np.linalg.norm(pts, axis=1).max()), 1e-9)


def hex_rgb(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def height_colors(pts):
    """[N, 3] colors from the soft height gradient of the plain (unsegmented) view."""
    h = pts[:, 1]
    v = ((h - h.min()) / max(float(np.ptp(h)), 1e-6))[:, None]
    return DEPTH_RGB[0] * (1 - v) + DEPTH_RGB[1] * v


def render(pts, rgb, size=224, ss=2):
    """Points (y-up) and their [N, 3] 0..255 colors -> RGBA uint8 image [size, size, 4], transparent background.
    Orthographic view from the default camera, fitted to the image; z-buffered round splats, nearer points brighter."""
    pts = np.asarray(pts, np.float64)
    P = np.stack([pts[:, 0], -pts[:, 2], pts[:, 1]], 1)  # plot axes
    fwd = -EYE / np.linalg.norm(EYE)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    sx, sy, dz = P @ right, P @ up, P @ fwd  # dz: larger = farther
    S = size * ss
    cx, cy = (sx.max() + sx.min()) / 2, (sy.max() + sy.min()) / 2
    half = max(float(sx.max() - sx.min()), float(sy.max() - sy.min()), 1e-6) / 2
    k = S * 0.44 / half
    px, py = (sx - cx) * k + S / 2, S / 2 - (sy - cy) * k
    depth = (dz - dz.min()) / max(float(np.ptp(dz)), 1e-6)  # 0 nearest .. 1 farthest
    R = max(2.0, 2.3 * ss * size / 224)  # splat radius in supersampled pixels
    r = int(np.ceil(R))
    ox, oy = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1))
    d2 = (ox ** 2 + oy ** 2).ravel()
    inside = d2 <= R * R
    ox, oy, d2 = ox.ravel()[inside], oy.ravel()[inside], d2[inside]
    X = (np.round(px)[:, None] + ox[None]).astype(np.int64)
    Y = (np.round(py)[:, None] + oy[None]).astype(np.int64)
    Z = depth[:, None] + d2[None] * (0.004 / (R * R))  # a slight dome, so overlapping beads stay round
    ok = (X >= 0) & (X < S) & (Y >= 0) & (Y < S)
    pid = np.broadcast_to(np.arange(len(P))[:, None], X.shape)[ok]
    sh = np.broadcast_to(1 - 0.3 * d2[None] / (R * R), X.shape)[ok]
    pix, Z = (Y * S + X)[ok], Z[ok]
    order = np.lexsort((Z, pix))  # by pixel, nearest first
    pix, pid, sh = pix[order], pid[order], sh[order]
    first = np.r_[True, pix[1:] != pix[:-1]]
    pix, pid, sh = pix[first], pid[first], sh[first]
    light = (0.62 + 0.38 * (1 - depth[pid])) * sh
    img = np.zeros((S * S, 4), np.float32)
    img[pix, :3] = np.asarray(rgb, np.float32)[pid] * light[:, None]
    img[pix, 3] = 255
    img = img.reshape(S, S, 4)
    if ss > 1:  # downsample with premultiplied alpha: smooth edges on any background
        a = img[..., 3:] / 255.0
        pre = np.concatenate([img[..., :3] * a, a], -1).reshape(size, ss, size, ss, 4).mean((1, 3))
        alpha = pre[..., 3:]
        rgbo = np.where(alpha > 0, pre[..., :3] / np.maximum(alpha, 1e-6), 0)
        img = np.concatenate([rgbo, alpha * 255], -1)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def png(rgba):
    """Encode an RGBA uint8 image [h, w, 4] as PNG bytes (zlib, no imaging library needed)."""
    h, w = rgba.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgba.reshape(h, w * 4)], 1).tobytes()  # filter 0 on every row

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def thumb_plain(pts, size=224):
    return png(render(pts, height_colors(np.asarray(pts, np.float32)), size))


def thumb_parts(pts, labels, colors, size=224):
    pal = np.stack([hex_rgb(c) for c in colors])
    return png(render(pts, pal[np.asarray(labels) % len(pal)], size))


def ply(pts, labels, colors):
    """ASCII PLY: x y z, the part color, and the part index of every point."""
    pal = np.stack([hex_rgb(c) for c in colors]).astype(np.int64)
    lab = np.asarray(labels, np.int64)
    rgb = pal[lab % len(pal)]
    head = ("ply\nformat ascii 1.0\ncomment point cloud playground part segmentation\n"
            f"element vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty int label\nend_header\n")
    rows = "\n".join(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]} {v}" for p, c, v in zip(np.asarray(pts, np.float64), rgb, lab))
    return (head + rows + "\n").encode()


def pack_result(r):
    """A stored segmentation as .npz bytes: how a helper worker hands its results to the one that exports."""
    buf = io.BytesIO()
    meta = {k: r[k] for k in ("key", "names", "colors", "category", "model")}
    np.savez(buf, pts=np.asarray(r["pts"], np.float32), labels=np.asarray(r["labels"], np.int16), meta=np.array(json.dumps(meta)))
    return buf.getvalue()


def unpack_result(data):
    z = np.load(io.BytesIO(data), allow_pickle=False)
    r = json.loads(str(z["meta"]))
    r.update(pts=z["pts"], labels=z["labels"])
    return r


def strip_ext(path):
    return path.rsplit(".", 1)[0] if "." in path.rsplit("/", 1)[-1] else path


def flat_names(paths):
    """One plain file name per path (no folders, no extension), all different. A name is the file's own name; when
    several files share it, the nearest folder names that tell them apart are put in front ("a1b2_model_normalized"):
    folders that every one of them has in common (like "models") are left out. Still equal (the same path twice): " (2)"."""
    split = [strip_ext(p).split("/") for p in paths]
    names = [parts[-1] for parts in split]
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(n.lower(), []).append(i)
    for same in groups.values():
        if len(same) < 2:
            continue
        dirs = {i: split[i][:-1][::-1] for i in same}  # nearest folder first
        pre = {i: [] for i in same}
        for lvl in range(max(len(d) for d in dirs.values())):
            comp = {i: dirs[i][lvl] if lvl < len(dirs[i]) else "" for i in same}
            if len(set(comp.values())) == 1:  # the same for all of them: says nothing
                continue
            for i in same:
                if comp[i]:
                    pre[i].insert(0, comp[i])
            if len({"_".join(pre[i] + [names[i]]).lower() for i in same}) == len(same):
                break
        for i in same:
            names[i] = "_".join(pre[i] + [names[i]])
    seen, out = {}, []
    for n in names:
        k = n.lower()
        seen[k] = seen.get(k, 0) + 1
        out.append(n if seen[k] == 1 else f"{n} ({seen[k]})")
    return out


def export_zip(items, results):
    """items: [{fid, path, key}] in display order; results: fid -> stored result. Returns (zip bytes, objects written).
    One labeled PLY per object at its folder path (labels/...), one colored render (PNG) per object, all side by side
    in one plain folder (renders/), plus summary.csv and parts.json."""
    buf = io.BytesIO()
    lines = ["file,render,category,model,points," + "part counts (name=points; ...)"]
    legend, used, n = {}, set(), 0
    items = [it for it in items if (r := results.get(it["fid"])) is not None and r["key"] == it["key"]]
    flat = flat_names([it["path"] for it in items])
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for it, render_name in zip(items, flat):
            r = results[it["fid"]]
            base = strip_ext(it["path"])
            stem, i = base, 2
            while stem in used:  # the same path imported twice
                stem, i = f"{base} ({i})", i + 1
            used.add(stem)
            name = stem + ".ply"
            z.writestr("labels/" + name, ply(r["pts"], r["labels"], r["colors"]))
            render = "renders/" + render_name + ".png"
            z.writestr(render, thumb_parts(r["pts"], r["labels"], r["colors"], size=512),
                       compress_type=zipfile.ZIP_STORED)  # PNG is compressed already
            cnt = np.bincount(np.asarray(r["labels"]), minlength=len(r["names"]))
            parts = "; ".join(f"{p}={int(cnt[j])}" for j, p in enumerate(r["names"]))
            cat = r.get("category") or ""
            lines.append(",".join(csv_cell(v) for v in ("labels/" + name, render, cat, r["model"], len(r["labels"]), parts)))
            legend[cat or "custom"] = [{"label": j, "name": p, "color": r["colors"][j % len(r["colors"])]} for j, p in enumerate(r["names"])]
            n += 1
        z.writestr("summary.csv", "\n".join(lines) + "\n")
        z.writestr("parts.json", json.dumps({"about": "Part index -> name and color, per category. Each PLY stores the index "
                                                      "in its 'label' property; points are centered and scaled to the unit sphere, y up.",
                                             "categories": legend}, indent=1))
    return buf.getvalue(), n


def csv_cell(v):
    s = str(v)
    return '"' + s.replace('"', '""') + '"' if any(ch in s for ch in ',"\n') else s
