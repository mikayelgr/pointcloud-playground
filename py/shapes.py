"""Point cloud inputs: procedural shapes built from trimesh primitives, and file import via trimesh / numpy.

Shapes are authored z-up (trimesh's convention) and returned y-up, the convention of the ModelNet40 /
ShapeNet data Point-MAE was trained on. Every primitive carries a part id, so procedural shapes come with
ground-truth part labels (ShapeNetPart part order where a category matches).
"""
import io
import numpy as np
import trimesh
from trimesh import creation as C

TAU = 2 * np.pi


def T(x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0, s=None):
    """4x4 transform: translate * Rz * Ry * Rx * scale."""
    m = trimesh.transformations.euler_matrix(rx, ry, rz, "sxyz")
    if s is not None:
        m = m @ np.diag([*(s if np.ndim(s) else (s, s, s)), 1.0])
    m[:3, 3] = (x, y, z)
    return m


class Shape:
    def __init__(self):
        self.meshes, self.parts = [], []

    def add(self, mesh, part=0):
        self.meshes.append(mesh)
        self.parts.append(part)
        return self

    def box(self, ex, ey, ez, part=0, **t):
        return self.add(C.box(extents=(ex, ey, ez), transform=T(**t)), part)

    def rod(self, a, b, r, part=0):
        return self.add(C.cylinder(radius=r, segment=[a, b], sections=24), part)

    def cyl(self, r, h, part=0, **t):
        return self.add(C.cylinder(radius=r, height=h, sections=40, transform=T(**t)), part)

    def ellipsoid(self, a, b, c, part=0, **t):
        return self.add(C.icosphere(subdivisions=3, radius=1.0).apply_transform(T(s=(a, b, c), **t)), part)

    def sphere(self, r, part=0, **t):
        return self.ellipsoid(r, r, r, part, **t)

    def lathe(self, profile, part=0, **t):  # profile: [(radius, z), ...] revolved around z
        return self.add(C.revolve(np.asarray(profile, float), sections=48).apply_transform(T(**t)), part)

    def cone(self, r, h, part=0, **t):
        return self.add(C.cone(radius=r, height=h, sections=48, transform=T(**t)), part)

    def torus(self, R, r, part=0, **t):
        return self.add(C.torus(major_radius=R, minor_radius=r).apply_transform(T(**t)), part)

    def mesh(self, v, f, part=0):
        return self.add(trimesh.Trimesh(np.asarray(v, float), np.asarray(f)), part)

    def build(self):
        mesh = trimesh.util.concatenate(self.meshes)
        face_part = np.concatenate([np.full(len(m.faces), p) for m, p in zip(self.meshes, self.parts)])
        return mesh, face_part


# ---------------------------------------------------------------------------------- generators (z-up)
def chair(s, r):
    w, d, sh, lw, bh = r.uniform(.8, 1.1), r.uniform(.8, 1.05), r.uniform(.85, 1.05), r.uniform(.04, .07), r.uniform(.8, 1.2)
    s.box(w, d, .08, 1, z=sh)
    for sx in (-1, 1):
        for sy in (-1, 1):
            s.box(lw, lw, sh, 2, x=sx * (w / 2 - lw), y=sy * (d / 2 - lw), z=sh / 2)
    s.box(w, .06, bh, 0, y=-d / 2 + .03, z=sh + bh / 2, rx=r.uniform(-.2, 0))
    if r.random() < .4:
        for sx in (-1, 1):
            s.box(.06, d * .8, .05, 3, x=sx * w / 2, z=sh + .3)
            s.box(.05, .05, .3, 3, x=sx * w / 2, y=d * .3, z=sh + .15)


def table(s, r):
    h = r.uniform(.6, .85)
    if r.random() < .35:
        rad = r.uniform(.7, 1.0)
        s.cyl(rad, .06, 0, z=h)
        s.cyl(.07, h, 1, z=h / 2)
        s.cyl(rad * .45, .04, 2, z=.02)
    else:
        w, d, lw = r.uniform(1.4, 2.2), r.uniform(.7, 1.1), r.uniform(.05, .08)
        s.box(w, d, .06, 0, z=h)
        for sx in (-1, 1):
            for sy in (-1, 1):
                s.box(lw, lw, h, 1, x=sx * (w / 2 - 2 * lw), y=sy * (d / 2 - 2 * lw), z=h / 2)


def airplane(s, r):
    L, R, span, sweep, chord = r.uniform(1.8, 2.2), r.uniform(.1, .15), r.uniform(1.6, 2.2), r.uniform(0, .5), r.uniform(.3, .45)
    s.ellipsoid(R, L / 2, R, 0)
    for sg in (-1, 1):
        s.box(span / 2, chord, .03, 1, x=sg * span / 4, y=.05 - sweep * span / 4, rz=sg * sweep * .8)
        s.box(span * .17, chord * .5, .02, 2, x=sg * span * .085, y=-L / 2 + .12, z=R * .3)
        s.cyl(.07, .3, 3, x=sg * span * .2, y=.15 - sweep * span * .2, z=-R - .05, rx=np.pi / 2)
    s.box(.02, chord * .6, .35, 2, y=-L / 2 + .15, z=R + .15)


def car(s, r):
    L, W, hb, wr = r.uniform(2.0, 2.4), r.uniform(.85, 1.0), r.uniform(.3, .4), r.uniform(.16, .2)
    s.box(L, W, hb, 3, z=wr + hb / 2)
    cl, ch = L * r.uniform(.45, .6), r.uniform(.25, .35)
    s.box(cl, W * .88, ch, 0, x=-L * .05, z=wr + hb + ch / 2)
    s.box(L * .3, W * .95, .02, 1, x=L * .33, z=wr + hb)
    for sx in (-1, 1):
        for sy in (-1, 1):
            s.cyl(wr, .12, 2, x=sx * L * .32, y=sy * W / 2, z=wr, rx=np.pi / 2)


def lamp(s, r):
    h, br = r.uniform(1.2, 1.8), r.uniform(.2, .3)
    s.cyl(br, .06, 0, z=.03)
    s.cyl(.025, h, 3, z=h / 2)
    s.lathe([(r.uniform(.35, .45), 0), (r.uniform(.15, .22), r.uniform(.3, .4))], 1, z=h - .15)
    s.sphere(.05, 2, z=h - .05)


def mug(s, r):
    rad, h = r.uniform(.3, .4), r.uniform(.7, 1.0)
    s.lathe([(0, 0), (rad, 0), (rad, h), (rad * .9, h), (rad * .9, .05), (0, .05)], 1)
    a = np.linspace(-np.pi / 2, np.pi / 2, 9)
    pts = np.stack([rad + .25 * h * np.cos(a), np.zeros_like(a), h / 2 + .3 * h * np.sin(a)], 1)
    for p, q in zip(pts[:-1], pts[1:]):
        s.rod(p, q, .04, 0)


def bottle(s, r):
    R, h, nk = r.uniform(.25, .4), r.uniform(1.2, 1.7), r.uniform(.07, .12)
    sh = h * r.uniform(.55, .7)
    s.lathe([(0, 0), (R, .01), (R, sh), (R * .8, sh + .12), (nk, sh + .3), (nk, h), (nk * 1.2, h), (nk * 1.2, h + .08), (0, h + .08)])


def bowl(s, r):
    R, depth = r.uniform(.7, .9), r.uniform(.35, .5)
    a = np.linspace(0, np.pi / 2, 17)
    outer = [(R * np.sin(t), depth * (1 - np.cos(t))) for t in a]
    inner = [(R * .93 * np.sin(t), depth * (1 - np.cos(t)) + .04) for t in a]
    s.lathe(outer + inner[::-1])


def cone(s, r):
    s.cone(r.uniform(.5, .8), r.uniform(1.0, 1.8))


def guitar(s, r):
    k = r.uniform(.9, 1.1)
    s.cyl(.42 * k, .14, 2)
    s.cyl(.32 * k, .14, 2, y=.5 * k)
    s.box(.08, .95, .05, 1, y=.5 * k + .75)
    s.box(.13, .25, .04, 0, y=.5 * k + 1.35)
    s.meshes[-4:] = [m.apply_transform(T(rx=np.pi / 2)) for m in s.meshes[-4:]]  # stand it up


def laptop(s, r):
    w, ang = r.uniform(1.3, 1.6), r.uniform(.25, .7)
    d = w * .7
    s.box(w, d, .05, 0, z=.025)
    s.box(w, .035, d, 1, y=-d / 2 - np.sin(ang) * d / 2, z=np.cos(ang) * d / 2 + .05, rx=-ang)


def monitor(s, r):
    w = r.uniform(1.2, 1.7)
    h, sy = w * r.uniform(.55, .65), r.uniform(.45, .6)
    s.box(w, .05, h, z=sy + h / 2)
    s.box(.08, .05, sy, y=-.08, z=sy / 2)
    s.box(r.uniform(.4, .6), .35, .03, z=.015)


def stairs(s, r):
    n, w, sd, sh = int(r.integers(5, 11)), r.uniform(.8, 1.2), r.uniform(.25, .35), r.uniform(.15, .2)
    for i in range(n):
        s.box(w, sd, sh * (i + 1), y=i * sd, z=sh * (i + 1) / 2)


def sofa(s, r):
    w, d, aw = r.uniform(1.8, 2.6), r.uniform(.85, 1.0), r.uniform(.15, .25)
    s.box(w, d, .42, z=.29)
    s.box(w, .22, r.uniform(.45, .6), y=-d / 2 + .11, z=.77)
    for sx in (-1, 1):
        s.box(aw, d, .62, x=sx * (w / 2 + aw / 2), z=.39)


def bed(s, r):
    w, l = r.uniform(1.3, 1.9), r.uniform(1.9, 2.2)
    s.box(w, l, .3, z=.25)
    s.box(w * .97, l * .97, .22, z=.5)
    s.box(w, .07, r.uniform(.8, 1.2), y=-l / 2, z=.5)
    for sx in (-1, 1):
        s.ellipsoid(w * .2, .17, .07, x=sx * w * .24, y=-l / 2 + .3, z=.66)


def bookshelf(s, r):
    w, h, d, ns = r.uniform(.8, 1.4), r.uniform(1.6, 2.2), r.uniform(.3, .4), int(r.integers(4, 7))
    for sx in (-1, 1):
        s.box(.04, d, h, x=sx * w / 2, z=h / 2)
    for i in range(ns + 1):
        s.box(w, d, .03, z=i / ns * h)
    s.box(w, .015, h, y=-d / 2, z=h / 2)


def person(s, r):
    h, arm = 1.8, r.uniform(-.6, .6)
    s.sphere(.12, z=h - .12)
    s.ellipsoid(.2, .12, .32, z=h - .55)
    for sg in (-1, 1):
        s.rod((sg * .22, 0, h - .35), (sg * .33, np.sin(arm * sg) * .35, h - .95), .05)
        s.rod((sg * .1, 0, h - .85), (sg * .12, 0, .05), .07)


def plant(s, r):
    s.lathe([(0, 0), (.25, 0), (.32, .45), (0, .4)])
    for _ in range(int(r.integers(5, 11))):
        a, el = r.uniform(0, TAU), r.uniform(.4, 1.3)
        tip = (np.cos(a) * r.uniform(.2, .6), np.sin(a) * r.uniform(.2, .6), .4 + el)
        s.rod((0, 0, .4), tip, .02)
        s.ellipsoid(.18, .07, .02, x=tip[0], y=tip[1], z=tip[2], rz=a)


def rocket(s, r):
    R, h, nh = r.uniform(.15, .22), r.uniform(1.4, 1.9), r.uniform(.3, .5)
    s.cyl(R, h, 0, z=h / 2)
    s.cone(R, nh, 2, z=h)
    nf = 3 if r.random() < .5 else 4
    for i in range(nf):
        a = i / nf * TAU
        s.box(.25, .02, .35, 1, x=np.cos(a) * (R + .12), y=np.sin(a) * (R + .12), z=.18, rz=a)


def tent(s, r):
    w, l, h = r.uniform(1.4, 1.8), r.uniform(1.6, 2.2), r.uniform(1.0, 1.3)
    v = [(-w / 2, -l / 2, 0), (w / 2, -l / 2, 0), (w / 2, l / 2, 0), (-w / 2, l / 2, 0), (0, -l / 2, h), (0, l / 2, h)]
    s.mesh(v, [(0, 4, 5), (0, 5, 3), (1, 2, 5), (1, 5, 4), (0, 1, 4), (3, 5, 2)])


def sphere(s, r):
    s.sphere(1.0)


def cube(s, r):
    s.box(1.4, 1.4, 1.4)


def torus(s, r):
    s.torus(1.0, r.uniform(.2, .4))


def capsule(s, r):
    s.add(C.capsule(height=1.2, radius=.4))


# name -> (generator, group, ModelNet40 label, ShapeNetPart category index)
GENERATORS = {
    "chair": (chair, "Furniture", "chair", 4), "table": (table, "Furniture", "table", 15), "sofa": (sofa, "Furniture", "sofa", None),
    "bed": (bed, "Furniture", "bed", None), "bookshelf": (bookshelf, "Furniture", "bookshelf", None),
    "airplane": (airplane, "Vehicles", "airplane", 0), "car": (car, "Vehicles", "car", 3), "rocket": (rocket, "Vehicles", None, 13),
    "lamp": (lamp, "Household", "lamp", 8), "mug": (mug, "Household", "cup", 11), "bottle": (bottle, "Household", "bottle", None),
    "bowl": (bowl, "Household", "bowl", None), "plant": (plant, "Household", "plant", None),
    "guitar": (guitar, "Objects", "guitar", 6), "laptop": (laptop, "Objects", "laptop", 9), "monitor": (monitor, "Objects", "monitor", None),
    "person": (person, "Objects", "person", None), "stairs": (stairs, "Architecture", "stairs", None), "tent": (tent, "Architecture", "tent", None),
    "cone": (cone, "Primitives", "cone", None), "sphere": (sphere, "Primitives", None, None), "cube": (cube, "Primitives", None, None),
    "torus": (torus, "Primitives", None, None), "capsule": (capsule, "Primitives", None, None),
}


def z_to_y_up(p):
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)


def generate(name, seed=1, n=8192):
    """Returns dict(points [n,3] y-up, normals [n,3], parts [n], name, modelnet, snp)."""
    fn, grp, mn, snp = GENERATORS[name]
    s = Shape()
    fn(s, np.random.default_rng(seed))
    mesh, face_part = s.build()
    pts, fidx = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return {"points": z_to_y_up(np.asarray(pts, np.float32)).astype(np.float32), "parts": face_part[fidx],
            "normals": z_to_y_up(np.asarray(mesh.face_normals[fidx], np.float32)).astype(np.float32),
            "name": name, "modelnet": mn, "snp": snp, "group": grp}


# ---------------------------------------------------------------------------------- file import
MESH_TYPES = {"ply", "obj", "stl", "off", "glb", "gltf"}


FILE_TYPES = MESH_TYPES | {"npy", "npz", "xyz", "txt", "csv", "pts", "pcd"}


def read_file(filename, data, n=8192, seed=0):
    """Read a mesh or point-cloud file (bytes), in the file's own axes.
    Returns dict(points [m,3], normals [m,3] or None, mesh: bool, info: str). Meshes are surface-sampled to n points
    (area-weighted, so the density is even), keeping the true face normal of every sample."""
    ext = filename.rsplit(".", 1)[-1].lower()
    nrm, mesh, info = None, False, ""
    if ext == "npy":
        a = np.load(io.BytesIO(data))
        pts = a.reshape(-1, a.shape[-1])[:, :3]
    elif ext == "npz":
        z = np.load(io.BytesIO(data))
        a = z[z.files[0]]
        pts = a.reshape(-1, a.shape[-1])[:, :3]
    elif ext in ("xyz", "txt", "csv", "pts"):
        text = data.decode("utf-8", "replace").replace(",", " ")
        rows = [ln.split() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith(("#", "//"))]
        rows = [r for r in rows if len(r) >= 3]
        try:
            pts = np.array([[float(v) for v in r[:3]] for r in rows], np.float32)
        except ValueError:  # a header line
            pts = np.array([[float(v) for v in r[:3]] for r in rows[1:]], np.float32)
    elif ext == "pcd":
        lines = data.decode("utf-8", "replace").splitlines()
        start = next(i for i, ln in enumerate(lines) if ln.startswith("DATA")) + 1
        if "ascii" not in lines[start - 1]:
            raise ValueError("Only ASCII .pcd files are supported")
        pts = np.array([[float(v) for v in ln.split()[:3]] for ln in lines[start:] if ln.strip()], np.float32)
    elif ext in MESH_TYPES:
        # Geometry only: materials / textures would pull in Pillow (absent here) and are never used.
        kw = {"skip_materials": True} if ext in ("obj", "ply", "glb", "gltf") else {}
        obj = trimesh.load(io.BytesIO(data), file_type=ext, process=False, **kw)
        if isinstance(obj, trimesh.Scene):
            parts = []  # bake each node's transform into a bare (vertices, faces) mesh, then merge
            for node in obj.graph.nodes_geometry:
                tf, gname = obj.graph[node]
                g = obj.geometry.get(gname)
                if isinstance(g, trimesh.Trimesh) and len(g.faces):
                    parts.append(trimesh.Trimesh(trimesh.transform_points(g.vertices, tf), g.faces, process=False))
                elif g is not None and hasattr(g, "vertices") and len(g.vertices):
                    parts.append(trimesh.PointCloud(trimesh.transform_points(g.vertices, tf)))
            if not parts:
                raise ValueError("The file contains no geometry")
            meshes = [p for p in parts if isinstance(p, trimesh.Trimesh)]
            obj = (trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]) if meshes else \
                trimesh.PointCloud(np.concatenate([p.vertices for p in parts]))
        if isinstance(obj, trimesh.Trimesh) and len(obj.faces):
            pts, fidx = trimesh.sample.sample_surface(obj, n, seed=seed)
            nrm = np.asarray(obj.face_normals[fidx], np.float32)
            mesh, info = True, f"{len(obj.vertices):,} vertices · {len(obj.faces):,} faces"
        else:  # a point-only .ply / .obj
            pts = np.asarray(obj.vertices)
    else:
        raise ValueError(f"Unsupported file type .{ext}. Use one of: " + ", ".join(sorted(FILE_TYPES)))
    pts = np.asarray(pts, np.float32)
    keep = np.isfinite(pts).all(1)
    pts = pts[keep]
    nrm = nrm[keep] if nrm is not None else None
    if len(pts) < 32:
        raise ValueError(f"Only {len(pts)} usable points in {filename}; need at least 32")
    if not info:
        info = f"{len(pts):,} points"
    if len(pts) > 200_000:
        sel = np.random.default_rng(seed).choice(len(pts), 200_000, replace=False)
        pts, nrm = pts[sel], (nrm[sel] if nrm is not None else None)
    return {"points": pts, "normals": nrm, "mesh": mesh, "info": info}


def load_file(filename, data, n=8192, z_up=False):
    """Points only (compatibility helper)."""
    pts = read_file(filename, data, n)["points"]
    return z_to_y_up(pts) if z_up else pts


# Public meshes fetched by the browser at runtime (alecjacobson/common-3d-test-models, raw GitHub = CORS enabled)
REMOTE = {
    "Stanford bunny": "stanford-bunny.obj", "Spot (cow)": "spot.obj", "Cow": "cow.obj", "Teapot": "teapot.obj",
    "Suzanne": "suzanne.obj", "Beetle": "beetle.obj", "Alligator": "alligator.obj", "Homer": "homer.obj",
    "Fandisk": "fandisk.obj", "Rocker arm": "rocker-arm.obj", "Armadillo": "armadillo.obj", "Horse": "horse.obj",
}
REMOTE_BASE = "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/"
