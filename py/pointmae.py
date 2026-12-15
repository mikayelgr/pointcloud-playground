"""Point-MAE family inference in numpy (runs in the browser via Pyodide / WebAssembly).

Mirrors the reference PyTorch code of Point-MAE (Pang et al., ECCV 2022):
    Group (FPS + KNN) -> mini-PointNet patch embedding -> [cls] + tokens, pos-embed(center)
    -> 12 x Block(x + pos) -> LayerNorm -> head
Pretraining (MAE): visible tokens -> encoder; decoder([enc(vis); mask_token] + pos) -> Linear -> 32x3 per masked patch.

Weights are the safetensors mirrors published by torch-pointcloud on Hugging Face (Point-MAE, ACT, PCP-MAE, Point-BERT).
"""
import numpy as np
from safetensors.numpy import load as st_load

BN_EPS = 1e-5
LN_EPS = 1e-5

MODELNET40 = ["airplane", "bathtub", "bed", "bench", "bookshelf", "bottle", "bowl", "car", "chair", "cone", "cup",
              "curtain", "desk", "door", "dresser", "flower_pot", "glass_box", "guitar", "keyboard", "lamp", "laptop",
              "mantel", "monitor", "night_stand", "person", "piano", "plant", "radio", "range_hood", "sink", "sofa",
              "stairs", "stool", "table", "tent", "toilet", "tv_stand", "vase", "wardrobe", "xbox"]
SCANOBJECTNN = ["bag", "bin", "box", "cabinet", "chair", "desk", "display", "door", "shelf", "table", "bed", "pillow",
                "sink", "sofa", "toilet"]
# ShapeNetPart: 16 categories, 50 parts (global part index = offset + local index)
SHAPENETPART = [("Airplane", ["body", "wing", "tail", "engine"]), ("Bag", ["handle", "body"]), ("Cap", ["panels", "peak"]),
                ("Car", ["roof", "hood", "wheel", "body"]), ("Chair", ["back", "seat", "leg", "arm"]),
                ("Earphone", ["earcup", "headband", "cord"]), ("Guitar", ["head", "neck", "body"]), ("Knife", ["blade", "handle"]),
                ("Lamp", ["base", "shade", "canopy", "tube"]), ("Laptop", ["keyboard", "screen"]),
                ("Motorbike", ["gas tank", "seat", "wheel", "handle", "light", "body"]), ("Mug", ["handle", "body"]),
                ("Pistol", ["barrel", "handle", "trigger"]), ("Rocket", ["body", "fin", "nose"]),
                ("Skateboard", ["wheel", "deck", "truck"]), ("Table", ["top", "leg", "support"])]
SNP_OFFSETS = np.cumsum([0] + [len(p) for _, p in SHAPENETPART])[:-1].tolist()


# ----------------------------------------------------------------------------- numeric helpers
def erf(x):
    # Abramowitz & Stegun 7.1.26 (|err| < 1.5e-7): exact-GELU as torch.nn.GELU() without needing scipy
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


def gelu(x):
    return (0.5 * x * (1.0 + erf(x * np.float32(0.7071067811865476)))).astype(np.float32)


def relu(x):
    return np.maximum(x, 0, dtype=np.float32)


def layer_norm(x, p):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return ((x - m) / np.sqrt(v + LN_EPS) * p["g"] + p["b"]).astype(np.float32)


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


# ----------------------------------------------------------------------------- geometry
def normalize(points):
    """Center at centroid, scale into the unit sphere (Point-MAE pc_normalize)."""
    p = np.asarray(points, np.float32)
    c = p.mean(0)
    p = p - c
    s = float(np.sqrt((p ** 2).sum(1)).max()) or 1.0
    return (p / s).astype(np.float32)


def fps(points, k, start=0):
    """Farthest point sampling (pointnet2 semantics: first index = start). Returns indices."""
    n = len(points)
    k = min(k, n)
    idx = np.zeros(k, np.int64)
    dist = np.full(n, 1e10, np.float32)
    far = start
    for i in range(k):
        idx[i] = far
        d = ((points - points[far]) ** 2).sum(1)
        np.minimum(dist, d, out=dist)
        far = int(dist.argmax())
    return idx


def sq_dists(a, b):
    """Pairwise squared distances [len(a), len(b)]."""
    return np.maximum((a * a).sum(1)[:, None] - 2.0 * a @ b.T + (b * b).sum(1)[None, :], 0.0)


def knn(points, queries, k):
    d = sq_dists(queries, points)
    part = np.argpartition(d, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(d, part, 1).argsort(1)
    return np.take_along_axis(part, order, 1)


def resample(points, n, rng=None):
    """Exactly n points: FPS when there are more, random duplication when fewer."""
    m = len(points)
    if m == n:
        return points
    rng = rng or np.random.default_rng(0)
    if m > n:
        if m > 12 * n:  # random pre-subsample huge clouds before FPS
            points = points[rng.choice(m, 12 * n, replace=False)]
        return points[fps(points, n)]
    extra = points[rng.integers(0, m, n - m)]
    return np.concatenate([points, extra], 0)


def group(points, num_groups, group_size, start=0):
    """Point-MAE Group: FPS centers + KNN patches expressed relative to their center."""
    cidx = fps(points, num_groups, start)
    centers = points[cidx]
    idx = knn(points, centers, group_size)
    neigh = points[idx] - centers[:, None, :]
    return {"centers": centers.astype(np.float32), "center_idx": cidx, "idx": idx, "neigh": neigh.astype(np.float32)}


def chamfer_l2(a, b):
    """Point-MAE 'cdl2': mean squared NN distance in both directions. a,b: [..., M, 3]"""
    d = ((a[..., :, None, :] - b[..., None, :, :]) ** 2).sum(-1)
    return d.min(-1).mean(-1) + d.min(-2).mean(-1)


def make_mask(centers, ratio, kind="random", seed=0):
    """Boolean mask over patches (True = masked). kind: random | block | top"""
    g = len(centers)
    k = int(ratio * g)
    mask = np.zeros(g, bool)
    rng = np.random.default_rng(seed)
    if kind == "block":  # nearest patches to a random seed patch (Point-MAE _mask_center_block)
        c = rng.integers(g)
        mask[np.argsort(((centers - centers[c]) ** 2).sum(1))[:k]] = True
    elif kind == "top":  # everything above a horizontal cut: shape completion from the bottom
        mask[np.argsort(-centers[:, 1])[:k]] = True
    else:  # Point-MAE _mask_center_rand
        mask[rng.permutation(g)[:k]] = True
    return mask


# ----------------------------------------------------------------------------- weights
def detect(names):
    has = names.__contains__
    if any(n.startswith("blocks.layers.") for n in names) or any("query_attn" in n for n in names):
        return "unsupported", "unsupported"
    if has("MAE_encoder.norm.weight") and has("increase_dim.lins.0.weight"):
        return "pointmae", "pretrain"
    if has("propagation_0.mlp.lins.0.weight"):
        return "pointmae", "partseg"
    if has("encoder.reduce_dim.weight"):
        return "pointbert", "cls"
    if has("pos_embed.1.lins.0.weight") and has("head.lins.0.weight"):
        return "pcpmae", "cls"
    if has("cls_token") and has("head.lins.0.weight"):
        return "pointmae", "cls"
    return "unknown", "unsupported"


class PointMAE:
    """A loaded checkpoint. `config` is the Hugging Face config.json of the mirror."""

    def __init__(self, tensors, config=None, name="model"):
        self.name = name
        self.config = config or {}
        hp = self.config.get("hparams", {})
        T = {k: v.astype(np.float32) for k, v in tensors.items() if "num_batches_tracked" not in k}
        self.n_params = int(sum(v.size for k, v in T.items() if "running_" not in k))
        self.family, self.task = detect(set(T))
        if self.task == "unsupported":
            raise ValueError(f"Unsupported checkpoint layout ({self.family})")

        def lin(p):
            w = T[p + ".weight"]
            return {"W": np.ascontiguousarray(w.reshape(w.shape[0], -1).T), "b": T.get(p + ".bias")}

        def bn(p):
            if p + ".running_mean" not in T:
                return None
            s = T[p + ".weight"] / np.sqrt(T[p + ".running_var"] + BN_EPS)
            return {"scale": s.astype(np.float32), "shift": (T[p + ".bias"] - T[p + ".running_mean"] * s).astype(np.float32)}

        def ln(p):
            return {"g": T[p + ".weight"], "b": T[p + ".bias"]}

        def blocks(p):
            out, i = [], 0
            while f"{p}.{i}.attn.qkv.weight" in T:
                q = f"{p}.{i}"
                out.append({"n1": ln(q + ".norm1"), "qkv": lin(q + ".attn.qkv"), "proj": lin(q + ".attn.proj"),
                            "n2": ln(q + ".norm2"), "fc1": lin(q + ".mlp.lins.0"), "fc2": lin(q + ".mlp.lins.1")})
                i += 1
            return out

        def embed(p):
            return {"l1": lin(p + ".local_mlp.lins.0"), "bn1": bn(p + ".local_mlp.norms.0.module"), "l2": lin(p + ".local_mlp.lins.1"),
                    "l3": lin(p + ".global_mlp.lins.0"), "bn3": bn(p + ".global_mlp.norms.0.module"), "l4": lin(p + ".global_mlp.lins.1")}

        def mlp2(p):
            return {"l1": lin(p + ".lins.0"), "l2": lin(p + ".lins.1")}

        def head(p):
            out, i = [], 0
            while f"{p}.lins.{i}.weight" in T:
                out.append((lin(f"{p}.lins.{i}"), bn(f"{p}.norms.{i}.module")))
                i += 1
            return out

        self.reduce = None
        self.cls_token = self.cls_pos = None
        self.decoder = None
        self.head = None
        self.seg = None
        self.sine_pos = False
        if self.task == "pretrain":
            self.embed = embed("MAE_encoder.encoder")
            self.pos = mlp2("MAE_encoder.pos_embed")
            self.blocks = blocks("MAE_encoder.blocks.blocks")
            self.norm = ln("MAE_encoder.norm")
            self.decoder = {"pos": mlp2("decoder_pos_embed"), "blocks": blocks("MAE_decoder.blocks"), "norm": ln("MAE_decoder.norm"),
                            "mask_token": T["mask_token"].reshape(-1), "increase": lin("increase_dim.lins.0")}
        elif self.family == "pointbert":
            self.embed = embed("encoder.encoder")
            self.reduce = lin("encoder.reduce_dim")
            self.pos = mlp2("encoder.pos_embed")
            self.blocks = blocks("encoder.blocks")
            self.norm = ln("encoder.norm")
            self.cls_token, self.cls_pos = T["encoder.cls_token"].reshape(1, -1), T["encoder.cls_pos"].reshape(1, -1)
            self.head = head("head")
        else:
            self.embed = embed("encoder")
            self.sine_pos = self.family == "pcpmae"
            self.pos = mlp2("pos_embed.1" if self.sine_pos else "pos_embed")
            self.blocks = blocks("blocks.blocks")
            self.norm = ln("norm_f")
            if "cls_token" in T:
                self.cls_token, self.cls_pos = T["cls_token"].reshape(1, -1), T["cls_pos"].reshape(1, -1)
            if self.task == "cls":
                self.head = head("head")
            if self.task == "partseg":
                self.seg = {"label": (lin("label_conv.lins.0"), bn("label_conv.norms.0.module")),
                            "prop": [(lin(f"propagation_0.mlp.lins.{i}"), bn(f"propagation_0.mlp.norms.{i}.module")) for i in (0, 1)],
                            "head": head("head"), "fetch": [3, 7, 11]}

        self.dim = self.blocks[0]["qkv"]["W"].shape[0]
        self.depth = len(self.blocks)
        self.heads = hp.get("num_heads", 6)
        self.decoder_heads = hp.get("decoder_num_heads", self.heads)
        self.num_groups = hp.get("num_groups", 128 if self.task == "partseg" else 64)
        self.group_size = hp.get("group_size", 32)
        self.num_points = self.config.get("num_points", self.num_groups * 16)
        classes = self.config.get("classes")
        if self.head is not None and not classes:
            nc = self.head[-1][0]["W"].shape[1]
            classes = MODELNET40 if nc == 40 else SCANOBJECTNN if nc == 15 else [f"class {i}" for i in range(nc)]
        self.classes = classes

    @classmethod
    def from_bytes(cls, data, config=None, name="model"):
        return cls(st_load(bytes(data)), config, name)

    # ------------------------------------------------------------------ modules
    @staticmethod
    def linear(x, L, bn=None, act=None):
        y = x @ L["W"]
        if L["b"] is not None:
            y = y + L["b"]
        if bn is not None:
            y = y * bn["scale"] + bn["shift"]
        if act == "relu":
            y = relu(y)
        elif act == "gelu":
            y = gelu(y)
        elif act == "leaky":
            y = np.where(y > 0, y, 0.2 * y)
        return y.astype(np.float32)

    def embed_patches(self, neigh):
        e, lin = self.embed, self.linear
        G, M, _ = neigh.shape
        h = lin(neigh.reshape(G * M, 3), e["l1"], e["bn1"], "relu")
        h = lin(h, e["l2"]).reshape(G, M, -1)
        g = np.broadcast_to(h.max(1, keepdims=True), h.shape)
        h = np.concatenate([g, h], -1).reshape(G * M, -1)
        h = lin(h, e["l3"], e["bn3"], "relu")
        tok = lin(h, e["l4"]).reshape(G, M, -1).max(1)
        if self.reduce is not None:
            tok = lin(tok, self.reduce)
        return tok

    def pos_embed(self, centers, p=None):
        p = p or self.pos
        x = centers
        if self.sine_pos and p is self.pos:
            x = sine_embed(centers, self.dim)
        return self.linear(self.linear(x, p["l1"], act="gelu"), p["l2"])

    def transformer(self, x, pos, blocks, heads, keep_attn=False, keep_hidden=False):
        T, D = x.shape
        hd = D // heads
        attn, hidden = [], []
        for b in blocks:
            x = x + pos
            h = layer_norm(x, b["n1"])
            qkv = self.linear(h, b["qkv"]).reshape(T, 3, heads, hd).transpose(1, 2, 0, 3)  # 3,H,T,hd
            q, k, v = qkv[0], qkv[1], qkv[2]
            a = softmax((q @ k.transpose(0, 2, 1)) / np.float32(np.sqrt(hd)))
            if keep_attn:
                attn.append(a)
            o = (a @ v).transpose(1, 0, 2).reshape(T, D)
            x = x + self.linear(o, b["proj"])
            h = layer_norm(x, b["n2"])
            x = x + self.linear(self.linear(h, b["fc1"], act="gelu"), b["fc2"])
            if keep_hidden:
                hidden.append(x)
        return x, attn, hidden

    # ------------------------------------------------------------------ pipeline
    def prepare(self, points, seed=0):
        return resample(normalize(points), self.num_points, np.random.default_rng(seed))

    def encode(self, pts, grp=None, keep=None, keep_attn=False, keep_hidden=False):
        grp = grp or group(pts, self.num_groups, self.group_size)
        tok = grp.get("tokens")
        if tok is None:
            tok = grp["tokens"] = self.embed_patches(grp["neigh"])
        ids = np.arange(len(tok)) if keep is None else np.asarray(keep)
        x, pos = tok[ids], self.pos_embed(grp["centers"][ids])
        if self.cls_token is not None:
            x = np.concatenate([self.cls_token, x], 0)
            pos = np.concatenate([self.cls_pos, pos], 0)
        x, attn, hidden = self.transformer(x, pos, self.blocks, self.heads, keep_attn, keep_hidden)
        return {"grp": grp, "x": layer_norm(x, self.norm), "attn": attn, "hidden": hidden, "has_cls": self.cls_token is not None}

    def global_feature(self, enc):
        x = enc["x"]
        if enc["has_cls"]:
            return np.concatenate([x[0], x[1:].max(0)])
        return np.concatenate([x.max(0), x.mean(0)])

    def classify(self, points, seed=0, keep_attn=False):
        if self.head is None:
            raise ValueError("This checkpoint has no classification head")
        pts = self.prepare(points, seed)
        enc = self.encode(pts, keep_attn=keep_attn)
        h = self.global_feature(enc)[None]
        for i, (L, bn) in enumerate(self.head):
            h = self.linear(h, L, bn, "relu" if i < len(self.head) - 1 else None)
        logits = h[0]
        return {"points": pts, "enc": enc, "logits": logits, "probs": softmax(logits), "classes": self.classes}

    def reconstruct(self, points, mask_ratio=0.6, mask_kind="random", seed=0):
        if self.decoder is None:
            raise ValueError("This checkpoint has no MAE decoder (load the Point-MAE pretrain checkpoint)")
        pts = self.prepare(points, seed)
        grp = group(pts, self.num_groups, self.group_size)
        mask = make_mask(grp["centers"], mask_ratio, mask_kind, seed)
        vis, msk = np.where(~mask)[0], np.where(mask)[0]
        enc = self.encode(pts, grp, keep=vis)
        if len(msk) == 0:
            return {"points": pts, "grp": grp, "mask": mask, "recon": np.zeros((0, self.group_size, 3), np.float32), "cd": np.zeros(0)}
        d = self.decoder
        x = np.concatenate([enc["x"], np.broadcast_to(d["mask_token"], (len(msk), self.dim))], 0)
        pos = np.concatenate([self.pos_embed(grp["centers"][vis], d["pos"]), self.pos_embed(grp["centers"][msk], d["pos"])], 0)
        x, _, _ = self.transformer(x, pos, d["blocks"], self.decoder_heads)
        rec = self.linear(layer_norm(x[len(vis):], d["norm"]), d["increase"]).reshape(len(msk), -1, 3)
        cd = chamfer_l2(rec, grp["neigh"][msk])
        return {"points": pts, "grp": grp, "mask": mask, "vis": vis, "msk": msk,
                "recon": rec + grp["centers"][msk][:, None, :], "cd": cd}

    def partseg(self, points, category, seed=0):
        if self.seg is None:
            raise ValueError("Not a part segmentation checkpoint")
        s, lin = self.seg, self.linear
        pts = self.prepare(points, seed)
        enc = self.encode(pts, keep_hidden=True)
        grp = enc["grp"]
        f = np.concatenate([layer_norm(enc["hidden"][i], self.norm) for i in s["fetch"]], -1)  # G, 1152
        onehot = np.zeros((1, 16), np.float32)
        onehot[0, category] = 1
        lab = lin(onehot, s["label"][0], s["label"][1], "leaky")[0]
        # PointNet feature propagation: 3-NN inverse-distance interpolation from patch centers to all points
        d = sq_dists(pts, grp["centers"])
        nn3 = np.argsort(d, 1)[:, :3]
        w = 1.0 / (np.take_along_axis(d, nn3, 1) + 1e-8)
        w = (w / w.sum(1, keepdims=True)).astype(np.float32)
        interp = (f[nn3] * w[..., None]).sum(1)
        h = np.concatenate([interp, pts], 1)  # torch-pointcloud: cat([interp, skip])
        for L, bn in s["prop"]:
            h = lin(h, L, bn, "relu")
        glob = np.concatenate([f.max(0), f.mean(0), lab])
        h = np.concatenate([h, np.broadcast_to(glob, (len(pts), len(glob)))], 1)
        for i, (L, bn) in enumerate(s["head"]):
            h = lin(h, L, bn, "relu" if i < len(s["head"]) - 1 else None)
        off, n = SNP_OFFSETS[category], len(SHAPENETPART[category][1])
        logits = h[:, off:off + n]
        return {"points": pts, "grp": grp, "labels": logits.argmax(1), "probs": softmax(logits, 1), "parts": SHAPENETPART[category][1]}


def sine_embed(p, dim):
    """PCP-MAE parameter-free sinusoidal embedding (torch-pointcloud PositionEmbeddingSine)."""
    nf = dim // 3 // 2 * 2
    dim_t = 10000.0 ** (2 * (np.arange(nf) // 2) / nf)
    arg = p[:, :, None] / dim_t  # n,3,nf
    out = np.where(np.arange(nf) % 2 == 0, np.sin(arg), np.cos(arg)).reshape(len(p), -1)
    if out.shape[1] < dim:
        out = np.pad(out, ((0, 0), (0, dim - out.shape[1])))
    return out.astype(np.float32)
