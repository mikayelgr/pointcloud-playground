"""Classic point-cloud networks in numpy, for the torch-pointcloud checkpoints on Hugging Face.

PointNet, PointNet++ (SSG / MSG), DGCNN, PointMLP, PCT and PointNeXt: classification and ShapeNetPart part
segmentation. Each forward pass mirrors the torch-pointcloud modules (PyTorch Geometric conventions: packed
points, `MLP` with `lins.i` / `norms.i.module`, `act_first`, `plain_last`) and reads its hyper-parameters from
the checkpoint's config.json. Inference only: BatchNorm uses running statistics, dropout is off.
"""
import numpy as np
from safetensors.numpy import load as st_load

from pointmae import MODELNET40, SCANOBJECTNN, SHAPENETPART, SNP_OFFSETS, fps, normalize, softmax, sq_dists

BN_EPS = 1e-5


# ----------------------------------------------------------------------------- activations
def _relu(x):
    return np.maximum(x, 0)


def _leaky(slope):
    return lambda x: np.where(x > 0, x, x * np.float32(slope))


def _gelu(x):
    from pointmae import gelu
    return gelu(x)


def make_act(name, kwargs=None):
    if name is None:
        return lambda x: x
    if name == "relu":
        return _relu
    if name == "leaky_relu":
        return _leaky((kwargs or {}).get("negative_slope", 0.01))
    if name == "gelu":
        return _gelu
    raise ValueError(f"Unsupported activation {name}")


# ----------------------------------------------------------------------------- neighborhoods
def fps_count(points, count):
    return fps(points, count)


def fps_ratio(points, ratio):
    return fps(points, int(np.ceil(ratio * len(points))))


def knn_idx(src, dst, k):
    """k nearest src points for every dst point (closest first), [len(dst), k]."""
    d = sq_dists(dst, src)
    k = min(k, len(src))
    part = np.argpartition(d, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(d, part, 1).argsort(1, kind="stable")
    return np.take_along_axis(part, order, 1)


def ball_query(src, dst, r, k):
    """Ball query keeping the first k sources in index order (the CUDA / PointNet++ reference semantics).
    Returns (idx [M, k], valid [M, k])."""
    d = sq_dists(dst, src)
    inside = d < r * r
    k = min(k, len(src))
    idx = np.argsort(~inside, axis=1, kind="stable")[:, :k]
    valid = np.arange(k)[None, :] < np.minimum(inside.sum(1), k)[:, None]
    idx = np.where(valid, idx, idx[:, :1])  # pad with the first neighbour (harmless under max-aggregation)
    return idx, valid


def masked_max(msg, valid):
    """msg [M, k, C], valid [M, k] -> [M, C]"""
    if valid is None or valid.all():
        return msg.max(1)
    return np.where(valid[..., None], msg, -np.inf).max(1).astype(np.float32)


def interpolate(x, pos_x, pos_y, k=3, weighting="squared", eps=1e-16):
    """torch-pointcloud knn_interpolate: inverse-distance weighted k-NN, from (x, pos_x) onto pos_y."""
    k = min(k, len(pos_x))
    if k == 1:
        return x[knn_idx(pos_x, pos_y, 1)[:, 0]]
    idx = knn_idx(pos_x, pos_y, k)
    d2 = ((pos_x[idx] - pos_y[:, None]) ** 2).sum(-1)
    w = 1.0 / (d2 + eps) if weighting == "squared" else 1.0 / (np.sqrt(d2) + eps)
    w = (w / w.sum(1, keepdims=True)).astype(np.float32)
    return (x[idx] * w[..., None]).sum(1)


def estimate_normals(p, k=16):
    """PCA normals, oriented away from the centroid (only used when the input has no normals)."""
    idx = knn_idx(p, p, min(k, len(p)))
    nb = p[idx] - p[idx].mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vec = np.linalg.eigh(cov)
    n = vec[:, :, 0]
    flip = ((p - p.mean(0)) * n).sum(1) < 0
    n[flip] *= -1
    return n.astype(np.float32)


def sample_idx(m, n, points, seed=0):
    """Indices of exactly n points: FPS when there are more, random duplication when fewer."""
    rng = np.random.default_rng(seed)
    if m == n:
        return np.arange(m)
    if m > n:
        pool = np.arange(m)
        if m > 12 * n:
            pool = np.sort(rng.choice(m, 12 * n, replace=False))
        return pool[fps(points[pool], n)]
    return np.concatenate([np.arange(m), rng.integers(0, m, n - m)])


# ----------------------------------------------------------------------------- base
class Net:
    """Shared plumbing: tensors, PyG-style MLP / BatchNorm, preprocessing, result dicts."""
    num_points = 1024
    family = "net"

    def __init__(self, tensors, config=None, name="model"):
        self.name = name
        self.config = config or {}
        self.h = self.config.get("hparams", {})
        self.t = {k: np.asarray(v, np.float32) for k, v in tensors.items() if np.asarray(v).dtype.kind == "f"}
        self.n_params = int(sum(v.size for k, v in tensors.items()
                                if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))))
        self.act = make_act(self.h.get("act", "relu"), self.h.get("act_kwargs"))
        self.act_first = bool(self.h.get("act_first", False))
        nc = self.h.get("num_classes", 0)
        self.classes = self.config.get("classes") or (MODELNET40 if nc == 40 else SCANOBJECTNN if nc == 15 else
                                                     [f"class {i}" for i in range(nc)])
        self.ds = name.split(".")[1] if "." in name else ""
        self.is_seg = "num_categories" in self.h
        if self.is_seg or "-2048" in self.ds:
            self.num_points = 2048

    @classmethod
    def from_bytes(cls, data, config=None, name="model"):
        return cls(st_load(bytes(data)), config, name)

    def has(self, k):
        return k in self.t

    # -- layers
    def lin(self, p, x):
        y = x @ self.t[p + ".weight"].T
        b = self.t.get(p + ".bias")
        return y + b if b is not None else y

    def norm(self, p, x):
        """BatchNorm (PyG wrapper `.module` or plain) with running stats; LayerNorm otherwise; identity if absent."""
        for q in (p + ".module", p):
            if q + ".running_mean" in self.t:
                t = self.t
                inv = t.get(q + ".weight", 1.0) / np.sqrt(t[q + ".running_var"] + BN_EPS)
                return (x - t[q + ".running_mean"]) * inv + t.get(q + ".bias", 0.0)
            if q + ".weight" in self.t:
                m = x.mean(-1, keepdims=True)
                v = ((x - m) ** 2).mean(-1, keepdims=True)
                return (x - m) / np.sqrt(v + 1e-5) * self.t[q + ".weight"] + self.t.get(q + ".bias", 0.0)
        return x

    def mlp(self, p, x, act=None, act_first=None, plain_last=True, last_act=True):
        """torch_geometric.nn.MLP. `last_act=False` is torch-pointcloud's _PlainLastActMLP (norm, no act, last)."""
        act = self.act if act is None else act
        af = self.act_first if act_first is None else act_first
        n = 0
        while f"{p}.lins.{n}.weight" in self.t:
            n += 1
        for i in range(n):
            x = self.lin(f"{p}.lins.{i}", x)
            if plain_last and i == n - 1:
                break
            use_act = last_act or i < n - 1
            if af and use_act:
                x = act(x)
            x = self.norm(f"{p}.norms.{i}", x)
            if not af and use_act:
                x = act(x)
        return x.astype(np.float32)

    def edge_conv(self, p, x_src, x_dst, idx, act=None):
        """EdgeConv: max_j nn([x_i, x_j - x_i]) over the neighbour table idx [M, k]."""
        xi = np.broadcast_to(x_dst[:, None], (len(x_dst), idx.shape[1], x_dst.shape[1]))
        msg = np.concatenate([xi, x_src[idx] - xi], -1).reshape(-1, 2 * x_dst.shape[1])
        out = self.mlp(p, msg, act=act, plain_last=False)
        return out.reshape(len(x_dst), idx.shape[1], -1).max(1)

    # -- preprocessing
    def features(self, pos, normals):
        """Per-point input features `x` (or None) following each checkpoint's torch-pointcloud transform."""
        c = self.h.get("in_channels", 0)
        height = pos[:, 1:2] - pos[:, 1:2].min()
        if c == 0:
            return None
        if c == 1:
            return height
        if c == 4:
            return np.concatenate([pos, height], 1)
        if c == 7:
            return np.concatenate([pos, normals, height], 1)
        if c == 6:
            return np.concatenate([pos, normals], 1)
        if c == 3 and self.normals_as_x():
            return normals
        return None  # in_channels 3 with x missing: the models fall back to x = pos

    def normals_as_x(self):
        return self.ds.startswith("shapenetpart") or self.name.startswith(("pointnet2-msg", "pointconv"))

    def needs_normals(self):
        c = self.h.get("in_channels", 0)
        return c in (6, 7) or (c == 3 and self.normals_as_x())

    def prepare(self, points, normals=None, seed=0):
        pts = np.asarray(points, np.float32)
        idx = sample_idx(len(pts), self.num_points, pts, seed)
        pos = normalize(pts[idx])
        if normals is not None:
            nrm = np.asarray(normals, np.float32)[idx]
        elif self.needs_normals():
            nrm = estimate_normals(pos)
        else:
            nrm = np.zeros_like(pos)
        return pos, nrm

    # -- public API (same shape of results as pointmae.PointMAE)
    def classify(self, points, normals=None, seed=0):
        pos, nrm = self.prepare(points, normals, seed)
        out = self.forward_cls(pos, self.features(pos, nrm))
        logits = out["logits"]
        return {"points": pos, "logits": logits, "probs": softmax(logits), "classes": self.classes,
                "centers": out.get("centers"), "saliency": out.get("saliency"), "feature": out.get("feature")}

    def partseg(self, points, category, normals=None, seed=0):
        pos, nrm = self.prepare(points, normals, seed)
        onehot = np.zeros(16, np.float32)
        onehot[category] = 1
        logits = self.forward_seg(pos, self.features(pos, nrm), onehot)
        off, n = SNP_OFFSETS[category], len(SHAPENETPART[category][1])
        lg = logits[:, off:off + n]
        return {"points": pos, "labels": lg.argmax(1), "probs": softmax(lg, 1), "parts": SHAPENETPART[category][1]}

    @staticmethod
    def saliency_of(x):
        """Critical-point score for a max-pooled feature map x [N, C]: how many channels each point wins."""
        return np.bincount(x.argmax(0), minlength=len(x)).astype(np.float32)


# ----------------------------------------------------------------------------- PointNet
class PointNet(Net):
    family = "PointNet"

    def tnet(self, p, x, feats=None, k=None):
        xt = x if feats is None else np.concatenate([x, feats], 1)
        xt = self.mlp(p + ".local_nn", xt, plain_last=False).max(0, keepdims=True)
        xt = self.mlp(p + ".global_nn", xt, plain_last=False)
        k = x.shape[1]
        m = self.lin(p + ".transform", xt).reshape(k, k) + np.eye(k, dtype=np.float32)
        return x @ m

    def forward_cls(self, pos, x):
        h = self.h
        xp = self.tnet("encoder.stnet", pos, x if h.get("input_transform_uses_features") else None)
        x = xp if x is None else np.concatenate([xp, x], 1)
        x = self.mlp("encoder.mlp1", x, plain_last=False)
        if self.has("encoder.ftnet.transform.weight"):
            x = self.tnet("encoder.ftnet", x)
        x = self.mlp("encoder.mlp2", x, plain_last=True)
        out_act = self.act if h.get("act_last", True) else (lambda v: v)
        x = self.norm("encoder.out_norm", out_act(x)) if self.act_first else out_act(self.norm("encoder.out_norm", x))
        g = x.max(0)
        return {"logits": self.mlp("head", g[None])[0], "saliency": self.saliency_of(x), "feature": g}


# ----------------------------------------------------------------------------- PointNet++
class PointNet2(Net):
    family = "PointNet++"

    def set_abstraction(self, p, x, pos, i):
        h = self.h
        if h.get("num_points"):
            cidx = fps_count(pos, h["num_points"][i])
        else:
            cidx = fps_ratio(pos, h["ratios"][i])
        dst = pos[cidx]
        radii, ks = h["radii"][i], h["num_neighbors"][i]
        radii = radii if isinstance(radii, list) else [radii]
        ks = ks if isinstance(ks, list) else [ks]
        outs = []
        for s, (r, k) in enumerate(zip(radii, ks)):
            idx, valid = ball_query(pos, dst, r, k)
            rel = pos[idx] - dst[:, None]
            if h.get("normalize_pos", True):
                rel = rel / r
            if x is None:
                msg = rel
            elif h.get("pos_first", False):
                msg = np.concatenate([rel, x[idx]], -1)
            else:
                msg = np.concatenate([x[idx], rel], -1)
            M, K, C = msg.shape
            y = self.mlp(f"{p}.convs.{s}.local_nn", msg.reshape(-1, C), plain_last=False).reshape(M, K, -1)
            outs.append(masked_max(y, valid))
        return np.concatenate(outs, 1), dst

    def encode(self, pos, x):
        if x is None and self.h.get("in_channels", 0) == 3:
            x = pos
        if self.has("encoder.stem.weight"):
            x = self.lin("encoder.stem", x)
        levels = [(x, pos)]
        n = len(self.h["sa_channels"])
        for i in range(n):
            x, pos = self.set_abstraction(f"encoder.sa_blocks.{i}", x, pos, i)
            levels.append((x, pos))
        return levels

    def forward_cls(self, pos, x):
        levels = self.encode(pos, x)
        x, p = levels[-1]
        if self.has("aggr.lins.0.weight"):
            if self.h.get("aggr_use_pos"):
                x = np.concatenate([x, p], 1)
            x = self.mlp("aggr", x, plain_last=False)
        g = x.max(0)
        return {"logits": self.mlp("head", g[None])[0], "centers": p, "feature": g}

    def forward_seg(self, pos, x, onehot):
        h = self.h
        levels = self.encode(pos, x)
        xe, pe = levels[-1]
        g = np.concatenate([xe, pe], 1) if h.get("global_use_pos", True) else xe
        g = self.mlp("global_sa.mlp", g, plain_last=False).max(0, keepdims=True)
        gpos = np.zeros((1, 3), np.float32)
        x_in, pos_in = levels[0]
        skip0 = [x_in, pos_in] if x_in is not None else [pos_in]
        if h.get("use_category", True):
            skip0.append(np.broadcast_to(onehot, (len(pos_in), 16)))
        skips = [(np.concatenate(skip0, 1), pos_in)] + levels[1:]
        nb = len(h["fp_channels"])
        fk = h.get("fp_k")
        ks = [1] + [3] * (nb - 1) if fk is None else ([fk] * nb if isinstance(fk, int) else fk)
        cur, cpos = g, gpos
        for i, (sx, spos) in enumerate(reversed(skips)):
            interp = interpolate(cur, cpos, spos, ks[i], "squared", h.get("fp_eps", 1e-16))
            cur = self.mlp(f"decoder.fp_blocks.{i}.mlp", np.concatenate([interp, sx], 1), plain_last=False)
            cpos = spos
        if self.has("head.lins.0.weight"):
            return self.mlp("head", cur)
        return self.lin("head", cur)


# ----------------------------------------------------------------------------- DGCNN
class DGCNN(Net):
    family = "DGCNN"

    def dynamic_tnet(self, p, x):
        idx = knn_idx(x, x, self.h.get("stnet_num_neighbors", 20))
        xt = self.edge_conv(p + ".edge_conv.nn", x, x, idx)
        xt = self.mlp(p + ".local_nn", xt, plain_last=False).max(0, keepdims=True)
        xt = self.mlp(p + ".global_nn", xt, plain_last=False)
        m = self.lin(p + ".transform", xt).reshape(3, 3) + np.eye(3, dtype=np.float32)
        return x @ m

    def encode(self, pos, x):
        h = self.h
        if self.has("stnet.edge_conv.nn.lins.0.weight"):
            pos = self.dynamic_tnet("stnet", pos)
        x = pos if x is None else np.concatenate([x, pos], 1)
        ks = h["num_neighbors"] if isinstance(h["num_neighbors"], list) else [h["num_neighbors"]] * len(h["channels"])
        outs = []
        for i in range(len(h["channels"])):
            src = pos if i == 0 else x
            idx = knn_idx(src, src, ks[i])
            x = self.edge_conv(f"encoder.blocks.{i}.conv.nn", x, x, idx)
            outs.append(x)
        return np.concatenate(outs, 1)

    def forward_cls(self, pos, x):
        x = self.encode(pos, x)
        if self.has("proj.lins.0.weight"):
            x = self.mlp("proj", x, plain_last=False)
        pools = self.h.get("global_pool", "max")
        pools = pools if isinstance(pools, list) else [pools]
        g = np.concatenate([x.max(0) if p == "max" else x.mean(0) for p in pools])
        return {"logits": self.mlp("head", g[None])[0], "saliency": self.saliency_of(x), "feature": g}

    def forward_seg(self, pos, x, onehot):
        x = self.encode(pos, x)
        g = self.mlp("proj", x, plain_last=False).max(0)
        c = self.mlp("cat_embed", onehot[None], plain_last=False)[0]
        glob = np.concatenate([g, c])
        x = np.concatenate([np.broadcast_to(glob, (len(x), len(glob))), x], 1)
        return self.mlp("head", x)


# ----------------------------------------------------------------------------- PointMLP
class PointMLP(Net):
    family = "PointMLP"

    def res_block(self, p, x):
        idt = x
        x = self.lin(p + ".lin1", x)
        x = self.act(self.norm(p + ".norm1", x))
        x = self.lin(p + ".lin2", x)
        return self.act(self.norm(p + ".norm2", x) + idt)

    def seq(self, p, x):
        i = 0
        while self.has(f"{p}.{i}.lin1.weight") or self.has(f"{p}.{i}.stem.weight"):
            if self.has(f"{p}.{i}.stem.weight"):  # LinearBlock
                x = self.act(self.norm(f"{p}.{i}.norm", self.lin(f"{p}.{i}.stem", x)))
            else:
                x = self.res_block(f"{p}.{i}", x)
            i += 1
        return x

    def forward_cls(self, pos, x):
        h = self.h
        x = pos if x is None else x
        x = self.mlp("stem", x, plain_last=False)
        nb = len(h["encoder_channels"]) - 1
        for i in range(nb):
            p = f"encoder.blocks.{i}"
            r = h["ratios"][i]
            didx = fps_ratio(pos, r) if r else np.arange(len(pos))
            pd, xd = pos[didx], x[didx]
            idx = knn_idx(pos, pd, h["num_neighbors"][i])
            xj, xi = x[idx], np.broadcast_to(xd[:, None], (len(xd), idx.shape[1], x.shape[1]))
            if h.get("use_pos", True):
                xj = np.concatenate([xj, pos[idx]], -1)
                xi_n = np.concatenate([xi, np.broadcast_to(pd[:, None], (len(pd), idx.shape[1], 3))], -1)
            else:
                xi_n = xi
            mean = xi_n if h.get("normalize", "center") == "anchor" else xj.mean(1, keepdims=True)
            msg = xj - mean
            if h.get("std_mode", "graph") == "batch":
                msg = msg / (msg.std(ddof=1) + 1e-5)
            else:
                msg = msg / np.sqrt((msg ** 2).mean() + 1e-5)
            msg = self.t[p + ".conv.alpha"] * msg + self.t[p + ".conv.beta"]
            msg = np.concatenate([msg, xi], -1)
            M, K, C = msg.shape
            y = self.seq(p + ".conv.local_nn", msg.reshape(-1, C)).reshape(M, K, -1).max(1)
            x = self.seq(p + ".pos_mlp", y)
            pos = pd
        g = x.max(0) if h.get("global_pool", "max") == "max" else x.mean(0)
        return {"logits": self.mlp("head", g[None])[0], "centers": pos, "feature": g}


# ----------------------------------------------------------------------------- PCT
class PCT(Net):
    family = "PCT"

    def offset_attention(self, p, x):
        q = x @ self.t[p + ".qk.weight"].T
        a = softmax(q @ q.T, -1)
        a = a / (1e-9 + a.sum(0, keepdims=True))
        off = x - a.T @ self.lin(p + ".v", x)
        off = self.act(self.norm(p + ".norm", self.lin(p + ".proj", off)))
        return (x + off).astype(np.float32), a

    def forward_cls(self, pos, x):
        h = self.h
        x = pos if x is None else np.concatenate([x, pos], 1)
        x = self.mlp("stem", x, plain_last=False)
        ks = h["num_neighbors"] if isinstance(h["num_neighbors"], list) else [h["num_neighbors"]] * len(h["channels"])
        for i, n in enumerate(h["num_points"]):
            cidx = fps_count(pos, n)
            pd = pos[cidx]
            idx = knn_idx(pos, pd, ks[i])
            x = self.edge_conv(f"embed.{i}.conv.nn", x, x[cidx], idx)
            pos = pd
        tok = self.mlp("attention_in", x, plain_last=False)
        outs, maps = [], []
        for i in range(h.get("num_attention_blocks", 4)):
            tok, a = self.offset_attention(f"attention.{i}", tok)
            outs.append(tok)
            maps.append(a)
        head_act = make_act(h.get("head_act", "leaky_relu"), h.get("head_act_kwargs", {"negative_slope": 0.2}))
        x = self.mlp("proj", np.concatenate(outs + [x], 1), act=head_act, plain_last=False)
        g = x.max(0)
        return {"logits": self.mlp("head", g[None], act=head_act)[0], "centers": pos, "feature": g, "attention": maps}


# ----------------------------------------------------------------------------- PointNeXt
class PointNeXt(Net):
    family = "PointNeXt"

    def sa(self, p, x, pos, i):
        h = self.h
        cidx = fps_ratio(pos, h["ratios"][i])
        dst, xd = pos[cidx], x[cidx]
        r, k = h["radiuses"][i], h["num_neighbors"][i]
        idx, valid = ball_query(pos, dst, r, k)
        msg = np.concatenate([(pos[idx] - dst[:, None]) / r, x[idx]], -1)
        M, K, C = msg.shape
        y = self.mlp(f"{p}.convs.0.local_nn", msg.reshape(-1, C), plain_last=False, last_act=False).reshape(M, K, -1)
        y = masked_max(y, valid)
        if h.get("sa_use_res", True):
            skip = self.mlp(f"{p}.skip_convs.0", xd, plain_last=True) if self.has(f"{p}.skip_convs.0.lins.0.weight") else xd
            y = self.act(y + skip)
        return y, dst

    def res_block(self, p, x, pos, r, k):
        idt = x
        idx, valid = ball_query(pos, pos, r, k)
        msg = np.concatenate([(pos[idx] - pos[:, None]) / r, x[idx]], -1)
        M, K, C = msg.shape
        y = masked_max(self.mlp(p + ".conv.local_nn", msg.reshape(-1, C), plain_last=False).reshape(M, K, -1), valid)
        y = self.mlp(p + ".mlp", y, plain_last=False, last_act=False)
        return self.act(y + idt)

    def encode(self, pos, x):
        h = self.h
        x = pos if x is None else x
        if self.has("stem.lins.0.weight"):
            x = self.mlp("stem", x, plain_last=h.get("stem_plain_last", True))
        levels = [(x, pos)]
        for i in range(len(h["encoder_channels"])):
            p = f"encoder.blocks.{i}"
            x, pos = self.sa(p + ".downsample", x, pos, i)
            j = 0
            while self.has(f"{p}.layers.{j}.conv.local_nn.lins.0.weight"):
                x = self.res_block(f"{p}.layers.{j}", x, pos, h["radiuses"][i + 1], h["num_neighbors"][i + 1])
                j += 1
            levels.append((x, pos))
        return levels

    def forward_cls(self, pos, x):
        levels = self.encode(pos, x)
        x, p = levels[-1]
        if self.has("global_sa.lins.0.weight"):
            x = self.mlp("global_sa", np.concatenate([p, x], 1), plain_last=False)
        g = x.max(0)
        return {"logits": self.mlp("head", g[None])[0], "centers": p, "feature": g}

    def forward_seg(self, pos, x, onehot):
        h = self.h
        levels = self.encode(pos, x)
        x, p = levels[-1]
        relu = _relu
        emb1 = relu(self.lin("decoder.global_conv1.0", levels[-2][0])).max(0)
        emb2 = relu(self.lin("decoder.global_conv2.0", x)).max(0)
        plain = h.get("decoder_plain_last", True)
        skips = levels[:-1]
        nb = len(skips)
        for i in range(nb):
            sx, sp = skips[nb - 1 - i]
            if i == nb - 1:
                sx = np.concatenate([sx, np.broadcast_to(np.concatenate([emb1, emb2, onehot]), (len(sx), 64 + 128 + 16))], 1)
            interp = interpolate(x, p, sp, 3, "inverse", 1e-16)
            x = self.mlp(f"decoder.blocks.{i}.mlp", np.concatenate([interp, sx], 1), plain_last=plain)
            p = sp
        x = np.concatenate([x, np.broadcast_to(x.max(0), x.shape), np.broadcast_to(x.mean(0), x.shape)], 1)
        return self.mlp("head", x)


# ----------------------------------------------------------------------------- registry
FAMILIES = {
    "pointnet": PointNet,
    "pointnet2": PointNet2, "pointnet2-ssg": PointNet2, "pointnet2-msg": PointNet2,
    "dgcnn": DGCNN,
    "pointmlp-base": PointMLP, "pointmlp-elite": PointMLP,
    "pct": PCT,
    "pointnext-sm": PointNeXt, "pointnext-sm-c64": PointNeXt, "pointnext-sm-c160": PointNeXt,
}
# (architecture, task) pairs implemented here
RUNNABLE = {(a, "classification") for a in FAMILIES} | {
    ("pointnet2-ssg", "part-segmentation"), ("pointnet2-msg", "part-segmentation"), ("dgcnn", "part-segmentation"),
    ("pointnext-sm", "part-segmentation"), ("pointnext-sm-c64", "part-segmentation"), ("pointnext-sm-c160", "part-segmentation")}


def build(data, config, name):
    arch = name.split(".")[0]
    return FAMILIES[arch].from_bytes(data, config, name)
