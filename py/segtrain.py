"""Custom part segmenter: frozen pretrained Point-MAE features + a small trainable head (scikit-learn).

The encoder is the self-supervised Point-MAE checkpoint and stays frozen. Every point gets a feature: the patch tokens of
encoder layers 3, 7 and 11 (the layers the official Point-MAE part-segmentation head reads), interpolated from the 3
nearest patch centres, plus the point's own position. A scikit-learn MLP learns the user's parts from those features,
from labels the user paints in the browser. Runs in the compute worker.
"""
import io
import pickle

import numpy as np

from pointmae import group, knn, layer_norm, normalize, resample, sq_dists

N_POINTS = 2048  # points per object, for labeling, training and prediction alike
N_GROUPS = 128  # patches (as in Point-MAE part segmentation)
GROUP_SIZE = 32
FETCH = (3, 7, 11)
SMOOTH_K = 8  # neighbours averaged after prediction, so labels don't speckle


def view_points(points):
    """The fixed set of points an object is labeled and segmented on: normalized, FPS-resampled (deterministic)."""
    return resample(normalize(points), N_POINTS, np.random.default_rng(0)).astype(np.float32)


def point_features(model, pts):
    """[N, 1152 + 3] features from the frozen encoder."""
    grp = group(pts, N_GROUPS, GROUP_SIZE)
    enc = model.encode(pts, grp, keep_hidden=True)
    f = np.concatenate([layer_norm(enc["hidden"][i], model.norm) for i in FETCH], -1)  # G, 3*384
    d = sq_dists(pts, grp["centers"])
    nn3 = np.argsort(d, 1)[:, :3]
    w = 1.0 / (np.take_along_axis(d, nn3, 1) + 1e-8)
    w = (w / w.sum(1, keepdims=True)).astype(np.float32)
    interp = (f[nn3] * w[..., None]).sum(1)
    return np.concatenate([interp, pts], 1).astype(np.float32)


def smooth(pts, probs, k=SMOOTH_K):
    nb = knn(pts, pts, k)
    return probs[nb].mean(1)


class Trainer:
    """Holds the training set between calls, so the page can train a few epochs at a time and show progress."""

    def __init__(self, n_parts, hidden=256, seed=0):
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler
        self.n_parts = n_parts
        self.scaler = StandardScaler()
        self.clf = MLPClassifier(hidden_layer_sizes=(hidden,), alpha=1e-3, batch_size=256, learning_rate_init=1e-3,
                                 random_state=seed)
        self.X, self.y, self.obj = [], [], []
        self.epoch = 0

    def add(self, feats, labels, obj_id, cap=1200, seed=0):
        """Labeled points of one object (label -1 = unlabeled, ignored). At most `cap` per object, balanced by part."""
        keep = np.where(labels >= 0)[0]
        if len(keep) > cap:
            rng = np.random.default_rng(seed)
            per = []  # a few of every part, then fill randomly: small parts must not vanish in the subsample
            for p in np.unique(labels[keep]):
                ids = keep[labels[keep] == p]
                per.append(rng.choice(ids, min(len(ids), cap // 4), replace=False))
            first = np.unique(np.concatenate(per))
            rest = np.setdiff1d(keep, first)
            fill = rng.choice(rest, max(0, min(len(rest), cap - len(first))), replace=False) if len(rest) else rest
            keep = np.concatenate([first, fill])
        self.X.append(feats[keep].astype(np.float16))
        self.y.append(labels[keep].astype(np.int64))
        self.obj.append(np.full(len(keep), obj_id))

    def prepare(self):
        """Split: whole held-out objects when there are 3+, else 20 % of the points. Returns a description of the split."""
        X, y, obj = np.concatenate(self.X).astype(np.float32), np.concatenate(self.y), np.concatenate(self.obj)
        ids = np.unique(obj)
        rng = np.random.default_rng(0)
        if len(ids) >= 3:
            hold = rng.choice(ids, max(1, round(len(ids) * 0.2)), replace=False)
            val = np.isin(obj, hold)
            how = f"{len(hold)} of {len(ids)} objects held out, never trained on"
        else:
            val = rng.random(len(y)) < 0.2
            how = "20% of the painted points held out (same objects)"
        self.scaler.fit(X[~val])
        self.Xt, self.yt = self.scaler.transform(X[~val]), y[~val]
        self.Xv, self.yv = self.scaler.transform(X[val]), y[val]
        self.X = self.y = self.obj = None
        return {"train": int(len(self.yt)), "val": int(len(self.yv)), "split": how}

    def step(self, epochs=2):
        classes = np.arange(self.n_parts)
        rng = np.random.default_rng(self.epoch)
        for _ in range(epochs):
            order = rng.permutation(len(self.yt))
            self.clf.partial_fit(self.Xt[order], self.yt[order], classes=classes)
            self.epoch += 1
        sub = rng.choice(len(self.yt), min(3000, len(self.yt)), replace=False)
        acc_t = float((self.clf.predict(self.Xt[sub]) == self.yt[sub]).mean())
        acc_v = float((self.clf.predict(self.Xv) == self.yv).mean()) if len(self.yv) else None
        return {"epoch": self.epoch, "loss": float(self.clf.loss_), "train_acc": acc_t, "val_acc": acc_v}

    def head(self):
        return Head(self.scaler, self.clf, self.n_parts)


class Head:
    def __init__(self, scaler, clf, n_parts):
        self.scaler, self.clf, self.n_parts = scaler, clf, n_parts

    def predict(self, pts, feats):
        """pts: view_points of an object, feats: point_features of them. Returns (labels, probs), smoothed."""
        probs = np.zeros((len(pts), self.n_parts), np.float32)
        probs[:, self.clf.classes_] = self.clf.predict_proba(self.scaler.transform(feats.astype(np.float32)))
        probs = smooth(pts, probs)
        return probs.argmax(1), probs

    def to_bytes(self):
        buf = io.BytesIO()
        pickle.dump({"scaler": self.scaler, "clf": self.clf, "n_parts": self.n_parts}, buf)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data):
        d = pickle.loads(data)
        return cls(d["scaler"], d["clf"], d["n_parts"])
