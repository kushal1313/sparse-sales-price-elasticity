"""Training / inference for sequence models (CPU friendly)."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import TrainConfig, elasticity_class
from .features import SEQ_FEATURES, Dataset, Scaler
from .models.sequence import ElasticityTransformer, RNNModel

DAYS_IDX = SEQ_FEATURES.index("days_before")


def build_model(kind: str, n_cat: int, cfg: TrainConfig) -> nn.Module:
    nf, ns = len(SEQ_FEATURES), 3
    if kind.startswith("transformer"):
        return ElasticityTransformer(nf, ns, n_cat, cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.ff_dim, cfg.dropout)
    return RNNModel(nf, ns, n_cat, kind, cfg.rnn_hidden, cfg.dropout)


class Batches:
    """Pre-scales and pads the whole dataset once; yields index batches."""

    def __init__(self, ds: Dataset, scaler: Scaler, y=None, w=None):
        n = len(ds.seqs)
        L = max(len(s) for s in ds.seqs)
        F = len(SEQ_FEATURES)
        self.x = np.zeros((n, L, F), np.float32)
        self.t = np.zeros((n, L, 1), np.float32)
        self.mask = np.zeros((n, L), bool)
        for i, s in enumerate(ds.seqs):
            self.x[i, : len(s)] = scaler.transform_seq(s)
            self.t[i, : len(s), 0] = s[:, DAYS_IDX]
            self.mask[i, : len(s)] = True
        self.static = scaler.transform_static(ds.static)
        self.cat = ds.category
        self.y = None if y is None else np.asarray(y, np.float32)
        self.w = np.ones(n, np.float32) if w is None else np.asarray(w, np.float32)
        self.cls = None if y is None else elasticity_class(self.y).astype(np.int64)
        self.n = n

    def get(self, idx):
        # trim padding to the longest sequence in the batch
        L = max(1, int(self.mask[idx].sum(1).max()))
        b = {
            "x": torch.from_numpy(self.x[idx, :L]), "t": torch.from_numpy(self.t[idx, :L]),
            "mask": torch.from_numpy(self.mask[idx, :L]), "cat": torch.from_numpy(self.cat[idx]),
            "static": torch.from_numpy(self.static[idx]),
        }
        if self.y is not None:
            b.update(y=torch.from_numpy(self.y[idx]), w=torch.from_numpy(self.w[idx]),
                     cls=torch.from_numpy(self.cls[idx]))
        return b

    def iterate(self, bs, shuffle, rng=None):
        order = rng.permutation(self.n) if shuffle else np.arange(self.n)
        for i in range(0, self.n, bs):
            yield self.get(order[i:i + bs])


def _forward(model, b, **kw):
    return model(b["x"], b["mask"], b["cat"], b["static"], b["t"], **kw)


class SeqTrainer:
    def __init__(self, kind: str, n_cat: int, cfg: TrainConfig, scaler: Scaler | None = None):
        self.kind, self.cfg, self.n_cat = kind, cfg, n_cat
        torch.manual_seed(cfg.seed)
        torch.set_num_threads(cfg.threads)
        self.model = build_model(kind, n_cat, cfg)
        self.scaler = scaler
        self.history: list[dict] = []

    def fit(self, train: Dataset, y, w, val: Dataset, yv, wv, lr=None, epochs=None, log=print):
        cfg = self.cfg
        if self.scaler is None:
            self.scaler = Scaler().fit(train)
        tb, vb = Batches(train, self.scaler, y, w), Batches(val, self.scaler, yv, wv)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr or cfg.lr, weight_decay=cfg.weight_decay)
        epochs = epochs or cfg.epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr or cfg.lr, total_steps=epochs * (tb.n // cfg.batch_size + 1))
        huber, ce = nn.HuberLoss(reduction="none", delta=0.5), nn.CrossEntropyLoss(reduction="none")
        rng = np.random.default_rng(cfg.seed)
        best, best_state, bad = float("inf"), None, 0
        for ep in range(epochs):
            t = time.time()
            self.model.train()
            tot = 0.0
            for b in tb.iterate(cfg.batch_size, True, rng):
                eps, logits = _forward(self.model, b)
                loss = ((huber(eps, b["y"]) + cfg.cls_loss_weight * ce(logits, b["cls"])) * b["w"]).sum() / b["w"].sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += loss.item() * len(b["y"])
            pv = self._predict_batches(vb)[0]
            vmae = float(np.average(np.abs(pv - vb.y), weights=vb.w))  # validation uses LABELS only (no truth)
            self.history.append({"epoch": ep, "train_loss": tot / tb.n, "val_mae_label": vmae, "sec": time.time() - t})
            if vmae < best - 1e-4:
                best, best_state, bad = vmae, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad += 1
            log(f"  [{self.kind}] epoch {ep:2d} loss {tot / tb.n:.4f} val_mae(label) {vmae:.4f} ({time.time() - t:.1f}s)")
            if bad >= cfg.patience:
                break
        self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _predict_batches(self, bt: Batches, mc: int = 0):
        """Returns mean eps, std eps (MC dropout), class probabilities."""
        if mc:
            self.model.train()  # keep dropout on for Monte-Carlo sampling
        else:
            self.model.eval()
        mus, sds, probs = [], [], []
        for b in bt.iterate(1024, False):
            if mc:
                runs = [_forward(self.model, b) for _ in range(mc)]
                e = torch.stack([r[0] for r in runs])
                p = torch.stack([r[1].softmax(-1) for r in runs]).mean(0)
                mus.append(e.mean(0).numpy()); sds.append(e.std(0).numpy()); probs.append(p.numpy())
            else:
                e, lg = _forward(self.model, b)
                mus.append(e.numpy()); sds.append(np.zeros(len(e), np.float32)); probs.append(lg.softmax(-1).numpy())
        self.model.eval()
        return np.concatenate(mus), np.concatenate(sds), np.concatenate(probs)

    def predict(self, ds: Dataset, mc: int = 0):
        return self._predict_batches(Batches(ds, self.scaler), mc)

    @torch.no_grad()
    def attention(self, ds: Dataset, i: int) -> np.ndarray:
        """Last-layer attention from the summary token to each history step (length L_i)."""
        if not self.kind.startswith("transformer"):
            raise ValueError("attention only for transformer")
        self.model.eval()
        b = Batches(ds, self.scaler).get(np.array([i]))
        _, _, attns = _forward(self.model, b, return_attn=True)
        return attns[-1][0, 0, 1:].numpy()

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "model.pt")
        (path / "meta.json").write_text(json.dumps({"kind": self.kind, "n_cat": self.n_cat,
                                                    "cfg": self.cfg.__dict__, "scaler": self.scaler.state(),
                                                    "history": self.history}))

    @classmethod
    def load(cls, path: Path) -> "SeqTrainer":
        meta = json.loads((path / "meta.json").read_text())
        tr = cls(meta["kind"], meta["n_cat"], TrainConfig(**meta["cfg"]), Scaler.from_state(meta["scaler"]))
        tr.model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
        tr.model.eval()
        tr.history = meta.get("history", [])
        return tr
