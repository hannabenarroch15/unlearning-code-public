"""
cosu_experiments.py
===================

Experiments for "Counterfactual Certification for Sequential Unlearning with Long-Run Performance Guarantees":
Counterfactual Sequential Unlearning (CoSU) for independent deletion requests of variable size.

Setting: FEMNIST digits, user-level deletions (a request removes all the records of one writer, or of one
"organization" of writers who leave together). Features: frozen ImageNet ResNet-18 cut at layer 2,
global-average pooled, whitened with 500 *public* writers, unit row norm (no PCA). With these features one
gradient step is far from enough: the accuracy keeps improving for about 4 kappa steps, so the cost of a
retraining is real. (With the deeper layer-3 features, one step already gave the final accuracy, and the
training length T = 10 kappa + 100 was fictitious.) Raw pixels, HOG and deeper ResNet features remain
available for ablations. The private model is a ridge-regularized softmax regression (strongly convex).

Protocol (Section 7; every value is set in one cell of the notebook)
  T          measured for every lambda': smallest number of steps within 0.1 point of the best validation
             accuracy of training without noise, below the public cap 10 kappa + 100. One rule for all methods.
  Privacy    eps = 0.5 per request (the audit is run at eps = 1; E1 sweeps eps from 0.25 to 4 for all methods).
  CoSU       one lambda', selected once on validation writers at a fixed budget of K_ref = 50 steps per
             request (the largest budget used); all experiments reuse it, with K = f kappa.
  DP         largest group / bounded contributions: own lambda', the T of that lambda', own g0, selected on
             validation writers for every experiment and every privacy level.
  Baselines  Descent-to-Delete and Langevin Unlearning at the lambda' of CoSU.
  Runs       5 runs per point, computed together in one batch (Section 6b): on a GPU, 5 runs cost about as
             much as one.
All calibration constants are public (L = n/2 + lambda, delta = 1/n).

Experiments (the notebook maps them to the paper)
  MIA exp_mia                   membership inference: user deleted in one request vs split into m requests,
                                as the first request or as a late one                                       (Sec. 6.3)
  X1  exp_writers               writers: CoSU (with / without reuse of past noise) vs DP largest user,
                                DP with bounded contributions, exact retraining                              (Sec. 6.2, 6.4)
  E1  exp_tradeoff_eps          accuracy vs epsilon, CoSU and the DP learners;  exp_noise_references         (Sec. 6.2)
  X2  exp_heterogeneity         heavy-tailed organizations (Zipf) vs DP learners                             (Sec. 6.4)
  X3  exp_eps_on_demand         privacy levels chosen at deletion time                                        (Sec. 6.4)
  A1  exp_calibration_check     numerical check of Theorem 1 / Corollary 1;  exp_sigma_profiles              (App.)
  A2  exp_excess_bound          excess risk vs the bound of Theorem 2                                        (App.)
  A3  exp_group_deletion_baselines  D2D and Langevin Unlearning: single-record and writer-level requests     (App.)
  S0  exp_training_noise        training noise sigma0 accounted for by the calibration                      (App.)
Planning tools: benchmark (speed of this machine), plan (predicted duration of every experiment before running
it), exp_noise_sensitivity / plan_groups (predicted accuracy of a stream without running it).

Every number, table and hyperparameter quoted in the paper is printed by paper_report(...) (Section 9), block
by block with the place where it is quoted, and saved to results/paper_numbers.txt.

Usage: the notebook, or  python cosu_experiments.py --features imagenet_resnet18_layer2

Conventions
-----------
* A stream is a list of index arrays `groups[r-1] = G_r`.
* Curves are indexed by r = 0..R, r = 0 being the model before any request.
* Certificates are for the SUM objective: group sensitivity eta * M * g.
"""
from __future__ import annotations

import contextlib
import functools
import io
import json
import math
import os
import time
import urllib.request
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **k):
        return x



# ============================================================
# 0. Utilities
# ============================================================

def get_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _timed(fn):
    """Stores the wall-clock time of an experiment in its result (key "seconds"), for the compute paragraph."""
    @functools.wraps(fn)
    def wrap(*args, **kwargs):
        t0 = time.time()
        out = fn(*args, **kwargs)
        if isinstance(out, dict) and not _ENGINE["dry"]:
            out["seconds"] = time.time() - t0
        return out
    return wrap


def save_json(obj, path: str) -> None:
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, default=conv, indent=1)



# ============================================================
# 1. Data
# ============================================================

def normalize_rows_l2(X: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return X / torch.linalg.vector_norm(X, dim=1, keepdim=True).clamp_min(eps)


@dataclass
class Data:
    Xtr: torch.Tensor
    ytr: torch.Tensor
    Xte: torch.Tensor
    yte: torch.Tensor
    num_classes: int
    name: str = "data"
    Xva: Optional[torch.Tensor] = None     # validation users (hyperparameter selection only)
    yva: Optional[torch.Tensor] = None
    info: Optional[Dict] = None            # description of the split and of the features (report only)

    @property
    def n(self) -> int:
        return int(self.Xtr.shape[0])

    @property
    def d(self) -> int:
        return int(self.Xtr.shape[1])

    @property
    def p(self) -> int:
        return self.d * self.num_classes

    def to(self, device) -> "Data":
        mv = lambda x: None if x is None else x.to(device)
        return Data(self.Xtr.to(device), self.ytr.to(device), self.Xte.to(device), self.yte.to(device),
                    self.num_classes, self.name, mv(self.Xva), mv(self.yva), getattr(self, "info", None))

    def validation_view(self) -> "Data":
        """Same training set, evaluated on the validation users (used for tuning only)."""
        assert self.Xva is not None, "no validation split"
        return Data(self.Xtr, self.ytr, self.Xva, self.yva, self.num_classes, self.name + "-val",
                    self.Xva, self.yva, getattr(self, "info", None))


FEMNIST_PARQUET = "https://huggingface.co/api/datasets/flwrlabs/femnist/parquet/default/train/0.parquet"


def _download(url: str, path: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    print(f"downloading {url} -> {path}")
    with urllib.request.urlopen(url) as r, open(path + ".part", "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
    os.replace(path + ".part", path)


def _femnist_digits_raw(cache_dir: str) -> Dict[str, np.ndarray]:
    """Digits (classes 0-9) of FEMNIST (LEAF, via flwrlabs/femnist): 402,957 images, 3,580 writers."""
    out = os.path.join(cache_dir, "femnist_digits.npz")
    if os.path.exists(out):
        z = np.load(out, allow_pickle=True)
        return {k: z[k] for k in z.files}
    import pyarrow.parquet as pq
    from PIL import Image
    pq_path = os.path.join(cache_dir, "femnist_train.parquet")
    if not os.path.exists(pq_path):
        _download(FEMNIST_PARQUET, pq_path)
    t = pq.read_table(pq_path)
    ch = np.array(t.column("character").to_pylist())
    wr = np.array(t.column("writer_id").to_pylist())
    idx = np.where(ch < 10)[0]
    imgs = t.column("image").to_pylist()
    X = np.stack([np.asarray(Image.open(io.BytesIO(imgs[i]["bytes"])).convert("L"), dtype=np.uint8).reshape(-1)
                  for i in tqdm(idx, desc="decoding FEMNIST digits")])
    names, writer = np.unique(wr[idx], return_inverse=True)
    np.savez_compressed(out, X=X, y=ch[idx].astype(np.int64), writer=writer.astype(np.int32), writer_names=names)
    return dict(X=X, y=ch[idx].astype(np.int64), writer=writer.astype(np.int32), writer_names=names)


def _imagenet_features(X_uint8: np.ndarray, size: int = 64, batch: int = 512, device=None,
                       stage: str = "layer3") -> np.ndarray:
    """
    Frozen ResNet-18 pretrained on ImageNet (torchvision weights), applied to the 28x28 digits resized to
    size x size (grey levels replicated on the 3 channels, ImageNet normalization); features are the
    global average of the requested residual stage. No FEMNIST image is used to train this network.
    """
    stage = str(stage).lower()
    if stage not in {"stem", "layer1", "layer2", "layer3", "layer4"}:
        raise ValueError(f"unknown ResNet-18 stage {stage!r}")
    from torchvision.models import resnet18, ResNet18_Weights
    dev = device or get_device()
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in tqdm(range(0, len(X_uint8), batch), desc="ImageNet ResNet-18 features", leave=False):
            x = torch.tensor(X_uint8[i:i + batch], dtype=torch.float32, device=dev).view(-1, 1, 28, 28) / 255.0
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
            x = (x - mean) / std
            x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
            if stage == "stem":
                out.append(x.mean((2, 3)).cpu())
                continue
            x = m.layer1(x)
            if stage == "layer1":
                out.append(x.mean((2, 3)).cpu())
                continue
            x = m.layer2(x)
            if stage == "layer2":
                out.append(x.mean((2, 3)).cpu())
                continue
            x = m.layer3(x)
            if stage == "layer3":
                out.append(x.mean((2, 3)).cpu())
                continue
            x = m.layer4(x)
            out.append(x.mean((2, 3)).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def _raw_pixel_stats(X_uint8: np.ndarray, public_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean/std of flattened raw pixels, using public writers only."""
    Xpub = X_uint8[public_mask].astype(np.float32).reshape(int(public_mask.sum()), -1) / 255.0
    mu = Xpub.mean(0, keepdims=True)
    sd = Xpub.std(0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    return mu.astype(np.float32), sd


def _raw_pixel_tensor(X_uint8: np.ndarray, mask: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> torch.Tensor:
    """Standardize raw pixels with public stats and L2-normalize rows."""
    X = X_uint8[mask].astype(np.float32).reshape(int(mask.sum()), -1) / 255.0
    X -= mu
    X /= sd
    t = torch.from_numpy(np.ascontiguousarray(X))
    return normalize_rows_l2(t)


def _hog_features(X_uint8: np.ndarray, *, cell_size: int = 7, num_bins: int = 8,
                  batch: int = 8192) -> np.ndarray:
    """
    Simple unsigned HOG: 4x4 cells on 28x28 digits, 8 orientation bins per cell.
    This is hand-crafted and uses no FEMNIST labels.
    """
    n_cells_y = 28 // cell_size
    n_cells_x = 28 // cell_size
    out = np.empty((len(X_uint8), n_cells_y * n_cells_x * num_bins), dtype=np.float32)
    bin_width = np.pi / num_bins
    for i in tqdm(range(0, len(X_uint8), batch), desc="HOG features", leave=False):
        x = X_uint8[i:i + batch].astype(np.float32).reshape(-1, 28, 28) / 255.0
        gx = np.empty_like(x)
        gy = np.empty_like(x)
        gx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        gx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        gx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        gy[:, 1:-1, :] = x[:, 2:, :] - x[:, :-2, :]
        gy[:, 0, :] = x[:, 1, :] - x[:, 0, :]
        gy[:, -1, :] = x[:, -1, :] - x[:, -2, :]
        mag = np.sqrt(gx * gx + gy * gy)
        bins = np.floor((np.mod(np.arctan2(gy, gx), np.pi)) / bin_width).astype(np.int16)
        bins = np.minimum(bins, num_bins - 1)
        f = out[i:i + len(x)]
        col = 0
        for cy in range(n_cells_y):
            ys = slice(cy * cell_size, (cy + 1) * cell_size)
            for cx in range(n_cells_x):
                xs = slice(cx * cell_size, (cx + 1) * cell_size)
                cmag = mag[:, ys, xs]
                cbins = bins[:, ys, xs]
                for b in range(num_bins):
                    f[:, col] = np.sum(cmag * (cbins == b), axis=(1, 2))
                    col += 1
    return out


def _feature_stats(F: np.ndarray, public_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean/std for feature matrices, using public writers only."""
    Fpub = F[public_mask].astype(np.float32)
    mu = Fpub.mean(0, keepdims=True)
    sd = Fpub.std(0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    return mu.astype(np.float32), sd


def _feature_tensor(F: np.ndarray, mask: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> torch.Tensor:
    X = (F[mask].astype(np.float32) - mu) / sd
    return normalize_rows_l2(torch.from_numpy(np.ascontiguousarray(X)))


def load_femnist(cache_dir: str = "./cache", n_public_writers: int = 500, n_test_writers: int = 300,
                 n_val_writers: int = 300, seed: int = 0, dim: int = 128, device: Optional[torch.device] = None,
                 feature_mode: str = "imagenet_resnet18_layer2"
                 ) -> Tuple[Data, List[np.ndarray]]:
    """
        tuned_dp = tune_dp(data, writers, lambdas=DEFAULT_LAMBDA_GRID, g0_grid=g0_grid, eps=eps, seed=seed)
    feature_mode="raw" (default):
            tuned_dp = tune_dp(data, orgs, lambdas=DEFAULT_LAMBDA_GRID, g0_grid=g0_grid, eps=eps, seed=seed)

        tuned_dp = tune_dp(data, writers, lambdas=DEFAULT_LAMBDA_GRID, g0_grid=g0_grid, eps=eps_min, seed=seed)
      statistics only, then normalized to unit l2 norm. This is the intended intermediate extractor.

    feature_mode="hog_fine":
      hand-crafted 392-dim HOG features with smaller cells. Stronger than "hog", but still does not
      collapse the accuracy curve at T=1.

    feature_mode="imagenet_resnet18_layer2":
      frozen ImageNet ResNet-18 features cut after residual layer 2, global-average pooled,
      public-whitened, and row-normalized. This is the recommended learned extractor: stronger
      than raw/HOG, but less saturated than the legacy layer-3 PCA representation.

    feature_mode="imagenet_resnet18_layer1":
      same, cut after residual layer 1; weaker learned-feature ablation.

    feature_mode="imagenet_resnet18" (legacy ablation):
      frozen ResNet-18 pretrained on ImageNet (no FEMNIST image is used to train it), reduced to `dim`
      dimensions by a PCA fitted on the *public* writers only, whitened with the public writers'
      statistics, then normalized to unit l2 norm.

    feature_mode="imagenet_resnet18_nopca" (diagnostic):
      same frozen ResNet-18 layer-3 features, but with the native 256 coordinates instead of public PCA.

      * public writers    : used only to fit the PCA and whitening, never deleted;
      * validation writers: hyperparameter selection (never used for reporting);
      * test writers      : held-out test set (unseen writers);
      * private writers   : training set of the certified model; each writer is a user.
    Returns (data, writers) where writers[u] are the indices (in data.Xtr) of user u's records.
    """
    feature_mode = str(feature_mode).lower()
    feat_seconds = None                           # time spent extracting the features (None: read from the cache)
    if feature_mode in {"imagenet_resnet18_layer1", "resnet18_layer1",
                        "imagenet_resnet18_layer2", "resnet18_layer2"}:
        stage = "layer1" if "layer1" in feature_mode else "layer2"
        feat_path = os.path.join(cache_dir, f"femnist_digits_imagenet_r18_{stage}_gap_seed{seed}.npz")
        if os.path.exists(feat_path):
            z = np.load(feat_path)
            Fe, y, w = z["F"], z["y"], z["writer"]
            if all(k in z.files for k in ("te_w", "tr_w", "pub_w")):
                te_w, tr_w, pub_w = z["te_w"], z["tr_w"], z["pub_w"]
            else:
                perm = np.random.default_rng(seed).permutation(int(w.max()) + 1)
                pub_w = perm[:n_public_writers]
                te_w = perm[n_public_writers:n_public_writers + n_test_writers]
                tr_w = perm[n_public_writers + n_test_writers:]
        else:
            raw = _femnist_digits_raw(cache_dir)
            y, w = raw["y"], raw["writer"]
            perm = np.random.default_rng(seed).permutation(int(w.max()) + 1)
            pub_w = perm[:n_public_writers]
            te_w = perm[n_public_writers:n_public_writers + n_test_writers]
            tr_w = perm[n_public_writers + n_test_writers:]
            t_feat = time.time()
            Fe = _imagenet_features(raw["X"], device=device, stage=stage)
            feat_seconds = time.time() - t_feat
            ensure_dir(cache_dir)
            np.savez_compressed(feat_path, F=Fe, y=y, writer=w, pub_w=pub_w, te_w=te_w, tr_w=tr_w)
        pub = np.isin(w, pub_w)
        mu, sd = _feature_stats(Fe, pub)
        tr_w = np.asarray(tr_w)
        va_w, tr_w = tr_w[:n_val_writers], tr_w[n_val_writers:]
        tr, te, va = np.isin(w, tr_w), np.isin(w, te_w), np.isin(w, va_w)
        data = Data(_feature_tensor(Fe, tr, mu, sd), torch.tensor(y[tr]).long(),
                    _feature_tensor(Fe, te, mu, sd), torch.tensor(y[te]).long(), 10,
                    f"femnist-imagenet-resnet18-{stage}",
                    _feature_tensor(Fe, va, mu, sd), torch.tensor(y[va]).long())
    elif feature_mode in {"resnet18", "imagenet", "imagenet_resnet18", "imagenet_resnet18_nopca", "resnet18_nopca"}:
        no_pca = feature_mode in {"imagenet_resnet18_nopca", "resnet18_nopca"}
        feat_path = os.path.join(
            cache_dir,
            "femnist_digits_imagenet_r18l3_nopca.npz" if no_pca
            else f"femnist_digits_imagenet_r18l3_pca{dim}_seed{seed}.npz",
        )
        if os.path.exists(feat_path):
            z = np.load(feat_path)
            Fe, y, w = z["F"], z["y"], z["writer"]
            if all(k in z.files for k in ("te_w", "tr_w", "pub_w")):
                te_w, tr_w, pub_w = z["te_w"], z["tr_w"], z["pub_w"]
            else:
                perm = np.random.default_rng(seed).permutation(int(w.max()) + 1)
                pub_w = perm[:n_public_writers]
                te_w = perm[n_public_writers:n_public_writers + n_test_writers]
                tr_w = perm[n_public_writers + n_test_writers:]
        else:
            raw = _femnist_digits_raw(cache_dir)
            y, w = raw["y"], raw["writer"]
            perm = np.random.default_rng(seed).permutation(int(w.max()) + 1)
            pub_w = perm[:n_public_writers]
            te_w = perm[n_public_writers:n_public_writers + n_test_writers]
            tr_w = perm[n_public_writers + n_test_writers:]
            t_feat = time.time()
            F0 = _imagenet_features(raw["X"], device=device, stage="layer3")
            feat_seconds = time.time() - t_feat
            if no_pca:
                Fe = F0.astype(np.float32)
            else:
                pub = np.isin(w, pub_w)
                mu0 = F0[pub].mean(0, keepdims=True)
                _, _, Vt = np.linalg.svd(F0[pub] - mu0, full_matrices=False)
                Fe = ((F0 - mu0) @ Vt[:dim].T).astype(np.float32)
            ensure_dir(cache_dir)
            np.savez_compressed(feat_path, F=Fe, y=y, writer=w, pub_w=pub_w, te_w=te_w, tr_w=tr_w)
        # whitening of the PCA coordinates with the public writers' statistics
        Fe = Fe / Fe[np.isin(w, pub_w)].std(0, keepdims=True)
        # validation writers are taken from the private pool, so the feature cache is unchanged
        tr_w = np.asarray(tr_w)
        va_w, tr_w = tr_w[:n_val_writers], tr_w[n_val_writers:]
        tr, te, va = np.isin(w, tr_w), np.isin(w, te_w), np.isin(w, va_w)
        data = Data(normalize_rows_l2(torch.tensor(Fe[tr])), torch.tensor(y[tr]).long(),
                    normalize_rows_l2(torch.tensor(Fe[te])), torch.tensor(y[te]).long(), 10,
                    "femnist-imagenet-resnet18-nopca" if no_pca else "femnist-imagenet-resnet18",
                    normalize_rows_l2(torch.tensor(Fe[va])), torch.tensor(y[va]).long())
    elif feature_mode in {"raw", "pixels", "raw_pixels"}:
        raw = _femnist_digits_raw(cache_dir)
        y, w = raw["y"], raw["writer"]
        perm = np.random.default_rng(seed).permutation(int(w.max()) + 1)
        pub_w = perm[:n_public_writers]
        te_w = perm[n_public_writers:n_public_writers + n_test_writers]
        tr_w = perm[n_public_writers + n_test_writers:]
        pub = np.isin(w, pub_w)
        mu, sd = _raw_pixel_stats(raw["X"], pub)
        tr_w = np.asarray(tr_w)
        va_w, tr_w = tr_w[:n_val_writers], tr_w[n_val_writers:]
        tr, te, va = np.isin(w, tr_w), np.isin(w, te_w), np.isin(w, va_w)
        data = Data(_raw_pixel_tensor(raw["X"], tr, mu, sd), torch.tensor(y[tr]).long(),
                    _raw_pixel_tensor(raw["X"], te, mu, sd), torch.tensor(y[te]).long(), 10,
                    "femnist-raw-pixels",
                    _raw_pixel_tensor(raw["X"], va, mu, sd), torch.tensor(y[va]).long())
    elif feature_mode in {"hog", "hog128", "handcrafted_hog", "hog_fine", "hog_c4_b8"}:
        fine = feature_mode in {"hog_fine", "hog_c4_b8"}
        cell_size, num_bins = (4, 8) if fine else (7, 8)
        feat_path = os.path.join(cache_dir, f"femnist_digits_hog_c{cell_size}_b{num_bins}.npz")
        if os.path.exists(feat_path):
            z = np.load(feat_path)
            Fh, y, w = z["F"], z["y"], z["writer"]
        else:
            raw = _femnist_digits_raw(cache_dir)
            y, w = raw["y"], raw["writer"]
            Fh = _hog_features(raw["X"], cell_size=cell_size, num_bins=num_bins)
            ensure_dir(cache_dir)
            np.savez_compressed(feat_path, F=Fh, y=y, writer=w)
        perm = np.random.default_rng(seed).permutation(int(w.max()) + 1)
        pub_w = perm[:n_public_writers]
        te_w = perm[n_public_writers:n_public_writers + n_test_writers]
        tr_w = perm[n_public_writers + n_test_writers:]
        pub = np.isin(w, pub_w)
        mu, sd = _feature_stats(Fh, pub)
        tr_w = np.asarray(tr_w)
        va_w, tr_w = tr_w[:n_val_writers], tr_w[n_val_writers:]
        tr, te, va = np.isin(w, tr_w), np.isin(w, te_w), np.isin(w, va_w)
        data = Data(_feature_tensor(Fh, tr, mu, sd), torch.tensor(y[tr]).long(),
                    _feature_tensor(Fh, te, mu, sd), torch.tensor(y[te]).long(), 10,
                    "femnist-hog-fine" if fine else "femnist-hog",
                    _feature_tensor(Fh, va, mu, sd), torch.tensor(y[va]).long())
    else:
        raise ValueError(f"unknown feature_mode={feature_mode!r}; use 'raw', 'hog', 'hog_fine', 'imagenet_resnet18_layer1', 'imagenet_resnet18_layer2', 'imagenet_resnet18', or 'imagenet_resnet18_nopca'")
    w_tr = w[tr]
    order = np.argsort(w_tr, kind="stable")
    bounds = np.flatnonzero(np.diff(w_tr[order])) + 1
    writers = [g.astype(np.int64) for g in np.split(order, bounds)]
    pub = np.isin(w, pub_w)
    data.info = dict(dataset="FEMNIST digits (flwrlabs/femnist)", feature_mode=feature_mode, split_seed=int(seed),
                     n_writers=int(len(np.unique(w))), n_images=int(len(y)),
                     n_public_writers=int(len(np.unique(w[pub]))), n_public_images=int(pub.sum()),
                     n_test_writers=int(len(np.unique(w[te]))), n_test_images=int(te.sum()),
                     n_val_writers=int(len(np.unique(w[va]))), n_val_images=int(va.sum()),
                     n_private_writers=int(len(writers)), n_private_images=int(tr.sum()),
                     feature_seconds=feat_seconds)
    return data, writers


def make_synthetic_data(n_users: int = 150, mean_size: int = 20, n_test: int = 600, d: int = 32,
                        num_classes: int = 10, separation: float = 1.0, seed: int = 0, clean: int = 6,
                        noise_clean: float = 0.35, noise_other: float = 2.0) -> Tuple[Data, List[np.ndarray]]:
    """
    Gaussian mixture with user structure (smoke tests only). The classes differ in all coordinates, but only the
    first `clean` ones have little noise: as for the real features, one gradient step (the classifier made of the
    class sums) is far from the trained model, and the accuracy keeps improving for a few kappa steps.
    noise_other = noise_clean gives the isotropic mixture, for which one step is already optimal.
    """
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    sizes = np.maximum(3, rng.normal(mean_size, 0.15 * mean_size, n_users).astype(int))
    n = int(sizes.sum())
    clean = int(min(clean, d))
    means = torch.zeros(num_classes, d)
    means[:, :clean] = separation * torch.randn(num_classes, clean, generator=g)
    if d > clean:
        means[:, clean:] = 3.0 * separation * torch.randn(num_classes, d - clean, generator=g) / math.sqrt(d - clean)
    sd = torch.cat([torch.full((clean,), float(noise_clean)), torch.full((d - clean,), float(noise_other))])

    def draw(m):
        y = torch.randint(0, num_classes, (m,), generator=g)
        return normalize_rows_l2(means[y] + sd * torch.randn(m, d, generator=g)), y
    Xtr, ytr = draw(n)
    Xte, yte = draw(n_test)
    Xva, yva = draw(n_test)
    cuts = np.cumsum(sizes)[:-1]
    writers = [a.astype(np.int64) for a in np.split(rng.permutation(n), cuts)]
    info = dict(dataset="synthetic Gaussian mixture (smoke test)", feature_mode="synthetic", split_seed=int(seed),
                n_private_writers=int(n_users), n_private_images=n, n_test_images=int(n_test),
                n_val_images=int(n_test))
    return Data(Xtr, ytr, Xte, yte, num_classes, "synthetic", Xva, yva, info), writers


def set_paper_style(large: bool = False) -> None:
    """Times fonts, TrueType embedding (as in the original notebook)."""
    import matplotlib as mpl
    s = (18, 22, 18) if large else (9, 10, 9)
    mpl.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman"],
                         "mathtext.fontset": "cm", "mathtext.rm": "serif", "font.size": s[0],
                         "axes.titlesize": s[1], "axes.labelsize": s[1], "xtick.labelsize": s[2],
                         "ytick.labelsize": s[2], "legend.fontsize": s[2] - 1})



# ============================================================
# 2. Model: softmax regression, SUM objective
# ============================================================

@torch.no_grad()
def softmax_grad_sum(W, X, y, lambd: float, num_classes: int) -> torch.Tensor:
    P = torch.softmax(X @ W, dim=1)
    P[torch.arange(X.shape[0], device=X.device), y] -= 1.0
    return X.T @ P + float(lambd) * W


@torch.no_grad()
def objective_sum(W, X, y, lambd: float) -> float:
    logits = X @ W
    ce = F.cross_entropy(logits, y, reduction="sum")
    return float(ce + 0.5 * float(lambd) * (W * W).sum())


@torch.no_grad()
def accuracy(W, X, y) -> float:
    return float(((X @ W).argmax(1) == y).float().mean())


@torch.no_grad()
def langevin_steps(W, X, y, *, lambd, eta, sigma, K, num_classes, gen=None):
    for _ in range(int(K)):
        W = W - eta * softmax_grad_sum(W, X, y, lambd, num_classes)
        if sigma > 0:
            W = W + math.sqrt(2.0 * eta) * float(sigma) * torch.randn(
                W.shape, device=W.device, dtype=W.dtype, generator=gen)
    return W


def _lambda_max_xtx(X: torch.Tensor) -> float:
    Xc = X.detach().cpu().double()
    return float(torch.linalg.matrix_norm(Xc, ord=2) ** 2)


@dataclass
class Consts:
    L: float
    eta: float
    m: float
    c: float
    M: float
    lambd: float
    p: int
    n: int

    @property
    def kappa(self) -> float:
        return self.L / self.m


def problem_constants(data: Data, lambd: float, L_mode: str = "public") -> Consts:
    """
    L_mode="public" (default): L = n/2 + lambda, valid for rows of unit norm and computed from the
    public dataset size only, so that the calibration does not depend on the private records.
    L_mode="data": L = lambda_max(X^T X)/2 + lambda (tighter, but data-dependent: not private).
    """
    if L_mode in ("public", "paper"):
        L = data.n / 2.0 + lambd
    else:
        L = 0.5 * _lambda_max_xtx(data.Xtr) + lambd
    eta = 1.0 / L
    m = float(lambd)
    return Consts(L=L, eta=eta, m=m, c=1.0 - eta * m, M=math.sqrt(2.0),
                  lambd=float(lambd), p=data.p, n=data.n)


# ============================================================
# 3. Privacy conversions (Gaussian DP)
# ============================================================

def _Phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def mu_bar_paper(eps: float, delta: float) -> float:
    """Sufficient GDP level of Lemma 1 (paper)."""
    a = math.sqrt(2.0 * math.log(1.0 / delta))
    return math.sqrt(a * a + 2.0 * eps) - a


def gdp_delta(eps: float, mu: float) -> float:
    """Exact delta(eps) of mu-GDP (Dong, Roth, Su)."""
    if mu <= 0:
        return 0.0
    return _Phi(-eps / mu + mu / 2.0) - math.exp(eps) * _Phi(-eps / mu - mu / 2.0)


def mu_exact(eps: float, delta: float, hi: float = 50.0) -> float:
    """Largest mu such that mu-GDP implies (eps, delta)-DP (bisection)."""
    lo = 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if gdp_delta(eps, mid) <= delta:
            lo = mid
        else:
            hi = mid
    return lo


def get_mu(eps: float, delta: float, mode: str = "exact") -> float:
    return mu_bar_paper(eps, delta) if mode == "paper" else mu_exact(eps, delta)


# ============================================================
# 4. Calibration
# ============================================================

class OnDemandCalibrator:
    """
    Online noise calibration of Theorem 1.

    Each request r carries public metadata (g_r, mu_r) and, optionally, a block label for dependent
    requests arriving at different times (appendix extension): requests of the same block are certified
    jointly, against the pipeline in which all groups of the block requested up to r are absent from
    the start, at the strictest level of the block. block=None (default) gives an independent request,
    certified against its own counterfactual reference.

    sigma0: training noise (noisy GD during the T training steps). Its propagated variance
        W_0 = 2 eta sigma0^2 S_2(T) is reused like the noise of past episodes.
    mode="marginal": reuse of past noise (training + past episodes) with the admissibility cap (Theorem 1);
    mode="local": no reuse, Q_r = b_r^2 / mu_r^2.
    cap="tight" (Theorem 1): the noise injected up to the end of episode q (q = 0: end of training) can
        hide the influence accumulated up to the end of episode q.
    cap="conservative": influence accumulated up to the *start* of episode q, episodes only (valid,
        slightly more noise; this is the variant of earlier versions).
    Call `.next(g, mu, block)` once per request, in order. Returns sigma_r.
    """

    def __init__(self, *, T: int, K: int, eta: float, M: float, c: float, mode: str = "marginal",
                 sigma0: float = 0.0, cap: str = "tight"):
        assert mode in {"marginal", "local"} and cap in {"tight", "conservative"}
        self.T, self.K, self.eta, self.M, self.c, self.mode = int(T), int(K), float(eta), float(M), float(c), mode
        self.cap = cap
        self.S2 = (1.0 - c ** (2 * K)) / (1.0 - c * c)
        self.c2K = c ** (2 * K)
        self.sigma0 = float(sigma0)
        S2T = (1.0 - c ** (2 * self.T)) / (1.0 - c * c)
        self.W0 = 2.0 * eta * self.sigma0 ** 2 * S2T if (mode == "marginal" and cap == "tight") else 0.0
        self.W: List[float] = []          # W_1..W_{r-1}
        self.hist: List[Tuple[int, float, object]] = []   # (g_s, mu_s, block_s)
        self.log: List[Dict] = []

    def A(self, r: int) -> float:
        """Influence I_r of a single record present until request r (i.e. until step H_r), propagated to N_r."""
        H = self.T + (r - 1) * self.K
        return self.eta * self.M * self.c ** self.K * (1.0 - self.c ** H) / (1.0 - self.c)

    def _members(self, r, g, mu, block):
        if block is None:
            return [(r, float(g), mu)]
        m = [(s, float(gs), ms) for s, (gs, ms, bs) in enumerate(self.hist, start=1) if bs == block]
        return m + [(r, float(g), mu)]

    def avail(self, r: int, q: int, members) -> float:
        """Discrepancy accumulated before step H_q (start of episode q), propagated to the end of episode r."""
        c, K = self.c, self.K
        return sum(gs * c ** (K * (r - min(q, s))) * self.A(min(q, s)) for s, gs, _ in members)

    def Wq(self, q: int) -> float:
        return self.W0 if q == 0 else self.W[q - 1]

    def next(self, g: int, mu: float, block=None) -> float:
        r = len(self.W) + 1
        mem = self._members(r, g, mu, block)
        mu_eff = min(ms for _, _, ms in mem)
        b = self.avail(r, r, mem)
        W_prev = self.Wq(r - 1)
        P = (self.c2K * W_prev) if r > 1 else (self.c2K * self.W0)
        beta, capped = 0.0, False
        if self.mode == "local" or P <= 0.0:
            Q = b * b / (mu_eff * mu_eff)
        else:
            def _cap(num, q):
                # c^(2K(r-q)) underflows to 0 for old episodes when c^K is tiny: their cap is never binding
                den = self.c ** (2 * self.K * (r - q)) * self.Wq(q)
                return num / den if den > 0.0 else math.inf
            if self.cap == "tight":
                # end of episode q (q = 0: end of training) = start of episode q+1
                caps = [_cap(self.avail(r, q + 1, mem), q) for q in range(0, r) if self.Wq(q) > 0]
            else:
                caps = [_cap(self.avail(r, q, mem), q) for q in range(1, r) if self.Wq(q) > 0]
            bbar = min(caps) if caps else math.inf
            beta = min(bbar, mu_eff * mu_eff / b, b / P)
            capped = beta == bbar and bbar < mu_eff * mu_eff / b
            resid = b - beta * P
            Q = 0.0 if resid <= 1e-12 * b else resid * resid / (mu_eff * mu_eff - beta * beta * P)
        self.W.append(P + Q)
        self.hist.append((float(g), mu, block))
        sigma = math.sqrt(max(Q, 0.0) / (2.0 * self.eta * self.S2))
        self.log.append(dict(r=r, g=int(g), mu=mu, mu_eff=mu_eff, block=block, n_members=len(mem), b=b,
                             beta=beta, x=beta * P, capped=capped, Q=Q, W=P + Q, sigma=sigma))
        return sigma


def cosu_sigmas(g_seq: Sequence[int], mu_seq: Sequence[float], *, T, K, eta, M, c, mode="marginal",
                blocks=None, sigma0: float = 0.0, cap: str = "tight") -> np.ndarray:
    cal = OnDemandCalibrator(T=T, K=K, eta=eta, M=M, c=c, mode=mode, sigma0=sigma0, cap=cap)
    blocks = blocks if blocks is not None else [None] * len(g_seq)
    return np.array([cal.next(g, mu, b) for g, mu, b in zip(g_seq, mu_seq, blocks)])


def record_level_sigma_closed_form(r: int, *, T, K, eta, M, c, mu) -> float:
    """Corollary 1(c) (= Theorem 1 of the previous version)."""
    G = eta * M ** 2 * c ** (2 * K) / (2 * mu ** 2) * (1 + c) / (1 - c)
    if r == 1:
        s2 = G * (1 - c ** T) ** 2 / (1 - c ** (2 * K))
    else:
        s2 = G * (1 - 2 * c ** (T + (r - 1) * K) / (1 + c ** K))
    return math.sqrt(max(s2, 0.0))


def verify_calibration(g_seq, mu_seq, *, T, K, eta, M, c, blocks=None, sigma0: float = 0.0, cap: str = "tight",
                       tol=1e-8) -> Dict:
    """
    Rebuilds, for every request r, the shift allocation used in the proof of Theorem 1
    (shifts proportional to the noise variance on training and past episodes, at a common rate, and on
    the current episode) with the discrepancy s_k = eta M sum_{s in block, k < H_s} g_s,
    and checks the constraints of the shifted-interpolation theorem:
    0 <= a_{k+1} <= c z_k + s_k, z_k >= 0, z_N = 0, and mu^2 <= mu_eff^2. Use small T (O(R * N_R)).
    """
    blocks = blocks if blocks is not None else [None] * len(g_seq)
    cal = OnDemandCalibrator(T=T, K=K, eta=eta, M=M, c=c, sigma0=sigma0, cap=cap)
    sig = [cal.next(g, mu, b) for g, mu, b in zip(g_seq, mu_seq, blocks)]
    s0 = sigma0 if cap == "tight" else 0.0
    worst_mu, ok = 0.0, True
    for r in range(1, len(g_seq) + 1):
        lg = cal.log[r - 1]
        mem = [s for s in range(1, r + 1) if (s == r) or (blocks[r - 1] is not None and blocks[s - 1] == blocks[r - 1])]
        mu = lg["mu_eff"]
        H, N = T + (r - 1) * K, T + r * K
        var = np.zeros(N)
        var[:T] = 2 * eta * s0 ** 2
        for j in range(1, r + 1):
            var[T + (j - 1) * K: T + j * K] = 2 * eta * sig[j - 1] ** 2
        w = c ** (2.0 * (N - 1 - np.arange(N)))
        P, Q = float((var[:H] * w[:H]).sum()), float((var[H:N] * w[H:N]).sum())
        b = lg["b"]
        beta = lg["beta"]
        gamma = (b - beta * P) / Q if Q > 0 else 0.0
        a = np.zeros(N)
        cw = c ** (N - 1.0 - np.arange(N))
        a[:H] = beta * var[:H] * cw[:H]
        a[H:N] = gamma * var[H:N] * cw[H:N]
        z = 0.0
        for k in range(N):
            s = eta * M * sum(g_seq[q - 1] for q in mem if k < T + (q - 1) * K)
            if a[k] > c * z + s + tol * max(1.0, b):
                ok = False
            z = c * z + s - a[k]
            if z < -tol * max(1.0, b):
                ok = False
        if abs(z) > tol * max(1.0, b):
            ok = False
        m2 = float(np.sum(np.where(var > 0, a ** 2 / np.where(var > 0, var, 1.0), 0.0)))
        if m2 > mu * mu * (1 + 1e-7):
            ok = False
        worst_mu = max(worst_mu, m2 / (mu * mu))
    return dict(ok=ok, max_mu2_ratio=worst_mu, sigmas=np.array(sig), log=cal.log)


def dp_train_sigma(g: int, *, T: int, eta: float, c: float, M: float, mu: float) -> float:
    """Proposition 4: noisy-GD training noise giving mu-GDP for groups of size g."""
    S1 = (1.0 - c ** T) / (1.0 - c)
    S2T = (1.0 - c ** (2 * T)) / (1.0 - c * c)
    return float(g) * eta * M * S1 / (mu * math.sqrt(2.0 * eta * S2T))


def theory_excess_bound(g_seq, h_seq, cs: Consts, *, K: int, T: int, sigma0: float = 0.0,
                        init_dist2: float = 0.0, refined: Optional[bool] = None) -> np.ndarray:
    """Theorem 2 bound for r = 0..R (r=0: E_0). refined=None -> use refined form iff (S) holds."""
    c, L, m, M, p, eta = cs.c, cs.L, cs.m, cs.M, cs.p, cs.eta
    g, h = np.asarray(g_seq, float), np.asarray(h_seq, float)
    R = len(g)
    if refined is None:
        refined = all(h[j] <= c ** (-K * (r - j) / 2) * h[r] + 1e-12
                      for r in range(R) for j in range(r))
    E0 = L / 2 * (c ** (2 * T) * init_dist2 + 2 * eta * p * sigma0 ** 2 * (1 - c ** (2 * T)) / (1 - c * c))
    B, C, cK = L * M ** 2 / (2 * m ** 2), L * p * M ** 2 / (2 * m ** 2), c ** K
    out = [E0]
    for r in range(1, R + 1):
        disc = cK ** (r - np.arange(1, r + 1))
        drift = B * c ** (2 * K) / (1 - cK) * np.sum(disc * g[:r] ** 2)
        if refined:
            psi = h[r - 1] ** 2 + (1 - cK) * np.sum(disc[:-1] * h[:r - 1] ** 2)
        else:
            psi = np.sum(disc * h[:r] ** 2)
        out.append(cK ** r * E0 + drift + C * c ** (2 * K) * psi)
    return np.array(out)



# ============================================================
# 5. Users, organizations and streams
# ============================================================

def make_organizations(writers: List[np.ndarray], a: Optional[float] = None, max_writers: int = 20,
                       seed: int = 0) -> List[np.ndarray]:
    """
    Groups writers into organizations whose number of writers is Zipf(a), truncated at max_writers.
    a=None: one organization per writer (natural users).
    """
    if a is None:
        return list(writers)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(writers))
    orgs, pos = [], 0
    while pos < len(writers):
        s = int(min(rng.zipf(a), max_writers, len(writers) - pos))
        orgs.append(np.concatenate([writers[i] for i in perm[pos:pos + s]]))
        pos += s
    return orgs


def make_user_stream(users: List[np.ndarray], R: int, seed: int = 0) -> List[np.ndarray]:
    """R distinct users drawn uniformly at random; request r deletes all records of user r."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(users), min(R, len(users)), replace=False)
    return [users[i] for i in idx]


def stream_sizes(groups) -> np.ndarray:
    return np.array([len(G) for G in groups], dtype=int)


def user_stats(users) -> Dict:
    s = stream_sizes(users)
    return dict(n_users=len(s), mean=float(s.mean()), median=float(np.median(s)), max=int(s.max()),
                max_over_mean=float(s.max() / s.mean()))



# ============================================================
# 6. Runners
# ============================================================

_TRAIN_CACHE: Dict = {}


@torch.no_grad()
def train_gd(data: Data, cs: Consts, *, T: int, sigma: float = 0.0, seed: int = 0,
             X=None, y=None, cache: bool = True) -> torch.Tensor:
    """T steps of (noisy) full-batch GD from W=0. Deterministic runs are cached."""
    X = data.Xtr if X is None else X
    y = data.ytr if y is None else y
    key = (id(data.Xtr), X.shape[0], cs.lambd, T, float(sigma), seed if sigma > 0 else None)
    if cache and sigma == 0 and key in _TRAIN_CACHE:
        return _TRAIN_CACHE[key].clone()
    gen = torch.Generator(device=X.device).manual_seed(int(seed))
    W = torch.zeros(X.shape[1], data.num_classes, device=X.device, dtype=X.dtype)
    W = langevin_steps(W, X, y, lambd=cs.lambd, eta=cs.eta, sigma=sigma, K=T,
                       num_classes=data.num_classes, gen=gen)
    if cache and sigma == 0:
        _TRAIN_CACHE[key] = W.clone()
    return W


@torch.no_grad()
def run_cosu(data: Data, cs: Consts, groups, *, K: int, T: int, eps, delta: float,
             sigma0: float = 0.0, mu_mode: str = "exact", calib_mode: str = "marginal",
             seed: int = 0, track_objective: bool = False, blocks=None, cap: str = "tight") -> Dict:
    """CoSU with the calibration of Theorem 1. eps may be a float or a per-request sequence."""
    R = len(groups)
    eps_seq = np.full(R, float(eps)) if np.isscalar(eps) else np.asarray(eps, float)
    mu_seq = [get_mu(e, delta, mu_mode) for e in eps_seq]
    g_seq = stream_sizes(groups)
    cal = OnDemandCalibrator(T=T, K=K, eta=cs.eta, M=cs.M, c=cs.c, mode=calib_mode, sigma0=sigma0, cap=cap)
    W = train_gd(data, cs, T=T, sigma=sigma0, seed=seed + 7)
    gen = torch.Generator(device=W.device).manual_seed(int(seed))
    mask = torch.ones(data.n, dtype=torch.bool, device=data.Xtr.device)
    acc, obj, sig = [accuracy(W, data.Xte, data.yte)], [], []
    if track_objective:
        obj.append(objective_sum(W, data.Xtr, data.ytr, cs.lambd))
    for r, G in enumerate(groups, start=1):
        s = cal.next(int(g_seq[r - 1]), mu_seq[r - 1], None if blocks is None else blocks[r - 1])
        mask[torch.as_tensor(G, device=mask.device)] = False
        Xr, yr = data.Xtr[mask], data.ytr[mask]
        W = langevin_steps(W, Xr, yr, lambd=cs.lambd, eta=cs.eta, sigma=s, K=K,
                           num_classes=data.num_classes, gen=gen)
        sig.append(s)
        acc.append(accuracy(W, data.Xte, data.yte))
        if track_objective:
            obj.append(objective_sum(W, Xr, yr, cs.lambd))
    return dict(name=f"CoSU K={K}" + ("" if calib_mode == "marginal" else " (local)"),
                acc=np.array(acc), sigma=np.array(sig), g=g_seq, mu=np.array(mu_seq),
                obj=np.array(obj) if track_objective else None,
                cumK=np.arange(R + 1) * K, calib_log=cal.log,
                W=np.array([l_["W"] for l_ in cal.log]), K=K)


@torch.no_grad()
def run_dp_train(data: Data, cs: Consts, groups, *, g_max: int, T: int, eps: float, delta: float,
                 mu_mode: str = "exact", seed: int = 0, keep_idx: Optional[np.ndarray] = None,
                 name: Optional[str] = None, track_objective: bool = False) -> Dict:
    """
    Training-time DP (noisy GD, Proposition 4) certified for groups of size <= g_max,
    no update at deletion time. keep_idx: train only on these records (contribution bounding).
    """
    mu = get_mu(eps, delta, mu_mode)
    X, y = data.Xtr, data.ytr
    if keep_idx is not None:
        kt = torch.as_tensor(keep_idx, device=X.device)
        X, y = X[kt], y[kt]
    s = dp_train_sigma(g_max, T=T, eta=cs.eta, c=cs.c, M=cs.M, mu=mu)
    W = train_gd(data, cs, T=T, sigma=s, seed=seed + 11, X=X, y=y, cache=False)
    a = accuracy(W, data.Xte, data.yte)
    R = len(groups)
    out = dict(name=name or f"DP train (g_max={g_max})", acc=np.full(R + 1, a),
               sigma_train=s, g_max=g_max, cumK=np.zeros(R + 1))
    if track_objective:
        mask = torch.ones(data.n, dtype=torch.bool, device=data.Xtr.device)
        obj = [objective_sum(W, data.Xtr, data.ytr, cs.lambd)]
        for G in groups:
            mask[torch.as_tensor(G, device=mask.device)] = False
            obj.append(objective_sum(W, data.Xtr[mask], data.ytr[mask], cs.lambd))
        out["obj"] = np.array(obj)
    return out


def contribution_bounding(users: List[np.ndarray], g0: int, seed: int = 0) -> np.ndarray:
    """Keep at most g0 records per user (uniformly at random); returns kept indices."""
    rng = np.random.default_rng(seed)
    kept = [u if len(u) <= g0 else rng.choice(u, g0, replace=False) for u in users]
    return np.sort(np.concatenate(kept))


# ---------------- D2D (Neel et al., "perfect" no-secret-state) ----------------

def _d2d_I_min(eps, delta, gamma, d_param):
    den = math.sqrt(2 * math.log(2 / delta) + eps) - math.sqrt(2 * math.log(2 / delta))
    inside = math.sqrt(2 * d_param) / ((1 - gamma) * den)
    return 1 if inside <= 1 else int(math.ceil(math.log(inside) / math.log(1 / gamma)))


def _d2d_sigma(eps, delta, gamma, I, M, m):
    gap = math.sqrt(2 * math.log(2 / delta) + 3 * eps) - math.sqrt(2 * math.log(2 / delta) + 2 * eps)
    gI = gamma ** I
    return 8 * M * gI / (m * max(1 - gI, 1e-300) * gap)


def _d2d_K(i, I, delta, gamma, d_param, ratio: float = 1.0):
    """
    Steps of the i-th update. ratio = g_{i-1} / g_i (per-request calibration): when the previous publication
    used a larger noise, the update must contract it by this extra factor.
    """
    val = (math.log(max(math.log(4 * d_param * i / delta), 1.0000001)) + math.log(max(ratio, 1.0))) \
        / math.log(1 / gamma)
    return int(math.ceil(I + max(0.0, val)))


def d2d_required_steps(sizes, *, I: int, delta: float, gamma: float, d_param: int) -> np.ndarray:
    """Steps of perfect D2D with the publication noise of request r calibrated for its own size g_r."""
    g = np.asarray(sizes, dtype=float)
    return np.array([_d2d_K(r, I, delta, gamma, d_param, ratio=(g[r - 2] / g[r - 1]) if r > 1 else 0.0)
                     for r in range(1, len(g) + 1)])


@torch.no_grad()
def run_d2d(data: Data, lambd: float, groups, *, T: int, eps: float, delta: float, I_base: int = 50,
            enforce_I_min: bool = True, g_scale: int = 1, per_request: bool = False,
            K_budget: Optional[int] = None, seed: int = 0) -> Dict:
    """
    D2D perfect (cumulated-deletion reference, no hidden state), SUM objective.
    per_request=False: one publication noise for all requests, calibrated for g_scale records (Theorem 28 of
                       Neel et al.), the model before any request being published with this noise.
    per_request=True:  the publication noise of request r is calibrated for its own size g_r, and the number of
                       steps includes log(max(1, g_{r-1}/g_r)) / log(1/gamma); the model before any request is
                       published without noise.
    """
    L = data.n / 2.0 + lambd                      # public smoothness bound (rows of unit norm)
    m, M = float(lambd), math.sqrt(2.0)
    gamma, eta = (L - m) / (L + m), 2.0 / (L + m)
    I = max(I_base, _d2d_I_min(eps, delta, gamma, data.p)) if enforce_I_min else I_base
    g = stream_sizes(groups)
    if per_request:
        s_list = np.array([_d2d_sigma(eps, delta, gamma, I, gr * M, m) for gr in g])
        K_list = d2d_required_steps(g, I=I, delta=delta, gamma=gamma, d_param=data.p)
        s0 = 0.0
    else:
        s0 = _d2d_sigma(eps, delta, gamma, I, g_scale * M, m)
        s_list = np.full(len(g), s0)
        K_list = np.array([_d2d_K(r, I, delta, gamma, data.p) for r in range(1, len(g) + 1)])
    gen = torch.Generator(device=data.Xtr.device).manual_seed(seed)
    W = torch.zeros(data.d, data.num_classes, device=data.Xtr.device)
    W = langevin_steps(W, data.Xtr, data.ytr, lambd=lambd, eta=eta, sigma=0, K=T, num_classes=data.num_classes)
    W = W + s0 * torch.randn(W.shape, device=W.device, generator=gen)
    mask = torch.ones(data.n, dtype=torch.bool, device=data.Xtr.device)
    acc, cumK, tot = [accuracy(W, data.Xte, data.yte)], [0], 0
    for r, G in enumerate(groups, start=1):
        Kr = int(K_list[r - 1])
        if K_budget is not None and tot + Kr > K_budget:
            break
        mask[torch.as_tensor(G, device=mask.device)] = False
        W = langevin_steps(W, data.Xtr[mask], data.ytr[mask], lambd=lambd, eta=eta, sigma=0, K=Kr,
                           num_classes=data.num_classes)
        W = W + float(s_list[r - 1]) * torch.randn(W.shape, device=W.device, generator=gen)
        tot += Kr
        acc.append(accuracy(W, data.Xte, data.yte)); cumK.append(tot)
    return dict(name="D2D", acc=np.array(acc), cumK=np.array(cumK), sigma_pub=s_list, I=I)


# ---------------- Langevin Unlearning (Chien et al.) ----------------

def _alpha_grid():
    return np.unique(np.concatenate([np.linspace(2, 20, 80), np.linspace(20, 200, 80),
                                     np.logspace(np.log10(200), np.log10(5e4), 120)]))


def _lu_eps0(alpha, S, sigma, M, m):
    """Initial Renyi bound of Chien et al. (Theorem 3.3, strongly convex case) for the SUM objective and a
    request deleting S records: gradient sensitivity S*M, hence alpha S^2 M^2 / (m sigma^2)."""
    return alpha * S ** 2 * M ** 2 / (m * sigma ** 2)


def _lu_rate(eta, m, lsi: str = "authors"):
    """
    Decay rate R = 2 sigma^2 eta / C_LSI of Chien et al. (Theorem 3.2, strongly convex case, eta <= 1/L).
    "authors": C_LSI = 2 sigma^2 / m, the value used in the experiments of Chien et al., i.e. R = eta m (default);
    "tight":   smallest LSI constant allowed for this step size, C_LSI = sigma^2 / (m (1 - eta m / 2)),
               i.e. R = eta m (2 - eta m).
    """
    if lsi == "tight":
        return eta * m * (2.0 - eta * m)
    if lsi == "authors":
        return eta * m
    raise ValueError(lsi)


def _lu_eps_alpha(alpha, step, k_list, *, S, sigma, eta, m, M, lsi="authors"):
    """
    Renyi bound of order alpha (scalar or array) after request `step`: Theorem 3.2 for the first request, then
    the recursion of Corollary 3.4 (Algorithms 6-8 of Chien et al.).
    S: number of records per request, or a sequence with S[j] the size of request j (1-indexed, S[0] unused).
    """
    S_ = (lambda j: S[j]) if np.ndim(S) else (lambda j: S)
    R = _lu_rate(eta, m, lsi)
    a = alpha * 2.0 ** (step - 1)
    e = np.exp(-R * k_list[1] / a) * _lu_eps0(a, S_(1), sigma, M, m)
    for j in range(2, step + 1):
        a = alpha * 2.0 ** (step - j)
        e = np.exp(-R * k_list[j] / a) * ((a - 0.5) / (a - 1)) * (_lu_eps0(2 * a, S_(j), sigma, M, m) + e)
    return e


def _lu_eps(step, k_list, *, S, sigma, eta, m, M, delta, grid, lsi="authors"):
    a = grid[grid > 1]
    return float(np.min(_lu_eps_alpha(a, step, k_list, S=S, sigma=sigma, eta=eta, m=m, M=M, lsi=lsi)
                        + math.log(1 / delta) / (a - 1)))


def _lu_next_K(r, k_list, *, S, sigma, eta, m, M, eps, delta, grid, cap, lsi="authors"):
    """Smallest K_r <= cap that certifies request r given K_1..K_{r-1} (stored in k_list); None if cap is too small."""
    def e_at(Kv):
        k_list[r] = Kv
        return _lu_eps(r, k_list, S=S, sigma=sigma, eta=eta, m=m, M=M, delta=delta, grid=grid, lsi=lsi)
    hi = 1
    while e_at(hi) > eps and hi < cap:
        hi = min(2 * hi, cap)
    if e_at(hi) > eps:
        k_list[r] = 0
        return None
    lo, best = 1, hi
    while lo <= hi:
        mid = (lo + hi) // 2
        if e_at(mid) <= eps:
            best, hi = mid, mid - 1
        else:
            lo = mid + 1
    k_list[r] = best
    return best


def lu_required_steps(sizes, *, sigma: float, eta: float, m: float, M: float, eps: float, delta: float,
                      lsi: str = "authors", K_max: int = 10 ** 8) -> np.ndarray:
    """Number of steps that the certificate of Langevin Unlearning requires at each request (no training)."""
    S = np.concatenate([[0], np.asarray(sizes, dtype=float)])
    k_list, grid = np.zeros(len(S), dtype=np.int64), _alpha_grid()
    for r in range(1, len(S)):
        if _lu_next_K(r, k_list, S=S, sigma=sigma, eta=eta, m=m, M=M, eps=eps, delta=delta, grid=grid,
                      cap=K_max, lsi=lsi) is None:
            k_list[r:] = K_max
            break
    return k_list[1:].copy()


@torch.no_grad()
def run_langevin_unlearning(data: Data, cs: Consts, groups, *, T: int, eps: float, delta: float,
                            sigma: float = 1.0, g_scale: int = 1, per_request: bool = False,
                            lsi: str = "authors", K_budget: Optional[int] = None, K_max: int = 20000,
                            seed: int = 0) -> Dict:
    """
    Chien et al. sequential recursion (SUM objective). S = g_scale records per request, or, with
    per_request=True, the actual size of each request. lsi: see _lu_rate.
    """
    grid = _alpha_grid()
    gen = torch.Generator(device=data.Xtr.device).manual_seed(seed)
    W = torch.zeros(data.d, data.num_classes, device=data.Xtr.device)
    W = langevin_steps(W, data.Xtr, data.ytr, lambd=cs.lambd, eta=cs.eta, sigma=sigma, K=T,
                       num_classes=data.num_classes, gen=gen)
    R = len(groups)
    S = np.concatenate([[0], stream_sizes(groups).astype(float)]) if per_request else g_scale
    k_list = np.zeros(R + 1, dtype=np.int64)
    mask = torch.ones(data.n, dtype=torch.bool, device=data.Xtr.device)
    acc, cumK, tot = [accuracy(W, data.Xte, data.yte)], [0], 0
    for r, G in enumerate(groups, start=1):
        cap = K_max if K_budget is None else min(K_max, K_budget - tot)
        if cap <= 0:
            break
        best = _lu_next_K(r, k_list, S=S, sigma=sigma, eta=cs.eta, m=cs.m, M=cs.M, eps=eps, delta=delta,
                          grid=grid, cap=cap, lsi=lsi)
        if best is None:
            break
        mask[torch.as_tensor(G, device=mask.device)] = False
        W = langevin_steps(W, data.Xtr[mask], data.ytr[mask], lambd=cs.lambd, eta=cs.eta, sigma=sigma,
                           K=best, num_classes=data.num_classes, gen=gen)
        tot += best
        acc.append(accuracy(W, data.Xte, data.yte)); cumK.append(tot)
    return dict(name="Langevin Unlearning", acc=np.array(acc), cumK=np.array(cumK))



# ---------------- Newton certified removal (Guo et al.), ported from the original code ----------------

@torch.no_grad()
def _softmax_hvp_sum(W, V, X, lambd):
    P = torch.softmax(X @ W, dim=1)
    Z = X @ V
    return X.T @ (P * (Z - (P * Z).sum(1, keepdim=True))) + lambd * V


@torch.no_grad()
def _cg_solve(W, X, B, *, lambd, tol=1e-6, max_iter=200, damping=1e-8):
    Xs, Rr = torch.zeros_like(B), B.clone()
    Pd, rs = Rr.clone(), torch.sum(Rr * Rr)
    bn = torch.sqrt(torch.sum(B * B)).clamp_min(1e-30)
    for _ in range(max_iter):
        HP = _softmax_hvp_sum(W, Pd, X, lambd) + damping * Pd
        al = rs / torch.sum(Pd * HP).clamp_min(1e-30)
        Xs, Rr = Xs + al * Pd, Rr - al * HP
        rn = torch.sum(Rr * Rr)
        if torch.sqrt(rn) <= tol * bn:
            break
        Pd, rs = Rr + (rn / rs.clamp_min(1e-30)) * Pd, rn
    return Xs


def _train_perturbed_lbfgs(X, y, *, lambd, B_loss, max_iter=500):
    W = torch.zeros_like(B_loss).requires_grad_(True)
    opt = torch.optim.LBFGS([W], lr=1.0, max_iter=max_iter, tolerance_grad=1e-7, tolerance_change=1e-9,
                            history_size=50, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(X @ W, y, reduction="sum") + 0.5 * lambd * (W * W).sum() + (B_loss * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach()


def run_guo_newton(data: Data, lambd: float, groups, *, eps: float, delta: float, sigma_train: float,
                   gamma_hess_lip: float = 1.0, lbfgs_max_iter: int = 500, cg_max_iter: int = 200,
                   seed: int = 0) -> Dict:
    """
    Guo et al. certified removal (objective perturbation + Newton step), group-aware:
    the removed gradient is the sum over the requested group. Stops before the first
    release whose accumulated residual bound exceeds sigma * eps / c(delta).
    """
    g_ = torch.Generator(device=data.Xtr.device).manual_seed(seed)
    B_loss = sigma_train * torch.randn(data.d, data.num_classes, device=data.Xtr.device, generator=g_)
    W = _train_perturbed_lbfgs(data.Xtr, data.ytr, lambd=lambd, B_loss=B_loss, max_iter=lbfgs_max_iter)
    thr = sigma_train * eps / math.sqrt(2 * math.log(1.5 / delta))
    mask = torch.ones(data.n, dtype=torch.bool, device=data.Xtr.device)
    acc, beta = [accuracy(W, data.Xte, data.yte)], 0.0
    with torch.no_grad():
        for G in groups:
            Gt = torch.as_tensor(G, device=mask.device)
            cand = mask.clone(); cand[Gt] = False
            Xr, Xg, yg = data.Xtr[cand], data.Xtr[Gt], data.ytr[Gt]
            Pg = torch.softmax(Xg @ W, 1); Pg[torch.arange(len(Gt)), yg] -= 1.0
            step = _cg_solve(W, Xr, Xg.T @ Pg, lambd=lambd, max_iter=cg_max_iter)
            res = gamma_hess_lip * math.sqrt(_lambda_max_xtx(Xr)) * float(step.norm()) * float((Xr @ step).norm())
            if beta + res > thr:
                break
            W, mask, beta = W + step, cand, beta + res
            acc.append(accuracy(W, data.Xte, data.yte))
    return dict(name=f"Guo Newton (sigma={sigma_train:g})", acc=np.array(acc), r_max=len(acc) - 1,
                sigma_train=sigma_train)


# ============================================================
# 6b. Batched engine: several runs computed together
# ============================================================
#
# On a GPU (Apple MPS in particular) one full-batch gradient step costs about the same for 1 run and for 5 runs
# computed together. Every experiment therefore runs its repetitions, and the variants that share a stream
# and a number of steps, as ONE batch of B models, W of shape (B, d, C).
#   * Deleted records are handled with row weights in {0, 1}: the gradient of the SUM objective on the retained
#     set is X^T (w * (softmax(XW) - Y)) + lambda W. No copy of the retained rows at each request.
#   * No advanced indexing and no transfer to the CPU inside the loop of gradient steps.
# The single-run functions of Section 6 (run_cosu, run_dp_train, run_d2d, run_langevin_unlearning) are kept as
# reference implementations; check_batched_engine() compares the two.

_ENGINE: Dict = dict(dry=False,            # dry run: count the gradient steps without computing anything (plan)
                     log=[],               # dry run: (rows, batch size, steps) of every call
                     bench=None,           # seconds per batched step, measured by benchmark()
                     progress=60.0)        # seconds between two progress messages (None: silent)


def _sync(device) -> None:
    """Waits for the device to finish (timings only)."""
    t = getattr(device, "type", str(device))
    if t == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    elif t == "cuda":
        torch.cuda.synchronize()


def _fmt_time(sec: float) -> str:
    return f"{sec:.0f} s" if sec < 90 else (f"{sec / 60:.1f} min" if sec < 5400 else f"{sec / 3600:.1f} h")


class _Progress:
    """Progress messages with the remaining time, every _ENGINE['progress'] seconds."""

    def __init__(self, label: str, total: int):
        self.label, self.total, self.done = label, max(1, int(total)), 0
        self.t0 = self.last = time.time()

    def tick(self, k: int) -> None:
        self.done += int(k)
        every = _ENGINE.get("progress")
        if _ENGINE["dry"] or not every:
            return
        now = time.time()
        if now - self.last >= every and self.done < self.total:
            self.last = now
            el = now - self.t0
            print(f"    [{self.label}] {100 * self.done / self.total:3.0f}%  {_fmt_time(el)} elapsed, "
                  f"about {_fmt_time(el * (self.total - self.done) / max(self.done, 1))} left", flush=True)


def _onehot(y: torch.Tensor, C: int, dtype) -> torch.Tensor:
    return F.one_hot(y, int(C)).to(dtype)


@torch.no_grad()
def grad_sum_batch(W: torch.Tensor, X: torch.Tensor, Y: torch.Tensor, lambd: float, w=None) -> torch.Tensor:
    """
    Gradient of the SUM objective for B models at once. W: (B, d, C); X: (n, d); Y: one-hot labels (n, C);
    w: optional row weights, (n,) shared by the batch or (n, B) one column per model.
    """
    B, d, C = W.shape
    n = X.shape[0]
    P = torch.softmax((X @ W.permute(1, 0, 2).reshape(d, B * C)).view(n, B, C), dim=2)
    P -= Y.unsqueeze(1)
    if w is not None:
        P *= w.view(n, 1, 1) if w.dim() == 1 else w.unsqueeze(2)
    G = (X.T @ P.view(n, B * C)).view(d, B, C).permute(1, 0, 2)
    return G + lambd * W


@torch.no_grad()
def steps_batch(W: torch.Tensor, X: torch.Tensor, Y: torch.Tensor, *, lambd: float, eta: float, K: int,
                sigma=None, w=None, gen=None, prog: Optional[_Progress] = None) -> torch.Tensor:
    """
    K steps of (noisy) full-batch gradient descent for B models: W <- W - eta grad + sqrt(2 eta) sigma_b xi.
    sigma: None, a float, or one level per model (sequence of length B).
    """
    K = int(K)
    if _ENGINE["dry"]:
        _ENGINE["log"].append((int(X.shape[0]), int(W.shape[0]), K))
        return W
    s = None
    if sigma is not None:
        sig = np.broadcast_to(np.asarray(sigma, dtype=float), (W.shape[0],))
        if np.any(sig > 0):
            s = torch.tensor(math.sqrt(2.0 * eta) * sig, device=W.device, dtype=W.dtype).view(-1, 1, 1)
    for _ in range(K):
        W = W - eta * grad_sum_batch(W, X, Y, lambd, w)
        if s is not None:
            W = W + s * torch.randn(W.shape, device=W.device, dtype=W.dtype, generator=gen)
    if prog is not None:
        prog.tick(K)
    return W


@torch.no_grad()
def accuracy_batch(W: torch.Tensor, X: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    """Accuracy of each of the B models, as a numpy array of length B."""
    B, d, C = W.shape
    if _ENGINE["dry"]:
        return np.zeros(B)
    Z = (X @ W.permute(1, 0, 2).reshape(d, B * C)).view(X.shape[0], B, C)
    return (Z.argmax(2) == y.unsqueeze(1)).float().mean(0).cpu().numpy().astype(float)


@torch.no_grad()
def objective_batch(W: torch.Tensor, X: torch.Tensor, Y: torch.Tensor, lambd: float, w=None) -> np.ndarray:
    """SUM objective of each of the B models (rows weighted by w); the sum over the rows is done in float64."""
    B, d, C = W.shape
    if _ENGINE["dry"]:
        _ENGINE["log"].append((int(X.shape[0]), int(B), 0.5))
        return np.zeros(B)
    n = X.shape[0]
    Z = (X @ W.permute(1, 0, 2).reshape(d, B * C)).view(n, B, C)
    L = torch.logsumexp(Z, dim=2) - (Z * Y.unsqueeze(1)).sum(2)
    if w is not None:
        L = L * (w.view(n, 1) if w.dim() == 1 else w)
    ce = L.cpu().double().sum(0).numpy()
    reg = 0.5 * float(lambd) * (W.cpu().double() ** 2).sum((1, 2)).numpy()
    return ce + reg


_TRAIN0_CACHE: Dict = {}


@torch.no_grad()
def train_noiseless(data: Data, lambd: float, eta: float, T: int, w=None, cache: bool = True) -> torch.Tensor:
    """T steps of full-batch GD from W = 0 on the rows weighted by w (None: all). Returns W of shape (d, C)."""
    key = (id(data.Xtr), float(lambd), float(eta), int(T))
    if cache and w is None and key in _TRAIN0_CACHE:
        return _TRAIN0_CACHE[key].clone()
    W = torch.zeros(1, data.d, data.num_classes, device=data.Xtr.device, dtype=data.Xtr.dtype)
    Y = _onehot(data.ytr, data.num_classes, data.Xtr.dtype)
    prog = _Progress(f"training, {T} steps", T)
    done = 0
    while done < T:                                   # by chunks, for the progress messages
        k = min(50, T - done)
        W = steps_batch(W, data.Xtr, Y, lambd=lambd, eta=eta, K=k, w=w, prog=prog)
        done += k
    if cache and w is None and not _ENGINE["dry"]:
        if len(_TRAIN0_CACHE) > 32:
            _TRAIN0_CACHE.clear()
        _TRAIN0_CACHE[key] = W[0].clone()
    return W[0]


_MU_CACHE: Dict = {}


def _mu(eps: float, delta: float, mode: str = "exact") -> float:
    key = (float(eps), float(delta), mode)
    if key not in _MU_CACHE:
        _MU_CACHE[key] = get_mu(float(eps), delta, mode)
    return _MU_CACHE[key]


def _agg(acc: np.ndarray, **extra) -> Dict:
    """acc: (n_runs, R + 1) accuracies, column 0 before any request. Same fields as _aggregate."""
    acc = np.asarray(acc, float)
    out = dict(extra)
    out["acc"] = acc.mean(0)
    out["acc_std"] = acc.std(0, ddof=1) if acc.shape[0] > 1 else np.zeros(acc.shape[1])
    out["acc_mean_runs"] = acc[:, 1:].mean(1) if acc.shape[1] > 1 else acc[:, 0].copy()
    out["acc_runs"] = acc
    out["n_runs"] = int(acc.shape[0])
    return out


@torch.no_grad()
def run_cosu_batch(data: Data, cs: Consts, groups, *, K: int, T: int, delta: float, variants: Sequence[Dict],
                   n_runs: int = 5, seed: int = 0, track_objective: bool = False, mu_mode: str = "exact",
                   label: str = "CoSU") -> List[Dict]:
    """
    CoSU on one stream, for several variants of the calibration and n_runs noise draws each, in ONE batch.
    variants: dicts with the optional keys
        eps        privacy level, a float or one value per request (default 1)
        calib_mode "marginal" (Theorem 1, default) or "local" (no reuse of past noise)
        blocks     None (independent requests) or one label per request (dependent requests, Appendix D)
        sigma0     training noise (default 0)
        cap, name
    Returns one result per variant, with the fields of _aggregate([run_cosu(...), ...]).
    """
    R, V = len(groups), len(variants)
    B = V * int(n_runs)
    g_seq = stream_sizes(groups) if R else np.zeros(0, int)
    dev, dt = data.Xtr.device, data.Xtr.dtype
    sig, logs, mus, s0 = np.zeros((V, R)), [], [], np.zeros(V)
    for v, var in enumerate(variants):
        eps = var.get("eps", 1.0)
        eps_seq = np.full(R, float(eps)) if np.isscalar(eps) else np.asarray(eps, float)[:R]
        mu_seq = [_mu(e, delta, mu_mode) for e in eps_seq]
        s0[v] = float(var.get("sigma0", 0.0))
        cal = OnDemandCalibrator(T=T, K=K, eta=cs.eta, M=cs.M, c=cs.c, mode=var.get("calib_mode", "marginal"),
                                 sigma0=s0[v], cap=var.get("cap", "tight"))
        blocks = var.get("blocks")
        sig[v] = [cal.next(int(g_seq[r]), mu_seq[r], None if blocks is None else blocks[r]) for r in range(R)]
        logs.append(cal.log)
        mus.append(np.array(mu_seq))
    Y = _onehot(data.ytr, data.num_classes, dt)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    if np.all(s0 == 0):
        W = train_noiseless(data, cs.lambd, cs.eta, T).unsqueeze(0).repeat(B, 1, 1)
    else:
        W = torch.zeros(B, data.d, data.num_classes, device=dev, dtype=dt)
        W = steps_batch(W, data.Xtr, Y, lambd=cs.lambd, eta=cs.eta, K=T, sigma=np.repeat(s0, n_runs), gen=gen,
                        prog=_Progress(f"{label}: noisy training, {B} runs", T))
    w = torch.ones(data.n, device=dev, dtype=dt)
    acc = np.zeros((B, R + 1))
    acc[:, 0] = accuracy_batch(W, data.Xte, data.yte)
    obj = np.zeros((B, R + 1)) if track_objective else None
    if track_objective:
        obj[:, 0] = objective_batch(W, data.Xtr, Y, cs.lambd)
    prog = _Progress(f"{label}, K={K}, {B} runs in one batch", R * K)
    for r, G in enumerate(groups, start=1):
        w[torch.as_tensor(G, device=dev)] = 0.0
        W = steps_batch(W, data.Xtr, Y, lambd=cs.lambd, eta=cs.eta, K=K, sigma=np.repeat(sig[:, r - 1], n_runs),
                        w=w, gen=gen, prog=prog)
        acc[:, r] = accuracy_batch(W, data.Xte, data.yte)
        if track_objective:
            obj[:, r] = objective_batch(W, data.Xtr, Y, cs.lambd, w)
    out = []
    for v, var in enumerate(variants):
        sl = slice(v * n_runs, (v + 1) * n_runs)
        mode = var.get("calib_mode", "marginal")
        res = _agg(acc[sl], name=var.get("name", f"CoSU K={K}" + ("" if mode == "marginal" else " (local)")),
                   sigma=sig[v], g=g_seq, mu=mus[v], cumK=np.arange(R + 1) * K, K=int(K),
                   W=np.array([l_["W"] for l_ in logs[v]]), W_std=np.zeros(R),
                   reuse=np.array([l_["x"] for l_ in logs[v]]), sigma0=float(s0[v]))
        if track_objective:
            res["obj"], res["obj_runs"] = obj[sl].mean(0), obj[sl]
        else:
            res["obj"] = None
        out.append(res)
    return out


@torch.no_grad()
def run_dp_batch(data: Data, cs: Consts, *, variants: Sequence[Dict], T: int, eps: float, delta: float,
                 n_runs: int = 5, seed: int = 0, on: str = "test", mu_mode: str = "exact",
                 return_W: bool = False, label: str = "DP") -> List[Dict]:
    """
    Training-time DP (noisy GD, Proposition 4), several variants and n_runs noise draws each, in ONE batch.
    variants: dicts with g (group size the noise is calibrated for) and keep_idx (None, or the records kept by
    contribution bounding). All variants share lambda' and T. on: "test" or "val" (hyperparameter selection).
    Returns per variant: acc_runs (n_runs,), sigma_train, and W if return_W.
    """
    mu = _mu(eps, delta, mu_mode)
    V = len(variants)
    B = V * int(n_runs)
    dev, dt = data.Xtr.device, data.Xtr.dtype
    Y = _onehot(data.ytr, data.num_classes, dt)
    sig = np.array([dp_train_sigma(v_["g"], T=T, eta=cs.eta, c=cs.c, M=cs.M, mu=mu) for v_ in variants])
    w = None
    if any(v_.get("keep_idx") is not None for v_ in variants) and not _ENGINE["dry"]:
        w = torch.zeros(data.n, B)                              # built on the CPU, then moved to the device
        for v, v_ in enumerate(variants):
            if v_.get("keep_idx") is None:
                w[:, v * n_runs:(v + 1) * n_runs] = 1.0
            else:
                col = torch.zeros(data.n)
                col[torch.as_tensor(np.asarray(v_["keep_idx"]))] = 1.0
                w[:, v * n_runs:(v + 1) * n_runs] = col.unsqueeze(1)
        w = w.to(device=dev, dtype=dt)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    W = torch.zeros(B, data.d, data.num_classes, device=dev, dtype=dt)
    prog = _Progress(f"{label}, T={T}, {B} runs in one batch", T)
    done = 0
    while done < T:
        k = min(50, T - done)
        W = steps_batch(W, data.Xtr, Y, lambd=cs.lambd, eta=cs.eta, K=k, sigma=np.repeat(sig, n_runs), w=w,
                        gen=gen, prog=prog)
        done += k
    Xe, ye = (data.Xte, data.yte) if on == "test" else (data.Xva, data.yva)
    a = accuracy_batch(W, Xe, ye)
    out = []
    for v, v_ in enumerate(variants):
        sl = slice(v * n_runs, (v + 1) * n_runs)
        r_ = dict(acc_runs=a[sl], sigma_train=float(sig[v]), g=int(v_["g"]))
        if return_W:
            r_["W"] = W[sl]
        out.append(r_)
    return out


@torch.no_grad()
def run_d2d_batch(data: Data, lambd: float, groups, *, T: int, eps: float, delta: float, I_base: int = 0,
                  n_runs: int = 5, K_budget: Optional[int] = None, seed: int = 0) -> Dict:
    """
    Descent-to-Delete, perfect unlearning without hidden state (Theorem 28 of Neel et al.), SUM objective,
    publication noise and number of steps of request r calibrated for its own size g_r (see run_d2d,
    per_request=True). n_runs draws of the publication noise in one batch. Stops before the first request that
    would bring the cumulative number of steps above K_budget.
    """
    L = data.n / 2.0 + lambd
    m, M = float(lambd), math.sqrt(2.0)
    gamma, eta = (L - m) / (L + m), 2.0 / (L + m)
    I = max(int(I_base), _d2d_I_min(eps, delta, gamma, data.p))
    g = stream_sizes(groups)
    s_list = np.array([_d2d_sigma(eps, delta, gamma, I, gr * M, m) for gr in g])
    K_list = d2d_required_steps(g, I=I, delta=delta, gamma=gamma, d_param=data.p)
    dev, dt = data.Xtr.device, data.Xtr.dtype
    Y = _onehot(data.ytr, data.num_classes, dt)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    W = train_noiseless(data, lambd, eta, T).unsqueeze(0).repeat(n_runs, 1, 1)
    w = torch.ones(data.n, device=dev, dtype=dt)
    acc, cumK, tot = [accuracy_batch(W, data.Xte, data.yte)], [0], 0
    n_do = 0
    for Kr in K_list:
        if K_budget is not None and tot + int(Kr) > K_budget:
            break
        tot += int(Kr); n_do += 1
    prog = _Progress(f"Descent-to-Delete, {n_runs} runs in one batch", max(1, int(np.sum(K_list[:n_do]))))
    tot = 0
    for r in range(1, n_do + 1):
        Kr = int(K_list[r - 1])
        w[torch.as_tensor(groups[r - 1], device=dev)] = 0.0
        W = steps_batch(W, data.Xtr, Y, lambd=lambd, eta=eta, K=Kr, w=w, prog=prog)
        if not _ENGINE["dry"]:
            W = W + float(s_list[r - 1]) * torch.randn(W.shape, device=dev, dtype=dt, generator=gen)
        tot += Kr
        acc.append(accuracy_batch(W, data.Xte, data.yte)); cumK.append(tot)
    return _agg(np.stack(acc, axis=1), name="D2D", cumK=np.array(cumK), sigma_pub=s_list, I=I, K_list=K_list)


@torch.no_grad()
def run_lu_batch(data: Data, cs: Consts, groups, *, T: int, eps: float, delta: float, sigma: float = 1.0,
                 lsi: str = "authors", n_runs: int = 5, K_budget: Optional[int] = None, K_max: int = 20000,
                 seed: int = 0) -> Dict:
    """
    Langevin Unlearning (Chien et al.), SUM objective, certificate for the size of each request (see
    run_langevin_unlearning, per_request=True). n_runs noise draws in one batch.
    """
    grid = _alpha_grid()
    dev, dt = data.Xtr.device, data.Xtr.dtype
    Y = _onehot(data.ytr, data.num_classes, dt)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = len(groups)
    S = np.concatenate([[0], stream_sizes(groups).astype(float)])
    k_list = np.zeros(R + 1, dtype=np.int64)
    plan_K, tot = [], 0
    for r in range(1, R + 1):                                  # certificate first: same steps for every run
        cap = K_max if K_budget is None else min(K_max, K_budget - tot)
        if cap <= 0:
            break
        best = _lu_next_K(r, k_list, S=S, sigma=sigma, eta=cs.eta, m=cs.m, M=cs.M, eps=eps, delta=delta,
                          grid=grid, cap=cap, lsi=lsi)
        if best is None:
            break
        plan_K.append(int(best)); tot += int(best)
    W = torch.zeros(n_runs, data.d, data.num_classes, device=dev, dtype=dt)
    prog = _Progress(f"Langevin Unlearning, {n_runs} runs in one batch", T + sum(plan_K))
    done = 0
    while done < T:
        k = min(50, T - done)
        W = steps_batch(W, data.Xtr, Y, lambd=cs.lambd, eta=cs.eta, K=k, sigma=sigma, gen=gen, prog=prog)
        done += k
    w = torch.ones(data.n, device=dev, dtype=dt)
    acc, cumK, tot = [accuracy_batch(W, data.Xte, data.yte)], [0], 0
    for r, Kr in enumerate(plan_K, start=1):
        w[torch.as_tensor(groups[r - 1], device=dev)] = 0.0
        W = steps_batch(W, data.Xtr, Y, lambd=cs.lambd, eta=cs.eta, K=Kr, sigma=sigma, w=w, gen=gen, prog=prog)
        tot += Kr
        acc.append(accuracy_batch(W, data.Xte, data.yte)); cumK.append(tot)
    return _agg(np.stack(acc, axis=1), name="Langevin Unlearning", cumK=np.array(cumK), K_list=np.array(plan_K))


def check_batched_engine(data: Optional[Data] = None, writers=None, lambd_prime: float = 0.05, T: int = 20,
                         K: int = 3, R: int = 4, n_runs: int = 64, tol: float = 2e-4) -> Dict:
    """
    Compares the batched engine with the single-run reference implementations:
      * without noise the two trajectories coincide (up to float32 rounding);
      * with noise, the mean accuracy over many runs agrees within the Monte Carlo error.
    """
    if data is None:
        data, writers = make_synthetic_data()
    cs, _, delta = setup_problem(data, lambd_prime, T=T)
    stream = make_user_stream(writers, R, seed=1)
    Y = _onehot(data.ytr, data.num_classes, data.Xtr.dtype)
    # (1) noiseless: gradient steps with row weights = gradient steps on the retained rows
    W_ref = train_gd(data, cs, T=T, cache=False)
    mask = torch.ones(data.n, dtype=torch.bool, device=data.Xtr.device)
    Wb = train_noiseless(data, cs.lambd, cs.eta, T, cache=False).unsqueeze(0)
    w = torch.ones(data.n, device=data.Xtr.device, dtype=data.Xtr.dtype)
    err = float((Wb[0] - W_ref).abs().max() / W_ref.abs().max().clamp_min(1e-30))
    for G in stream:
        mask[torch.as_tensor(G, device=mask.device)] = False
        w[torch.as_tensor(G, device=w.device)] = 0.0
        W_ref = langevin_steps(W_ref, data.Xtr[mask], data.ytr[mask], lambd=cs.lambd, eta=cs.eta, sigma=0.0, K=K,
                               num_classes=data.num_classes)
        Wb = steps_batch(Wb, data.Xtr, Y, lambd=cs.lambd, eta=cs.eta, K=K, w=w)
        err = max(err, float((Wb[0] - W_ref).abs().max() / W_ref.abs().max().clamp_min(1e-30)))
    o_ref = objective_sum(W_ref, data.Xtr[mask], data.ytr[mask], cs.lambd)
    o_b = float(objective_batch(Wb, data.Xtr, Y, cs.lambd, w)[0])
    # (2) with noise: same calibration, same distribution of the accuracy
    b = run_cosu_batch(data, cs, stream, K=K, T=T, delta=delta, variants=[dict(eps=1.0)], n_runs=n_runs, seed=0)[0]
    ref = np.array([run_cosu(data, cs, stream, K=K, T=T, eps=1.0, delta=delta, seed=s_)["acc"] for s_ in range(n_runs)])
    r0 = run_cosu(data, cs, stream, K=K, T=T, eps=1.0, delta=delta, seed=0)
    se = math.sqrt(b["acc_runs"][:, 1:].mean(1).var(ddof=1) / n_runs + ref[:, 1:].mean(1).var(ddof=1) / n_runs)
    gap = float(abs(b["acc_mean_runs"].mean() - ref[:, 1:].mean()))
    out = dict(max_rel_error_noiseless=err, objective_rel_error=abs(o_ref - o_b) / abs(o_ref),
               same_noise_levels=bool(np.allclose(b["sigma"], r0["sigma"], rtol=1e-12)),
               mean_acc_batched=float(b["acc_mean_runs"].mean()), mean_acc_reference=float(ref[:, 1:].mean()),
               gap=gap, monte_carlo_se=se)
    out["ok"] = bool(err < tol and out["objective_rel_error"] < 1e-5 and out["same_noise_levels"]
                     and gap < 4 * se + 1e-9)
    return out


def benchmark(data: Data, Bs: Sequence[int] = (1, 5, 15, 25), reps: int = 5, verbose: bool = True) -> Dict:
    """
    Seconds per batched gradient step on this machine, for batches of B runs on the whole training set.
    The result is stored and used by plan() to predict the duration of every experiment.
    """
    X, dev, dt = data.Xtr, data.Xtr.device, data.Xtr.dtype
    Y = _onehot(data.ytr, data.num_classes, dt)
    w = torch.ones(data.n, device=dev, dtype=dt)
    times = {}
    for B in Bs:
        W = torch.zeros(B, data.d, data.num_classes, device=dev, dtype=dt)
        grad_sum_batch(W, X, Y, 1.0, w); _sync(dev)
        t0 = time.perf_counter()
        for _ in range(reps):
            W = W - 1e-9 * grad_sum_batch(W, X, Y, 1.0, w)
        _sync(dev)
        times[int(B)] = (time.perf_counter() - t0) / reps
    bench = dict(n=data.n, times=times, device=str(dev))
    _ENGINE["bench"] = bench
    if verbose:
        print(f"one full-batch gradient step on {data.n:,} records ({dev}):")
        for B, t_ in times.items():
            print(f"  batch of {B:2d} runs: {1e3 * t_:7.1f} ms per step = {1e3 * t_ / B:6.2f} ms per run")
    return bench


def _step_seconds(rows: int, B: int, bench: Optional[Dict] = None) -> float:
    """Predicted duration of one batched step on `rows` records for B runs (interpolation of the benchmark)."""
    bench = bench or _ENGINE.get("bench")
    if not bench:
        return float("nan")
    Bs = sorted(bench["times"])
    ts = [bench["times"][b] for b in Bs]
    if B <= Bs[-1]:
        t_ = float(np.interp(B, Bs, ts))
    else:                                              # linear beyond the largest batch measured
        slope = (ts[-1] - ts[-2]) / (Bs[-1] - Bs[-2]) if len(Bs) > 1 else ts[-1] / Bs[-1]
        t_ = ts[-1] + slope * (B - Bs[-1])
    return t_ * rows / bench["n"]


def plan(experiments: Dict, bench: Optional[Dict] = None, verbose: bool = True) -> Dict:
    """
    Predicted duration of every experiment, before running anything: each entry of `experiments` (name ->
    function without argument) is called in "dry" mode, where the gradient steps are counted and not computed.
        EXPS = {"X1": lambda: ce.exp_writers(...), ...};  ce.plan(EXPS)
    Durations use the last benchmark(). Returns {name: dict(steps, run_steps, seconds)}.
    """
    bench = bench or _ENGINE.get("bench")
    out, was = {}, _ENGINE["dry"]
    for name, fn in experiments.items():
        _ENGINE["dry"], _ENGINE["log"] = True, []
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                fn()
            err = None
        except Exception as e:                                 # pragma: no cover
            err = f"{type(e).__name__}: {e}"
        finally:
            _ENGINE["dry"] = was
        log = _ENGINE["log"]
        n_ref = bench["n"] if bench else max([r for r, _, _ in log], default=1)
        out[name] = dict(steps=float(sum(k for _, _, k in log)),
                         run_steps=float(sum(k * b * r / n_ref for r, b, k in log)),
                         seconds=float(sum(k * _step_seconds(r, b, bench) for r, b, k in log)), error=err)
    _ENGINE["log"] = []
    if verbose:
        tot = sum(v["seconds"] for v in out.values() if v["error"] is None)
        print(f"{'experiment':<26}{'batched steps':>15}{'steps x runs':>15}{'predicted time':>17}")
        for name, v in out.items():
            if v["error"]:
                print(f"{name:<26}  could not be planned ({v['error']})")
            else:
                print(f"{name:<26}{v['steps']:>15,.0f}{v['run_steps']:>15,.0f}{_fmt_time(v['seconds']):>17}")
        print(f"{'total':<26}{'':>30}{_fmt_time(tot):>17}"
              + ("" if bench else "   (run ce.benchmark(data) first to get durations)"))
    return out


# ============================================================
# 7. Experiments
# ============================================================
#
# Protocol (the notebook sets every value in one cell):
#   T          Training length = cost of a retraining. For every lambda', T(lambda') is MEASURED: the smallest
#              number of steps whose validation accuracy, without noise, is within 0.1 point of the best
#              accuracy reached below the public cap 10 kappa + 100. One rule for all methods; each method
#              uses the T of its own lambda'.
#   CoSU       One lambda', selected once on validation writers: separate stream of 30 writer-level requests,
#              fixed budget of K_ref = 50 steps per request, accuracy averaged over the requests and over 3 noise
#              draws; among the values within 0.5 point of the best, the largest lambda' (smallest kappa).
#              (The noise draws differ by about 0.5 point: a smaller gap is a tie.)
#              Every experiment reuses this lambda' and its T, with K = f kappa.
#   Privacy    eps = 0.5 per request. (At eps = 1, with these features, the noise costs at most 3 points to
#              every method: the comparison says little. E1 sweeps eps for all methods.)
#   DP         Largest group / bounded contributions: own lambda' (same grid, plus 1), the T of that lambda',
#              own g0, selected on validation writers for every experiment and every privacy level (3 noise
#              draws), then 5 runs.
#   Baselines  Descent-to-Delete and Langevin Unlearning at the lambda' of CoSU, trained long enough for their
#              own theorems; cost counted in gradient steps.
#   Runs       5 runs per point, computed in one batch (Section 6b).

def _mean_std(curves: List[np.ndarray]):
    Lm = min(len(c) for c in curves)
    M_ = np.stack([np.asarray(c, float)[:Lm] for c in curves])
    return M_.mean(0), (M_.std(0, ddof=1) if len(curves) > 1 else np.zeros(Lm))


def _aggregate(runs: List[Dict], keys=("acc", "W")) -> Dict:
    out = {k: v for k, v in runs[0].items() if k not in ("calib_log", "snapshots")}
    for k in keys:
        if runs[0].get(k) is not None:
            out[k], out[k + "_std"] = _mean_std([r[k] for r in runs])
    acc_means = [float(np.mean(r["acc"][1:])) if len(r["acc"]) > 1 else float(r["acc"][0]) for r in runs]
    out["acc_mean_runs"] = np.array(acc_means)
    out["n_runs"] = len(runs)
    return out


DEFAULT_LAMBDA_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
# DP learners: the same grid, plus one larger value (at small epsilon their best lambda' is the largest one)
DEFAULT_DP_LAMBDA_GRID = DEFAULT_LAMBDA_GRID + (1.0,)
# bound g0 of contribution bounding, in multiples of the largest writer
DEFAULT_G0_FACTORS = (0.0625, 0.125, 0.25, 0.5, 1.0)
BASELINE_RECORD_REQUESTS = 50


def setup_problem(data: Data, lambd_prime: float, T: Optional[int] = None) -> Tuple[Consts, int, float]:
    """
    Public constants only: lambda = lambd_prime * n0, L = n0/2 + lambda (rows of unit norm),
    kappa = L/m = 1/(2 lambd_prime) + 1, delta = 1/n0, with n0 the public dataset size.
    T: training length; if None, the public cap 10 kappa + 100 (use setup_problem_tuned_T for the measured T).
    """
    cs = problem_constants(data, lambd_prime * data.n, L_mode="public")
    T = int(T) if T is not None else int(10 * cs.kappa) + 100
    return cs, T, 1.0 / data.n


def _K(f: float, cs: Consts) -> int:
    return max(1, int(round(f * cs.kappa)))


def _training_T_checkpoints(T_max: int) -> List[int]:
    """Checkpoints of the validation curve: every step up to 10, then a geometric grid of ratio about 1.25."""
    base = list(range(0, 11)) + [12, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600,
                                 750, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000, 12000,
                                 16000, 20000, 30000]
    return sorted({int(t) for t in base if int(t) <= int(T_max)} | {int(T_max)})


_T_TUNE_CACHE: Dict = {}


@torch.no_grad()
def training_accuracy_curve(data: Data, cs: Consts, T_max: int, *,
                            checkpoints: Optional[Sequence[int]] = None) -> List[Dict]:
    """Validation accuracy of training WITHOUT noise (full-batch GD from 0) at the checkpoints, up to T_max."""
    assert data.Xva is not None and data.yva is not None, "the selection of T needs a validation split"
    cps = _training_T_checkpoints(T_max) if checkpoints is None else sorted({int(t) for t in checkpoints} | {0})
    cps = [t for t in cps if t <= int(T_max)]
    W = torch.zeros(1, data.d, data.num_classes, device=data.Xtr.device, dtype=data.Xtr.dtype)
    Y = _onehot(data.ytr, data.num_classes, data.Xtr.dtype)
    rows = [dict(T=0, val_acc=float(accuracy_batch(W, data.Xva, data.yva)[0]))]
    prog = _Progress(f"validation curve along T, lambda'={cs.lambd / data.n:g}", int(T_max))
    for t_prev, t in zip(cps[:-1], cps[1:]):
        W = steps_batch(W, data.Xtr, Y, lambd=cs.lambd, eta=cs.eta, K=t - t_prev, prog=prog)
        rows.append(dict(T=int(t), val_acc=float(accuracy_batch(W, data.Xva, data.yva)[0])))
    return rows


def tune_training_T(data: Data, cs: Consts, T_max: int, *, plateau_tol: float = 1e-3,
                    checkpoints: Optional[Sequence[int]] = None) -> Dict:
    """
    Measured training length: the smallest T whose validation accuracy (training without noise) is within
    `plateau_tol` of the BEST accuracy reached up to the public cap T_max = 10 kappa + 100.
    The whole curve up to the cap is computed: a rule that stops as soon as the accuracy stalls would stop in
    the first steps, where the accuracy is flat because W only grows along its first direction.
    """
    ck = None if checkpoints is None else tuple(sorted({int(t) for t in checkpoints}))
    key = (id(data.Xtr), id(data.Xva), float(cs.lambd), int(T_max), float(plateau_tol), ck)
    if key in _T_TUNE_CACHE:
        return _T_TUNE_CACHE[key]
    if _ENGINE["dry"]:                                          # plan(): not measured yet, count the whole curve
        _ENGINE["log"].append((data.n, 1, int(T_max)))
        T_guess = int(min(T_max, max(1, round(4 * cs.kappa))))
        return dict(T=T_guess, T_max=int(T_max), plateau_tol=float(plateau_tol), selected_val_acc=0.0,
                    best_T=T_guess, best_val_acc=0.0, acc_T1=0.0, curve=[], guessed=True)
    curve = training_accuracy_curve(data, cs, int(T_max), checkpoints=checkpoints)
    best = max(curve, key=lambda r: r["val_acc"])
    threshold = float(best["val_acc"]) - float(plateau_tol)
    selected = next(r for r in curve if float(r["val_acc"]) >= threshold)
    acc1 = next((r["val_acc"] for r in curve if r["T"] == 1), float("nan"))
    out = dict(T=int(selected["T"]), T_max=int(T_max), plateau_tol=float(plateau_tol),
               selected_val_acc=float(selected["val_acc"]), best_T=int(best["T"]),
               best_val_acc=float(best["val_acc"]), acc_T1=float(acc1), curve=curve)
    _T_TUNE_CACHE[key] = out
    return out


def setup_problem_tuned_T(data: Data, lambd_prime: float, *, T_plateau_tol: float = 1e-3,
                          T_checkpoints: Optional[Sequence[int]] = None
                          ) -> Tuple[Consts, int, float, Dict]:
    """Constants of lambda' with the MEASURED training length T(lambda') (see tune_training_T)."""
    cs, T_max, delta = setup_problem(data, lambd_prime)
    info = tune_training_T(data, cs, T_max, plateau_tol=T_plateau_tol, checkpoints=T_checkpoints)
    return cs, int(info["T"]), delta, info


def _summary(cur: Dict) -> Dict:
    a = cur["acc_mean_runs"]
    return dict(mean=float(a.mean()), std=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                before=float(cur["acc"][0]), final=float(cur["acc"][-1]),
                min=float(np.min(cur["acc"][1:])) if len(cur["acc"]) > 1 else float(cur["acc"][0]))


# ---------------- hyperparameter selection on validation users ----------------

@_timed
def tune_cosu(data: Data, users: List[np.ndarray], *, lambdas=DEFAULT_LAMBDA_GRID, K_ref: int = 50, R: int = 30,
              eps=0.5, n_seeds: int = 3, tie_tol: float = 5e-3, seed: int = 0, T_plateau_tol: float = 1e-3,
              K_fixed: Optional[int] = None) -> Dict:
    """
    Selects the lambda' of CoSU (and the training length T that goes with it) on validation users.
    For every lambda' of the grid: T(lambda') is measured (tune_training_T), then CoSU is run on a separate
    stream of R requests with a FIXED budget of K_ref steps per request (same compute for every lambda'),
    n_seeds noise draws in one batch. Criterion: validation accuracy averaged over the requests and the draws.
    Among the values within tie_tol of the best, the largest lambda' is selected (smallest kappa: cheaper
    training and unlearning); tie_tol=0 selects the best value.
    """
    if K_fixed is not None:
        K_ref = int(K_fixed)
    if int(K_ref) < 1:
        raise ValueError("K_ref must be positive")
    dv = data.validation_view()
    stream = make_user_stream(users, R, seed=seed + 1000)
    eps_s = eps if np.isscalar(eps) else np.asarray(eps)[:len(stream)]
    rows = []
    for lp in lambdas:
        cs, T, delta, T_info = setup_problem_tuned_T(data, lp, T_plateau_tol=T_plateau_tol)
        r_ = run_cosu_batch(dv, cs, stream, K=int(K_ref), T=T, delta=delta, variants=[dict(eps=eps_s)],
                            n_runs=n_seeds, seed=seed + 999, label=f"selection of lambda' ({lp:g})")[0]
        curve = np.asarray(r_["acc"], dtype=float)
        runs = np.asarray(r_["acc_mean_runs"], dtype=float)
        rows.append(dict(method="CoSU", lambd_prime=float(lp), kappa=float(cs.kappa), K=int(K_ref),
                         K_fixed=int(K_ref), T=int(T), T_tuning=T_info,
                         val_acc=float(runs.mean()), val_std=float(runs.std(ddof=1)) if len(runs) > 1 else 0.0,
                         acc_after_T=float(curve[0]), acc_mean_after_deletions=float(runs.mean()),
                         acc_final_after_deletions=float(curve[-1]), acc_curve=curve, n_seeds=int(n_seeds)))
    top = max(rows, key=lambda r_: r_["val_acc"])
    close = [r_ for r_ in rows if r_["val_acc"] >= top["val_acc"] - float(tie_tol)]
    best = max(close, key=lambda r_: r_["lambd_prime"])
    return dict(best=best, argmax=top, rows=rows, K_fixed=int(K_ref), K_ref=int(K_ref), K_cap=None, R=len(stream),
                n_seeds=int(n_seeds), tie_tol=float(tie_tol), eps=eps if np.isscalar(eps) else "per request")


def tune_dp(data: Data, users: List[np.ndarray], *, lambdas=DEFAULT_DP_LAMBDA_GRID, g0_grid, eps, n_seeds: int = 3,
            seed: int = 0, T_plateau_tol: float = 1e-3) -> Dict:
    """
    Selects, on validation users, lambda' for DP provisioned for the largest user and (lambda', g0) for DP
    with bounded contributions. For every lambda', the training length is the measured T(lambda') and all the
    configurations (largest user, every g0 < g_max), n_seeds noise draws each, are trained in one batch.
    """
    g_max = int(stream_sizes(users).max())
    eps_min = float(np.min(eps))
    g0s = [int(g0) for g0 in g0_grid if int(g0) < g_max]
    keeps = {g0: contribution_bounding(users, g0, seed=seed) for g0 in g0s}
    rows = []
    for lp in lambdas:
        cs, T, delta, T_info = setup_problem_tuned_T(data, lp, T_plateau_tol=T_plateau_tol)
        variants = [dict(g=g_max, keep_idx=None)] + [dict(g=g0, keep_idx=keeps[g0]) for g0 in g0s]
        res = run_dp_batch(data, cs, variants=variants, T=T, eps=eps_min, delta=delta, n_runs=n_seeds,
                           seed=seed + 999, on="val", label=f"selection for DP, lambda'={lp:g}")
        for v_, r_ in zip(variants, res):
            a = np.asarray(r_["acc_runs"], float)
            rows.append(dict(method="DP user-level" if v_["keep_idx"] is None else "DP bounded",
                             lambd_prime=float(lp), g0=int(v_["g"]), T=int(T), T_tuning=T_info,
                             val_acc=float(a.mean()), val_std=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                             n_seeds=int(n_seeds)))
    usr = [r_ for r_ in rows if r_["method"] == "DP user-level"]
    bnd = [r_ for r_ in rows if r_["method"] == "DP bounded"]
    if _ENGINE["dry"]:                                  # plan(): no accuracy yet, assume the middle of the grid
        user = sorted(usr, key=lambda r_: r_["lambd_prime"])[len(usr) // 2]
        same = [r_ for r_ in bnd if r_["lambd_prime"] == user["lambd_prime"]]
        bounded = same[0] if same else dict(user, method="DP bounded")
    else:
        user = max(usr, key=lambda r_: r_["val_acc"])
        bounded = max(bnd + [dict(user, method="DP bounded")], key=lambda r_: r_["val_acc"])
    return dict(user=user, bounded=bounded, rows=rows, g_max=g_max, n_seeds=int(n_seeds), eps=eps_min)


def _dp_runs(data, users, stream, tuned, *, eps, n_repeats, seed):
    """Final runs of the two DP learners (test accuracy; no update at deletion time: constant curves)."""
    out, R, g_max = {}, len(stream), tuned["g_max"]
    for name, key in (("DP user-level", "user"), ("DP bounded", "bounded")):
        lp, g0 = tuned[key]["lambd_prime"], int(tuned[key]["g0"])
        cs, T_cap, delta = setup_problem(data, lp)
        T = int(tuned[key].get("T", T_cap))
        keep = contribution_bounding(users, g0, seed=seed) if (key == "bounded" and g0 < g_max) else None
        r_ = run_dp_batch(data, cs, variants=[dict(g=g_max if key == "user" else g0, keep_idx=keep)], T=T,
                          eps=eps, delta=delta, n_runs=n_repeats, seed=seed + (11 if key == "user" else 23),
                          label=name)[0]
        a = np.asarray(r_["acc_runs"], float)
        cur = _agg(np.repeat(a[:, None], R + 1, axis=1), name=name, sigma_train=r_["sigma_train"],
                   cumK=np.zeros(R + 1), lambd_prime=float(lp), T=T)
        if key == "user":
            cur.update(g_max=g_max, W_prop=2 * cs.eta * r_["sigma_train"] ** 2
                       * (1 - cs.c ** (2 * T)) / (1 - cs.c ** 2))
        else:
            cur.update(g_max=g0, g0=g0, kept_fraction=1.0 if keep is None else len(keep) / data.n)
        out[name] = cur
    return out


# ---------------- reference minimizers ----------------

def reference_minimizers(data: Data, cs: Consts, groups, *, checkpoints: Sequence[int],
                         max_iter: int = 200) -> Dict:
    """
    theta_r^* and f_r(theta_r^*) at the given request indices (r=0 allowed), warm-started L-BFGS on the rows
    still present (row weights, no copy). The objective is evaluated with a float64 sum (objective_batch).
    """
    cps = sorted(set(int(c) for c in checkpoints))
    if _ENGINE["dry"]:
        _ENGINE["log"].append((data.n, 1, 2.5 * (max_iter + 25 * (len(cps) - 1))))
        Z_ = torch.zeros(data.d, data.num_classes)
        return dict(fstar={r: 0.0 for r in cps}, Wstar={r: Z_ for r in cps})
    X, y = data.Xtr, data.ytr
    Y = _onehot(y, data.num_classes, X.dtype)
    w = torch.ones(data.n, device=X.device, dtype=X.dtype)
    W = torch.zeros(data.d, data.num_classes, dtype=X.dtype, device=X.device)

    def solve(W0):
        with torch.enable_grad():
            Wv = W0.clone().requires_grad_(True)
            opt = torch.optim.LBFGS([Wv], lr=1.0, max_iter=max_iter, tolerance_grad=1e-2, tolerance_change=1e-12,
                                    history_size=30, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                loss = (F.cross_entropy(X @ Wv, y, reduction="none") * w).sum() + 0.5 * cs.lambd * (Wv * Wv).sum()
                loss.backward()
                return loss
            opt.step(closure)
        return Wv.detach()

    fstar, Wstar, done = {}, {}, 0
    prog = _Progress("reference minimizers", len(cps))
    for r in cps:
        for G in groups[done:r]:
            w[torch.as_tensor(G, device=X.device)] = 0.0
        done = r
        W = solve(W)
        fstar[r] = float(objective_batch(W.unsqueeze(0), X, Y, cs.lambd, w)[0])
        Wstar[r] = W.clone()
        prog.tick(1)
    return dict(fstar=fstar, Wstar=Wstar)


@torch.no_grad()
def _retrain_exact(data: Data, cs: Consts, T: int, groups) -> float:
    """Exact retraining from scratch on D_R (certificate with epsilon = 0), test accuracy."""
    w = torch.ones(data.n, device=data.Xtr.device, dtype=data.Xtr.dtype)
    for G in groups:
        w[torch.as_tensor(G, device=w.device)] = 0.0
    W = train_noiseless(data, cs.lambd, cs.eta, T, w=w, cache=False)
    return float(accuracy_batch(W.unsqueeze(0), data.Xte, data.yte)[0])


# ---------------- noise sensitivity: predicts the accuracy of a stream before running it ----------------

@_timed
def exp_noise_sensitivity(data: Data, *, lambd_prime: float, T: int, levels: Optional[Sequence[float]] = None,
                          n_draws: int = 8, on: str = "val", seed: int = 0) -> Dict:
    """
    Accuracy of the model trained without noise (T steps) when N(0, s^2) noise is added to every coordinate,
    as a function of s. The model released by CoSU after request r is, to a good approximation, the noiseless
    model plus Gaussian noise of standard deviation sqrt(W_r), which the calibration gives without any
    training: this curve therefore predicts the accuracy of CoSU on any stream, for any K and epsilon
    (predict_stream_accuracy). Costs T gradient steps (cached) and a few evaluations.
    """
    cs, T, delta = setup_problem(data, lambd_prime, T=T)
    W = train_noiseless(data, cs.lambd, cs.eta, T)
    Xe, ye = (data.Xva, data.yva) if on == "val" else (data.Xte, data.yte)
    levels = np.concatenate([[0.0], np.geomspace(1e-3, 30.0, 46)]) if levels is None else np.asarray(levels, float)
    gen = torch.Generator(device=W.device).manual_seed(int(seed))
    mean, std = [], []
    for s in levels:
        Wb = W.unsqueeze(0) + float(s) * torch.randn((n_draws,) + tuple(W.shape), device=W.device, dtype=W.dtype,
                                                    generator=gen)
        a = accuracy_batch(Wb, Xe, ye)
        mean.append(float(a.mean())); std.append(float(a.std(ddof=1)) if n_draws > 1 else 0.0)
    return dict(levels=levels, acc=np.array(mean), acc_std=np.array(std), lambd_prime=float(lambd_prime), T=int(T),
                on=on, n_draws=int(n_draws), consts=dict(asdict(cs), kappa=cs.kappa), delta=delta)


def predict_stream_accuracy(sens: Dict, g_seq, *, K: int, eps=1.0, mode: str = "marginal", blocks=None) -> Dict:
    """Predicted accuracy of CoSU after every request of a stream of sizes g_seq (no training)."""
    cs, T, delta = sens["consts"], sens["T"], sens["delta"]
    g_seq = np.asarray(g_seq, int)
    eps_seq = np.full(len(g_seq), float(eps)) if np.isscalar(eps) else np.asarray(eps, float)
    cal = OnDemandCalibrator(T=T, K=K, eta=cs["eta"], M=cs["M"], c=cs["c"], mode=mode)
    for r, g in enumerate(g_seq):
        cal.next(int(g), _mu(eps_seq[r], delta), None if blocks is None else blocks[r])
    noise = np.sqrt(np.array([l_["W"] for l_ in cal.log]))
    acc = np.interp(noise, sens["levels"], sens["acc"])
    return dict(noise=noise, acc=acc, mean=float(acc.mean()), worst=float(acc.min()), K=int(K))


def plan_groups(data: Data, writers: List[np.ndarray], sens: Dict, *, a_list=(4.0, 3.0, 2.5),
                max_writers_list=(3, 4, 6, 8, 10, 20), K_factors=(0.3, 1.0), R: int = 60, eps: float = 1.0,
                seed: int = 0, verbose: bool = True) -> List[Dict]:
    """
    Predicted mean and worst accuracy of CoSU on streams of organizations (Zipf(a) writers, at most max_writers
    per organization), for several caps, WITHOUT running them: used to choose the cap of exp_heterogeneity.
    Same organizations and streams as exp_heterogeneity (same seeds).
    """
    kappa = sens["consts"]["kappa"]
    w_max = int(stream_sizes(writers).max())
    rows = []
    for cap in max_writers_list:
        for a in a_list:
            orgs = make_organizations(writers, a, max_writers=cap, seed=seed)
            g = stream_sizes(make_user_stream(orgs, R, seed=seed + 1))
            st = user_stats(orgs)
            row = {"max writers": cap, "a": a, "largest group": st["max"], "max/mean": round(st["max_over_mean"], 1),
                   "largest / largest writer": round(st["max"] / w_max, 1), "largest request": int(g.max())}
            for f in K_factors:
                p = predict_stream_accuracy(sens, g, K=max(1, int(round(f * kappa))), eps=eps)
                row[f"mean, K={f:g}k"] = round(100 * p["mean"], 1)
                row[f"worst, K={f:g}k"] = round(100 * p["worst"], 1)
            rows.append(row)
    if verbose:
        cols = list(rows[0])
        print(f"predicted validation accuracy (%) of CoSU on {R} requests of organizations; without noise: "
              f"{100 * sens['acc'][0]:.1f}")
        print("  " + "".join(f"{c:>{max(len(c) + 2, 9)}}" for c in cols))
        for r_ in rows:
            print("  " + "".join(f"{r_[c]:>{max(len(c) + 2, 9)}}" for c in cols))
    return rows


# ---------------- X1: natural users ----------------

@_timed
def exp_writers(data: Data, writers: List[np.ndarray], *, cosu_tuning: Dict, K_factors=(0.1, 0.3, 0.6, 1.0),
                local_factors=(0.1, 0.3), joint_factors=(), R: int = 100, eps: float = 1.0,
                g0_factors=DEFAULT_G0_FACTORS, n_repeats: int = 5, dp_lambdas=DEFAULT_DP_LAMBDA_GRID,
                dp_seeds: int = 3, diag_every: int = 10, diag_runs: int = 5, seed: int = 0) -> Dict:
    """
    X1 -- each request deletes all the records of one FEMNIST writer.
    CoSU at the lambda' and T of cosu_tuning, with K = f kappa: calibration of Theorem 1 (K_factors), without
    reuse of past noise (local_factors), certified against the cumulated-deletion reference (joint_factors:
    all requests in one block, Appendix D). The variants that share K run in one batch, n_repeats runs each.
    DP learners: own lambda', T and g0, selected on validation writers. Exact retraining.
    Diagnostic (diag_every): excess empirical risk at the lambda' of CoSU.
    """
    w_max = int(stream_sizes(writers).max())
    g0_grid = sorted({max(1, int(round(f * w_max))) for f in g0_factors})
    lp, T = float(cosu_tuning["best"]["lambd_prime"]), int(cosu_tuning["best"]["T"])
    cs, _, delta = setup_problem(data, lp, T=T)
    stream = make_user_stream(writers, R, seed=seed + 1)
    Rn = len(stream)
    methods, by_K, merged = {}, {}, []
    for mode, fs in (("marginal", K_factors), ("local", local_factors), ("joint", joint_factors)):
        for f in fs:
            K = _K(f, cs)
            if any(m_ == mode for m_, _ in by_K.get(K, [])):
                merged.append((mode, f, K))                      # two factors give the same number of steps
                continue
            by_K.setdefault(K, []).append((mode, f))
    for K in sorted(by_K):
        variants = [dict(eps=eps, calib_mode="local" if mode == "local" else "marginal",
                         blocks=["all"] * Rn if mode == "joint" else None) for mode, _ in by_K[K]]
        res = run_cosu_batch(data, cs, stream, K=K, T=T, delta=delta, variants=variants, n_runs=n_repeats,
                             seed=seed + K, label="X1 CoSU")
        for (mode, f), cur in zip(by_K[K], res):
            name = f"CoSU K={K}" + {"marginal": "", "local": " (local)", "joint": " (cumulated)"}[mode]
            cur.update(name=name, K=K, K_factor=f, mode=mode, T=T)
            methods[name] = cur
    tuned_dp = tune_dp(data, writers, lambdas=dp_lambdas, g0_grid=g0_grid, eps=eps, n_seeds=dp_seeds, seed=seed)
    methods.update(_dp_runs(data, writers, stream, tuned_dp, eps=eps, n_repeats=n_repeats, seed=seed))
    first = next(c for c in methods.values() if c.get("mode") == "marginal")
    nonpriv = float(first["acc"][0])
    retrain = _retrain_exact(data, cs, T, stream)
    # exact retraining with the budget of CoSU: K steps from scratch instead of T (epsilon = 0, same cost per request)
    retrain_budget = {int(c["K"]): _retrain_exact(data, cs, int(c["K"]), stream)
                      for c in methods.values() if c.get("mode") == "marginal"}
    diag = None
    if diag_every:
        cps = list(range(0, Rn + 1, diag_every))
        ref = reference_minimizers(data, cs, stream, checkpoints=cps)
        fs_ = np.array([ref["fstar"][r] for r in cps])
        diag = dict(checkpoints=np.array(cps), lambd_prime=lp)
        for f in dict.fromkeys((K_factors[0], 1.0 if 1.0 in K_factors else K_factors[-1])):
            K = _K(f, cs)
            rr = run_cosu_batch(data, cs, stream, K=K, T=T, delta=delta, variants=[dict(eps=eps)],
                                n_runs=diag_runs, seed=seed + 500 + K, track_objective=True,
                                label="X1 excess risk")[0]
            diag[f"CoSU K={K}"] = np.maximum(rr["obj"][cps] - fs_, 0.0)
        dd = run_dp_batch(data, cs, variants=[dict(g=w_max, keep_idx=None)], T=T, eps=eps, delta=delta,
                          n_runs=diag_runs, seed=seed + 600, return_W=True, label="X1 excess risk, DP")[0]
        Y = _onehot(data.ytr, data.num_classes, data.Xtr.dtype)
        w = torch.ones(data.n, device=data.Xtr.device, dtype=data.Xtr.dtype)
        obj, done = [], 0
        for r in cps:
            for G in stream[done:r]:
                w[torch.as_tensor(G, device=w.device)] = 0.0
            done = r
            obj.append(float(objective_batch(dd["W"], data.Xtr, Y, cs.lambd, w).mean()))
        diag["DP user-level (same lambda')"] = np.maximum(np.array(obj) - fs_, 0.0)
    return dict(consts=dict(asdict(cs), kappa=cs.kappa), T=T, eps=eps, delta=delta, R=Rn,
                stats=user_stats(writers), g=stream_sizes(stream), K_factors=tuple(K_factors),
                local_factors=tuple(local_factors), joint_factors=tuple(joint_factors), merged=merged,
                methods=methods, tuned_dp=tuned_dp, tuned_cosu=cosu_tuning, nonprivate_acc=nonpriv,
                retrain_acc=retrain, retrain_budget=retrain_budget, diag=diag, diag_runs=int(diag_runs),
                g0_grid=g0_grid,
                data_info=getattr(data, "info", None),
                data_name=data.name)


def add_joint_reference(data: Data, writers: List[np.ndarray], res_w: Dict, *, K_factors=(0.3, 1.0),
                        n_repeats: Optional[int] = None, seed: int = 0) -> Dict:
    """
    Adds to an X1 result the same CoSU runs certified against the cumulated-deletion reference (all requests in
    one block, Appendix D) for the factors that are not there yet. Same stream and constants as exp_writers.
    """
    lp, T = res_w["tuned_cosu"]["best"]["lambd_prime"], int(res_w["T"])
    cs, _, delta = setup_problem(data, lp, T=T)
    stream = make_user_stream(writers, res_w["R"], seed=seed + 1)
    n_rep = n_repeats or max(c["n_runs"] for c in res_w["methods"].values() if c.get("mode") == "marginal")
    for f in K_factors:
        K = _K(f, cs)
        name = f"CoSU K={K} (cumulated)"
        if name in res_w["methods"]:
            continue
        cur = run_cosu_batch(data, cs, stream, K=K, T=T, delta=delta,
                             variants=[dict(eps=res_w["eps"], blocks=["all"] * len(stream))], n_runs=n_rep,
                             seed=seed + K + 7, label="X1 CoSU, cumulated-deletion reference")[0]
        cur.update(name=name, K=K, K_factor=f, mode="joint", T=T)
        res_w["methods"][name] = cur
    return res_w


# ---------------- X2: heterogeneous users ----------------

@_timed
def exp_heterogeneity(data: Data, writers: List[np.ndarray], *, cosu_tuning: Dict, a_list=(4.0, 3.0, 2.5),
                      max_writers: int = 6, K_factors=(0.3, 1.0), R: int = 60, eps: float = 1.0,
                      g0_factors=DEFAULT_G0_FACTORS + (2.0, 5.0), n_repeats: int = 5,
                      dp_lambdas=DEFAULT_DP_LAMBDA_GRID, dp_seeds: int = 3, trace_a: Optional[float] = 3.0,
                      seed: int = 0) -> Dict:
    """
    X2 -- users are organizations of Zipf(a) writers, at most max_writers per organization (a=None: writers).
    CoSU reuses the lambda' and T of cosu_tuning; the DP learners select lambda' (hence T) and g0 on validation
    users for every level; g0 grid in multiples of the largest writer.
    """
    w_max = int(stream_sizes(writers).max())
    g0_grid = sorted({max(1, int(round(f * w_max))) for f in g0_factors})
    lp, T = float(cosu_tuning["best"]["lambd_prime"]), int(cosu_tuning["best"]["T"])
    cs, _, delta = setup_problem(data, lp, T=T)
    levels, trace = [], None
    for a in a_list:
        orgs = make_organizations(writers, a, max_writers=max_writers, seed=seed)
        stream = make_user_stream(orgs, R, seed=seed + 1)
        label = "writers" if a is None else f"Zipf({a:g})"
        lvl = dict(a=a, label=label, stats=user_stats(orgs), g=stream_sizes(stream), methods={},
                   tuned_cosu=cosu_tuning, consts=dict(asdict(cs), kappa=cs.kappa), T=T)
        for f in K_factors:
            K = _K(f, cs)
            cur = run_cosu_batch(data, cs, stream, K=K, T=T, delta=delta, variants=[dict(eps=eps)],
                                 n_runs=n_repeats, seed=seed + K, label=f"X2 {label}, CoSU")[0]
            cur.update(K=K, K_factor=f, T=T)
            lvl["methods"][f"CoSU {f:g}k"] = cur
        lvl["tuned_dp"] = tune_dp(data, orgs, lambdas=dp_lambdas, g0_grid=g0_grid, eps=eps, n_seeds=dp_seeds,
                                  seed=seed)
        lvl["methods"].update(_dp_runs(data, orgs, stream, lvl["tuned_dp"], eps=eps, n_repeats=n_repeats, seed=seed))
        lvl["nonprivate_acc"] = float(lvl["methods"][f"CoSU {K_factors[0]:g}k"]["acc"][0])
        levels.append(lvl)
        if a == trace_a:
            trace = lvl
    return dict(eps=eps, K_factors=tuple(K_factors), g0_grid=g0_grid, levels=levels, max_writers=int(max_writers),
                trace=trace if trace is not None else levels[-1])


# ---------------- X3: privacy levels chosen at deletion time ----------------

@_timed
def exp_eps_on_demand(data: Data, writers: List[np.ndarray], *, cosu_tuning: Dict, eps_levels=(0.25, 1.0, 4.0),
                      probs=(0.2, 0.5, 0.3), K_factor: float = 0.3, R: int = 100,
                      g0_factors=DEFAULT_G0_FACTORS, n_repeats: int = 5, dp_lambdas=DEFAULT_DP_LAMBDA_GRID,
                      dp_seeds: int = 3, seed: int = 0) -> Dict:
    """
    X3 -- each writer-level request comes with its own epsilon_r (drawn from eps_levels with probs).
    CoSU calibrates each request at its own level; training-time DP must provision eps_min.
    Control: CoSU forced to certify every request at eps_min. The two CoSU variants run in one batch.
    """
    rng = np.random.default_rng(seed + 7)
    stream = make_user_stream(writers, R, seed=seed + 1)
    eps_seq = rng.choice(np.asarray(eps_levels, float), size=len(stream), p=np.asarray(probs, float))
    eps_min = float(min(eps_levels))
    w_max = int(stream_sizes(writers).max())
    g0_grid = sorted({max(1, int(round(f * w_max))) for f in g0_factors})
    lp, T = float(cosu_tuning["best"]["lambd_prime"]), int(cosu_tuning["best"]["T"])
    cs, _, delta = setup_problem(data, lp, T=T)
    K = _K(K_factor, cs)
    names = ("CoSU, eps_r on demand", "CoSU, all at eps_min")
    res = run_cosu_batch(data, cs, stream, K=K, T=T, delta=delta, variants=[dict(eps=eps_seq), dict(eps=eps_min)],
                         n_runs=n_repeats, seed=seed + K, label="X3 CoSU")
    methods = {}
    for name, cur in zip(names, res):
        cur.update(name=name, K=K, K_factor=float(K_factor), lambd_prime=lp, T=T)
        methods[name] = cur
    tuned_dp = tune_dp(data, writers, lambdas=dp_lambdas, g0_grid=g0_grid, eps=eps_min, n_seeds=dp_seeds, seed=seed)
    methods.update(_dp_runs(data, writers, stream, tuned_dp, eps=eps_min, n_repeats=n_repeats, seed=seed))
    return dict(eps_seq=eps_seq, eps_levels=tuple(eps_levels), probs=tuple(probs), eps_min=eps_min, methods=methods,
                tuned=dict(cosu=cosu_tuning, cosu_min=cosu_tuning, dp=tuned_dp), K_factor=float(K_factor),
                g0_grid=g0_grid, R=len(stream), T=T, consts=dict(asdict(cs), kappa=cs.kappa))


# ---------------- E1: privacy-utility trade-off ----------------

@_timed
def exp_noise_references(data: Data, writers: List[np.ndarray], *, lambd_prime: float = 0.01,
                         T: Optional[int] = None, K_factors=(0.3, 1.0), R: int = 100,
                         eps: float = 1.0, seed: int = 0) -> Dict:
    """
    Propagated noise sqrt(W_r) required by the counterfactual reference (Theorem 1) and by the
    cumulated-deletion reference (all requests certified jointly, i.e. one block: the group to hide at
    round r is G_1 u ... u G_r), on the writer-level stream; theory only (no training).
    """
    cs, T, delta = setup_problem(data, lambd_prime, T=T)
    mu = get_mu(eps, delta)
    g = stream_sizes(make_user_stream(writers, R, seed=seed + 1))
    R = len(g)
    out = dict(T=T, kappa=cs.kappa, K_factors=tuple(K_factors), g=g, curves={}, eps=eps, lambd_prime=lambd_prime,
               g_max=int(stream_sizes(writers).max()))
    for f in K_factors:
        K = _K(f, cs)
        for ref, blocks in (("counterfactual", None), ("cumulated-deletion", ["all"] * R)):
            cal = OnDemandCalibrator(T=T, K=K, eta=cs.eta, M=cs.M, c=cs.c)
            s_ = np.array([cal.next(int(gi), mu, b) for gi, b in zip(g, blocks if blocks is not None else [None] * R)])
            out["curves"][(f, ref)] = dict(K=K, sigma=s_, W=np.array([l_["W"] for l_ in cal.log]))
    S2T = (1 - cs.c ** (2 * T)) / (1 - cs.c ** 2)
    out["W_dp"] = 2 * cs.eta * dp_train_sigma(out["g_max"], T=T, eta=cs.eta, c=cs.c, M=cs.M, mu=mu) ** 2 * S2T
    return out


@_timed
def exp_tradeoff_eps(data: Data, writers: List[np.ndarray], *, lambd_prime: float = 0.01,
                     T: Optional[int] = None, eps_list=(0.25, 0.5, 1.0, 2.0, 4.0),
                     K_factors=(0.3, 1.0), R: int = 100, n_repeats: int = 5, dp: bool = True,
                     g0_factors=DEFAULT_G0_FACTORS, dp_lambdas=DEFAULT_DP_LAMBDA_GRID, dp_seeds: int = 3,
                     seed: int = 0) -> Dict:
    """
    E1 -- accuracy averaged over the requests, as a function of the privacy level.
    CoSU: for each K, all the privacy levels and their n_repeats runs form one batch.
    dp=True: the two DP learners at every privacy level, with the protocol of X1 (own lambda', T and g0
    selected on validation writers for that level, then n_repeats runs on the test writers).
    """
    cs, T, delta = setup_problem(data, lambd_prime, T=T)
    stream = make_user_stream(writers, R, seed=seed + 1)
    rows = {}
    for f in K_factors:
        K = _K(f, cs)
        res = run_cosu_batch(data, cs, stream, K=K, T=T, delta=delta, variants=[dict(eps=e) for e in eps_list],
                             n_runs=n_repeats, seed=seed + 100 + K, label="E1 CoSU, all privacy levels")
        for e, cur in zip(eps_list, res):
            cur.update(K=K, K_factor=f, eps=e)
            rows[(f, e)] = cur
    out = dict(consts=dict(asdict(cs), kappa=cs.kappa), T=T, eps_list=list(eps_list), K_factors=list(K_factors),
               rows=rows, R=len(stream), n_runs=int(n_repeats))
    if dp:
        w_max = int(stream_sizes(writers).max())
        g0_grid = sorted({max(1, int(round(f * w_max))) for f in g0_factors})
        out.update(dp={}, dp_tuned={}, g0_grid=g0_grid, dp_lambdas=tuple(dp_lambdas))
        for e in eps_list:
            tuned = tune_dp(data, writers, lambdas=dp_lambdas, g0_grid=g0_grid, eps=e, n_seeds=dp_seeds, seed=seed)
            runs = _dp_runs(data, writers, stream, tuned, eps=e, n_repeats=n_repeats, seed=seed)
            out["dp_tuned"][e] = tuned
            for name, cur in runs.items():
                cur.update(eps=e)
                out["dp"][(name, e)] = cur
    return out


def plot_tradeoff(x1: Dict, e1: Dict, nref: Dict, out_dir: Optional[str] = None, fname: str = "femnist_tradeoff.pdf"):
    """Left: accuracy vs K (eps=1). Middle: accuracy vs eps. Right: noise, counterfactual vs cumulated-deletion."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axes[0]
    for mode, sty, lab in (("marginal", "o-", "CoSU"), ("local", "s--", "no reuse of past noise")):
        pts = sorted((v["K_factor"], v["acc_mean_runs"]) for v in x1["methods"].values()
                     if v.get("mode") == mode)
        if pts:
            f_ = np.array([p[0] for p in pts]); m_ = np.array([100 * p[1].mean() for p in pts])
            s_ = np.array([100 * p[1].std(ddof=1) if len(p[1]) > 1 else 0 for p in pts])
            ax.errorbar(f_, m_, yerr=s_, fmt=sty, ms=3, lw=1, capsize=2, label=lab)
    ax.axhline(100 * x1["nonprivate_acc"], color="k", lw=0.8, label="non-private")
    for name, ls_ in (("DP user-level", "--"), ("DP bounded", ":")):
        if name in x1["methods"]:
            ax.axhline(100 * x1["methods"][name]["acc_mean_runs"].mean(), color="0.4", ls=ls_, lw=0.9,
                       label=name.replace("DP bounded", "DP, bounded contributions").replace("DP user-level", "DP, largest user"))
    ax.set_xscale("log"); ax.set_xlabel("$K/\\kappa$"); ax.set_ylabel("mean test accuracy (%)")
    #ax.set_title("$\\varepsilon=1$", fontsize=8)
    ax.legend(fontsize=5.5)
    ax = axes[1]
    for i, f in enumerate(e1["K_factors"]):
        runs_ = [100 * np.asarray(e1["rows"][(f, e)]["acc_mean_runs"], float) for e in e1["eps_list"]]
        m_ = [r_.mean() for r_ in runs_]
        s_ = [r_.std(ddof=1) if len(r_) > 1 else 0.0 for r_ in runs_]
        ax.errorbar(e1["eps_list"], m_, yerr=s_, fmt="o-", ms=3, lw=1, capsize=2, color=f"C{i}",
                    label=f"CoSU, $K={f:g}\\kappa$".replace("$K=1\\kappa$", "$K=\\kappa$"))
    ax.axhline(100 * x1["nonprivate_acc"], color="k", lw=0.8, label="non-private")
    ax.set_xscale("log", base=2); ax.set_xlabel("$\\varepsilon$ per request"); ax.legend(fontsize=5.5)
    ax = axes[2]
    x = np.arange(1, len(nref["g"]) + 1)
    for i, f in enumerate(nref["K_factors"]):
        #for ref, sty in (("counterfactual", "-"), ("cumulated-deletion", "--")):
        for ref, sty in (("counterfactual", "-"),):
            ax.plot(x, np.sqrt(nref["curves"][(f, ref)]["W"]), sty, color=f"C{i}", lw=1,
                    #label=f"{ref}, $K={f:g}\\kappa$".replace("$K=1\\kappa$", "$K=\\kappa$"))
                    label=f"CoSU, $K={f:g}\\kappa$".replace("$K=1\\kappa$", "$K=\\kappa$"))
    ax.axhline(np.sqrt(nref["W_dp"]), color="k", ls=":", lw=0.9, label="DP ($g_{\\max}$)")
    ax.set_yscale("log"); ax.set_xlabel("request $r$"); ax.set_ylabel("propagated noise std")
    ax.legend(fontsize=5.5)
    fig.tight_layout()
    _save(fig, out_dir, fname)
    return fig


# ---------------- MIA: independent vs dependent requests ----------------

def _roc(s_in: np.ndarray, s_out: np.ndarray):
    thr = np.unique(np.concatenate([s_in, s_out]))[::-1]
    tpr = np.array([0.0] + [(s_in >= t).mean() for t in thr])
    fpr = np.array([0.0] + [(s_out >= t).mean() for t in thr])
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc


@_timed
def exp_mia(data: Data, writers: List[np.ndarray], *, n_writers: int = 200, lambd_prime: float = 0.01,
            K_factor: float = 0.1, eps: float = 1.0, parts=(1, 2, 4, 8), n_runs: int = 1024, batch: int = 64,
            n_before: int = 0, n_after: int = 0, kinds=("canary", "natural"), canary_size: int = 16,
            seed: int = 0, T: Optional[int] = None, K: Optional[int] = None, verbose: bool = True) -> Dict:
    """
    Membership inference at the user level (all the records of a target writer), on a sub-population of
    n_writers private writers. The target's records are deleted either as ONE request (independent
    requests: the counterfactual certificate applies to the user), or split into m > 1 requests issued
    consecutively and each certified as if it were independent (dependent requests treated separately).
    n_before other writers are deleted before the target (n_before = 0: the target is the first request;
    n_before > 0 audits a LATE request, whose calibration reuses the noise of the previous ones), n_after after.
    Worlds: IN (the target's records were in the training set and are deleted by the requests) and OUT
    (they never were; the requests are phantoms with the same public metadata). The adversary knows
    everything but the world: it observes the final release.
    Targets: a natural writer, and a crafted "canary" user (as in DP auditing) made of canary_size copies of
    one image with a wrong label, whose gradients stay large and aligned (near the worst case of the
    certificate).
    Attacks: (i) white-box likelihood-ratio direction (projection on the noiseless difference of the two
    worlds), (ii) black-box loss of the target's records. Empirical GDP parameter mu_hat = mean gap /
    pooled std of the white-box score, to be compared with the certified level mu_bar.
    K: number of corrective steps (default round(K_factor * kappa)); T: training length (default: public cap).
    """
    rng = np.random.default_rng(seed)
    dev, dt = data.Xtr.device, data.Xtr.dtype
    sub = rng.choice(len(writers), size=n_writers, replace=False)
    idx = np.concatenate([writers[i] for i in sub])
    pos, users = 0, []
    for i in sub:
        users.append(np.arange(pos, pos + len(writers[i]))); pos += len(writers[i])
    it = torch.as_tensor(idx, device=dev)
    Xs, ys = data.Xtr[it].clone(), data.ytr[it].clone()
    n_sub, C = int(Xs.shape[0]), data.num_classes
    lambd = lambd_prime * n_sub
    Lc = n_sub / 2.0 + lambd
    cs = Consts(L=Lc, eta=1.0 / Lc, m=lambd, c=1.0 - lambd / Lc, M=math.sqrt(2.0), lambd=lambd,
                p=data.p, n=n_sub)
    T = int(T) if T is not None else int(10 * cs.kappa) + 100
    delta = 1.0 / n_sub
    K = _K(K_factor, cs) if K is None else int(K)
    if K < 1:
        raise ValueError("K must be positive")
    parts = tuple(sorted({int(m) for m in parts}))
    if any(m < 1 for m in parts):
        raise ValueError("parts must contain positive split counts")
    mu_bar = get_mu(eps, delta)
    order = rng.permutation(n_writers)
    targets, others = order[:len(kinds)], order[len(kinds):]
    # crafted canary (DP auditing): copies of one image of the target writer with a wrong label; the
    # model, trained on the other records, predicts the true label with confidence, so the canary's
    # gradients stay close to the bound M = sqrt(2) and are aligned (near worst case for the certificate)
    for ti, kind in enumerate(kinds):
        if kind == "canary":
            users[targets[ti]] = users[targets[ti]][:canary_size]
            G_t = torch.as_tensor(users[targets[ti]], device=dev)
            Xs[G_t] = Xs[G_t[0]].clone()
            ys[G_t] = (ys[G_t[0]] + 1) % C
    Ys = _onehot(ys, C, dt)
    out = dict(consts=dict(asdict(cs), kappa=cs.kappa), lambd_prime=lambd_prime, T=T, K=K, eps=eps, delta=delta,
               mu_bar=mu_bar, n=n_sub, n_writers=n_writers, parts=list(parts), kinds=list(kinds), results={},
               K_over_kappa=K / cs.kappa, n_runs=int(n_runs), batch=int(batch), canary_size=int(canary_size),
               n_before=int(n_before), n_after=int(n_after))
    gen = torch.Generator(device=dev).manual_seed(seed + 123)
    nba = n_before + n_after
    for ti, t in enumerate(targets):
        G_t = users[t]
        Gt = torch.as_tensor(G_t, device=dev)
        before = [users[u] for u in others[ti * nba: ti * nba + n_before]]
        after = [users[u] for u in others[ti * nba + n_before: (ti + 1) * nba]]
        w0 = torch.ones(n_sub, 2)                                # column 0: world IN, column 1: world OUT
        w0[torch.as_tensor(np.asarray(G_t)), 1] = 0.0
        w0 = w0.to(device=dev, dtype=dt)
        W0 = steps_batch(torch.zeros(2, data.d, C, device=dev, dtype=dt), Xs, Ys, lambd=cs.lambd, eta=cs.eta,
                         K=T, w=w0)
        for m in parts:
            split = np.array_split(rng.permutation(G_t), m)
            stream = before + list(split) + after
            cal = OnDemandCalibrator(T=T, K=K, eta=cs.eta, M=cs.M, c=cs.c)
            sig = [cal.next(len(G), mu_bar) for G in stream]

            def run(world, B, noise=True):
                W = W0[world].unsqueeze(0).repeat(B, 1, 1)
                w = w0[:, world].clone()
                for G, s_ in zip(stream, sig):
                    w[torch.as_tensor(G, device=dev)] = 0.0
                    W = steps_batch(W, Xs, Ys, lambd=cs.lambd, eta=cs.eta, K=K, sigma=s_ if noise else None,
                                    w=w, gen=gen)
                return W
            direction = (run(0, 1, noise=False) - run(1, 1, noise=False))[0]
            scores = {}
            for world in (0, 1):
                wb, ls = [], []
                for b0 in range(0, n_runs, batch):
                    W = run(world, min(batch, n_runs - b0))
                    if _ENGINE["dry"]:
                        continue
                    B = W.shape[0]
                    wb.append((W * direction.unsqueeze(0)).sum((1, 2)).cpu().numpy())
                    Z = (Xs[Gt] @ W.permute(1, 0, 2).reshape(data.d, B * C)).view(len(G_t), B, C)
                    ll = (Z * Ys[Gt].unsqueeze(1)).sum(2) - torch.logsumexp(Z, dim=2)      # minus the loss
                    ls.append(ll.mean(0).cpu().numpy())
                if not _ENGINE["dry"]:
                    scores[world] = (np.concatenate(wb).astype(float), np.concatenate(ls).astype(float))
            if _ENGINE["dry"]:
                continue
            (wi, li), (wo, lo) = scores[0], scores[1]
            mu_hat = float((wi.mean() - wo.mean()) / math.sqrt(0.5 * (wi.var(ddof=1) + wo.var(ddof=1))))
            bs = []                                             # bootstrap interval for mu_hat
            for _ in range(500):
                a_, b_ = rng.choice(wi, len(wi)), rng.choice(wo, len(wo))
                bs.append((a_.mean() - b_.mean()) / math.sqrt(0.5 * (a_.var(ddof=1) + b_.var(ddof=1))))
            fpr_w, tpr_w, auc_w = _roc(wi, wo)
            fpr_l, tpr_l, auc_l = _roc(li, lo)
            out["results"][(ti, m)] = dict(
                g=len(G_t), kind=kinds[ti], mu_hat=mu_hat,
                mu_ci=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))), auc_wb=auc_w, auc_loss=auc_l,
                roc_wb=(fpr_w, tpr_w), roc_loss=(fpr_l, tpr_l), sigmas=np.array(sig),
                reuse=np.array([l_["x"] for l_ in cal.log]), rank=n_before + 1)
            if verbose:
                print(f"[MIA] target {ti} ({kinds[ti]}, g={len(G_t)}), request {n_before + 1}, m={m}: "
                      f"mu_hat={mu_hat:.3f} (mu_bar={mu_bar:.3f}), AUC wb={auc_w:.3f}, loss={auc_l:.3f}", flush=True)
    return out


def plot_mia(res: Dict, out_dir: Optional[str] = None, fname: str = "femnist_mia.pdf"):
    from scipy.stats import norm
    fig, axes = plt.subplots(1, 2, figsize=(5, 2.6))
    ax = axes[0]
    tids = sorted({k[0] for k in res["results"]})
    for ti in tids:
        target_parts = sorted(m for target_id, m in res["results"] if target_id == ti)
        mh = [res["results"][(ti, m)]["mu_hat"] for m in target_parts]
        lo = [res["results"][(ti, m)]["mu_ci"][0] for m in target_parts]
        hi = [res["results"][(ti, m)]["mu_ci"][1] for m in target_parts]
        g = res["results"][(ti, target_parts[0])]["g"]
        kind = res["results"][(ti, target_parts[0])]["kind"]
        ax.errorbar(target_parts, mh, yerr=[np.array(mh) - lo, np.array(hi) - mh], marker="o", ms=3, capsize=2,
                    lw=1, label=f"{kind} user ($g={g}$)")
    ax.axhline(res["mu_bar"], color="k", ls="--", lw=0.9, label=r"certified level $\bar\mu$")
    all_parts = sorted({m for _, m in res["results"]})
    ax.set_xscale("log", base=2); ax.set_xticks(all_parts, [str(m) for m in all_parts])
    ax.set_xlabel("number of requests the user is split into ($m$)")
    ax.set_ylabel(r"empirical GDP level $\hat\mu$ (white-box)")
    ax.legend(fontsize=8)
    ax = axes[1]
    a = np.linspace(1e-4, 1, 400)
    ax.plot(a, 1 - norm.cdf(norm.ppf(1 - a) - res["mu_bar"]), "k--", lw=0.9, label=r"certificate $\bar\mu$-GDP")
    ti = tids[0]
    target_parts = sorted(m for target_id, m in res["results"] if target_id == ti)
    #ax.set_title(f"{res['results'][(ti, parts[0])]['kind']} user, white-box attack", fontsize=7)
    for m, sty in ((target_parts[0], "-"), (target_parts[-1], "-")):
        fpr, tpr = res["results"][(ti, m)]["roc_wb"]
        lab = "one request (independent)" if m == 1 else f"{m} requests (dependent)"
        ax.plot(fpr, tpr, sty, lw=1.1, label=lab)
    ax.plot([0, 1], [0, 1], color="0.7", lw=0.6)
    ax.set_xscale("log"); ax.set_xlim(1e-2, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate"); ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    _save(fig, out_dir, fname)
    return fig


# ---------------- S0: training noise (hybrid DP + unlearning) ----------------

@_timed
def exp_training_noise(data: Data, writers: List[np.ndarray], *, lambd_prime: float = 0.01,
                       T: Optional[int] = None, sigma0_factors=(0.0, 0.5, 1.0),
                       K_factors=(1.0,), R: int = 100, eps: float = 1.0,
                       n_repeats: int = 5, seed: int = 0) -> Dict:
    """
    S0 -- effect of the training noise sigma0, which the calibration of Theorem 1 reuses. sigma0 is a
    fraction of the level that makes training DP for the largest writer (Proposition 4): factor 1 makes
    the first request free (Corollary 1(d)), at the price of a noisy model before any request.
    For each K, all the values of sigma0 and their runs form one batch (training included).
    """
    cs, T, delta = setup_problem(data, lambd_prime, T=T)
    stream = make_user_stream(writers, R, seed=seed + 1)
    g_max = int(stream_sizes(writers).max())
    s_dp = dp_train_sigma(g_max, T=T, eta=cs.eta, c=cs.c, M=cs.M, mu=get_mu(eps, delta))
    rows = {}
    for f in K_factors:
        K = _K(f, cs)
        res = run_cosu_batch(data, cs, stream, K=K, T=T, delta=delta,
                             variants=[dict(eps=eps, sigma0=s0 * s_dp) for s0 in sigma0_factors],
                             n_runs=n_repeats, seed=seed + 200 + K, label="S0 CoSU, training noise")
        for s0, cur in zip(sigma0_factors, res):
            cur.update(K=K, K_factor=f, sigma0_factor=s0, sigma0=s0 * s_dp, first_sigma=float(cur["sigma"][0]),
                       mean_sigma=float(cur["sigma"][1:].mean()) if len(cur["sigma"]) > 1 else float("nan"))
            rows[f"K={f:g}k, sigma0={s0:g} sDP"] = cur
    return dict(consts=dict(asdict(cs), kappa=cs.kappa), T=T, g_max=g_max, sigma_dp=s_dp, rows=rows, eps=eps,
                R=len(stream))


def latex_table_training_noise(res: Dict) -> str:
    out = ["\\begin{tabular}{lccccc}", "\\toprule",
           "$K$ & $\\sigma_0/\\sigma_{\\mathrm{DP}}$ & before & mean over requests & $\\sigma_1$ & mean $\\sigma_r$, $r\\ge2$ \\\\",
           "\\midrule"]
    for k, v in res["rows"].items():
        a = 100 * v["acc_mean_runs"]
        out.append(f"${v['K_factor']:g}\\kappa$ & {v['sigma0_factor']:g} & {100 * v['acc'][0]:.1f} & "
                   f"{a.mean():.1f} $\\pm$ {a.std(ddof=1) if len(a) > 1 else 0:.1f} & {v['first_sigma']:.3g} & {v['mean_sigma']:.3g} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out)


# ---------------- appendix experiments ----------------

@_timed
def exp_excess_bound(data: Data, writers: List[np.ndarray], *, lambd_prime: float = 0.01,
                     T: Optional[int] = None, a: float = 3.0, max_writers: int = 6,
                     K_factor: float = 1.0, R: int = 60, every: int = 5,
                     eps: float = 1.0, n_repeats: int = 5, seed: int = 0) -> Dict:
    """A2 -- excess risk f_r(theta_r) - f_r(theta_r^*) on a heterogeneous stream, vs the Theorem 2 bound."""
    cs, T, delta = setup_problem(data, lambd_prime, T=T)
    orgs = make_organizations(writers, a, max_writers=max_writers, seed=seed)
    stream = make_user_stream(orgs, R, seed=seed + 1)
    g = stream_sizes(stream)
    K = _K(K_factor, cs)
    cps = list(range(0, len(stream) + 1, every))
    ref = reference_minimizers(data, cs, stream, checkpoints=cps)
    fs = np.array([ref["fstar"][r] for r in cps])
    rr = run_cosu_batch(data, cs, stream, K=K, T=T, delta=delta, variants=[dict(eps=eps)], n_runs=n_repeats,
                        seed=seed + 300, track_objective=True, label="A2 CoSU, excess risk")[0]
    exc = np.maximum(rr["obj_runs"][:, cps] - fs[None, :], 1e-12)
    mu = get_mu(eps, delta)
    W0 = ref["Wstar"][0]
    bound = theory_excess_bound(g, g / mu, cs, K=K, T=T, sigma0=0.0, init_dist2=float((W0 * W0).sum()))
    return dict(consts=dict(asdict(cs), kappa=cs.kappa), T=T, K=K, g=g, checkpoints=np.array(cps),
                excess_cosu=exc.mean(0), excess_cosu_std=exc.std(0, ddof=1) if n_repeats > 1 else np.zeros(len(cps)),
                bound=bound, a=a, max_writers=int(max_writers), K_factor=K_factor, eps=eps, n_runs=int(n_repeats))


@_timed
def exp_group_deletion_baselines(data: Data, writers: List[np.ndarray], *, lambd_prime: float = 0.01,
                                 T: Optional[int] = None, R_records: int = BASELINE_RECORD_REQUESTS, R_groups: int = 12,
                                 K_records=(0.1, 0.3), K_groups=(0.1, 0.3, 1.0), eps: float = 1.0,
                                 budget_factor: float = 10.0, lu_sigma: float = 1.0, lu_lsi: str = "authors",
                                 lu_sigmas_cert=(1.0, 3.0, 10.0), d2d_I_base: int = 0,
                                 baseline_T: Optional[int] = None, n_repeats: int = 5, seed: int = 0) -> Dict:
    """
    A3 -- certified first-order baselines (Descent-to-Delete, Langevin Unlearning) against CoSU, on two streams:
      "records": at most 50 requests of one record each, the setting of both baselines;
      "groups":  R_groups writer-level requests.
    Both baselines are calibrated for the size g_r of each request (not for the largest one): Langevin Unlearning
    through its recursion, D2D through its publication noise (and log(g_{r-1}/g_r)/log(1/gamma) more steps when
    a request is smaller than the previous one).
    steps:   number of corrective steps required at each request of the stream (from the certificates only).
    methods: runs (n_repeats in one batch). A method stops before the first request that would bring its
             cumulative number of corrective steps above B = budget_factor * T.
    lu_cert: certificate of Langevin Unlearning for other training noises (no training), for the text.
    T is the public cap 10 kappa + 100 by default (the cost of a retraining, and the unit of the budget B),
    used as the common training length of every method in this comparison. The certificates of the baselines
    put conditions on their own training: D2D needs T >= T_min (Theorem 28 of Neel et al.), and Langevin
    Unlearning assumes a model trained to stationarity; T_min is reported, but does not change the common
    training length.
    """
    cs, T_selected, delta = setup_problem(data, lambd_prime, T=T)
    T_cap = int(10 * cs.kappa) + 100
    T = int(baseline_T) if baseline_T is not None else T_cap
    B = int(budget_factor * T)
    gamma = (cs.L - cs.m) / (cs.L + cs.m)
    I = max(d2d_I_base, _d2d_I_min(eps, delta, gamma, data.p))
    D0 = math.sqrt(2.0 * data.n * math.log(data.num_classes) / cs.lambd)      # ||theta*|| <= D0 (zero init)
    lu = dict(eta=cs.eta, m=cs.m, M=cs.M, eps=eps, delta=delta, lsi=lu_lsi)
    rng = np.random.default_rng(seed + 2)
    specs = {}
    if R_records:
        R_records_eff = min(int(R_records), BASELINE_RECORD_REQUESTS)
        specs["records"] = ([np.array([i]) for i in rng.choice(data.n, R_records_eff, replace=False)], K_records)
    if R_groups:
        specs["groups"] = (make_user_stream(writers, R_groups, seed=seed + 1), K_groups)
    streams = {}
    for key, (stream, K_factors) in specs.items():
        R, g = len(stream), stream_sizes(stream)
        steps, methods = {}, {}
        for K in sorted({_K(f, cs) for f in K_factors}):
            sub = stream[:min(R, B // K)]
            cur = run_cosu_batch(data, cs, sub, K=K, T=T, delta=delta, variants=[dict(eps=eps)],
                                 n_runs=n_repeats, seed=seed + 400 + K, label=f"A3 {key}, CoSU")[0]
            methods[f"CoSU K={K}"] = cur
            steps[f"CoSU K={K}"] = np.full(R, K)
        T_min = I + math.log(D0 * cs.m / (2 * g.min() * cs.M)) / math.log(1 / gamma)
        T_base = T
        steps["D2D"] = d2d_required_steps(g, I=I, delta=delta, gamma=gamma, d_param=data.p)
        methods["D2D"] = run_d2d_batch(data, cs.lambd, stream, T=T_base, eps=eps, delta=delta, I_base=I,
                                       n_runs=n_repeats, K_budget=B, seed=seed + 410)
        steps["Langevin Unlearning"] = lu_required_steps(g, sigma=lu_sigma, **lu)
        methods["Langevin Unlearning"] = run_lu_batch(data, cs, stream, T=T_base, eps=eps, delta=delta,
                                                      sigma=lu_sigma, lsi=lu_lsi, n_runs=n_repeats, K_budget=B,
                                                      K_max=B, seed=seed + 420)
        d2d = dict(sigma_pub=np.array([_d2d_sigma(eps, delta, gamma, I, gr * cs.M, cs.m) for gr in g]),
                   T_min=T_min)
        lu_cert = {float(sg): lu_required_steps(g, sigma=sg, **lu) for sg in lu_sigmas_cert}
        streams[key] = dict(R=R, g=g, steps=steps, methods=methods, d2d=d2d, lu_cert=lu_cert, T_base=T_base)
    return dict(consts=dict(asdict(cs), kappa=cs.kappa), T=T, T_selected=T_selected, T_cap=T_cap, B=B, budget_factor=budget_factor,
                eps=eps, delta=delta, lu_sigma=lu_sigma, lu_lsi=lu_lsi, lu_rate=_lu_rate(cs.eta, cs.m, lu_lsi),
                d2d_I=I, d2d_gamma=gamma, d2d_D0=D0, streams=streams)


def _steps_line(k: np.ndarray, T: int, B: int) -> str:
    over = next((i + 1 for i, v in enumerate(k) if v > T), None)
    return (f"steps at r=1: {k[0]}, r={len(k)}: {k[-1]} | mean {k.mean():.1f} | whole stream {k.sum()} steps = "
            f"{k.sum() / T:.1f} retrainings | growth per request (2nd half) "
            f"{np.diff(k)[len(k) // 2:].mean() if len(k) > 2 else 0:.1f} | first request above T: {over} | "
            f"requests within B: {int(np.sum(np.cumsum(k) <= B))}/{len(k)}")


def baselines_summary(res: Dict) -> str:
    """The numbers of A3 quoted in the text."""
    T, B = res["T"], res["B"]
    out = [f"T = {T}, kappa = {res['consts']['kappa']:.2f}, eps = {res['eps']:g}, budget B = {B} steps "
           f"({B / T:.0f} retrainings)",
           f"D2D: gamma = {res['d2d_gamma']:.4f}, horizon I = {res['d2d_I']}, D0 = {res['d2d_D0']:.2f}",
           f"Langevin Unlearning: sigma = {res['lu_sigma']:g}, LSI constant '{res['lu_lsi']}', "
           f"decay rate R = {res['lu_rate']:.4f} (eta m = {res['consts']['eta'] * res['consts']['m']:.4f})"]
    for key, s in res["streams"].items():
        out.append(f"--- {key}: {s['R']} requests, sizes {s['g'].min()} to {s['g'].max()} (mean {s['g'].mean():.1f})")
        out.append(f"requests smaller than the previous one: {int(np.sum(np.diff(s['g']) < 0))}, largest ratio "
                   f"g_(r-1)/g_r = {float(np.max(s['g'][:-1] / s['g'][1:])) if s['R'] > 1 else 1.0:.2f}")
        out.append(f"D2D publication noise (per request): {s['d2d']['sigma_pub'].min():.2e} to "
                   f"{s['d2d']['sigma_pub'].max():.2e}, training condition T >= {math.ceil(s['d2d']['T_min'])}")
        for name, k in s["steps"].items():
            cur = s["methods"][name]
            a = cur["acc_mean_runs"]
            out.append(f"{name:20s} {_steps_line(k, T, B)}")
            out.append(f"{'':20s} run: {len(cur['acc']) - 1}/{s['R']} requests, accuracy {100 * a.mean():.1f} +- "
                       f"{100 * (a.std(ddof=1) if len(a) > 1 else 0):.1f} % (before any request "
                       f"{100 * cur['acc'][0]:.1f} %)")
        for sg, k in s["lu_cert"].items():
            out.append(f"  LU certificate, sigma = {sg:g}: {_steps_line(k, T, B)}")
    return "\n".join(out)


@_timed
def exp_calibration_check(n_trials: int = 50, R: int = 15, T: int = 60, K: int = 3, c: float = 0.95,
                          eta: float = 0.1, M: float = 1.0, seed: int = 0) -> Dict:
    """
    A1 -- numerical check of Theorem 1 and Corollary 1. For random streams (independent requests, and
    dependent requests grouped in blocks, appendix extension), with and without training noise sigma0:
    admissibility of the shift allocation of the proof, GDP parameter equal to the target level,
    upper bound of Corollary 1(a); closed form of Corollary 1(c);
    Corollary 1(d): the first request is free iff sigma0 reaches the DP level of Proposition 6.
    """
    rng = np.random.default_rng(seed)
    res = []
    for trial in range(2 * n_trials):
        g = list(rng.choice([1, 1, 2, 5, 20, 100], size=R))
        mu = list(rng.choice([0.1, 0.3, 1.0, 2.0], size=R))
        blocks = None if trial < n_trials else list(rng.integers(0, 4, size=R))
        s0 = [0.0, 0.3, 3.0][trial % 3]
        v = verify_calibration(g, mu, T=T, K=K, eta=eta, M=M, c=c, blocks=blocks, sigma0=s0)
        ok_bounds = all(lg["Q"] <= lg["b"] ** 2 / lg["mu_eff"] ** 2 * (1 + 1e-9) for lg in v["log"])
        res.append(dict(ok=v["ok"], max_mu2_ratio=v["max_mu2_ratio"], bounds=ok_bounds))
    s_rec = cosu_sigmas([3] * 10, [0.5] * 10, T=T, K=K, eta=eta, M=M, c=c)
    s_cf = [3 * record_level_sigma_closed_form(r, T=T, K=K, eta=eta, M=M, c=c, mu=0.5) for r in range(1, 11)]
    sdp = dp_train_sigma(20, T=T, eta=eta, c=c, M=M, mu=0.5)
    first = [cosu_sigmas([20], [0.5], T=T, K=K, eta=eta, M=M, c=c, sigma0=f * sdp)[0] for f in (0.99, 1.0)]
    return dict(all_admissible=all(r["ok"] for r in res),
                all_within_upper_bound=all(r["bounds"] for r in res),
                max_mu2_ratio=max(r["max_mu2_ratio"] for r in res),
                constant_size_matches_closed_form=bool(np.allclose(s_rec, s_cf, rtol=1e-10)),
                first_request_free_at_dp_level=bool(first[0] > 0 and first[1] == 0.0),
                n_trials=2 * n_trials)


@_timed
def exp_sigma_profiles(data: Data, writers: List[np.ndarray], *, lambd_prime: float = 0.01,
                       T: Optional[int] = None, K_factors=(0.1, 1.0), R: int = 100,
                       eps: float = 1.0, a: float = 3.0, max_writers: int = 20, seed: int = 0) -> Dict:
    """
    A1 figure -- propagated noise (sqrt W_r) of CoSU, Theorem 1 vs no reuse of past noise, for several size profiles,
    and that of training-time DP provisioned for the largest user of the dataset.
    """
    cs, T, delta = setup_problem(data, lambd_prime, T=T)
    mu = get_mu(eps, delta)
    orgs = make_organizations(writers, a, max_writers, seed)
    w = stream_sizes(make_user_stream(writers, R, seed=seed + 1))
    o = stream_sizes(make_user_stream(orgs, R, seed=seed + 1))
    spike = np.full(R, int(np.median(w))); spike[R // 4] = 20 * int(np.median(w))
    profiles = {"writers": (w, int(stream_sizes(writers).max())),
                f"organizations, Zipf({a:g})": (o, int(stream_sizes(orgs).max())),
                "one large request": (spike, int(spike.max()))}
    S2T = (1 - cs.c ** (2 * T)) / (1 - cs.c ** 2)
    out = dict(T=T, kappa=cs.kappa, K_factors=K_factors, profiles={}, eps=eps, lambd_prime=lambd_prime,
               max_writers=int(max_writers))
    for name, (g, gmax) in profiles.items():
        d = dict(g=g, g_max=gmax)
        for f in K_factors:
            K = _K(f, cs)
            for mode in ("marginal", "local"):
                cal = OnDemandCalibrator(T=T, K=K, eta=cs.eta, M=cs.M, c=cs.c, mode=mode)
                sig = np.array([cal.next(int(gi), mu) for gi in g])
                d[(f, mode)] = dict(K=K, sigma=sig, W=np.array([l_["W"] for l_ in cal.log]))
        sdp = dp_train_sigma(gmax, T=T, eta=cs.eta, c=cs.c, M=cs.M, mu=mu)
        d["W_dp"] = 2 * cs.eta * sdp ** 2 * S2T
        out["profiles"][name] = d
    return out


# ============================================================
# 8. Plots and tables
# ============================================================

def _save(fig, out_dir, fname):
    if out_dir:
        ensure_dir(out_dir)
        fig.savefig(os.path.join(out_dir, fname), bbox_inches="tight")


def _band(ax, x, m, s, **kw):
    line, = ax.plot(x, m, **kw)
    if s is not None and np.any(np.asarray(s) > 0):
        ax.fill_between(x, m - s, m + s, color=line.get_color(), alpha=0.15, lw=0)
    return line


def plot_writers(res: Dict, out_dir: Optional[str] = None, fname: str = "femnist_writers.pdf"):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.35, 1]))
    kap, T = res["consts"]["kappa"], res["T"]
    ax = axes[0]
    marg = [(n_, c) for n_, c in res["methods"].items() if c.get("mode") == "marginal"]
    for n_, c in marg:
        _band(ax, np.arange(len(c["acc"])), 100 * c["acc"], 100 * c["acc_std"], lw=1.1,
              label=f"CoSU, $K={c['K']}$ ($K/\\kappa={c['K_factor']:g}$)")
    d, b = res["methods"]["DP user-level"], res["methods"]["DP bounded"]
    ax.axhline(100 * res["nonprivate_acc"], color="0.55", lw=0.8, label="non-private (no guarantee)")
    ax.axhline(100 * d["acc"][0], color="k", ls="--", lw=1, label=f"DP user-level ($g_{{\\max}}={d['g_max']}$)")
    ax.axhline(100 * b["acc"][0], color="k", ls=":", lw=1, label=f"DP bounded ($g_0={b['g0']}$)")
    lo = min([100 * d["acc"][0], 100 * b["acc"][0]] + [100 * np.min(c["acc"][1:]) for _, c in marg]) - 0.5
    ax.set_ylim(lo, 100 * res["nonprivate_acc"] + 0.6); ax.set_xlim(0, res["R"])
    ax.set_xlabel("request $r$ (one writer each)"); ax.set_ylabel("test accuracy (%)")
    fig.legend(*ax.get_legend_handles_labels(), fontsize=6.3, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.16))
    ax = axes[1]
    for mode, sty, lab in (("marginal", "o-", "CoSU, calibration of Thm. 1"), ("local", "s--", "CoSU, no reuse of past noise")):
        cc = sorted([c for c in res["methods"].values() if c.get("mode") == mode], key=lambda c: c["K_factor"])
        if cc:
            ax.errorbar([c["K_factor"] for c in cc], [100 * c["acc_mean_runs"].mean() for c in cc],
                        yerr=[100 * c["acc_mean_runs"].std(ddof=1) if c["n_runs"] > 1 else 0 for c in cc],
                        fmt=sty, ms=4, capsize=2, lw=1, label=lab)
    ax.axhline(100 * res["nonprivate_acc"], color="0.55", lw=0.8)
    ax.axhline(100 * d["acc"][0], color="k", ls="--", lw=1)
    ax.axhline(100 * b["acc"][0], color="k", ls=":", lw=1)
    ax.set_xscale("log"); ax.set_xlabel("$K/\\kappa$"); ax.set_ylabel("mean test accuracy (%)")
    ax.legend(fontsize=6.3, loc="lower right")
    top = ax.secondary_xaxis("top", functions=(lambda v: v * kap / T * 100, lambda v: v * T / kap / 100))
    top.set_xlabel("steps per request (% of $T$)", fontsize=7)
    fig.tight_layout()
    _save(fig, out_dir, fname)
    return fig


def plot_heterogeneity(res: Dict, out_dir: Optional[str] = None, fname: str = "femnist_heterogeneity.pdf",
                       writers_res: Optional[Dict] = None):
    """Trace stream. Left: request sizes and propagated noise; right: test accuracy along the same stream."""
    fig, axes = plt.subplots(1, 2, figsize=(5, 2.4))
    tr = res["trace"]; g = tr["g"]
    lab = lambda f: f"CoSU, $K={f:g}\\kappa$".replace("$K=1\\kappa$", "$K=\\kappa$")
    ax = axes[0]
    axg = ax.twinx()
    bars = axg.bar(np.arange(1, len(g) + 1), g, color="0.88", width=1.0, zorder=0); axg.set_yscale("log")
    axg.tick_params(axis="y", which="both", colors="0.45")
    for f in res["K_factors"]:
        c = tr["methods"][f"CoSU {f:g}k"]
        ax.plot(np.arange(1, len(c["W"]) + 1), np.sqrt(c["W"]), lw=1.1, label=lab(f))
    ax.axhline(np.sqrt(tr["methods"]["DP user-level"]["W_prop"]), color="k", ls="--", lw=0.9)
               #, label="DP, largest group")
    ax.set_yscale("log"); ax.set_zorder(axg.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_xlabel("request $r$"); ax.set_ylabel("propagated noise std")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + [bars], l + ["request size $g_r$"], fontsize=8, loc="upper center")
    ax = axes[1]
    for f in res["K_factors"]:
        c = tr["methods"][f"CoSU {f:g}k"]
        _band(ax, np.arange(len(c["acc"])), 100 * c["acc"], 100 * c["acc_std"], lw=1.1)
              #label=lab(f))
    ax.axhline(100 * tr["methods"]["DP user-level"]["acc"][0], color="k", ls="--", lw=0.9, label="DP, largest group")
    ax.axhline(100 * tr["methods"]["DP bounded"]["acc"][0], color="k", ls=":", lw=0.9, label="DP, bounded contributions")
    ax.axhline(100 * tr["nonprivate_acc"], color="0.7", lw=0.6, label="non-private")
    ax.set_xlabel("request $r$"); ax.set_ylabel("test accuracy (%)"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(w_pad=0.1)
    _save(fig, out_dir, fname)
    return fig



def plot_eps(res: Dict, out_dir: Optional[str] = None, fname: str = "femnist_eps_on_demand.pdf"):
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    names = list(res["methods"])
    m_ = [100 * res["methods"][n_]["acc_mean_runs"].mean() for n_ in names]
    s_ = [100 * res["methods"][n_]["acc_mean_runs"].std(ddof=1) if res["methods"][n_]["n_runs"] > 1 else 0 for n_ in names]
    ax.barh(np.arange(len(names)), m_, xerr=s_, color=["C0", "C1", "0.3", "0.6"][:len(names)], capsize=2)
    ax.set_yticks(np.arange(len(names)), [n_.replace("eps_min", "$\\varepsilon_{\\min}$").replace("eps_r", "$\\varepsilon_r$")
                                          for n_ in names], fontsize=7)
    ax.set_xlim(min(m_) - 3, max(m_) + 1); ax.set_xlabel("mean test accuracy (%)")
    ax.invert_yaxis()
    fig.tight_layout()
    _save(fig, out_dir, fname)
    return fig


def plot_excess_bound(res: Dict, out_dir: Optional[str] = None, fname: str = "femnist_excess_bound.pdf"):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    cp = res["checkpoints"]; k = cp >= 1
    axg = ax.twinx(); axg.bar(np.arange(1, len(res["g"]) + 1), res["g"], color="0.88", width=1.0)
    axg.set_yscale("log"); axg.set_ylabel("request size $g_r$", color="0.45")
    _band(ax, cp[k], res["excess_cosu"][k], res["excess_cosu_std"][k], marker=".", label=f"CoSU, $K={res['K']}$ (measured)")
    ax.plot(np.arange(1, len(res["bound"])), res["bound"][1:], color="C3", lw=1, label="Theorem 2 bound")
    ax.set_yscale("log"); ax.set_xlabel("request $r$"); ax.set_ylabel("excess empirical risk")
    ax.set_zorder(axg.get_zorder() + 1); ax.patch.set_visible(False); ax.legend(fontsize=6)
    fig.tight_layout()
    _save(fig, out_dir, fname)
    return fig


def plot_diag(res_w: Dict, out_dir: Optional[str] = None, fname: str = "femnist_writers_excess.pdf"):
    d = res_w["diag"]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    cp = d["checkpoints"]; k = cp >= 1
    for n_, v in d.items():
        if n_ in ("checkpoints", "lambd_prime"):
            continue
        lab = (n_.replace("CoSU K=", "CoSU, $K=") + "$") if n_.startswith("CoSU") else "user-level DP"
        ax.plot(cp[k], np.asarray(v)[k], "o-" if n_.startswith("CoSU") else "ks--", ms=3, lw=1, label=lab)
    ax.set_yscale("log"); ax.set_xlabel("request $r$"); ax.set_ylabel("excess empirical risk"); ax.legend(fontsize=6)
    fig.tight_layout()
    _save(fig, out_dir, fname)
    return fig


def plot_baselines(res: Dict, out_dir: Optional[str] = None, fname: str = "femnist_baselines.pdf"):
    """
    One row per stream. Left: cumulated number of corrective steps required up to request r (dotted: full
    retraining at every request). Right: test accuracy averaged over the
    requests processed within the budget, one bar per method (mean over the runs, error bar: std over the runs);
    a method that stops before the end of the stream is annotated with the number of requests it processed.
    """
    titles = {"records": "single-record requests", "groups": "writer-level requests"}
    keys = [k for k in ("records", "groups") if k in res["streams"]]
    T_full = int(res.get("T_cap", res["T"]))
    fig, axes = plt.subplots(len(keys), 2, figsize=(7.2, 2.3 * len(keys)), squeeze=False)
    Ks = sorted({int(n_.split("=")[1]) for s in res["streams"].values() for n_ in s["steps"] if n_.startswith("CoSU")})
    col = {f"CoSU K={K}": c for K, c in zip(Ks, ("C0", "C1", "C4", "C5", "C6", "C8"))}
    col.update({"D2D": "C2", "Langevin Unlearning": "C3"})
    lab = lambda n_: "Descent-to-Delete" if n_ == "D2D" else (n_.replace("CoSU K=", "CoSU, $K=") + "$"
                                                              if n_.startswith("CoSU") else n_)
    tick = lambda n_: ("Descent-to-\nDelete" if n_ == "D2D" else "Langevin\nUnlearning" if n_.startswith("Langevin")
                       else n_.replace("CoSU K=", "CoSU\n$K=") + "$")
    for row, key in enumerate(keys):
        s = _baseline_stream_view(res, key)
        x = np.arange(1, s["R"] + 1)
        mk = dict(marker=".", ms=3) if s["R"] <= 20 else {}
        ax = axes[row, 0]
        cum = {name: np.cumsum(np.asarray(k, float)) for name, k in s["steps"].items()}   # steps up to request r
        for name, k in cum.items():
            ax.plot(x, k, color=col[name], lw=1, label=lab(name), **mk)
        full = T_full * x
        ax.plot(x, full, color="k", ls=":", lw=0.9, label="full retraining")
        top = max(max(float(k[-1]) for k in cum.values()), float(full[-1]))
        ax.set_yscale("log"); ax.set_ylim(0.7, 1.2 * top); ax.set_xlim(1, s["R"])
        ax.set_xlabel("request $r$"); ax.set_ylabel("cumulated corrective steps")
        ax.set_title(f"{s['R']} {titles[key]}", fontsize=8)
        ax.legend(fontsize=6, ncol=2, loc="upper left", columnspacing=1.0, handlelength=1.6)
        ax = axes[row, 1]
        names = list(s["methods"])
        bars = {}
        for i, name in enumerate(names):
            cur = s["methods"][name]
            n_done = len(cur["acc"]) - 1
            if n_done >= 1:                                     # mean over the requests processed, per run
                a = 100 * np.asarray(cur["acc_mean_runs"], float)
                bars[i] = (float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0, n_done)
        lo = min((m_ - sd_ for m_, sd_, _ in bars.values()), default=0.0)
        hi = max((m_ + sd_ for m_, sd_, _ in bars.values()), default=100.0)
        span = max(hi - lo, 4.0)                                # at least 4 points: no zoom on the run-to-run noise
        y0, y1 = math.floor(lo - 0.5 * span), hi + 0.55 * span  # room above the bars for the labels
        for i, name in enumerate(names):
            if i in bars:
                m_, sd_, n_done = bars[i]
                ax.bar(i, m_ - y0, bottom=y0, width=0.55, color=col[name], yerr=sd_,
                       error_kw=dict(lw=0.8, capsize=2, capthick=0.8, ecolor="k"), zorder=2)
                txt = f"{m_:.1f}" + (f"\n{n_done} request{'s' if n_done > 1 else ''}\nwithin budget"
                                     if n_done < s["R"] else "")
                ax.text(i, m_ + sd_ + 0.03 * (y1 - y0), txt, ha="center", va="bottom", fontsize=6, color="0.15",
                        linespacing=1.1)
            else:
                ax.text(i, y0 + 0.5 * (y1 - y0), "no request\nwithin budget", ha="center", va="center", fontsize=6,
                        color="0.15", linespacing=1.1)
        ax.set_ylim(y0, y1); ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([tick(n_) for n_ in names], fontsize=6.5)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel("mean test accuracy (%)")
        ax.set_title(f"{s['R']} {titles[key]}", fontsize=8)
    fig.tight_layout()
    _save(fig, out_dir, fname)
    return fig


def plot_sigma_profiles(res: Dict, out_dir: Optional[str] = None, fname: str = "sigma_profiles_groups.pdf"):
    names = list(res["profiles"])
    fig, axes = plt.subplots(1, len(names), figsize=(7.2, 2.4))
    for ax, name in zip(axes, names):
        d = res["profiles"][name]; x = np.arange(1, len(d["g"]) + 1)
        axg = ax.twinx(); axg.bar(x, d["g"], color="0.88", width=1.0); axg.set_yscale("log")
        if ax is axes[-1]:
            axg.set_ylabel("$g_r$", color="0.45")
        for i, f in enumerate(res["K_factors"]):
            ax.plot(x, np.sqrt(d[(f, "marginal")]["W"]), color=f"C{i}", lw=1.1, label=f"Thm. 1, $K={f:g}\\kappa$")
            ax.plot(x, np.sqrt(d[(f, "local")]["W"]), color=f"C{i}", lw=0.9, ls="--", label=f"no reuse, $K={f:g}\\kappa$")
        ax.axhline(np.sqrt(d["W_dp"]), color="k", ls=":", lw=1, label="DP, largest group")
        ax.set_yscale("log"); ax.set_title(name, fontsize=8); ax.set_xlabel("request $r$")
        ax.set_zorder(axg.get_zorder() + 1); ax.patch.set_visible(False)
    axes[0].set_ylabel("propagated noise std"); axes[0].legend(fontsize=5.5)
    fig.tight_layout()
    _save(fig, out_dir, fname)
    return fig


def _pm(cur):
    a = 100 * cur["acc_mean_runs"]
    return f"{a.mean():.1f} $\\pm$ {a.std(ddof=1):.1f}" if len(a) > 1 else f"{a.mean():.1f}"


def latex_tables(res_w: Optional[Dict] = None, res_h: Optional[Dict] = None, res_e: Optional[Dict] = None) -> str:
    """LaTeX tables for the paper: accuracy in %, averaged over requests r >= 1, mean +- std over runs."""
    out = []
    if res_w is not None:
        T, n_ = res_w["T"], res_w["methods"]
        out.append("% --- Table: writer-level deletions ---")
        out.append("\\begin{tabular}{lcccr}\n\\toprule\nMethod & before & mean over requests & worst request & steps / request \\\\\n\\midrule")
        out.append(f"Non-private (no guarantee) & {100 * res_w['nonprivate_acc']:.1f} & -- & -- & -- \\\\")
        out.append(f"Exact retraining ($\\varepsilon=0$) & -- & {100 * res_w['retrain_acc']:.1f}$^\\dagger$ & -- & {T} ($100\\%$) \\\\")
        for name, c in n_.items():
            if not name.startswith("CoSU"):
                continue
            s = _summary(c)
            lab = f"CoSU, $K={c['K_factor']:g}\\kappa$" + {"local": " (no reuse)",
                                                            "joint": " (cumulated-deletion reference)"}.get(c["mode"], "")
            out.append(f"{lab} & {100 * s['before']:.1f} & {_pm(c)} & {100 * s['min']:.1f} & {c['K']} (${100 * c['K'] / T:.1f}\\%$) \\\\")
        d, b = n_["DP user-level"], n_["DP bounded"]
        out.append("\\midrule")
        out.append(f"DP user-level ($g_{{\\max}}={d['g_max']}$) & {100 * d['acc'][0]:.1f} & {_pm(d)} & {100 * d['acc'][0]:.1f} & 0 \\\\")
        out.append(f"DP bounded ($g_0={b['g0']}$, {100 * b['kept_fraction']:.0f}\\% kept) & {100 * b['acc'][0]:.1f} & {_pm(b)} & {100 * b['acc'][0]:.1f} & 0 \\\\")
        out.append("\\bottomrule\n\\end{tabular}")
    if res_h is not None:
        out.append("% --- Table: heterogeneous users ---")
        fs = res_h["K_factors"]
        out.append("\\begin{tabular}{lcc" + "c" * (len(fs) + 2) + "}\n\\toprule")
        out.append("Users & max/mean & $g_{\\max}$ & " + " & ".join(f"CoSU $K={f:g}\\kappa$" for f in fs)
                   + " & DP user-level & DP bounded \\\\\n\\midrule")
        for l in sorted(res_h["levels"], key=lambda l: l["stats"]["max_over_mean"]):
            vals = [_pm(l["methods"][f"CoSU {f:g}k"]) for f in fs] + [_pm(l["methods"]["DP user-level"]), _pm(l["methods"]["DP bounded"])]
            out.append(f"{l['label']} & {l['stats']['max_over_mean']:.1f} & {l['stats']['max']:,} & " + " & ".join(vals) + " \\\\")
        out.append("\\bottomrule\n\\end{tabular}")
    if res_e is not None:
        out.append("% --- Table: privacy levels chosen at deletion time ---")
        out.append("\\begin{tabular}{lc}\n\\toprule\nMethod & mean test accuracy \\\\\n\\midrule")
        for name, c in res_e["methods"].items():
            lab = name.replace("eps_min", "$\\varepsilon_{\\min}$").replace("eps_r", "$\\varepsilon_r$")
            out.append(f"{lab} & {_pm(c)} \\\\")
        out.append("\\bottomrule\n\\end{tabular}")
    return "\n".join(out)


def tuning_table(res_w=None, res_h=None, res_e=None) -> str:
    """Selected hyperparameters (validation users)."""
    rows = ["\\begin{tabular}{llcccc}\n\\toprule\nExperiment & Method & $\\lambda'$ & $K_{\\rm tune}$ & $T$ & $g_0$ \\\\\n\\midrule"]
    def add(exp, tc, td):
        kt = tc["best"].get("K", "--")
        rows.append(f"{exp} & CoSU & {tc['best']['lambd_prime']:g} & {kt} & {tc['best']['T']} & -- \\\\")
        rows.append(f"{exp} & DP user-level & {td['user']['lambd_prime']:g} & -- & {td['user']['T']} & -- \\\\")
        rows.append(f"{exp} & DP bounded & {td['bounded']['lambd_prime']:g} & -- & {td['bounded']['T']} & {td['bounded']['g0']} \\\\")
    if res_w is not None:
        add("Writers", res_w["tuned_cosu"], res_w["tuned_dp"])
    if res_h is not None:
        for l in res_h["levels"]:
            add(l["label"], l["tuned_cosu"], l["tuned_dp"])
    if res_e is not None:
        add("$\\varepsilon_r$ at deletion time", res_e["tuned"]["cosu"], res_e["tuned"]["dp"])
    rows.append("\\bottomrule\n\\end{tabular}")
    return "\n".join(rows)


def plot_lambda_selection(tc: Dict, out_dir: Optional[str] = None, fname: str = "femnist_lambda_selection.pdf"):
    """Selection of lambda': validation accuracy along training (left) and along the selection stream (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    rows = sorted(tc["rows"], key=lambda r: r["lambd_prime"])
    best = tc["best"]
    ax = axes[0]
    for i, r in enumerate(rows):
        ti = r.get("T_tuning") or {}
        cv = [q for q in ti.get("curve", []) if q["T"] >= 1]
        if not cv:
            continue
        ax.plot([q["T"] for q in cv], [100 * q["val_acc"] for q in cv], color=f"C{i}", lw=1.1 if r is not best else 1.8,
                label=f"$\\lambda'={r['lambd_prime']:g}$, $T={r['T']}$")
        ax.plot([r["T"]], [100 * ti["selected_val_acc"]], "o", color=f"C{i}", ms=4)
    ax.set_xscale("log"); ax.set_xlabel("training steps"); ax.set_ylabel("validation accuracy (%), no noise")
    ax.legend(fontsize=6)
    ax = axes[1]
    for i, r in enumerate(rows):
        ax.plot(np.arange(len(r["acc_curve"])), 100 * np.asarray(r["acc_curve"]), color=f"C{i}",
                lw=1.1 if r is not best else 1.8)
    ax.set_xlabel(f"request of the selection stream ($K={tc.get('K_fixed', '?')}$ steps each)")
    ax.set_ylabel("validation accuracy (%)")
    fig.tight_layout()
    _save(fig, out_dir, fname)
    return fig


def plot_sensitivity(sens: Dict, out_dir: Optional[str] = None, fname: str = "femnist_noise_sensitivity.pdf",
                     marks: Optional[Dict[str, float]] = None):
    """Accuracy of the trained model as a function of the noise added to every coordinate. marks: label -> noise."""
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    lv, acc, sd = np.asarray(sens["levels"])[1:], 100 * np.asarray(sens["acc"])[1:], 100 * np.asarray(sens["acc_std"])[1:]
    _band(ax, lv, acc, sd, lw=1.2)
    ax.axhline(100 * sens["acc"][0], color="0.6", lw=0.7)
    for i, (lab, s) in enumerate((marks or {}).items()):
        ax.axvline(s, color=f"C{i + 1}", ls=":", lw=0.9, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("noise std added to every coordinate"); ax.set_ylabel("accuracy (%)")
    if marks:
        ax.legend(fontsize=6)
    fig.tight_layout()
    _save(fig, out_dir, fname)
    return fig


# ============================================================
# 9. Paper report: every number, table and hyperparameter quoted in the paper
# ============================================================
#
#   report_setting        Sec. 6.1, App. J (data, feature map, constants, privacy parameters)
#   report_tuning         App. J (grids, validation accuracy of every configuration, selected lambda', T, g_0;
#                         tab:tuning and a table of the lambda' selection) = report_lambda_tuning + report_dp_tuning
#   hyperparameter_rows, validation_rows: the same information as rows, for pd.DataFrame(...)
#   report_writers        Sec. 6.2 and 6.4 "Natural users" (tab:femnist-writers, numbers of the text)
#   report_mia            Sec. 6.3 and App. J (tab:mia, numbers of the text; the same for a late request)
#   report_sensitivity    accuracy as a function of the noise added to the model; predictions vs runs
#   report_heterogeneity  Sec. 6.4 "Groups of coordinated users" (tab:femnist-heterogeneity)
#   report_eps            Sec. 6.4 "Privacy levels chosen at deletion time" (tab:femnist-eps)
#   report_baselines      Sec. 6.2 (last sentences), App. H and App. I (Descent-to-Delete, Langevin Unlearning)
#   report_appendix       App. I (calibration check, noise profiles, excess risk, tab:sigma0)
#   paper_report          everything it is given, printed and saved; paper_report_from_results: from all_results.pt
#
# Every argument is optional: a missing experiment only skips the parts that need it, and a block that fails
# (results computed with an older version of the code) is skipped without stopping the report. Values are
# rounded once, from the full-precision results.

_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
          10: "ten"}


# ---------------- formatting helpers ----------------

def _acc_runs(c) -> np.ndarray:
    """Accuracy (%) averaged over the requests, one value per run."""
    return 100 * np.asarray(c["acc_mean_runs"], float)


def _acc_mean(c) -> float:
    return float(_acc_runs(c).mean())


def _acc_std(c) -> Optional[float]:
    a = _acc_runs(c)
    return float(a.std(ddof=1)) if len(a) > 1 else None


def _acc_before(c) -> float:
    return 100 * float(c["acc"][0])


def _acc_worst(c) -> float:
    a = np.asarray(c["acc"], float)
    return 100 * float(a[1:].min() if len(a) > 1 else a[0])


def _pm_tex(c, bold: bool = False) -> str:
    m = f"{_acc_mean(c):.1f}"
    if bold:
        m = "\\textbf{" + m + "}"
    s = _acc_std(c)
    if s is None:
        return m
    t = f"{s:.1f}"
    return m + " $\\pm$ " + ("$<$0.1" if t == "0.0" else t)


def _pm_txt(c) -> str:
    s = _acc_std(c)
    return f"{_acc_mean(c):.1f} %" + ("" if s is None else f" +- {s:.2f}")


def _klab(f) -> str:
    return "$K=\\kappa$" if np.isclose(f, 1.0) else f"$K={f:g}\\kappa$"


def _kname(f) -> str:
    return "K=kappa" if np.isclose(f, 1.0) else f"K={f:g}kappa"


def _int_tex(n) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def _sci(v: float, tex: bool = True) -> str:
    """4.4e4 as '4.4\\times10^{4}' (tex) or '4.4e4'."""
    v = float(v)
    if v == 0 or not math.isfinite(v):
        return f"{v:g}"
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10 ** e
    if f"{abs(m):.1f}" == "10.0":
        m, e = m / 10, e + 1
    return f"{m:.1f}\\times10^{{{e}}}" if tex else f"{m:.1f}e{e}"


def _nruns_words(cs) -> str:
    ns = sorted({int(c["n_runs"]) for c in cs})
    return " / ".join(_WORDS.get(n, str(n)) for n in ns)


def _diff_pts(a: float, b: float) -> str:
    """a - b in points, as a reader computes it from the rounded table values (exact value if it differs)."""
    d_tab, d = round(a, 1) - round(b, 1), a - b
    s = f"{d_tab:+.1f}"
    return s if f"{d:+.1f}" == s else f"{s} (unrounded: {d:+.2f})"


def _cosu_curves(x1: Dict, mode: str = "marginal") -> List[Dict]:
    cs = [c for c in x1["methods"].values() if c.get("mode") == mode]
    return sorted(cs, key=lambda c: c["K_factor"])


def _cosu_at(x1: Dict, f: float, mode: str = "marginal") -> Optional[Dict]:
    for c in _cosu_curves(x1, mode):
        if np.isclose(c["K_factor"], f):
            return c
    return None


def _kv(label, value) -> None:
    print(f"  {label:<54} {value}")


def _head(title: str) -> None:
    print("\n" + "=" * 112 + f"\n{title}\n" + "=" * 112)


def _block(title: str, fn, *args, **kwargs) -> None:
    """One block of the report; a failure skips only this block."""
    _head(title)
    try:
        out = fn(*args, **kwargs)
        if out is not None:
            print(out)
    except Exception as e:                                    # pragma: no cover
        print(f"  [skipped: {type(e).__name__}: {e}]")


def _lp(consts: Dict) -> float:
    return float(consts["lambd"]) / float(consts["n"])


def _T_cap(lambd_prime: float) -> int:
    return int(10 * (1.0 / (2.0 * lambd_prime) + 1.0)) + 100


def _T_text(row: Dict, T=None) -> str:
    """Training length of a tuning row, with the way it was obtained."""
    T = row.get("T", T)
    ti = row.get("T_tuning")
    if not ti:
        return f"{T} (given, not measured)"
    s = (f"{T}   = smallest number of steps within {100 * ti['plateau_tol']:g} point of the best validation "
         f"accuracy reached below the public cap T_max = {ti['T_max']}")
    if ti.get("curve"):
        s += (f"; validation accuracy {100 * ti['selected_val_acc']:.2f} % at T, best "
              f"{100 * ti['best_val_acc']:.2f} % at T = {ti['best_T']}")
    return s


def _acc_T1(ti: Optional[Dict]) -> Optional[float]:
    """Validation accuracy after ONE gradient step, from the curve measured for T."""
    if not ti:
        return None
    if ti.get("acc_T1") is not None and np.isfinite(ti["acc_T1"]):
        return float(ti["acc_T1"])
    return next((float(r["val_acc"]) for r in ti.get("curve", []) if r["T"] == 1), None)


def _acc_Tmax(ti: Optional[Dict]) -> Optional[float]:
    """Validation accuracy after T_max gradient steps, from the curve measured for T."""
    if not ti:
        return None
    T_max = ti.get("T_max")
    curve = ti.get("curve", [])
    if T_max is not None:
        acc = next((float(r["val_acc"]) for r in curve if int(r["T"]) == int(T_max)), None)
        if acc is not None:
            return acc
    if curve:
        return float(curve[-1]["val_acc"])
    return None


# ---------------- setting (Sec. 6.1, App. J) ----------------

def _rep_data(data, writers, info) -> None:
    info = info or {}
    if data is not None:
        _kv("dataset", data.name)
        _kv("n (private training records)", f"{data.n:,}")
        _kv("features d / classes / parameters p = d x classes", f"{data.d} / {data.num_classes} / {data.p}")
        _kv("test records / validation records",
            f"{len(data.yte):,} / " + (f"{len(data.yva):,}" if data.yva is not None else "none"))
    for key, lab in (("dataset", "source"), ("feature_mode", "feature map (feature_mode)"), ("split_seed", "split seed")):
        if info.get(key) is not None:
            _kv(lab, info[key])
    for key, lab in (("public", "public writers / images (feature statistics only)"),
                     ("test", "test writers / images"), ("val", "validation writers / images"),
                     ("private", "private writers / images")):
        nw, ni = info.get(f"n_{key}_writers"), info.get(f"n_{key}_images")
        if nw is not None or ni is not None:
            _kv(lab, f"{nw if nw is None else format(nw, ',')} / {ni if ni is None else format(ni, ',')}")
    if info.get("n_writers") is not None:
        _kv("all writers / images", f"{info['n_writers']:,} / {info['n_images']:,}")
    if writers is not None:
        s = stream_sizes(writers)
        _kv("users (one per private writer)", f"{len(s):,}")
        _kv("records per writer: mean / median / min / max", f"{s.mean():.1f} / {np.median(s):g} / {s.min()} / {s.max()}")
        _kv("largest writer / mean writer", f"{s.max() / s.mean():.2f}")
    if info.get("feature_seconds"):
        _kv("feature extraction (compute paragraph)", f"{info['feature_seconds'] / 60:.0f} min")


def _rep_constants(cs: Dict, T: int, eps: float, delta: float, best: Optional[Dict] = None, x1=None) -> None:
    n, kap, c, lp = int(cs["n"]), float(cs["kappa"]), float(cs["c"]), _lp(cs)
    best = best or {}
    _kv("lambda' (selected on the validation writers)", f"{lp:g}")
    _kv("lambda = lambda' n = m", f"{cs['lambd']:,.2f}   (n = {n:,})")
    _kv("L = n/2 + lambda   /   eta = 1/L", f"{cs['L']:,.2f}   /   {cs['eta']:.3e}")
    _kv("M", f"{cs['M']:.4f}  (sqrt 2)")
    _kv("kappa = L/m = 1/(2 lambda') + 1", f"{kap:.2f}")
    _kv("c = 1 - 1/kappa", f"{c:.4f}")
    _kv("p", cs["p"])
    _kv("public cap T_max = 10 kappa + 100", _T_cap(lp))
    _kv("T = training steps = cost of a retraining", _T_text(best, T))
    _kv("T / kappa   and   c^T", f"{T / kap:.1f}   and   {c ** T:.1e}")
    ti = best.get("T_tuning")
    a1 = _acc_T1(ti)
    if ti and a1 is not None:
        gain = 100 * (ti["selected_val_acc"] - a1)
        _kv("validation accuracy after ONE step / after T steps", f"{100 * a1:.1f} % / {100 * ti['selected_val_acc']:.1f} %"
                                                                  f"   (training brings {gain:+.1f} points)")
        if gain < 1.0:
            _kv("WARNING", "one gradient step already gives the accuracy of T steps: T is not a meaningful cost of "
                           "retraining with these features")
    if ti and ti.get("curve"):
        _kv("validation accuracy (%) along training, T: acc",
            "  ".join(f"{r['T']}: {100 * r['val_acc']:.2f}" for r in ti["curve"]))
    _kv("delta = 1/n", f"{delta:.3e}")
    _kv(f"mu_bar for eps = {eps:g} (exact conversion, used)", f"{get_mu(eps, delta):.4f}")
    _kv(f"mu_bar for eps = {eps:g} (Lemma 1, sufficient, not used)", f"{mu_bar_paper(eps, delta):.4f}")
    fs = list(x1["K_factors"]) if x1 is not None else [0.1, 0.3, 1.0]
    Ks = [max(1, int(round(f * kap))) for f in fs]
    for f, K in zip(fs, Ks):
        _kv(f"K for {_kname(f)}", f"{K} steps = {100 * K / T:.1f}% of T (T/K = {T / K:.1f}), c^K = {c ** K:.3f}")
    if len(set(Ks)) < len(Ks):
        _kv("WARNING", "several K factors give the same number of steps: their rows are merged in the results")
    if x1 is not None:
        _kv("non-private test accuracy (T steps, no noise)", f"{100 * x1['nonprivate_acc']:.1f} %")
        if x1.get("retrain_acc") is not None:
            _kv("exact retraining after the last request", f"{100 * x1['retrain_acc']:.1f} %")
        _kv("requests / runs", f"{x1['R']} / {_nruns_words(x1['methods'].values())}")


def report_setting(data: Optional[Data] = None, writers=None, x1: Optional[Dict] = None,
                   cosu_tuning: Optional[Dict] = None, eps: float = 1.0) -> None:
    """
    Sec. 6.1 and App. J: data, feature map, constants. Works from the data (and the selection of lambda')
    before any experiment, or from the saved results alone (x1).
    """
    info = getattr(data, "info", None) or (x1 or {}).get("data_info")
    if data is not None or info:
        _block("SETTING  data and feature map  (Sec. 6.1; App. J 'Data', 'Feature map')", _rep_data, data, writers, info)
    tc = cosu_tuning if cosu_tuning is not None else (x1 or {}).get("tuned_cosu")
    title = ("SETTING  model, constants and privacy parameters  "
             "(Sec. 6.2; App. J 'Model and constants', 'Privacy parameters')")
    if x1 is not None:
        _block(title, _rep_constants, x1["consts"], int(x1["T"]), float(x1["eps"]), float(x1["delta"]),
               tc["best"] if tc else None, x1)
    elif tc is not None and data is not None:
        b = tc["best"]
        cs = problem_constants(data, b["lambd_prime"] * data.n, L_mode="public")
        _block(title, _rep_constants, dict(asdict(cs), kappa=cs.kappa), int(b["T"]), eps, 1.0 / data.n, b, None)


# ---------------- hyperparameters (App. J, tab:tuning) ----------------

_LAM = "lambda'"


def _tc_sig(tc: Dict) -> Tuple:
    return tuple((r["lambd_prime"], r.get("K"), r.get("T"), round(float(r["val_acc"]), 12)) for r in tc["rows"])


def _cosu_tunings(cosu_tuning=None, x1=None, x2=None, x3=None, mia=None) -> List[List]:
    """Distinct selections of the lambda' of CoSU, each with the list of the experiments that use it."""
    cands = []
    if cosu_tuning is not None:
        cands.append(("all experiments", cosu_tuning))
    if mia is not None and (mia.get("cosu_tuning") or mia.get("lambda_tuning")) is not None:
        cands.append(("MIA", mia.get("cosu_tuning") or mia.get("lambda_tuning")))
    if x1 is not None:
        cands.append(("X1 writers", x1["tuned_cosu"]))
    if x2 is not None:
        cands += [(f"X2 {l['label']}", l["tuned_cosu"]) for l in x2["levels"]]
    if x3 is not None:
        cands += [("X3 eps_r on demand", x3["tuned"]["cosu"]), ("X3 all at eps_min", x3["tuned"]["cosu_min"])]
    out: List[List] = []
    for lab, tc in cands:
        for item in out:
            if item[0] is tc or _tc_sig(item[0]) == _tc_sig(tc):
                item[1].append(lab)
                break
        else:
            out.append([tc, [lab]])
    return out


def _dp_tunings(x1=None, x2=None, x3=None) -> List[Tuple]:
    """(label, LaTeX label, tuned CoSU, tuned DP, eps of the DP learners, largest user) for every experiment / level."""
    out = []
    if x1 is not None:
        out.append(("Writers (X1)", "Writers", x1["tuned_cosu"], x1["tuned_dp"], x1.get("eps")))
    if x2 is not None:
        for l in x2["levels"]:
            w = l["a"] is None
            out.append((("Writers" if w else f"Zipf({l['a']:g})") + " (X2)", "Writers" if w else f"Zipf$({l['a']:g})$",
                        l["tuned_cosu"], l["tuned_dp"], x2.get("eps")))
    if x3 is not None:
        out.append(("Writers, eps_r at deletion time (X3)", "Writers, $\\varepsilon_r$ at deletion time",
                    x3["tuned"]["cosu"], x3["tuned"]["dp"], x3.get("eps_min")))
    return out


def _tuning_desc(tc: Dict) -> str:
    """How the lambda' of CoSU was selected."""
    R = tc.get("R", tc.get("R_tune", "?"))
    if tc.get("K_fixed") is not None:
        k = f"fixed budget of K = {tc['K_fixed']} steps per request for every lambda'"
    else:
        kf, cap = tc.get("K_factor", tc["best"].get("K_factor")), tc.get("K_cap")
        k = (f"K = {kf:g} kappa" if kf is not None else "K = ?") + (f", capped at {cap} steps" if cap is not None else "")
    ns = tc.get("n_seeds", 1)
    s = (f"CoSU on a separate stream of {R} requests, {k}, {ns} noise draw{'s' if ns > 1 else ''} in one batch; "
         "criterion: validation accuracy averaged over the requests" + (" and the draws" if ns > 1 else ""))
    if tc.get("tie_tol"):
        s += f"; among the values within {100 * tc['tie_tol']:g} point of the best, the largest lambda' is selected"
    return s


def validation_rows(tuned_cosu: Optional[Dict] = None, tuned_dp: Optional[Dict] = None) -> List[Dict]:
    """Validation accuracy (%) of every configuration tried, one row per lambda'; pd.DataFrame(validation_rows(...))."""
    rc_all = tuned_cosu["rows"] if tuned_cosu else []
    rd_all = tuned_dp["rows"] if tuned_dp else []
    out = []
    for lp in sorted({r["lambd_prime"] for r in rc_all} | {r["lambd_prime"] for r in rd_all}):
        rc = next((r for r in rc_all if r["lambd_prime"] == lp), None)
        rd = [r for r in rd_all if r["lambd_prime"] == lp]
        any_ = rc or rd[0]
        ti = any_.get("T_tuning") or {}
        row = {_LAM: lp, "kappa": round(1 / (2 * lp) + 1, 2), "T_max": _T_cap(lp), "T": any_.get("T")}
        if rc is not None:
            a1 = _acc_T1(ti)
            if a1 is not None:
                row["after 1 step"] = 100 * a1
            if rc.get("acc_after_T") is not None:
                row["after T steps"] = 100 * rc["acc_after_T"]
            amax = _acc_Tmax(ti)
            if amax is not None:
                row["after T_max steps"] = 100 * amax
            row["K_tune"] = rc.get("K")
            row["CoSU mean over requests"] = 100 * rc["val_acc"]
            if rc.get("val_std") is not None:
                row["std over draws"] = 100 * rc["val_std"]
            if rc.get("acc_final_after_deletions") is not None:
                row["CoSU last request"] = 100 * rc["acc_final_after_deletions"]
        for r in rd:
            row["DP largest" if r["method"] == "DP user-level" else f"DP g0={r['g0']}"] = 100 * r["val_acc"]
        out.append(row)
    return out


def _print_rows(rows: List[Dict], sel: Dict) -> None:
    """Prints validation_rows as a text table; sel maps a column to the lambda' whose cell is starred."""
    cols: List[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    width = {c: max(len(c) + 2, 9) for c in cols}
    print("    " + "".join(f"{c:>{width[c]}}" for c in cols))
    for r in rows:
        line = ""
        for c in cols:
            v = r.get(c)
            if v is None:
                txt = "--"
            elif c in (_LAM, "kappa"):
                txt = f"{v:g}"
            elif isinstance(v, (int, np.integer)):
                txt = str(int(v))
            else:
                txt = f"{v:.2f}" + ("*" if sel.get(c) == r[_LAM] else "")
            line += f"{txt:>{width[c]}}"
        print("    " + line)


def _rep_cosu_tuning(tc: Dict, labels: List[str]) -> None:
    b = tc["best"]
    grid = sorted({r["lambd_prime"] for r in tc["rows"]})
    top = tc.get("argmax") or max(tc["rows"], key=lambda r: r["val_acc"])
    _kv("used by", ", ".join(labels))
    _kv("lambda' grid", "{" + ", ".join(f"{v:g}" for v in grid) + "}")
    _kv("protocol", _tuning_desc(tc))
    _kv("training length", "T(lambda') is measured: smallest number of steps within 0.1 point of the best validation "
                           "accuracy of training without noise, below T_max = 10 kappa + 100")
    print("\n  validation accuracy (%), one line per lambda'; * = selected (criterion: CoSU mean over requests)")
    _print_rows(validation_rows(tc, None), {"CoSU mean over requests": b["lambd_prime"]})
    print()
    kap = 1 / (2 * b["lambd_prime"]) + 1
    _kv("selected lambda' / kappa", f"{b['lambd_prime']:g} / {kap:.2f}")
    if top["lambd_prime"] != b["lambd_prime"]:
        _kv("best value of the criterion", f"lambda' = {top['lambd_prime']:g} ({100 * top['val_acc']:.2f} %); the selected "
                                           f"value is {100 * (top['val_acc'] - b['val_acc']):.2f} point below and has a "
                                           f"kappa {(1 / (2 * top['lambd_prime']) + 1) / kap:.1f} times smaller")
    _kv("selected T", _T_text(b))
    _kv("K of the selection stream", f"{b.get('K')} steps = {b.get('K') / kap:.2f} kappa = "
                                     f"{100 * b.get('K') / b['T']:.1f}% of T")
    _kv("validation accuracy, mean over the requests", f"{100 * b['val_acc']:.2f} %"
        + (f" +- {100 * b['val_std']:.2f} over {b.get('n_seeds', '?')} draws" if b.get("val_std") is not None else ""))
    if b.get("acc_after_T") is not None:
        _kv("validation accuracy after training / last request", f"{100 * b['acc_after_T']:.2f} % / "
                                                                 f"{100 * b['acc_final_after_deletions']:.2f} %")
    others = sorted((r for r in tc["rows"] if r is not b), key=lambda r: -r["val_acc"])
    if others:
        _kv("other values, by decreasing accuracy", ", ".join(f"{r['lambd_prime']:g}: {100 * r['val_acc']:.2f} %" for r in others))
    if len(grid) > 1 and b["lambd_prime"] in (grid[0], grid[-1]):
        _kv("WARNING", f"the selected lambda' = {b['lambd_prime']:g} is at the edge of the grid")
    if any((r.get("T_tuning") or {}).get("curve") for r in tc["rows"]):
        print("\n  validation accuracy (%) of training without noise along T, for every lambda' (T: acc; > = selected T)")
        for r in sorted(tc["rows"], key=lambda r: r["lambd_prime"]):
            ti = r.get("T_tuning")
            if ti and ti.get("curve"):
                print(f"    lambda' = {r['lambd_prime']:<6g} " + "  ".join(
                    (">" if q["T"] == ti["T"] else "") + f"{q['T']}: {100 * q['val_acc']:.2f}" for q in ti["curve"]))


def _rep_dp_tuning(label: str, tc: Dict, td: Dict, eps) -> None:
    u, b = td["user"], td["bounded"]
    grid = sorted({r["lambd_prime"] for r in td["rows"]})
    g0s = sorted({r["g0"] for r in td["rows"] if r["method"] == "DP bounded"})
    sel = {"DP largest": u["lambd_prime"]}
    if b["g0"] < td["g_max"]:
        sel[f"DP g0={b['g0']}"] = b["lambd_prime"]
    print(f"\n  [{label}]  DP learners, validation accuracy (%), mean over {td.get('n_seeds', 1)} draw(s); "
          f"eps = {eps}; largest user g_max = {td['g_max']:,}; "
          f"lambda' grid {{{', '.join(format(v, 'g') for v in grid)}}}"
          + ("  (lambda' and T shared with CoSU)" if len(grid) == 1 and grid[0] == tc["best"]["lambd_prime"] else "")
          + f"; g_0 grid {{{', '.join(str(v) for v in g0s)}}}; * = selected")
    _print_rows(validation_rows(None, td), sel)
    print(f"    selected  DP largest group  lambda' = {u['lambd_prime']:g}, T = {u.get('T')}, validation {100 * u['val_acc']:.2f} %")
    print(f"    selected  DP bounded        lambda' = {b['lambd_prime']:g}, T = {b.get('T')}, g_0 = {b['g0']}, validation "
          f"{100 * b['val_acc']:.2f} %" + ("   (no bound g_0 < g_max helps: same as DP largest group)"
                                          if b["g0"] >= td["g_max"] else ""))
    if len(grid) > 1:
        for meth, r in (("DP largest group", u), ("DP bounded", b)):
            if r["lambd_prime"] in (grid[0], grid[-1]):
                print(f"    WARNING  {meth}: the selected lambda' = {r['lambd_prime']:g} is at the edge of the grid")
    if len(g0s) > 1 and b["g0"] == g0s[0]:
        print(f"    WARNING  DP bounded: the selected g_0 = {g0s[0]} is the smallest of the grid")


def _rep_dp_tunings(x1, x2, x3) -> None:
    for lab, _, tc, td, eps in _dp_tunings(x1, x2, x3):
        _rep_dp_tuning(lab, tc, td, eps)


def hyperparameter_rows(cosu_tuning=None, x1=None, x2=None, x3=None, mia=None) -> List[Dict]:
    """Selected hyperparameters, one row per (experiment, method); pd.DataFrame(ce.hyperparameter_rows(...))."""
    rows = []

    def add(exp, meth, r, group=None):
        lp = float(r["lambd_prime"])
        rows.append({"experiment": exp, "method": meth, _LAM: lp, "kappa": round(1 / (2 * lp) + 1, 2),
                     "T": r.get("T"), "T_max": _T_cap(lp), "K_tune": r.get("K") if meth == "CoSU" else None,
                     "group size": group, "val_acc (%)": round(100 * float(r["val_acc"]), 2)})
    for tc, labels in _cosu_tunings(cosu_tuning, x1, x2, x3, mia):
        add(", ".join(labels), "CoSU", tc["best"])
    for lab, _, _, td, _ in _dp_tunings(x1, x2, x3):
        add(lab, "DP largest group", td["user"], td["g_max"])
        add(lab, "DP bounded", td["bounded"], td["bounded"]["g0"])
    return rows


def table_lambda_tuning(tc: Dict) -> str:
    """LaTeX table of the selection of (lambda', T) on the validation writers."""
    b = tc["best"]
    R = tc.get("R", tc.get("R_tune", "??"))
    kdesc = (f"$K={tc['K_fixed']}$ steps per request" if tc.get("K_fixed") is not None
             else f"$K={tc.get('K_factor', 1):g}\\kappa$ steps per request")
    ns = tc.get("n_seeds", 1)
    rows = sorted(tc["rows"], key=lambda r: r["lambd_prime"])
    full = all(r.get("acc_after_T") is not None for r in rows)
    one = all(_acc_T1(r.get("T_tuning")) is not None for r in rows)
    tmax = all(_acc_Tmax(r.get("T_tuning")) is not None for r in rows)
    tie = (f" We select the largest $\\lambda'$ within ${100 * tc['tie_tol']:g}$ point of the best (in bold)."
           if tc.get("tie_tol") else " The selected value is in bold.")
    o = ["\\begin{table}[t]", "\\centering",
         "\\caption{Selection of $\\lambda'$ on the validation writers. For every $\\lambda'$, the training length $T$ is",
         "the smallest number of steps whose validation accuracy, without noise, is within $0.1$ point of the best",
         "accuracy reached below $T_{\\max}=10\\kappa+100$; CoSU is then run on a separate stream of",
         f"${R}$ requests with {kdesc}. Validation accuracy (\\%)" + (" after one step," if one else "")
         + (" after $T$ steps," if full else "") + (" after $T_{\\max}$ steps" if tmax else "")
         + " and averaged over the requests"
         + (f" (mean over {_WORDS.get(ns, ns)} noise draws)." if ns > 1 else ".") + tie + "}",
         "\\label{tab:lambda-tuning}",
         "\\begin{tabular}{lcccc" + ("c" if one else "") + ("c" if full else "") + ("c" if tmax else "") + "}", "\\toprule",
         "$\\lambda'$ & $\\kappa$ & $T_{\\max}$ & $T$ & " + ("one step & " if one else "")
         + ("$T$ steps & " if full else "") + ("$T_{\\max}$ steps & " if tmax else "")
         + "over requests \\\\", "\\midrule"]
    for r in rows:
        lp = r["lambd_prime"]
        lam, acc = f"{lp:g}", f"{100 * r['val_acc']:.1f}"
        if r is b:
            lam, acc = "\\textbf{" + lam + "}", "\\textbf{" + acc + "}"
        o.append(f"{lam} & {1 / (2 * lp) + 1:.1f} & {_int_tex(_T_cap(lp))} & {_int_tex(r.get('T'))} & "
                 + (f"{100 * _acc_T1(r['T_tuning']):.1f} & " if one else "")
                 + (f"{100 * r['acc_after_T']:.1f} & " if full else "")
                 + (f"{100 * _acc_Tmax(r['T_tuning']):.1f} & " if tmax else "") + f"{acc} \\\\")
    o += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(o)


def table_tuning(x1=None, x2=None, x3=None) -> str:
    """tab:tuning: hyperparameters selected for every experiment (g_0 only when lambda' and T are shared)."""
    ents = _dp_tunings(x1, x2, x3)
    pairs = {(float(r["lambd_prime"]), r.get("T")) for _, _, tc, td, _ in ents
             for r in (tc["best"], td["user"], td["bounded"])}
    if len(pairs) == 1:
        lp, T = next(iter(pairs))
        o = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{Hyperparameters selected on validation writers. All methods use $\\lambda'={lp:g}$ and $T={T}$",
             "(Table~\\ref{tab:lambda-tuning}); the bound $g_0$ of DP with bounded contributions is selected for every",
             "experiment.}", "\\label{tab:tuning}", "\\begin{tabular}{lccc}", "\\toprule",
             "Groups & $g_{\\max}$ & grid of $g_0$ & selected $g_0$ \\\\", "\\midrule"]
        for _, tex, _, td, _ in ents:
            g0s = sorted({r["g0"] for r in td["rows"] if r["method"] == "DP bounded"})
            o.append(f"{tex} & {_int_tex(td['g_max'])} & $\\{{{','.join(str(g) for g in g0s)}\\}}$ & {td['bounded']['g0']} \\\\")
    else:
        o = ["\\begin{table}[t]", "\\centering",
             "\\caption{Hyperparameters selected on validation writers: ridge parameter $\\lambda'$, number of training",
             "steps $T$ and, for DP with bounded contributions, bound $g_0$.}", "\\label{tab:tuning}",
             "\\begin{tabular}{lccc}", "\\toprule",
             "Groups & CoSU $(\\lambda',T)$ & DP largest group $(\\lambda',T)$ & DP bounded $(\\lambda',T,g_0)$ \\\\",
             "\\midrule"]
        for _, tex, tc, td, _ in ents:
            c, u, b = tc["best"], td["user"], td["bounded"]
            o.append(f"{tex} & ({c['lambd_prime']:g}, {c.get('T')}) & ({u['lambd_prime']:g}, {u.get('T')}) & "
                     f"({b['lambd_prime']:g}, {b.get('T')}, {b['g0']}) \\\\")
        if x3 is not None and x3["tuned"]["cosu_min"] is not x3["tuned"]["cosu"]:
            c = x3["tuned"]["cosu_min"]["best"]
            o.append(f"Writers, every request at $\\varepsilon_{{\\min}}$ & ({c['lambd_prime']:g}, {c.get('T')}) & -- & -- \\\\")
    o += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(o)


def report_lambda_tuning(cosu_tuning=None, x1=None, x2=None, x3=None, mia=None) -> None:
    """App. J 'Hyperparameter selection': lambda' grid, validation accuracy for every lambda', selected (lambda', T)."""
    tunings = _cosu_tunings(cosu_tuning, x1, x2, x3, mia)
    for i, (tc, labels) in enumerate(tunings):
        tag = "" if len(tunings) == 1 else f" #{i + 1}"
        _block(f"HYPERPARAMETERS  selection of lambda' and T for CoSU{tag}  (App. J 'Hyperparameter selection')",
               _rep_cosu_tuning, tc, labels)
        _block(f"TABLE  tab:lambda-tuning{tag}  (new table: validation accuracy for every lambda')",
               table_lambda_tuning, tc)


def report_dp_tuning(x1=None, x2=None, x3=None) -> None:
    """App. J 'Hyperparameter selection': DP learners (lambda', g_0), and tab:tuning for the experiments given."""
    if any(x is not None for x in (x1, x2, x3)):
        _block("HYPERPARAMETERS  DP learners: validation accuracy of every configuration  "
               "(App. J 'Hyperparameter selection')", _rep_dp_tunings, x1, x2, x3)
        _block("TABLE  tab:tuning  (selected hyperparameters)", table_tuning, x1, x2, x3)


def report_tuning(cosu_tuning=None, x1=None, x2=None, x3=None, mia=None) -> None:
    """App. J 'Hyperparameter selection': everything (report_lambda_tuning + report_dp_tuning)."""
    report_lambda_tuning(cosu_tuning, x1, x2, x3, mia)
    report_dp_tuning(x1, x2, x3)


# ---------------- writers (Sec. 6.2, Sec. 6.4 "Natural users", tab:femnist-writers) ----------------

def table_writers(x1: Dict) -> str:
    T, M_ = x1["T"], x1["methods"]
    cosu, d, b = _cosu_curves(x1), M_["DP user-level"], M_["DP bounded"]
    best = max(cosu + [d, b], key=_acc_mean)
    ret = f"{100 * x1['retrain_acc']:.1f}" if x1.get("retrain_acc") is not None else "??"
    o = ["\\begin{table}[t]", "\\centering",
         f"\\caption{{Writer-level deletions (${x1['R']}$ requests, $\\varepsilon={x1['eps']:g}$): test accuracy (\\%) before",
         f"any request, averaged over the requests (mean $\\pm$ std over {_nruns_words(cosu + [d, b])} runs), and at the worst",
         "request. $^\\dagger$After the last request.}",
         "\\label{tab:femnist-writers}", "\\small", "\\begin{adjustbox}{max width=\\linewidth}",
         "\\begin{tabular}{lcccr}", "\\toprule", "Method & before & mean & worst & steps / request \\\\", "\\midrule",
         f"Non-private (no guarantee) & {100 * x1['nonprivate_acc']:.1f} & -- & -- & -- \\\\",
         f"Exact retraining ($\\varepsilon=0$) & -- & {ret}$^\\dagger$ & -- & {T} ($100\\%$) \\\\",
         "\\midrule"]
    for c in cosu:
        o.append(f"CoSU, {_klab(c['K_factor'])} & {_acc_before(c):.1f} & {_pm_tex(c, c is best)} & {_acc_worst(c):.1f} & "
                 f"{c['K']} (${100 * c['K'] / T:.1f}\\%$) \\\\")
    joint = _cosu_curves(x1, "joint")
    if joint:
        o.append("% \\midrule")
        for c in joint:
            o.append(f"% Cumulated-deletion, {_klab(c['K_factor'])} & {_acc_before(c):.1f} & {_pm_tex(c)} & "
                     f"{_acc_worst(c):.1f} & {c['K']} (${100 * c['K'] / T:.1f}\\%$) \\\\")
    o.append("\\midrule")
    o.append(f"DP, largest group ($g_{{\\max}}={d['g_max']}$) & {_acc_before(d):.1f} & {_pm_tex(d, d is best)} & "
             f"{_acc_before(d):.1f} & 0 \\\\")
    o.append(f"DP, bounded contributions ($g_0={b['g0']}$) & {_acc_before(b):.1f} & {_pm_tex(b, b is best)} & "
             f"{_acc_before(b):.1f} & 0 \\\\")
    o += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}"]
    return "\n".join(o)


def _rep_tradeoff(x1: Dict, e1=None, nref=None) -> None:
    T, kappa, c = x1["T"], x1["consts"]["kappa"], x1["consts"]["c"]
    nonpriv = 100 * x1["nonprivate_acc"]
    _kv("number of requests", x1["R"])
    _kv("non-private accuracy (CoSU before any request)", f"{nonpriv:.1f} %")
    if x1.get("retrain_acc") is not None:
        _kv("exact retraining: T steps per request / accuracy", f"{T} / {100 * x1['retrain_acc']:.1f} %")
    _kv("kappa, c = 1 - 1/kappa", f"{kappa:.2f}, {c:.4f}")
    for c_ in _cosu_curves(x1):
        _kv(f"CoSU {_kname(c_['K_factor'])}",
            f"{_pm_txt(c_)}   {c_['K']} steps = {100 * c_['K'] / T:.1f}% of T (T/K = {T / c_['K']:.1f})   "
            f"vs non-private: {_diff_pts(_acc_mean(c_), nonpriv)} points   worst request {_acc_worst(c_):.1f} %")
    rb = x1.get("retrain_budget") or {}
    for c_ in _cosu_curves(x1):
        if c_["K"] in rb:
            _kv(f"exact retraining with only {c_['K']} steps (eps = 0)",
                f"{100 * rb[c_['K']]:.1f} %   CoSU with the same {c_['K']} steps per request: {_acc_mean(c_):.1f} %  "
                f"({_diff_pts(_acc_mean(c_), 100 * rb[c_['K']])} points)")
    for c_ in _cosu_curves(x1, "local"):
        ref = _cosu_at(x1, c_["K_factor"])
        _kv(f"no reuse of past noise, {_kname(c_['K_factor'])}", f"{_pm_txt(c_)}   ({c_['K']} steps)"
            + (f"   vs with reuse: {_diff_pts(_acc_mean(c_), _acc_mean(ref))} points" if ref is not None else ""))
    for c_ in _cosu_curves(x1, "joint"):
        _kv(f"cumulated-deletion reference, {_kname(c_['K_factor'])}", f"{_pm_txt(c_)}   worst {_acc_worst(c_):.1f} %")
    k03, k1 = _cosu_at(x1, 0.3), _cosu_at(x1, 1.0)
    if k03 is not None and k1 is not None:
        dK = k1["K"] - k03["K"]
        _kv("K=kappa instead of K=0.3kappa", f"{dK} more steps per request; noise x c^{dK} = {c ** dK:.2f} "
                                             f"(i.e. divided by {c ** -dK:.2f})")
    if e1 is not None:
        eps_list, fs = list(e1["eps_list"]), list(e1["K_factors"])
        acc = lambda f, e: 100 * float(np.mean(e1["rows"][(f, e)]["acc_mean_runs"]))
        nr = sorted({int(v["n_runs"]) for v in e1["rows"].values()})
        print(f"\n  Middle panel -- mean accuracy (%) per privacy level (T = {e1['T']}, runs: {nr}):")
        print("    " + f"{'eps':<12}" + "".join(f"{e:>8g}" for e in eps_list))
        for f in fs:
            print("    " + f"{_kname(f):<12}" + "".join(f"{acc(f, e):>8.1f}" for e in eps_list))
        dp_ = e1.get("dp") or {}
        dnames = [(n_, l_) for n_, l_ in (("DP user-level", "DP largest"), ("DP bounded", "DP bounded"))
                  if all((n_, e) in dp_ for e in eps_list)]
        dacc = lambda n_, e: 100 * float(np.mean(dp_[(n_, e)]["acc_mean_runs"]))
        sd_ = lambda a: 100 * float(np.std(np.asarray(a, float), ddof=1)) if len(a) > 1 else 0.0
        for n_, l_ in dnames:
            print("    " + f"{l_:<12}" + "".join(f"{dacc(n_, e):>8.1f}" for e in eps_list))
        if dnames:
            best = lambda e: max(dacc(n_, e) for n_, _ in dnames)
            print("  std over the runs (points):")
            for f in fs:
                print("    " + f"{_kname(f):<12}"
                      + "".join(f"{sd_(e1['rows'][(f, e)]['acc_mean_runs']):>8.2f}" for e in eps_list))
            for n_, l_ in dnames:
                print("    " + f"{l_:<12}" + "".join(f"{sd_(dp_[(n_, e)]['acc_mean_runs']):>8.2f}" for e in eps_list))
            print("  CoSU minus the best DP learner at the same privacy level (points):")
            for f in fs:
                print("    " + f"{_kname(f):<12}" + "".join(f"{acc(f, e) - best(e):>+8.1f}" for e in eps_list))
            print("  DP learners, hyperparameters selected on the validation writers for every privacy level:")
            for e in eps_list:
                u, b = dp_.get(("DP user-level", e)), dp_.get(("DP bounded", e))
                txt = []
                if u is not None:
                    txt.append(f"largest user: lambda' = {u['lambd_prime']:g}, T = {u['T']}")
                if b is not None:
                    txt.append(f"bounded: lambda' = {b['lambd_prime']:g}, T = {b['T']}, g_0 = {b.get('g0')}, "
                               f"keeps {100 * b.get('kept_fraction', 1.0):.0f}% of the data")
                print(f"    eps={e:g}:  " + ";   ".join(txt))
            print("  privacy level at which CoSU is as accurate as the best DP learner at eps:")
            for f in fs:
                out_ = []
                for e in eps_list:
                    ok = [e2 for e2 in eps_list if acc(f, e2) >= best(e)]
                    out_.append(f"eps={e:g} -> " + (f"{min(ok):g}" if ok else "none"))
                print("    " + f"{_kname(f):<12}" + "    ".join(out_))
        if len(fs) >= 2:
            lo, hi = min(fs), max(fs)
            print(f"  'epsilon divided by two without losing accuracy' -- {_kname(hi)} at eps/2 vs {_kname(lo)} at eps:")
            for e in eps_list:
                h = [e2 for e2 in eps_list if np.isclose(e2, e / 2)]
                if h:
                    print(f"    eps={e:g}: {_kname(lo)} -> {acc(lo, e):.1f}    eps={h[0]:g}: {_kname(hi)} -> "
                          f"{acc(hi, h[0]):.1f}    ({_diff_pts(acc(hi, h[0]), acc(lo, e))} points)")
    if nref is not None:
        sd = math.sqrt(nref["W_dp"])
        print(f"\n  Right panel -- propagated noise std sqrt(W_r) over {len(nref['g'])} requests (T = {nref['T']}); "
              f"DP provisioned for the largest user: {sd:.3g}")
        for f in nref["K_factors"]:
            cf = nref["curves"][(f, "counterfactual")]
            w = np.sqrt(cf["W"])
            ratio = sd / w
            third = max(1, len(w) // 3)
            _kv(f"  CoSU {_kname(f)} (K={cf['K']})",
                f"DP / CoSU: median x{np.median(ratio):.1f} (min x{ratio.min():.1f}, max x{ratio.max():.1f})   "
                f"CoSU noise: {w.min():.3g} to {w.max():.3g}; mean of last third / first third = "
                f"{w[-third:].mean() / w[:third].mean():.2f}")
        cn = 1.0 - 1.0 / nref["kappa"]
        for f in nref["K_factors"]:
            cf, cu = nref["curves"][(f, "counterfactual")], nref["curves"].get((f, "cumulated-deletion"))
            if cu is not None:
                _kv(f"  cumulated / counterfactual, {_kname(f)} (not plotted)",
                    f"x{np.sqrt(cu['W'][-1] / cf['W'][-1]):.1f} at the last request    1/(1-c^K) = "
                    f"{1 / (1 - cn ** cf['K']):.2f}  (App. D 'Price of a joint certificate')")


def _rep_natural_users(x1: Dict) -> None:
    T, M_ = x1["T"], x1["methods"]
    d, b = M_["DP user-level"], M_["DP bounded"]
    _kv("DP, largest writer", f"{_pm_txt(d)}   (g_max = {d['g_max']}, lambda' = {d['lambd_prime']:g}, T = {d.get('T')}, "
                              f"sigma_train = {d['sigma_train']:.3g})")
    _kv("DP, bounded contributions", f"{_pm_txt(b)}   (g_0 = {b['g0']}, keeps {100 * b['kept_fraction']:.0f}% of the data, "
                                     f"lambda' = {b['lambd_prime']:g}, T = {b.get('T')}, sigma_train = {b['sigma_train']:.3g})")
    for c in _cosu_curves(x1):
        _kv(f"CoSU {_kname(c['K_factor'])} vs DP bounded / DP largest",
            f"{_diff_pts(_acc_mean(c), _acc_mean(b))} / {_diff_pts(_acc_mean(c), _acc_mean(d))} points   ({c['K']} steps, "
            f"{100 * c['K'] / T:.1f}% of T)")
    ok = [c for c in _cosu_curves(x1) if _acc_mean(c) >= _acc_mean(b)]
    if ok:
        _kv("smallest K at least as accurate as DP bounded", f"{_kname(ok[0]['K_factor'])} ({ok[0]['K']} steps)")


def report_writers(x1: Optional[Dict], e1=None, nref=None) -> None:
    """Sec. 6.2 and Sec. 6.4 'Natural users'."""
    if x1 is None:
        return
    _block("TABLE  tab:femnist-writers", table_writers, x1)
    _block("TEXT  Sec. 6.2: 'Figure~\\ref{fig:tradeoff} and Table~\\ref{tab:femnist-writers} report ...', "
           "'Corrective steps can be traded for privacy ...', 'The right panel shows ...'", _rep_tradeoff, x1, e1, nref)
    _block("TEXT  Sec. 6.4 \\paragraph{Natural users}", _rep_natural_users, x1)


# ---------------- membership inference (Sec. 6.3, App. J, tab:mia) ----------------

def table_mia(mia: Dict, label: str = "tab:mia") -> str:
    nr, nb = mia.get("n_runs"), int(mia.get("n_before", 0) or 0)
    late = f" The target is request number ${nb + 1}$ of the stream." if nb else ""
    o = ["\\begin{table}[t]", "\\centering",
         f"\\caption{{Membership inference (${_int_tex(nr) if nr else '??'}$ runs per world, $\\bar\\mu={mia['mu_bar']:.3f}$): empirical",
         "Gaussian-DP level $\\hat\\mu$ of the white-box attack with its $95\\%$ bootstrap interval, and",
         "AUC of the white-box and black-box attacks, for a user of $g$ records deleted in one",
         "request ($m=1$) or split into $m$ requests certified separately." + late + "}", f"\\label{{{label}}}",
         "\\begin{tabular}{lcccccc}", "\\toprule",
         "User & $g$ & $m$ & $\\hat\\mu$ & $95\\%$ interval & AUC, white-box & AUC, black-box \\\\", "\\midrule"]
    last = None
    for (ti, m), v in sorted(mia["results"].items()):
        if last is not None and ti != last:
            o.append("\\midrule")
        last = ti
        lo, hi = v["mu_ci"]
        o.append(f"{v['kind']} & {v['g']} & {m} & {v['mu_hat']:.3f} & $[{lo:.3f},{hi:.3f}]$ & "
                 f"{v['auc_wb']:.3f} & {v['auc_loss']:.3f} \\\\")
    o += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(o)


def _rep_mia(mia: Dict) -> None:
    cs, mu = mia["consts"], mia["mu_bar"]
    lp = mia.get("lambd_prime", _lp(cs))
    nb = mia.get("n_before")
    _kv("sub-population: writers / records n", f"{mia['n_writers']} / {mia['n']:,}")
    _kv("lambda' / kappa", f"{lp:g} / {cs['kappa']:.2f}")
    _kv("T (training steps; public cap 10 kappa + 100)", f"{mia['T']}   (cap {_T_cap(lp)})")
    _kv("K", f"{mia['K']} steps = {mia['K'] / cs['kappa']:.2f} kappa, c^K = {cs['c'] ** mia['K']:.3f}")
    if mia.get("canary_size") is not None:
        _kv("canary: copies of one image with a wrong label", mia["canary_size"])
    _kv("eps / delta = 1/n / certified mu_bar", f"{mia['eps']:g} / {mia['delta']:.3e} / {mu:.3f}")
    _kv("runs per world / batch", f"{mia.get('n_runs', '?')} / {mia.get('batch', '?')}")
    if nb is not None:
        _kv("rank of the target in the stream", f"request {nb + 1}" + ("  (first request: no past noise to reuse)" if nb == 0
            else f"  ({nb} other writers deleted before: the calibration of the target reuses their noise)"))
    _kv("m (number of requests the user is split into)", mia["parts"])
    for ti in sorted({k[0] for k in mia["results"]}):
        rs = [(m, mia["results"][(t_, m)]) for t_, m in sorted(mia["results"]) if t_ == ti]
        kind, g = rs[0][1]["kind"], rs[0][1]["g"]
        print(f"\n  {kind} user, g = {g} records")
        for m, v in rs:
            lo, hi = v["mu_ci"]
            flag = "within the certificate" if v["mu_hat"] <= mu else ("ABOVE mu_bar" + (" (interval too)" if lo > mu else
                                                                                         " (interval contains mu_bar)"))
            extra = ""
            if v.get("reuse") is not None and nb:
                sg = np.asarray(v["sigmas"], float)[nb:nb + m]
                extra = f"   sigma of the target's request{'s' if m > 1 else ''}: {', '.join(_sig3(s) for s in sg)}"
            _kv(f"  m = {m}", f"mu_hat = {v['mu_hat']:.2f} [{lo:.2f}, {hi:.2f}] = {v['mu_hat'] / mu:.1f} x mu_bar   "
                              f"AUC white-box {v['auc_wb']:.2f}, black-box {v['auc_loss']:.2f}   {flag}{extra}")
        mh = [v["mu_hat"] for _, v in rs]
        aw, al = [v["auc_wb"] for _, v in rs], [v["auc_loss"] for _, v in rs]
        _kv("  mu_hat for each m", ", ".join(f"m={m}: {v['mu_hat']:.2f}" for m, v in rs))
        _kv("  mu_hat range over m", f"{min(mh):.2f} to {max(mh):.2f}   (largest = {max(mh) / mu:.1f} x mu_bar)")
        _kv("  AUC white-box, from m = 1 to the largest m", f"{aw[0]:.2f} to {aw[-1]:.2f}   (range {min(aw):.2f} to {max(aw):.2f})")
        _kv("  largest |AUC white-box - AUC black-box|", f"{max(abs(a - b) for a, b in zip(aw, al)):.3f}")


def report_mia(mia: Optional[Dict], late: Optional[Dict] = None) -> None:
    """Sec. 6.3 and App. J 'Membership inference'. late: the same audit with the target as a late request."""
    if mia is not None:
        _block("TEXT  Sec. 6.3 \\paragraph{Protocol}, \\paragraph{Results}; App. J \\paragraph{Membership inference}",
               _rep_mia, mia)
        _block("TABLE  tab:mia", table_mia, mia)
    if late is not None:
        _block("TEXT  membership inference on a LATE request (new: the calibration reuses the noise of past requests)",
               _rep_mia, late)
        _block("TABLE  tab:mia-late  (new)", table_mia, late, "tab:mia-late")


# ---------------- groups of variable size (Sec. 6.4, tab:femnist-heterogeneity) ----------------

def _het_rows(x2: Dict, x1=None) -> List[Tuple]:
    """(label, stats, [CoSU per K factor..., DP largest, DP bounded], number of requests), in the paper's order."""
    fs, rows = x2["K_factors"], []
    if x1 is not None and not any(l["a"] is None for l in x2["levels"]):
        cs = [_cosu_at(x1, f) for f in fs]
        if all(c is not None for c in cs):
            rows.append(("Writers", x1["stats"], cs + [x1["methods"]["DP user-level"], x1["methods"]["DP bounded"]],
                         x1["R"]))
        else:
            print("% WARNING: x1 was not run at the K factors of x2 -> no Writers row")
    for l in x2["levels"]:
        m = l["methods"]
        rows.append(("Writers" if l["a"] is None else f"Zipf$({l['a']:g})$", l["stats"],
                     [m[f"CoSU {f:g}k"] for f in fs] + [m["DP user-level"], m["DP bounded"]], len(l["g"])))
    return rows


def table_heterogeneity(x2: Dict, x1=None) -> str:
    fs, rows = x2["K_factors"], _het_rows(x2, x1)
    R_w = sorted({r[3] for r in rows if r[0] == "Writers"})
    R_o = sorted({r[3] for r in rows if r[0] != "Writers"})
    req = lambda R: ", ".join(f"${v}$" for v in R) if R else "??"
    o = ["\\begin{table}[t]", "\\centering",
         "\\caption{Groups of variable size: accuracy (\\%) averaged over the requests (mean $\\pm$ std",
         f"over {_nruns_words([c for r in rows for c in r[2]])} runs) for writers ({req(R_w)} requests) and for organizations of Zipf$(a)$ writers who",
         f"    leave together ({req(R_o)} requests).}}",
         "\\label{tab:femnist-heterogeneity}", "\\small", "\\begin{adjustbox}{max width=\\linewidth}",
         "\\begin{tabular}{lcc" + "c" * (len(fs) + 2) + "}", "\\toprule",
         f"Groups & $\\frac{{\\max}}{{\\text{{mean}}}}$ & $g_{{\\max}}$ & \\multicolumn{{{len(fs)}}}{{c}}{{CoSU}} & "
         "\\multicolumn{2}{c}{DP} \\\\",
         " & & & " + " & ".join(_klab(f) for f in fs) + " & largest & bounded \\\\", "\\midrule"]
    for label, st, cs, _ in rows:
        best = max(cs, key=_acc_mean)
        o.append(f"{label} & {st['max_over_mean']:.1f} & {_int_tex(st['max'])} & "
                 + " & ".join(_pm_tex(c, c is best) for c in cs) + " \\\\")
    o += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}"]
    return "\n".join(o)


def _rep_groups(x2: Dict) -> None:
    lv = [l for l in x2["levels"] if l["a"] is not None]
    if not lv:
        return
    lst = lambda v: ", ".join(f"{x:.1f}" for x in v)
    rng_ = lambda v: f"{min(v):.1f} -- {max(v):.1f}"
    _kv("levels", ", ".join(l["label"] for l in lv))
    if x2.get("max_writers") is not None:
        _kv("writers per organization", f"Zipf(a), truncated at {x2['max_writers']}")
    _kv("requests per level / runs", f"{', '.join(str(len(l['g'])) for l in lv)} / "
                                     f"{_nruns_words([c for l in lv for c in l['methods'].values()])}")
    _kv("organizations per level", ", ".join(f"{l['stats']['n_users']:,}" for l in lv))
    _kv("largest group (records)", f"{max(l['stats']['max'] for l in lv):,}   ("
        + ", ".join(f"{l['stats']['max']:,}" for l in lv) + ")")
    mm = [l["stats"]["max_over_mean"] for l in lv]
    _kv("largest group / mean group", f"{rng_(mm)}   ({lst(mm)})")
    _kv("largest request of the stream (records)", ", ".join(f"{int(np.max(l['g'])):,}" for l in lv))
    for name, lab in (("DP user-level", "DP, largest group (%)"), ("DP bounded", "DP, bounded contributions (%)")):
        v = [_acc_mean(l["methods"][name]) for l in lv]
        extra = f"   (g_0 = {', '.join(str(l['methods'][name]['g0']) for l in lv)}; kept " \
                f"{', '.join(format(100 * l['methods'][name]['kept_fraction'], '.0f') + '%' for l in lv)})" \
            if name == "DP bounded" else ""
        _kv(lab, f"{lst(v)}   range {rng_(v)}{extra}")
    for f in x2["K_factors"]:
        cs = [l["methods"][f"CoSU {f:g}k"] for l in lv]
        _kv(f"CoSU {_kname(f)}: mean (%)", f"{lst([_acc_mean(c) for c in cs])}   (K = {', '.join(str(c['K']) for c in cs)}; "
                                           f"T = {', '.join(str(l['T']) for l in lv)})")
        _kv(f"CoSU {_kname(f)}: worst request (%)", lst([_acc_worst(c) for c in cs]))
        _kv(f"CoSU {_kname(f)}: last request (%)", lst([100 * float(c["acc"][-1]) for c in cs]))
    _kv("non-private accuracy per level (%)", lst([100 * l["nonprivate_acc"] for l in lv]))
    tr = x2.get("trace")
    if tr is not None:
        _kv("level plotted in fig:femnist-heterogeneity", tr["label"])


def report_heterogeneity(x2: Optional[Dict], x1=None) -> None:
    """Sec. 6.4 'Groups of coordinated users'."""
    if x2 is None:
        return
    _block("TABLE  tab:femnist-heterogeneity", table_heterogeneity, x2, x1)
    _block("TEXT  Sec. 6.4 \\paragraph{Groups of coordinated users}", _rep_groups, x2)


# ---------------- privacy levels chosen at deletion time (Sec. 6.4, tab:femnist-eps) ----------------

def table_eps(x3: Dict) -> str:
    M_ = x3["methods"]
    lab = {"CoSU, eps_r on demand": "CoSU, each request at its level $\\varepsilon_r$",
           "CoSU, all at eps_min": "CoSU, every request at $\\varepsilon_{\\min}$",
           "DP user-level": "DP, largest group, $\\varepsilon_{\\min}$",
           "DP bounded": f"DP, bounded contributions ($g_0={M_['DP bounded']['g0']}$), $\\varepsilon_{{\\min}}$"}
    best = max(M_.values(), key=_acc_mean)
    lv = ",".join(f"{e:g}" for e in x3["eps_levels"])
    pr = ",".join(f"{p:g}" for p in x3["probs"])
    o = ["\\begin{table}[t]", "\\centering",
         f"\\caption{{Levels chosen at deletion time ($\\varepsilon_r\\in\\{{{lv}\\}}$ with probabilities",
         f"${pr}$): accuracy (\\%) averaged over requests, mean $\\pm$ std over {_nruns_words(M_.values())} runs.}}",
         "\\label{tab:femnist-eps}", "\\small", "\\begin{adjustbox}{max width=\\linewidth}",
         "\\begin{tabular}{lc}", "\\toprule", "Method & accuracy \\\\", "\\midrule"]
    o += [f"{lab.get(name, name)} & {_pm_tex(c, c is best)} \\\\" for name, c in M_.items()]
    o += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}"]
    return "\n".join(o)


def _rep_eps(x3: Dict) -> None:
    M_ = x3["methods"]
    a, b = M_["CoSU, eps_r on demand"], M_["CoSU, all at eps_min"]
    dp = max(_acc_mean(M_["DP user-level"]), _acc_mean(M_["DP bounded"]))
    seq = np.asarray(x3["eps_seq"], float)
    _kv("levels / probabilities / eps_min", f"{tuple(x3['eps_levels'])} / {tuple(x3['probs'])} / {x3['eps_min']:g}")
    _kv("requests / runs", f"{len(seq)} / {_nruns_words(M_.values())}")
    kf = x3.get("K_factor")
    _kv("K", (f"{kf:g} kappa: " if kf is not None else "") + f"{a['K']} steps (on demand, lambda' = {a['lambd_prime']:g}, "
        f"T = {a.get('T')}), {b['K']} steps (all at eps_min, lambda' = {b['lambd_prime']:g}, T = {b.get('T')})")
    if kf is not None and not np.isclose(kf, 1.0):
        _kv("WARNING", f"the text of the paper says K = kappa; this run uses K = {kf:g} kappa "
                       "(pass K_factor=1.0 to exp_eps_on_demand, or change the text)")
    _kv("levels actually drawn", ", ".join(f"{int((seq == e).sum())} x eps={e:g}" for e in x3["eps_levels"]))
    _kv("CoSU, each request at its own level", _pm_txt(a))
    _kv("CoSU, every request at eps_min", f"{_pm_txt(b)}   ({_diff_pts(_acc_mean(a), _acc_mean(b))} points for on demand)")
    d, bd = M_["DP user-level"], M_["DP bounded"]
    _kv("DP largest / bounded", f"{_acc_mean(d):.1f} % / {_acc_mean(bd):.1f} %   -> both below {int(np.floor(dp)) + 1}%"
                                f"   (lambda' = {d['lambd_prime']:g} / {bd['lambd_prime']:g}, T = {d.get('T')} / {bd.get('T')}, "
                                f"g_0 = {bd['g0']})")


def report_eps(x3: Optional[Dict]) -> None:
    """Sec. 6.4 'Privacy levels chosen at deletion time'."""
    if x3 is None:
        return
    _block("TABLE  tab:femnist-eps", table_eps, x3)
    _block("TEXT  Sec. 6.4 \\paragraph{Privacy levels chosen at deletion time}", _rep_eps, x3)


# ---------------- certified first-order baselines (Sec. 6.2, App. H, App. I) ----------------

def _steps_stats(k, T: int, B: int) -> Dict:
    k = np.asarray(k, dtype=float)
    half = np.diff(k)[len(k) // 2:]
    return dict(first=int(k[0]), last=int(k[-1]), lo=int(k.min()), hi=int(k.max()), mean=float(k.mean()),
                total=int(k.sum()), retrain=float(k.sum() / T), growth=float(half.mean()) if len(half) else 0.0,
                above_T=next((i + 1 for i, v in enumerate(k) if v > T), None),
                within_B=int(np.sum(np.cumsum(k) <= B)), n=len(k),
                lead_ones=next((i for i, v in enumerate(k) if v > 1), len(k)))


def _truncate_baseline_method(cur: Dict, R: int) -> Dict:
    """View of an A3 run restricted to the first R requests; keeps old cached results display-compatible."""
    out = dict(cur)
    cols = min(int(R) + 1, len(np.asarray(cur.get("acc", []))))
    for k in ("acc", "acc_std", "cumK"):
        if cur.get(k) is not None:
            out[k] = np.asarray(cur[k])[:cols]
    if cur.get("acc_runs") is not None:
        out["acc_runs"] = np.asarray(cur["acc_runs"])[:, :cols]
        out["acc_mean_runs"] = (out["acc_runs"][:, 1:].mean(1)
                                if cols > 1 else out["acc_runs"][:, 0].copy())
    if cur.get("K_list") is not None:
        out["K_list"] = np.asarray(cur["K_list"])[:int(R)]
    return out


def _baseline_stream_view(a3: Dict, key: str) -> Dict:
    """A3 stream for display/reporting, capped to 50 single-record requests even for old cached results."""
    s = a3["streams"][key]
    if key != "records" or int(s.get("R", len(s.get("g", [])))) <= BASELINE_RECORD_REQUESTS:
        return s
    R = BASELINE_RECORD_REQUESTS
    out = dict(s)
    out["R"] = R
    out["g"] = np.asarray(s["g"])[:R]
    out["steps"] = {name: np.asarray(k)[:R] for name, k in s["steps"].items()}
    out["methods"] = {name: _truncate_baseline_method(cur, R) for name, cur in s["methods"].items()}
    if s.get("d2d") is not None:
        out["d2d"] = dict(s["d2d"])
        if out["d2d"].get("sigma_pub") is not None:
            out["d2d"]["sigma_pub"] = np.asarray(out["d2d"]["sigma_pub"])[:R]
    if s.get("lu_cert") is not None:
        out["lu_cert"] = {sg: np.asarray(k)[:R] for sg, k in s["lu_cert"].items()}
    return out


def _rep_baseline_constants(a3: Dict) -> None:
    cs, T, B, eps = a3["consts"], a3["T"], a3["B"], a3["eps"]
    n, kap, c = int(cs["n"]), cs["kappa"], cs["c"]
    delta = a3.get("delta", 1.0 / n)
    gam, I = a3["d2d_gamma"], a3["d2d_I"]
    _kv("lambda' / kappa / eps / delta", f"{_lp(cs):g} / {kap:.2f} / {eps:g} / {delta:.3e}")
    _kv("T (common training length = cost of a retraining)", T)
    _kv("budget B", f"{B:,} steps = {B / T:.0f} retrainings")
    print("  --- Descent-to-Delete (App. H)")
    _kv("gamma = (L-m)/(L+m)", f"{gam:.3f}")
    _kv("base horizon I", I)
    _kv("D_0 = sqrt(2 log(10) / lambda')", f"{a3['d2d_D0']:.2f}")
    sig1 = _d2d_sigma(eps, delta, gam, I, cs["M"], cs["m"])
    _kv("sigma_D2D for one record (sigma_D2D,r = this x g_r)", f"{sig1:.2e}   = ${_sci(sig1)}$")
    for ratio in (2, 10):
        v = math.log(ratio) / math.log(1 / gam)
        _kv(f"extra steps, request {ratio}x smaller than the previous", f"{v:.1f}  (rounded with the other terms; about {round(v)})")
    for key, s in a3["streams"].items():
        tmin, tb = int(math.ceil(s["d2d"]["T_min"])), s.get("T_base", T)
        _kv(f"condition on the training length, {key}",
            f"T >= {tmin}: " + ("satisfied by T" if T >= tmin else "NOT satisfied by T")
            + f" (T = {T}); baselines trained {tb} steps")
    print("  --- Langevin Unlearning (App. H)")
    R_ = a3["lu_rate"]
    a_star = 1 + math.log(1 / delta) / eps
    _kv("sigma_LU / log-Sobolev constant", f"{a3['lu_sigma']:g} / '{a3['lu_lsi']}'"
        + ("  (C_LSI = 2 sigma^2 / m, as Chien et al.)" if a3["lu_lsi"] == "authors" else ""))
    _kv("decay rate R  (eta m = 1/kappa)", f"{R_:.5f}  ({cs['eta'] * cs['m']:.5f})")
    _kv("alpha* = 1 + log(1/delta)/eps", f"{a_star:.1f}")
    _kv("predicted growth alpha* log 2 / (2R)", f"{a_star * math.log(2) / (2 * R_):.1f} steps per request")
    g = _alpha_grid()
    _kv("grid of Renyi orders", f"{g.min():g} to {g.max():g} ({len(g)} values)")
    _kv("c^T (stationarity after the common training)", f"{c ** T:.1e}")
    for key, s in a3["streams"].items():
        tb = s.get("T_base", T)
        _kv(f"c^T_base, {key} (T_base = {tb})", f"{c ** tb:.1e}   = ${_sci(c ** tb)}$")
    if any(s.get("T_base", T) != T for s in a3["streams"].values()):
        print("  NOTE  the baselines are trained longer than CoSU (their certificates need it); App. H says "
              "'the condition on the training length is T >= ... (T = ...)' and 'after the T training steps "
              "(c^T ~ ...)': quote T_base there.")


def _rep_baseline_stream(a3: Dict, key: str) -> None:
    s, T, B = _baseline_stream_view(a3, key), a3["T"], a3["B"]
    g = np.asarray(s["g"])
    _kv("requests / sizes (records)", f"{s['R']} / {g.min()} to {g.max()} (mean {g.mean():.1f})")
    if s["R"] > 1 and g.min() != g.max():
        _kv("requests smaller than the previous one", f"{int(np.sum(np.diff(g) < 0))}; largest ratio g_(r-1)/g_r = "
                                                      f"{float(np.max(g[:-1] / g[1:])):.2f}")
    sp = s["d2d"]["sigma_pub"]
    _kv("D2D publication noise", f"{sp.min():.2e} to {sp.max():.2e}   (max = ${_sci(sp.max())}$)")
    for name, k in s["steps"].items():
        st, cur = _steps_stats(k, T, B), s["methods"][name]
        done = len(cur["acc"]) - 1
        print(f"\n  {name}")
        if st["lo"] == st["hi"]:
            _kv("    steps per request", f"{st['lo']}")
        else:
            _kv("    steps per request", f"{st['lo']} to {st['hi']} (first request {st['first']}, last {st['last']}, "
                                         f"mean {st['mean']:.1f})")
        _kv("    whole stream", f"{st['total']:,} steps = {st['retrain']:.1f} retrainings"
                                f"   (one request: {st['lo'] / T:.2f} to {st['hi'] / T:.2f} retraining; first request "
                                f"{st['first'] / T:.2f})")
        if name == "Langevin Unlearning":
            _kv("    first requests", ", ".join(str(int(v)) for v in k[:10]))
            _kv("    requests with one step at the start", st["lead_ones"])
            _kv("    growth per request (second half of the stream)", f"{st['growth']:.1f} steps")
            _kv("    first request above a retraining (T steps)", st["above_T"])
        _kv("    requests within the budget", f"{st['within_B']}/{st['n']} (certificate), {done}/{s['R']} (run)")
        _kv("    accuracy over the requests processed", f"{_pm_txt(cur)}   (before any request {_acc_before(cur):.1f} %, "
                                                        f"last processed {100 * float(cur['acc'][-1]):.1f} %, "
                                                        f"{cur['n_runs']} runs)")
    for sg, k in s["lu_cert"].items():
        st = _steps_stats(k, T, B)
        _kv(f"  LU certificate only, sigma_LU = {sg:g}",
            f"first request {st['first']}, last {st['last']}; growth {st['growth']:.1f}/request; above T from request "
            f"{st['above_T']}; total {st['retrain']:.0f} retrainings; {st['within_B']} requests within the budget")


def _rep_baseline_main_text(a3: Dict) -> None:
    if "records" not in a3["streams"]:
        print("  (no single-record stream)")
        return
    s = _baseline_stream_view(a3, "records")
    T, B = a3["T"], a3["B"]
    d, l = _steps_stats(s["steps"]["D2D"], T, B), _steps_stats(s["steps"]["Langevin Unlearning"], T, B)
    cos = sorted((int(k[0]), n_) for n_, k in s["steps"].items() if n_.startswith("CoSU"))
    _kv("number of single-record requests", s["R"])
    _kv("Descent-to-Delete: steps per request", f"{d['lo']} to {d['hi']}  ('needs {d['hi']} steps per request')")
    _kv("Langevin Unlearning: growth per request", f"{l['growth']:.0f} steps")
    _kv("Langevin Unlearning: exceeds a retraining from request", l["above_T"])
    _kv("CoSU: steps per request", ", ".join(str(k) for k, _ in cos))
    _kv("'for the same accuracy': mean accuracy", "   ".join(
        f"{n_}: {_acc_mean(s['methods'][n_]):.1f} %" for n_ in [c[1] for c in cos] + ["D2D", "Langevin Unlearning"]))
    _kv("number of requests processed by each run", "   ".join(
        f"{n_}: {len(s['methods'][n_]['acc']) - 1}" for n_ in [c[1] for c in cos] + ["D2D", "Langevin Unlearning"]))


def report_baselines(a3: Optional[Dict]) -> None:
    """Sec. 6.2 (last sentences), App. H (constants) and App. I 'Certified first-order baselines'."""
    if a3 is None:
        return
    _block("TEXT  Sec. 6.2: 'The certificates of existing first-order methods require more computation ...'",
           _rep_baseline_main_text, a3)
    _block("TEXT  App. H: constants of Descent-to-Delete and Langevin Unlearning", _rep_baseline_constants, a3)
    titles = {"records": "single-record requests ('We first consider ...')", "groups": "writer-level requests ('On ... writer-level requests ...')"}
    for key in a3["streams"]:
        _block(f"TEXT  App. I \\paragraph{{Certified first-order baselines}}, fig:baselines -- {titles.get(key, key)}",
               _rep_baseline_stream, a3, key)


# ---------------- appendix (App. I) ----------------

def _rep_calibration_check(a1c: Dict) -> None:
    _kv("random streams", a1c["n_trials"])
    _kv("all shift allocations admissible", a1c["all_admissible"])
    _kv("largest mu^2 / target mu^2", f"{a1c['max_mu2_ratio']:.15f}   (|ratio - 1| = {abs(a1c['max_mu2_ratio'] - 1):.1e})")
    _kv("new noise within the bound of Corollary 1(a)", a1c["all_within_upper_bound"])
    _kv("constant sizes: closed form of Corollary 1(b)", a1c["constant_size_matches_closed_form"])
    _kv("first request free iff sigma_0 at the DP level", a1c["first_request_free_at_dp_level"])


def _rep_profiles(a1: Dict) -> None:
    _kv("T / kappa / K factors", f"{a1['T']} / {a1['kappa']:.2f} / {tuple(a1['K_factors'])}")
    for name, d in a1["profiles"].items():
        g = np.asarray(d["g"])
        print(f"\n  profile '{name}': {len(g)} requests, sizes {g.min()} to {g.max()}, DP provisioned for g_max = {d['g_max']}")
        for f in a1["K_factors"]:
            wm, wl = np.sqrt(d[(f, "marginal")]["W"]), np.sqrt(d[(f, "local")]["W"])
            _kv(f"  {_kname(f)} (K={d[(f, 'marginal')]['K']})",
                f"no reuse / Theorem 1: median x{np.median(wl / wm):.2f} (max x{np.max(wl / wm):.2f})   "
                f"DP / CoSU: median x{np.median(math.sqrt(d['W_dp']) / wm):.1f}")


def _rep_diag(x1: Dict) -> None:
    d = x1["diag"]
    cp = np.asarray(d["checkpoints"])
    k = cp >= 1
    nr = x1.get("diag_runs", 1)
    _kv("common lambda' / records n", f"{d['lambd_prime']:g} / {x1['consts']['n']:,}")
    _kv("checkpoints r", f"{cp[k].min()} to {cp[k].max()} ({int(k.sum())} values), "
                         + (f"mean over {_WORDS.get(nr, nr)} runs" if nr > 1 else "one run"))
    for name, v in d.items():
        if name in ("checkpoints", "lambd_prime"):
            continue
        v = np.asarray(v, float)[k]
        _kv(name, f"{_sci(v.min(), False)} to {_sci(v.max(), False)}   = ${_sci(v.min())}$ to ${_sci(v.max())}$   "
                  f"(median {_sci(np.median(v), False)})")


def _rep_excess_bound(a2: Dict) -> None:
    cp = np.asarray(a2["checkpoints"])
    k = cp >= 1
    exc, bnd, g = np.asarray(a2["excess_cosu"])[k], np.asarray(a2["bound"])[cp[k]], np.asarray(a2["g"])
    ratio = bnd / exc
    i = int(np.argmax(exc))
    _kv("stream", f"Zipf({a2.get('a', '?')}) organizations, {len(g)} requests, sizes {g.min()} to {g.max():,}")
    _kv("K / T / lambda' / runs", f"{a2['K']} ({a2.get('K_factor', '?')} kappa) / {a2['T']} / {_lp(a2['consts']):g} / "
                                  f"{a2.get('n_runs', '?')}")
    _kv("excess risk of CoSU: median", f"{_sci(np.median(exc), False)}   = ${_sci(np.median(exc))}$")
    _kv("excess risk of CoSU: largest", f"{_sci(exc.max(), False)}   = ${_sci(exc.max())}$   (request {cp[k][i]}, "
                                        f"largest request so far: {int(g[:cp[k][i]].max()):,} records)")
    _kv("bound / measured: median ratio", f"x{np.median(ratio):.0f}   (min x{ratio.min():.1f}, max x{ratio.max():.0f})")
    _kv("bound above the measured excess at every checkpoint", bool(np.all(ratio >= 1)))
    half = max(1, len(exc) // 2)
    _kv("no accumulation: median of second half / first half", f"{np.median(exc[half:]) / np.median(exc[:half]):.2f}")


def _sig3(v: float) -> str:
    """Three significant digits, trailing zeros kept (3.00, 0.0645, 10.7); 0 for 0."""
    v = float(v)
    if v == 0 or not math.isfinite(v):
        return f"{v:g}"
    return f"{v:.{max(0, 2 - int(math.floor(math.log10(abs(v)))))}f}"


def table_sigma0(s0: Dict) -> str:
    rows = list(s0["rows"].values())
    fs = sorted({v["K_factor"] for v in rows})
    multi = len(fs) > 1
    kdesc = "" if multi else f"{_klab(fs[0])}, "
    o = ["\\begin{table}[t]", "\\centering",
         f"\\caption{{Training noise $\\sigma_0$ (writer-level requests, {kdesc}{_nruns_words(rows)} runs): accuracy (\\%)",
         "before any request and averaged over the requests, and noise of the first and of the later", "requests.}",
         "\\label{tab:sigma0}", "\\begin{tabular}{" + ("l" if multi else "") + "ccccc}", "\\toprule",
         ("$K$ & " if multi else "") + "$\\sigma_0/\\sigma_{\\mathrm{DP}}$ & before & mean over requests & $\\sigma_1$ & "
         "mean $\\sigma_r$, $r\\ge2$ \\\\", "\\midrule"]
    for v in rows:
        o.append((f"{_klab(v['K_factor'])} & " if multi else "") + f"{v['sigma0_factor']:g} & {_acc_before(v):.1f} & "
                 f"{_pm_tex(v)} & {_sig3(v['first_sigma'])} & {_sig3(v['mean_sigma'])} \\\\")
    o += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(o)


def _rep_sigma0(s0: Dict) -> None:
    _kv("lambda' / T / requests", f"{_lp(s0['consts']):g} / {s0['T']} / {s0.get('R', '?')}")
    _kv("sigma_DP (training noise, DP for the largest writer)", f"{s0['sigma_dp']:.4g}   (g_max = {s0['g_max']})")
    for name, v in s0["rows"].items():
        _kv(name, f"before {_acc_before(v):.1f} %, mean {_pm_txt(v)}, sigma_1 = {_sig3(v['first_sigma'])}, mean sigma_r "
                  f"(r >= 2) = {_sig3(v['mean_sigma'])}   ({v['n_runs']} runs)")
    for f in sorted({v["K_factor"] for v in s0["rows"].values()}):
        vs = sorted((v for v in s0["rows"].values() if v["K_factor"] == f), key=lambda v: v["sigma0_factor"])
        _kv(f"{_kname(f)}: accuracy before any request", f"from {_acc_before(vs[0]):.1f} % (sigma_0 = {vs[0]['sigma0_factor']:g} sigma_DP) "
                                                         f"to {_acc_before(vs[-1]):.1f} % (sigma_0 = {vs[-1]['sigma0_factor']:g} sigma_DP)")
        best = max(vs, key=_acc_mean)
        _kv(f"{_kname(f)}: best mean accuracy at", f"sigma_0 = {best['sigma0_factor']:g} sigma_DP")


def report_appendix(a1_check=None, a1=None, a2=None, s0=None, x1=None) -> None:
    """App. I: calibration check, noise profiles, excess risk at a common regularization, Theorem 2, training noise."""
    if a1_check is not None:
        _block("TEXT  App. I \\paragraph{Numerical check of the calibration}", _rep_calibration_check, a1_check)
    if a1 is not None:
        _block("TEXT  App. I \\paragraph{Noise profiles}, fig:sigma-profiles", _rep_profiles, a1)
    if x1 is not None and x1.get("diag") is not None:
        _block("TEXT  App. I \\paragraph{Excess risk at a common regularization}, fig:writers-excess", _rep_diag, x1)
    if a2 is not None:
        _block("TEXT  App. I \\paragraph{Excess risk and Theorem 2}, fig:excess-bound", _rep_excess_bound, a2)
    if s0 is not None:
        _block("TABLE  tab:sigma0", table_sigma0, s0)
        _block("TEXT  App. I \\paragraph{Training noise}", _rep_sigma0, s0)


# ---------------- noise sensitivity and predictions ----------------

def _rep_sensitivity(sens: Dict) -> None:
    lv, acc = np.asarray(sens["levels"], float), np.asarray(sens["acc"], float)
    _kv("model", f"trained without noise, lambda' = {sens['lambd_prime']:g}, T = {sens['T']}; accuracy on "
                 f"{'validation' if sens.get('on') == 'val' else 'test'} writers, {sens.get('n_draws', '?')} draws per level")
    _kv("accuracy without noise", f"{100 * acc[0]:.1f} %")
    for drop in (0.5, 1, 2, 5, 10, 20, 40):
        below = np.flatnonzero(acc <= acc[0] - drop / 100)
        if len(below):
            i = below[0]
            s = lv[i] if i == 0 else float(np.interp(acc[0] - drop / 100, [acc[i], acc[i - 1]], [lv[i], lv[i - 1]]))
            _kv(f"noise std that costs {drop:g} point" + ("s" if drop > 1 else ""), f"{s:.3g} per coordinate")
    print("  noise std: accuracy (%)   " + "  ".join(f"{s:.3g}: {100 * a:.1f}" for s, a in zip(lv[1::3], acc[1::3])))

def _rep_prediction(sens: Dict, x1=None, x2=None, e1=None) -> None:
    print("  predicted from the noise calibration and the sensitivity curve (validation writers), against the runs "
          "(test writers);\n  the two sets of writers differ, so compare the losses with respect to the model "
          "without noise.")
    base_p = 100 * float(sens["acc"][0])

    def line(tag, g, K, eps, cur, base_m, mode="marginal", blocks=None):
        p = predict_stream_accuracy(sens, g, K=K, eps=eps, mode=mode, blocks=blocks)
        _kv(tag, f"mean: predicted {100 * p['mean']:.1f} ({100 * p['mean'] - base_p:+.1f}), measured {_acc_mean(cur):.1f} "
                 f"({_acc_mean(cur) - base_m:+.1f})   worst request: predicted {100 * p['worst']:.1f} "
                 f"({100 * p['worst'] - base_p:+.1f}), measured {_acc_worst(cur):.1f} ({_acc_worst(cur) - base_m:+.1f})")
    if x1 is not None:
        for c in _cosu_curves(x1) + _cosu_curves(x1, "local"):
            line(f"X1 writers, {_kname(c['K_factor'])}" + (" (no reuse)" if c["mode"] == "local" else ""), x1["g"],
                 c["K"], x1["eps"], c, 100 * x1["nonprivate_acc"], mode="local" if c["mode"] == "local" else "marginal")
    if x2 is not None:
        for l in x2["levels"]:
            for f in x2["K_factors"]:
                c = l["methods"][f"CoSU {f:g}k"]
                line(f"X2 {l['label']}, {_kname(f)}", l["g"], c["K"], x2["eps"], c, 100 * l["nonprivate_acc"])

def report_sensitivity(sens: Optional[Dict], x1=None, x2=None) -> None:
    """Accuracy as a function of the noise added to the model, and predictions of the streams against the runs."""
    if sens is None:
        return
    _block("PLANNING  accuracy as a function of the noise added to the trained model (not in the paper)",
           _rep_sensitivity, sens)
    if x1 is not None or x2 is not None:
        _block("CHECK  accuracy predicted without training vs measured", _rep_prediction, sens, x1, x2)


# ---------------- runs, timings ----------------

def _rep_runs(mia, x1, e1, x2, x3, a2, a3, s0) -> None:
    if mia is not None:
        _kv("MIA (fig:mia, tab:mia)", f"{mia.get('n_runs', '?')} runs per world")
    if x1 is not None:
        _kv("X1 (fig:tradeoff left, tab:femnist-writers)", f"{_nruns_words(x1['methods'].values())} runs, {x1['R']} requests")
    if e1 is not None:
        _kv("E1 (fig:tradeoff middle)", f"{_nruns_words(e1['rows'].values())} runs")
    if x2 is not None:
        _kv("X2 (fig/tab:femnist-heterogeneity)", f"{_nruns_words([c for l in x2['levels'] for c in l['methods'].values()])} runs, "
                                                  f"{', '.join(str(len(l['g'])) for l in x2['levels'])} requests")
    if x3 is not None:
        _kv("X3 (tab:femnist-eps)", f"{_nruns_words(x3['methods'].values())} runs, {len(x3['eps_seq'])} requests")
    if a2 is not None:
        _kv("A2 (fig:excess-bound)", f"{a2.get('n_runs', '?')} runs")
    if a3 is not None:
        for key, s in a3["streams"].items():
            _kv(f"A3 {key} (fig:baselines)", f"{_nruns_words(s['methods'].values())} runs, {s['R']} requests")
    if s0 is not None:
        _kv("S0 (tab:sigma0)", f"{_nruns_words(s0['rows'].values())} runs")
    if x1 is not None and x1.get("diag") is not None:
        nd = x1.get("diag_runs", 1)
        _kv("fig:writers-excess", f"{_WORDS.get(nd, nd)} run" + ("s" if nd > 1 else ""))


def _rep_per_run(x1, x2, x3) -> None:
    def show(tag, methods):
        for name, c in methods.items():
            print(f"  {tag:<12} {name:<28} " + " ".join(f"{v:6.2f}" for v in _acc_runs(c)))
    if x1 is not None:
        show("writers", x1["methods"])
    if x2 is not None:
        for l in x2["levels"]:
            show(l["label"], l["methods"])
    if x3 is not None:
        show("eps", x3["methods"])


def _rep_compute(named: Dict, timings=None, info=None) -> None:
    if info and info.get("feature_seconds"):
        _kv("feature extraction (once)", f"{info['feature_seconds'] / 60:.0f} min")
    tot = 0.0
    for name, r in named.items():
        sec = (timings or {}).get(name)
        if sec is None and isinstance(r, dict):
            sec = r.get("seconds")
        if sec is not None:
            tot += sec
            _kv(name, f"{sec / 60:.1f} min")
    _kv("total", f"{tot / 60:.0f} min")
    _kv("threads / device", f"{torch.get_num_threads()} / {'cuda' if torch.cuda.is_available() else 'cpu'} "
                            "(of this session, not necessarily of the runs)")


# ---------------- everything ----------------

def paper_report(data: Optional[Data] = None, writers=None, *, cosu_tuning=None, sens=None, mia=None, mia_late=None,
                 x1=None, e1=None, nref=None, x2=None, x3=None, a1_check=None, a1=None, a2=None, a3=None, s0=None,
                 timings=None, save_to: Optional[str] = None, runs: bool = True) -> None:
    """
    Prints every number, table and hyperparameter quoted in the paper, grouped by the place where it is quoted,
    and saves the text to `save_to`. Every argument is optional.

        ce.paper_report(data, writers, cosu_tuning=cosu_tuning, mia=mia, x1=x1, e1=e1, nref=nref, x2=x2, x3=x3,
                        a1_check=a1c, a1=a1, a2=a2, a3=a3, s0=s0, save_to="results/paper_numbers.txt")
    """
    if cosu_tuning is None and mia is not None:
        cosu_tuning = mia.get("cosu_tuning") or mia.get("lambda_tuning")
    if cosu_tuning is None and x1 is not None:
        cosu_tuning = x1.get("tuned_cosu")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report_setting(data, writers, x1, cosu_tuning)
        report_tuning(cosu_tuning, x1, x2, x3, mia)
        report_writers(x1, e1, nref)
        report_mia(mia, mia_late)
        report_heterogeneity(x2, x1)
        report_eps(x3)
        report_baselines(a3)
        report_appendix(a1_check, a1, a2, s0, x1)
        report_sensitivity(sens, x1, x2)
        named = {"selection of lambda' and T": cosu_tuning, "MIA": mia, "MIA, late request": mia_late, "X1": x1,
                 "E1": e1, "NREF": nref, "X2": x2, "X3": x3, "A1 check": a1_check, "A1 profiles": a1, "A2": a2,
                 "A3": a3, "S0": s0}
        named = {k: v for k, v in named.items() if v is not None}
        if named:
            _block("CAPTIONS  number of runs and requests of every experiment", _rep_runs, mia, x1, e1, x2, x3, a2, a3, s0)
            info = getattr(data, "info", None) or (x1 or {}).get("data_info")
            _block("TEXT  App. J \\paragraph{Compute}", _rep_compute, named, timings, info)
        if runs and any(v is not None for v in (x1, x2, x3)):
            _block("CHECK  accuracy (%) averaged over the requests, one value per run", _rep_per_run, x1, x2, x3)
    text = buf.getvalue()
    print(text)
    if save_to:
        ensure_dir(os.path.dirname(save_to) or ".")
        with open(save_to, "w") as f:
            f.write(text)
        print(f"[report saved to {save_to}]")


def paper_report_from_results(res, data: Optional[Data] = None, writers=None, save_to: Optional[str] = None) -> None:
    """Same report from the dictionary saved by the notebook or by run_all (or from its path)."""
    if isinstance(res, str):
        res = torch.load(res, weights_only=False)
    t = dict(res.get("timings") or {})
    names = {"selection of lambda' and T": "cosu_tuning", "MIA": "MIA", "MIA, late request": "MIA_late", "X1": "X1",
             "E1": "E1", "NREF": "NREF", "X2": "X2", "X3": "X3", "A1 check": "A1_check", "A1 profiles": "A1_profiles",
             "A2": "A2", "A3": "A3", "S0": "S0"}
    timings = {k: t[v] for k, v in names.items() if t.get(v) is not None}
    paper_report(data, writers, cosu_tuning=res.get("cosu_tuning") or res.get("shared_tuning"), sens=res.get("SENS"),
                 mia=res.get("MIA"), mia_late=res.get("MIA_late"), x1=res.get("X1"), e1=res.get("E1"),
                 nref=res.get("NREF"), x2=res.get("X2"), x3=res.get("X3"), a1_check=res.get("A1_check"),
                 a1=res.get("A1_profiles"), a2=res.get("A2"), a3=res.get("A3"), s0=res.get("S0"),
                 timings=timings, save_to=save_to)


# ---------------- the tables of the paper, displayed in the notebook ----------------

def paper_table(tex: str, show_caption: bool = True):
    """
    A LaTeX table of the paper (as returned by table_writers, table_heterogeneity, table_eps, table_mia,
    table_sigma0, table_tuning) as a pandas DataFrame with the SAME rows, columns and labels, for display in the
    notebook. The caption is printed above it.
    """
    import re
    import pandas as pd

    def clean(s: str) -> str:
        s = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}\{([^}]*)\}", r"\1", s.strip())
        s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
        s = s.replace("\\frac{\\max}{\\text{mean}}", "max/mean")
        for a, b in (("$\\pm$", "±"), ("$<$", "<"), ("\\kappa", "κ"), ("\\varepsilon", "ε"), ("\\sigma", "σ"),
                     ("\\lambda", "λ"), ("\\hat\\mu", "μ̂"), ("\\bar\\mu", "μ̄"), ("\\mathrm{DP}", "DP"), ("\\ge", "≥"),
                     ("\\min", "min"), ("\\max", "max"), ("{,}", ","), ("$^\\dagger$", "†"), ("\\%", "%"),
                     ("\\{", "{"), ("\\}", "}"), ("\\in", " in ")):
            s = s.replace(a, b)
        s = re.sub(r"_\{([^}]*)\}", r"_\1", s)
        return re.sub(r"\s+", " ", s.replace("$", "").replace("\\", "")).strip()

    lines = [l for l in tex.splitlines() if not l.strip().startswith("%")]
    body = "\n".join(lines)
    cap = re.search(r"\\caption\{(.*?)\}\s*\\label", body, flags=re.S)
    core = body[body.index("\\toprule"):body.index("\\bottomrule")]
    head, _, rest = core.partition("\\midrule")
    hl = [l.strip()[:-2] for l in head.splitlines() if "&" in l]
    cols: List[str] = []
    for cell in hl[0].split("&"):                              # first header line, \multicolumn expanded
        m = re.search(r"\\multicolumn\{(\d+)\}", cell)
        cols += [clean(cell)] * (int(m.group(1)) if m else 1)
    if len(hl) > 1:                                            # second header line (sub-columns)
        sub = [clean(c) for c in hl[1].split("&")]
        cols = [(a + " " + b).strip() if b and a else (a or b) for a, b in zip(cols, sub + [""] * len(cols))]
    rows = []
    for l in rest.splitlines():
        if "&" in l:
            cells = [clean(c) for c in l.strip().rstrip("\\").split("&")]
            rows.append(cells + [""] * (len(cols) - len(cells)))
    df = pd.DataFrame(rows, columns=cols)
    if df[cols[0]].is_unique:
        df = df.set_index(cols[0])
    if show_caption and cap:
        print(clean(cap.group(1)))
    return df


# ---------------- choosing the feature extractor: what does ONE gradient step give? ----------------

def feature_scan(cache_dir: str = "./cache", modes=("imagenet_resnet18_layer1", "imagenet_resnet18_layer2"),
                 lambdas=(0.01,), device=None, seed: int = 0, verbose: bool = True) -> List[Dict]:
    """
    For several feature maps: validation accuracy of the model trained without noise after ONE gradient step
    (the classifier made of the class sums) and after the measured training length T, for each lambda'.
    A feature map is suitable when training brings a large gain over the first step (the cost of a retraining is
    then real) and the trained model is accurate. Costs the feature extraction of each mode (cached) and one
    validation curve per (mode, lambda').
    """
    rows = []
    for mode in modes:
        data, _ = load_femnist(cache_dir, seed=seed, device=device, feature_mode=mode)
        if device is not None:
            data = data.to(device)
        for lp in lambdas:
            cs, T, _, info = setup_problem_tuned_T(data, lp)
            rows.append({"features": mode, "d": data.d, "lambda'": lp, "kappa": round(cs.kappa, 1), "T": T,
                         "one step (%)": round(100 * info["acc_T1"], 1),
                         "T steps (%)": round(100 * info["selected_val_acc"], 1),
                         "gain of training": round(100 * (info["selected_val_acc"] - info["acc_T1"]), 1)})
            if verbose:
                r = rows[-1]
                print(f"{mode:28s} d={r['d']:<4d} lambda'={lp:<6g} T={T:<5d} one step {r['one step (%)']:5.1f} %   "
                      f"T steps {r['T steps (%)']:5.1f} %   gain {r['gain of training']:+.1f}", flush=True)
    return rows


# ============================================================
# 10. The experiments of the paper, and a command-line run
# ============================================================

def paper_experiments(data: Data, writers: List[np.ndarray], cosu_tuning: Dict, *, n_runs: int = 5,
                      eps: float = 0.5, K_factors=(0.1, 0.3, 0.6, 1.0), local_factors=(0.1, 0.3),
                      joint_factors=(), R_writers: int = 100, R_orgs: int = 60, zipf_a=(4.0, 3.0, 2.5),
                      max_writers: int = 3, K_groups=(0.3, 1.0), K_levels: float = 0.3,
                      eps_levels=(0.25, 1.0, 4.0), eps_probs=(0.2, 0.5, 0.3),
                      eps_list=(0.25, 0.5, 1.0, 2.0, 4.0), K_eps=(0.3, 1.0), dp_sweep: bool = True,
                      dp_lambdas=DEFAULT_DP_LAMBDA_GRID, dp_seeds: int = 3, mia_eps: float = 1.0,
                      mia_writers: int = 200, mia_runs: int = 1024, mia_K_factor: float = 0.1,
                      mia_parts=(1, 2, 4, 8), canary_size: int = 16, mia_late_before: int = 10,
                      R_records: int = BASELINE_RECORD_REQUESTS, R_groups: int = 12, K_records=(0.1, 0.3), K_baselines=(0.1, 0.3, 1.0),
                      budget_factor: float = 10.0,
                      R_noise: int = 50, K_noise=(1.0,), calibration_trials: int = 50, seed: int = 0) -> Dict:
    """
    The experiments of the paper as functions without argument, with ONE place for their settings:
        EXPS = ce.paper_experiments(data, writers, cosu_tuning, **P);  ce.plan(EXPS);  x1 = EXPS["X1"]()
    CoSU uses the lambda' and T of cosu_tuning everywhere; n_runs runs per point.
    eps is the privacy level of every experiment except the audit (mia_eps), the sweep of E1 (eps_list) and
    X3 (eps_levels). dp_sweep: the two DP learners at every privacy level of E1 (middle panel of Fig. 1).
    """
    lp, T = float(cosu_tuning["best"]["lambd_prime"]), int(cosu_tuning["best"]["T"])
    kappa = 1.0 / (2.0 * lp) + 1.0
    K_mia = max(1, int(round(mia_K_factor * kappa)))
    mia = dict(n_writers=mia_writers, lambd_prime=lp, T=T, K=K_mia, eps=mia_eps, n_runs=mia_runs,
               canary_size=canary_size, seed=seed)
    dp = dict(dp_lambdas=dp_lambdas, dp_seeds=dp_seeds)
    return {
        "MIA": lambda: exp_mia(data, writers, parts=mia_parts, **mia),
        "MIA_late": lambda: exp_mia(data, writers, parts=(min(mia_parts), max(mia_parts)), kinds=("canary",),
                                    n_before=mia_late_before, **mia),
        "X1": lambda: exp_writers(data, writers, cosu_tuning=cosu_tuning, K_factors=K_factors,
                                  local_factors=local_factors, joint_factors=joint_factors, R=R_writers, eps=eps,
                                  n_repeats=n_runs, diag_every=max(1, R_writers // 10), diag_runs=n_runs,
                                  seed=seed, **dp),
        "E1": lambda: exp_tradeoff_eps(data, writers, lambd_prime=lp, T=T, eps_list=eps_list, K_factors=K_eps,
                                       R=R_writers, n_repeats=n_runs, dp=dp_sweep, seed=seed, **dp),
        "NREF": lambda: exp_noise_references(data, writers, lambd_prime=lp, T=T, K_factors=K_eps, R=R_writers,
                                             eps=eps, seed=seed),
        "X2": lambda: exp_heterogeneity(data, writers, cosu_tuning=cosu_tuning, a_list=zipf_a,
                                        max_writers=max_writers, K_factors=K_groups, R=R_orgs, eps=eps,
                                        n_repeats=n_runs, seed=seed, **dp),
        "X3": lambda: exp_eps_on_demand(data, writers, cosu_tuning=cosu_tuning, eps_levels=eps_levels,
                                        probs=eps_probs, K_factor=K_levels, R=R_writers, n_repeats=n_runs,
                                        seed=seed, **dp),
        "A1_check": lambda: exp_calibration_check(n_trials=calibration_trials),
        "A1_profiles": lambda: exp_sigma_profiles(data, writers, lambd_prime=lp, T=T, R=R_orgs, eps=eps,
                                                  max_writers=max_writers),
        "A2": lambda: exp_excess_bound(data, writers, lambd_prime=lp, T=T, a=3.0, max_writers=max_writers,
                                       K_factor=1.0, R=R_orgs, every=max(1, R_orgs // 12), eps=eps,
                                       n_repeats=n_runs, seed=seed),
        "A3": lambda: exp_group_deletion_baselines(data, writers, lambd_prime=lp, T=T, R_records=R_records,
                                                   R_groups=R_groups, K_records=K_records, K_groups=K_baselines,
                                                   eps=eps, budget_factor=budget_factor, n_repeats=n_runs,
                                                   seed=seed),
        "S0": lambda: exp_training_noise(data, writers, lambd_prime=lp, T=T, R=R_noise, K_factors=K_noise,
                                         eps=eps, n_repeats=n_runs, seed=seed),
    }


SMOKE_SETTINGS = dict(n_runs=2, R_writers=15, R_orgs=12, zipf_a=(3.0, 2.0), mia_writers=60, mia_runs=64,
                      mia_parts=(1, 4), mia_late_before=3, R_records=20, R_groups=5, R_noise=10,
                      calibration_trials=10, dp_lambdas=(0.01, 0.1), dp_seeds=1)
SMOKE_TUNING = dict(lambdas=(0.003, 0.01, 0.03), K_ref=10, R=10, n_seeds=2)


@dataclass
class Config:
    out_dir: str = "./results"
    fig_dir: str = "./figs2"
    cache_dir: str = "./cache"
    feature_mode: str = "imagenet_resnet18_layer2"
    smoke: bool = False
    device: str = "auto"
    seed: int = 0
    eps: float = 0.5
    n_runs: int = 5
    K_ref: int = 50
    max_writers: int = 3
    run: Tuple[str, ...] = ("MIA", "MIA_late", "X1", "E1", "NREF", "X2", "X3", "A1_check", "A1_profiles", "A2",
                            "A3", "S0")


def load_data(cfg: Config) -> Tuple[Data, List[np.ndarray]]:
    dev = get_device(cfg.device)
    if cfg.smoke:
        d, w = make_synthetic_data(seed=cfg.seed)
    else:
        d, w = load_femnist(cfg.cache_dir, seed=cfg.seed, device=dev, feature_mode=cfg.feature_mode)
    return d.to(dev), w


def run_all(cfg: Config) -> Dict:
    """Same pipeline as the notebook: speed, selection of lambda', planning, experiments, figures, report."""
    suffix = "" if cfg.feature_mode == "imagenet_resnet18_layer2" else f"_{cfg.feature_mode}"
    fig_dir = cfg.fig_dir if not suffix else os.path.join(cfg.fig_dir, cfg.feature_mode)
    ensure_dir(cfg.out_dir); ensure_dir(fig_dir); set_seed(cfg.seed)
    data, writers = load_data(cfg)
    path = os.path.join(cfg.out_dir, f"all_results{suffix}.pt")
    res: Dict = {}
    benchmark(data)
    tune = dict(SMOKE_TUNING) if cfg.smoke else dict(K_ref=cfg.K_ref)
    res["cosu_tuning"] = tune_cosu(data, writers, eps=cfg.eps, seed=cfg.seed, **tune)
    lp, T = res["cosu_tuning"]["best"]["lambd_prime"], res["cosu_tuning"]["best"]["T"]
    res["SENS"] = exp_noise_sensitivity(data, lambd_prime=lp, T=T)
    settings = dict(SMOKE_SETTINGS) if cfg.smoke else dict(n_runs=cfg.n_runs)
    settings.update(eps=cfg.eps, max_writers=cfg.max_writers, seed=cfg.seed)
    exps = {k: v for k, v in paper_experiments(data, writers, res["cosu_tuning"], **settings).items() if k in cfg.run}
    plan(exps)
    for name, fn in exps.items():
        print(f"[{name}] ...", flush=True)
        res[name] = fn()
        print(f"[{name}] {_fmt_time(res[name].get('seconds', 0.0))}", flush=True)
        torch.save(res, path)
    if plt is not None:
        plot_lambda_selection(res["cosu_tuning"], fig_dir)
        for key, fn in (("MIA", plot_mia), ("X2", plot_heterogeneity), ("A1_profiles", plot_sigma_profiles),
                        ("A2", plot_excess_bound), ("A3", plot_baselines)):
            if key in res:
                fn(res[key], fig_dir)
        if "X1" in res:
            plot_writers(res["X1"], fig_dir); plot_diag(res["X1"], fig_dir)
            if "E1" in res and "NREF" in res:
                plot_tradeoff(res["X1"], res["E1"], res["NREF"], fig_dir)
    res.update(config=asdict(cfg), result_path=path, fig_dir=fig_dir)
    torch.save(res, path)
    paper_report_from_results(res, data, writers, save_to=os.path.join(cfg.out_dir, f"paper_numbers{suffix}.txt"))
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="tiny synthetic run (minutes)")
    ap.add_argument("--run", default=",".join(Config.run))
    ap.add_argument("--out", default="./results")
    ap.add_argument("--figs", default="./figs2")
    ap.add_argument("--cache", default="./cache")
    ap.add_argument("--features", default="imagenet_resnet18_layer2",
                    choices=("raw", "hog", "hog_fine", "imagenet_resnet18_layer1", "imagenet_resnet18_layer2",
                             "imagenet_resnet18", "imagenet_resnet18_nopca"))
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    run_all(Config(out_dir=a.out, fig_dir=a.figs, cache_dir=a.cache, smoke=a.smoke, run=tuple(a.run.split(",")),
                   n_runs=a.runs, device=a.device, feature_mode=a.features))
