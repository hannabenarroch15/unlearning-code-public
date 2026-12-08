"""
pilu_experiments.py
====================

Reproduce the figures and tables of
"Certified Per-Instance Unlearning Using Individual Sensitivity Bounds" (PILU).

Usage
-----
    python pilu_experiments.py                       # everything
    python pilu_experiments.py --figs fig3b fig9 fig6
    python pilu_experiments.py --smoke               # synthetic data, tiny settings:
                                                      # checks the whole pipeline in minutes

"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
import warnings
# DINOv2 (torch.hub) warns that xFormers is missing: harmless (standard PyTorch attention
# is used), but the message prints the local torch.hub cache path.
warnings.filterwarnings("ignore", message="xFormers is not available")
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import torch

import matplotlib
if "ipykernel" not in sys.modules:          # headless when run as a script
    matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import utils        # noqa: E402
import batch        # noqa: E402
import plots        # noqa: E402
import base         # noqa: E402
import benchmark    # noqa: E402


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class Config:
    # ---- paths ----
    mat_path: str = "nyu_depth_v2_labeled.mat"          # only needed for the first run (or env PILU_NYU_MAT)
    cache_path: str = "cache/nyu_dinov2_200img.npz"     # relative to this script's folder
    out_dir: str = "figures"
    device: str = "auto"                                # "auto", "cpu", "cuda", "mps"
    seed: int = 0

    # ---- data (Appendix I.2) ----
    n_train: int = 150
    n_val: int = 25
    n_test: int = 25
    backbone: str = "dinov2_vitb14"
    img_size: int = 224
    extract_batch: int = 8
    min_valid_ratio_image: float = 0.7
    min_valid_ratio_patch: float = 0.3

    # ---- model and certificate (Section 5) ----
    lam_over_n: float = 0.1             # lambda = 0.1 n, selected in Table 2
    sigma_learn: float = 0.1
    T: int = 800
    K: int = 80
    eps_list: list = field(default_factory=lambda: list(np.geomspace(0.1, 10.0, 10)))
    n_trials: int = 10
    m_convention: str = "lambda"      

    # ---- representative points (Appendix I.2) ----
    indices: list = field(default_factory=lambda: [30170, 18625, 1873, 35054, 15032])
    full_range_indices: list = field(default_factory=lambda: [30170, 25416, 17214, 32745, 27176])
    grad_norm_threshold: float = 60.0
    selection_quantiles: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)
    recompute_indices: bool = False     # True: use the recomputed indices instead of `indices`

    # ---- Table 2 ----
    lam_validation_grid: list = field(default_factory=lambda: list(10.0 ** np.arange(-6, 2)))

    # ---- Fig. 3a ----
    traj_seeds: int = 40
    traj_max_plot: int = 10

    # ---- Fig. 4 ----
    K_list: list = field(default_factory=lambda: [10, 20, 50, 80, 130, 200])
    T_list: list = field(default_factory=lambda: [20, 50, 100, 200, 300, 500, 1000])
    eps_ablation: float = 1.0
    n_trials_K: int = 10
    n_trials_T: int = 10

    # ---- Fig. 5 ----
    clip_C: float = 42.0

    # ---- Fig. 6 / Table 1 ----
    batch_sizes: tuple = (256, 512, 1024, 2048)
    # Learning horizons in epochs, as reported in the paper (T_updates = epochs * n_b):
    batch_T_epochs: dict = field(default_factory=lambda: {256: 166, 512: 151, 1024: 146, 2048: 143})
    # Set a value here to replay that search instead of fixing the epochs.
    batch_target_test_rmse: float | None = None

    minibatch_eta: str = "full"

    # ---- Fig. 10 / Table 3 ----
    guo_T_list: list = field(default_factory=lambda: [100, 200, 500, 1000, 2000, 5000, 10000, 20000])
    sigma_guo: float = 0.5
    sigma_pilu_guo: float = 0.5
    K_guo: int = 1
    guo_index_pos: int = 4              # Table 3 is computed for indices[4]

    # ---- plotting ----
    show: bool = False                  # also display figures (notebook)
    formats: tuple = ("png", "pdf")

    # ---- Fig. 11 / Tables 4, 5: gain distribution over all NYU points (Theorem 4.3) ----
    gain_eps: list = field(default_factory=lambda: [0.1, 0.5, 1.0])
    gain_chunk: int = 2048              # points processed at once (memory ~ chunk * T * 8 bytes * 4)
    gain_validate_mc: bool = True       # Monte Carlo check of the closed-form RMSE prediction
    gain_mc_eps: list = field(default_factory=lambda: [0.1, 1.0])
    gain_mc_trials: int = 5

    # ---- Figs. 12-14 / Tables 6-9: CIFAR-10 softmax regression, Theorem 4.2 ----
    cifar_root: str = "data"
    cifar_cache_path: str = "cache/cifar10_dinov2_vitb14_cls.npz"
    cifar_backbone: str = "dinov2_vitb14"
    cifar_extract_batch: int = 64
    cifar_n_val: int = 5000             # taken from the 50k training images
    cifar_n_train: int | None = 20000   # training images used (None: all remaining 45k images)
    cifar_T: int = 1000
    cifar_K: int = 100
    cifar_lam_grid: list = field(default_factory=lambda: [1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    cifar_lam_over_n: float | None = None   # None: chosen on the validation images
    cifar_eps_list: list = field(default_factory=lambda: list(np.geomspace(0.1, 10.0, 11)))   # contains 1
    cifar_n_trials: int = 20            # noise draws per noise level (all advanced together)
    # Representative points: quantiles of N_i. Half of the points need a noise level more
    # than 100 times below the uniform one, so the quantiles are taken in the upper half.
    cifar_quantiles: tuple = (0.5, 0.75, 0.9, 0.95, 0.99)
    cifar_sigma_grid: int = 24          # noise levels of the accuracy-versus-sigma curve (0: skip)
    cifar_pop_eps: list = field(default_factory=lambda: [0.1, 1.0, 10.0])   # all-points summary
    # Retraining check (one retraining per point; (): skip), in addition to cifar_quantiles
    cifar_tight_quantiles: tuple = (0.0, 0.25, 1.0)
    cifar_resume: bool = False          # save finished jobs, so that an interrupted run resumes


def smoke_config() -> Config:
    """Tiny settings on synthetic data: checks every call in a few minutes."""
    cfg = Config()
    cfg.out_dir = "figures_smoke"
    cfg.device = "cpu"
    cfg.T, cfg.K = 40, 5
    cfg.eps_list = [0.5, 1.0, 5.0]
    cfg.n_trials = 2
    cfg.indices = [3, 17, 40, 61, 90]
    cfg.full_range_indices = [5, 20, 44, 70, 101]
    cfg.traj_seeds, cfg.traj_max_plot = 3, 3
    cfg.K_list, cfg.T_list = [2, 5], [10, 40]
    cfg.n_trials_K = cfg.n_trials_T = 2
    cfg.clip_C = 5.0
    cfg.batch_sizes = (16, 32)
    cfg.batch_T_epochs = {16: 3, 32: 3}
    cfg.guo_T_list = [10, 20, 40]
    cfg.gain_chunk = 50
    cfg.gain_mc_trials = 2
    cfg.cifar_T, cfg.cifar_K = 60, 10
    cfg.cifar_lam_grid = [1e-2, 1e-1]
    cfg.cifar_eps_list = [0.5, 1.0, 5.0]
    cfg.cifar_n_trials = 2
    cfg.cifar_sigma_grid = 5
    cfg.cifar_pop_eps = [0.5, 5.0]
    cfg.cifar_tight_quantiles = (0.0, 1.0)
    return cfg


def resolve_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_style():
    """Matplotlib style of the notebook (cell 32)."""
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm", "mathtext.rm": "serif",
        "font.size": 18, "axes.titlesize": 24, "axes.labelsize": 24,
        "xtick.labelsize": 20, "ytick.labelsize": 20,
        "legend.fontsize": 20, "legend.title_fontsize": 20,
    })


# =============================================================================
# Saving figures produced by the project functions
# =============================================================================

CS_FAILURES: list = []


def _record_cs_failure(cs_feasibility, s_i, T, K, c, title_prefix):
    """Replaces plots._plot_cs_feasibility_failure: record instead of plotting.

    A failure means the closed-form certificate used by the code is NOT valid for
    that request (the code does not fall back to the QP of Appendix C.4).
    """
    if cs_feasibility[0]:
        return
    CS_FAILURES.append({"where": str(title_prefix), "T": int(T), "K": int(K), "c": float(c),
                        "min_z": float(cs_feasibility[4])})
    _warn(f"Cauchy-Schwarz allocation infeasible ({title_prefix}): "
                  "the closed-form certificate is not valid here.")


plots._plot_cs_feasibility_failure = _record_cs_failure
base._plot_cs_feasibility_failure = _record_cs_failure


class FigureSaver:
    """Intercepts plt.show() inside the project functions and saves each figure.

    Figures are named in the order in which the function shows them. Extra
    figures beyond `names` are saved with an `_extra<k>` suffix.
    """

    def __init__(self, out_dir, names, show=False, formats=("png", "pdf")):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.names = list(names)
        self.show = show
        self.formats = formats
        self.saved = []

    def __enter__(self):
        self._orig_show = plt.show
        self._k = 0

        def _show(*args, **kwargs):          # plain function: matplotlib sets attributes on plt.show
            return self._save(*args, **kwargs)

        plt.show = _show
        return self

    def _save(self, *args, **kwargs):
        fig = plt.gcf()
        if self._k < len(self.names):
            name = self.names[self._k]
        else:
            name = f"{self.names[-1] if self.names else 'figure'}_extra{self._k}"
        for fmt in self.formats:
            fig.savefig(self.out_dir / f"{name}.{fmt}", bbox_inches="tight")
        self.saved.append(name)
        self._k += 1
        if self.show:
            self._orig_show(*args, **kwargs)
        plt.close(fig)

    def __exit__(self, *exc):
        plt.show = self._orig_show
        if self.saved:
            print("  saved:", ", ".join(self.saved))
        return False


def save_results(cfg: Config, name: str, obj):
    path = Path(cfg.out_dir) / "results" / f"{name}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def write_text(cfg: Config, name: str, text: str):
    path = Path(cfg.out_dir) / "tables" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(text)


# =============================================================================
# Data: NYU-Depth V2 -> DINOv2 patch tokens (port of notebook cell 2)
# =============================================================================

def _valid_mask_and_ratio(arr):
    arr = np.asarray(arr, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > 0)
    return valid, float(valid.mean())


def _resize_depth_and_mask(depth_arr, out_h, out_w):
    import torch.nn.functional as F
    depth_arr = np.asarray(depth_arr, dtype=np.float32)
    valid = np.isfinite(depth_arr) & (depth_arr > 0)
    depth_clean = depth_arr.copy()
    depth_clean[~valid] = 0.0
    d = torch.from_numpy(depth_clean)[None, None]
    m = torch.from_numpy(valid.astype(np.float32))[None, None]
    d_res = F.interpolate(d, size=(out_h, out_w), mode="bilinear", align_corners=False)
    m_res = F.interpolate(m, size=(out_h, out_w), mode="nearest")
    return d_res[0, 0].numpy().astype(np.float32), (m_res[0, 0].numpy() > 0.5)


def _patch_targets(depth_arr, gh, gw, out_h, out_w, min_valid_ratio_patch):
    depth_res, mask_res = _resize_depth_and_mask(depth_arr, out_h, out_w)
    ph, pw = out_h // gh, out_w // gw
    ys = np.full(gh * gw, np.nan, dtype=np.float32)
    ms = np.zeros(gh * gw, dtype=bool)
    for idx in range(gh * gw):
        i, j = divmod(idx, gw)
        patch_d = depth_res[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
        patch_m = mask_res[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
        if float(patch_m.mean()) < min_valid_ratio_patch:
            continue
        vals = patch_d[patch_m]
        if vals.size == 0:
            continue
        y = float(np.median(vals))
        if np.isfinite(y) and y > 0:
            ys[idx], ms[idx] = y, True
    return ys, ms


def extract_nyu_features(cfg: Config, device: str) -> dict:
    """Extract DINOv2 patch + class tokens for the first n_train+n_val+n_test valid images."""
    import h5py
    from PIL import Image
    from torchvision import transforms

    H = W = cfg.img_size
    tfm = transforms.Compose([
        transforms.Resize((H, W)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    net = torch.hub.load("facebookresearch/dinov2", cfg.backbone, verbose=False).eval().to(device)
    with torch.inference_mode():
        out = net.forward_features(torch.randn(1, 3, H, W, device=device))
    n_patches = out["x_norm_patchtokens"].shape[1]
    gh = gw = int(round(math.sqrt(n_patches)))

    with h5py.File(cfg.mat_path, "r") as f:
        images = np.array(f["images"])
        depths = np.array(f["depths"])
    images = np.transpose(images, (0, 2, 3, 1)) if images.shape[1] == 3 else np.transpose(images, (3, 0, 1, 2))
    depths = np.transpose(depths, (2, 0, 1)) if depths.shape[-1] == images.shape[0] else depths
    images = np.rot90(images.astype(np.uint8), k=-1, axes=(1, 2)).copy()
    depths = np.rot90(depths.astype(np.float32), k=-1, axes=(1, 2)).copy()

    n_keep = cfg.n_train + cfg.n_val + cfg.n_test
    X_list, Y_list, M_list, IMG_list = [], [], [], []
    buf_x, buf_meta = [], []

    def flush():
        if not buf_x:
            return
        with torch.inference_mode():
            o = net.forward_features(torch.stack(buf_x, 0).to(device))
            cls = o["x_norm_clstoken"].float()
            pt = o["x_norm_patchtokens"].float()
            feats = torch.cat([pt, cls.unsqueeze(1).expand(-1, pt.shape[1], -1)], dim=-1)
        feats = feats.cpu().numpy().astype(np.float32)
        for b, (ys, ms, img_u8) in enumerate(buf_meta):
            X_list.append(feats[b]); Y_list.append(ys[:, None]); M_list.append(ms); IMG_list.append(img_u8)
        buf_x.clear(); buf_meta.clear()

    for k in range(images.shape[0]):
        if len(X_list) + len(buf_x) >= n_keep:
            break
        _, vr = _valid_mask_and_ratio(depths[k])
        if vr < cfg.min_valid_ratio_image:
            continue
        ys, ms = _patch_targets(depths[k], gh, gw, H, W, cfg.min_valid_ratio_patch)
        if ms.sum() == 0:
            continue
        img = Image.fromarray(images[k]).convert("RGB")
        buf_x.append(tfm(img))
        buf_meta.append((ys, ms, np.asarray(img.resize((W, H)), dtype=np.uint8)))
        if len(buf_x) == cfg.extract_batch:
            flush()
    flush()

    return {
        "Ximg_raw": np.stack(X_list)[:n_keep], "Yimg_raw": np.stack(Y_list)[:n_keep],
        "Mimg_raw": np.stack(M_list)[:n_keep], "IMG_u8": np.stack(IMG_list)[:n_keep],
        "gh": gh, "gw": gw,
    }


def synthetic_features(cfg: Config) -> dict:
    """Small synthetic stand-in with the same structure (for --smoke)."""
    rng = np.random.default_rng(cfg.seed)
    n_img, gh, gw, D = cfg.n_train + cfg.n_val + cfg.n_test, 4, 4, 23
    P = gh * gw
    Ximg = rng.normal(size=(n_img, P, D)).astype(np.float32)
    w_true = rng.normal(size=(D,)).astype(np.float32) / np.sqrt(D)
    Yimg = (2.5 + Ximg @ w_true + 0.3 * rng.normal(size=(n_img, P))).astype(np.float32)[..., None]
    Yimg = np.clip(Yimg, 0.7, 9.9)
    Mimg = np.ones((n_img, P), dtype=bool)
    IMG = rng.integers(0, 255, size=(n_img, 32, 32, 3), dtype=np.uint8)
    return {"Ximg_raw": Ximg, "Yimg_raw": Yimg, "Mimg_raw": Mimg, "IMG_u8": IMG, "gh": gh, "gw": gw}


def _resolve(path) -> Path:
    """Relative paths are taken relative to the folder of this script, not the working
    directory, so the caches are found whatever the folder you launch from."""
    p = Path(os.path.expanduser(str(path)))
    return p if p.is_absolute() else HERE / p


def _disp(path) -> str:
    """Path shown in logs: relative to the script folder or the working directory,
    never absolute, so that notebook outputs do not reveal local user paths."""
    p = Path(path)
    for root in (HERE, Path.cwd()):
        try:
            return str(p.resolve().relative_to(root.resolve()))
        except ValueError:
            pass
    return p.name


def _warn(msg: str):
    """Printed warning (warnings.warn would show the absolute path of this file)."""
    print(f"WARNING: {msg}", file=sys.stderr)


def _find_mat(cfg: Config):
    """Look for the NYU .mat: env var PILU_NYU_MAT, cfg.mat_path (cwd), then the script folder."""
    cands = []
    if os.environ.get("PILU_NYU_MAT"):
        cands.append(Path(os.path.expanduser(os.environ["PILU_NYU_MAT"])))
    p = Path(os.path.expanduser(str(cfg.mat_path)))
    cands += [p] if p.is_absolute() else [Path.cwd() / p, HERE / p]
    return next((c for c in cands if c.exists()), None)


def _load_cache(path: Path, meta: dict):
    """Return the cached arrays if the cache exists and was built with the same settings."""
    if not path.exists():
        return None
    z = dict(np.load(path, allow_pickle=False))
    stored = json.loads(str(z.pop("meta"))) if "meta" in z else None
    if stored is not None and stored != meta:
        _warn(f"cache {_disp(path)} was built with {stored}, current settings {meta}: re-extracting")
        return None
    return z


def load_data(cfg: Config, device: str, smoke: bool = False) -> dict:
    """Train/val/test split by images, X standardized with train statistics + bias,
    y kept in meters (as in notebook cell 2)."""
    if smoke:
        cfg.n_train, cfg.n_val, cfg.n_test = 8, 2, 2
        raw = synthetic_features(cfg)
    else:
        cache = _resolve(cfg.cache_path)
        meta = {"backbone": cfg.backbone, "img_size": cfg.img_size,
                "n_images": cfg.n_train + cfg.n_val + cfg.n_test,
                "min_valid_ratio_image": cfg.min_valid_ratio_image,
                "min_valid_ratio_patch": cfg.min_valid_ratio_patch}
        raw = _load_cache(cache, meta)
        if raw is not None:
            print(f"NYU features loaded from cache {_disp(cache)} (the .mat is not needed)")
        else:
            mat = _find_mat(cfg)
            if mat is None:
                raise FileNotFoundError(
                    f"No feature cache at {_disp(cache)} and NYU file '{cfg.mat_path}' not found.\n"
                    "Give its location once, e.g. cfg.mat_path = '/path/to/nyu_depth_v2_labeled.mat' "
                    "(notebook), --mat /path/to/... (script) or the environment variable PILU_NYU_MAT. "
                    f"The features are then cached in {_disp(cache)} and later runs no longer need the .mat.")
            cfg.mat_path = str(mat)
            print(f"extracting DINOv2 features from {_disp(mat)} (first run only)...")
            raw = extract_nyu_features(cfg, device)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, **raw, meta=json.dumps(meta))
            print(f"NYU features cached in {_disp(cache)}: later runs load them directly")
        raw["gh"], raw["gw"] = int(raw["gh"]), int(raw["gw"])

    a, b, c = cfg.n_train, cfg.n_train + cfg.n_val, cfg.n_train + cfg.n_val + cfg.n_test
    splits = {"tr": slice(0, a), "va": slice(a, b), "te": slice(b, c)}
    Ximg, Yimg, Mimg = raw["Ximg_raw"], raw["Yimg_raw"], raw["Mimg_raw"]
    D_in = Ximg.shape[-1]

    flat = {}
    for s, sl in splits.items():
        m = Mimg[sl].reshape(-1)
        flat[s] = (Ximg[sl].reshape(-1, D_in)[m], Yimg[sl].reshape(-1, 1)[m])

    x_mean = flat["tr"][0].mean(axis=0, keepdims=True)
    x_std = np.clip(flat["tr"][0].std(axis=0, keepdims=True), 1e-8, None)

    def prep(X):
        Xs = (X - x_mean.reshape(-1)) / x_std.reshape(-1)
        return np.concatenate([Xs, np.ones((*Xs.shape[:-1], 1), dtype=np.float32)], axis=-1).astype(np.float32)

    out = {"gh": raw["gh"], "gw": raw["gw"], "device": device}
    for s in splits:
        out[f"X{s}_t"] = torch.from_numpy(prep(flat[s][0])).to(device)
        out[f"Y{s}_t"] = torch.from_numpy(flat[s][1].astype(np.float32)).to(device)
    out["Ximg_tr"] = prep(Ximg[splits["tr"]])                  # (N_img, P, p) for Fig. 7
    out["Yimg_tr"] = Yimg[splits["tr"]]
    out["Mimg_tr"] = Mimg[splits["tr"]]
    out["IMG_tr"] = raw["IMG_u8"][splits["tr"]]
    out["n"], out["p"] = out["Xtr_t"].shape
    out["d"] = 1
    print(f"data: n={out['n']} train patches, p={out['p']}, "
          f"val={out['Xva_t'].shape[0]}, test={out['Xte_t'].shape[0]}")
    return out


def step_size_and_m(X_t, lam, m_convention="lambda"):
    """eta = 1/L with L = lambda_max(X^T X) + lambda (as in the notebook)."""
    sv = torch.linalg.svdvals(X_t.detach().cpu().float())
    lam_max, lam_min = float(sv.max() ** 2), float(sv.min() ** 2)
    eta = 1.0 / (lam_max + lam)
    m = lam if m_convention == "lambda" else lam_min + lam
    return eta, m, lam_max


# =============================================================================
# Context shared by all figures
# =============================================================================

class Ctx:
    """Data + derived constants used by every figure."""

    def __init__(self, cfg: Config, data: dict, smoke: bool = False):
        self.cfg = cfg
        self.smoke = smoke
        self.data = data
        self.device = data["device"]
        self.n, self.p, self.d = data["n"], data["p"], data["d"]
        self.lam = cfg.lam_over_n * self.n
        self.eta, self.m, self.lam_max = step_size_and_m(data["Xtr_t"], self.lam, cfg.m_convention)
        self.c = 1.0 - self.eta * self.m
        self.indices = list(cfg.indices)
        print(f"lambda = {self.lam:.6g}, lambda_max(X^T X) = {self.lam_max:.6g}, "
              f"eta = {self.eta:.4e}, m = {self.m:.6g}, c = {self.c:.8f}, "
              f"eta*lambda*T = {self.eta * self.lam * cfg.T:.3f}")

    @property
    def Xtr(self):
        return self.data["Xtr_t"]

    @property
    def Ytr(self):
        return self.data["Ytr_t"]

    @property
    def Xte(self):
        return self.data["Xte_t"]

    @property
    def Yte(self):
        return self.data["Yte_t"]

    def w0(self):
        return torch.zeros(self.p, self.d, device=self.device)

    def saver(self, names):
        return FigureSaver(self.cfg.out_dir, names, show=self.cfg.show, formats=self.cfg.formats)


def _seed(s):
    torch.manual_seed(s)
    np.random.seed(s)


# =============================================================================
# Tables 2 and 1
# =============================================================================

def table2_lambda_validation(ctx: Ctx):
    """Table 2: exact ridge minimizer for lambda in {1e-6,...,10} x n, on validation images."""
    import pandas as pd
    Xtr = ctx.Xtr.detach().cpu().double()
    Ytr = ctx.Ytr.detach().cpu().double()
    Xva = ctx.data["Xva_t"].detach().cpu().double()
    Yva = ctx.data["Yva_t"].detach().cpu().double()
    n, p = Xtr.shape
    XtX, Xty, I = Xtr.T @ Xtr, Xtr.T @ Ytr, torch.eye(p, dtype=torch.float64)

    def rmse(W, X, Y):
        return float((X @ W - Y).pow(2).sum(dim=1).mean().sqrt())

    rows = []
    for r in ctx.cfg.lam_validation_grid:
        lam = float(r * n)
        W = torch.linalg.solve(XtX + lam * I, Xty)
        rows.append({"lambda/n": r, "lambda": lam,
                     "train_rmse": rmse(W, Xtr, Ytr), "val_rmse": rmse(W, Xva, Yva)})
    df = pd.DataFrame(rows)
    best = df.loc[df["val_rmse"].idxmin()]
    print(df.to_string(index=False))
    print(f"best lambda/n = {best['lambda/n']:.3g} (val RMSE {best['val_rmse']:.4f} m); "
          f"config uses lambda/n = {ctx.cfg.lam_over_n}")

    def fr(r):
        e = int(round(np.log10(r)))
        return "$1$" if e == 0 else ("$10$" if e == 1 else f"$10^{{{e}}}$")

    def fl(lam):
        return f"${lam:,.0f}$".replace(",", r"\,") if lam >= 1e4 else f"${lam:.4g}$"

    lines = []
    for _, row in df.iterrows():
        val = f"{row['val_rmse']:.3f}"
        if row["lambda"] == best["lambda"]:
            val = r"\mathbf{" + val + "}"
        lines.append(f"{fr(row['lambda/n'])} & {fl(row['lambda'])} & "
                     f"${row['train_rmse']:.3f}$ & ${val}$ \\\\")
    write_text(ctx.cfg, "table2_lambda_validation.tex", "\n".join(lines))
    save_results(ctx.cfg, "table2_lambda_validation", df)
    return df


def table1_minibatch_cost(ctx: Ctx, T_updates: dict):
    """Table 1: processed examples b*T and b*K (full batch: n*T, n*K)."""
    K = ctx.cfg.K
    lines = []
    rows = [(b, T_updates[b]) for b in sorted(T_updates)] + [("n", ctx.cfg.T)]
    for b, T in rows:
        bb = ctx.n if b == "n" else int(b)
        fmt = lambda v: f"${v:,}$".replace(",", r"\,")
        lines.append(f"${b}$ & {fmt(T)} & {fmt(bb * T)} & {K} & {fmt(bb * K)} & {fmt(bb * (T + K))} \\\\")
    write_text(ctx.cfg, "table1_minibatch_cost.tex", "\n".join(lines))


# =============================================================================
# Representative points
# =============================================================================

@torch.no_grad()
def select_representative_indices(ctx: Ctx):
    """Average per-sample gradient norm ||x_i|| ||r_i|| over the noisy iterates
    w_1..w_T (as in base.train_langevin), threshold, then empirical quantiles."""
    cfg = ctx.cfg
    _seed(cfg.seed)
    X, Y = ctx.Xtr.float(), ctx.Ytr.float()
    weights = torch.ones(ctx.n, device=ctx.device)
    x_norm = torch.linalg.vector_norm(X, dim=1)
    w = ctx.w0()
    acc = torch.zeros(ctx.n, device=ctx.device)
    for _ in range(cfg.T):
        w, _ = utils.langevin_step_weighted(w, X, Y, weights, ctx.lam, cfg.sigma_learn, ctx.eta,
                                            task="regression")
        acc += x_norm * torch.linalg.vector_norm(X @ w - Y, dim=1)
    norms = (acc / cfg.T).cpu().numpy()

    valid = np.where(norms <= cfg.grad_norm_threshold)[0]
    order = valid[np.argsort(norms[valid])]
    sel = [int(order[int(q * (len(order) - 1))]) for q in cfg.selection_quantiles]
    full_order = np.argsort(norms)
    sel_full = [int(full_order[int(q * (len(full_order) - 1))]) for q in (0, .25, .5, .75, 1.0)]

    print(f"average gradient norm: min {norms.min():.3g}, max {norms.max():.3g}; "
          f"{len(valid)} points <= {cfg.grad_norm_threshold} ({100 * len(valid) / ctx.n:.1f}%)")
    print("selected (truncated set, quantiles", cfg.selection_quantiles, "):", sel)
    print("config indices                                   :", cfg.indices)
    print("full-range quantiles (0,.25,.5,.75,1)            :", sel_full)
    if sel != list(cfg.indices):
        print("NOTE: recomputed indices differ from the configured ones (the average is taken "
              "over a noisy trajectory, so the ranking depends on the seed).")
    save_results(cfg, "representative_indices",
                 {"norms": norms, "selected": sel, "selected_full_range": sel_full})
    if cfg.recompute_indices:
        ctx.indices = sel
    return sel, norms


# =============================================================================
# Figures 2 and 7 (patches)
# =============================================================================

def _flat_to_image_patch(ctx: Ctx, flat_idx):
    mask = ctx.data["Mimg_tr"]
    P = mask.shape[1]
    pos = int(np.flatnonzero(mask.reshape(-1))[int(flat_idx)])
    img, patch = divmod(pos, P)
    r, c = divmod(patch, ctx.data["gw"])
    return img, patch, r, c


def fig2_patches(ctx: Ctx):
    """Fig. 2: RGB images with the selected patch in red (notebook cell 31)."""
    gh, gw = ctx.data["gh"], ctx.data["gw"]
    IMG = ctx.data["IMG_tr"]
    ph, pw = IMG.shape[1] // gh, IMG.shape[2] // gw
    idxs = ctx.indices
    with ctx.saver(["fig2_representative_patches"]):
        fig, axes = plt.subplots(1, len(idxs), figsize=(1.6 * len(idxs), 2.2))
        for ax, idx in zip(np.atleast_1d(axes), idxs):
            img, _, r, c = _flat_to_image_patch(ctx, idx)
            ax.imshow(IMG[img])
            ax.add_patch(plt.Rectangle((c * pw, r * ph), pw, ph, fill=False, lw=2, edgecolor="red"))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"index: {int(idx)}", fontsize=20, pad=6)
        fig.subplots_adjust(wspace=0.05, left=0.02, right=0.98, top=0.82, bottom=0.02)
        plt.show()


@torch.no_grad()
def learned_model(ctx: Ctx, seed=None):
    """theta_T of the noisy learning phase (sigma_learn, T), as used for Fig. 7."""
    _seed(ctx.cfg.seed if seed is None else seed)
    return plots._fullbatch_langevin_learn_state(
        ctx.Xtr, ctx.Ytr, torch.ones(ctx.n, device=ctx.device),
        ctx.lam, ctx.cfg.sigma_learn, ctx.cfg.T, ctx.w0(), ctx.eta, "regression")


def fig7_patch_predictions(ctx: Ctx, w_learned=None):
    """Fig. 7: RGB / ground-truth / predicted 16x16 depth maps (notebook cell 24)."""
    if w_learned is None:
        w_learned = learned_model(ctx)
    gh, gw = ctx.data["gh"], ctx.data["gw"]
    IMG, Mimg = ctx.data["IMG_tr"], ctx.data["Mimg_tr"]
    gt_img = ctx.data["Yimg_tr"][..., 0]
    W = w_learned.detach().cpu().numpy().reshape(-1)
    pred_img = ctx.data["Ximg_tr"] @ W
    ph, pw = IMG.shape[1] // gh, IMG.shape[2] // gw
    idxs = ctx.indices
    ncols = len(idxs)

    with ctx.saver(["fig7_patch_predictions"]):
        fig, axes = plt.subplots(3, ncols, figsize=(2.35 * ncols, 2.6 * 3),
                                 gridspec_kw={"wspace": 0.03, "hspace": 0.18})
        axes = np.asarray(axes).reshape(3, ncols)
        for col, idx in enumerate(idxs):
            img, _, r, c = _flat_to_image_patch(ctx, idx)
            ms = Mimg[img].reshape(gh, gw)
            gt = np.where(ms, gt_img[img].reshape(gh, gw), np.nan)
            pr = np.where(ms, pred_img[img].reshape(gh, gw), np.nan)
            vmin = float(np.nanmin([np.nanmin(gt), np.nanmin(pr)]))
            vmax = float(np.nanmax([np.nanmax(gt), np.nanmax(pr)]))
            gt_val, pr_val = float(gt[r, c]), float(pr[r, c])

            ax = axes[0, col]
            ax.imshow(IMG[img])
            ax.add_patch(plt.Rectangle((c * pw, r * ph), pw, ph, fill=False, lw=2, color="red"))
            ax.set_title(f"index={idx}\nimage={img}, patch=({r},{c})")
            for row, (M, title) in enumerate([(gt, f"Ground truth={gt_val:.3f}"),
                                             (pr, f"Prediction={pr_val:.3f}, "
                                                  f"error={abs(pr_val - gt_val):.3f}")], start=1):
                ax = axes[row, col]
                ax.imshow(M, vmin=vmin, vmax=vmax, cmap="inferno", interpolation="nearest")
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, lw=2, color="red"))
                ax.set_title(title)
            for row in range(3):
                axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
                for s in axes[row, col].spines.values():
                    s.set_visible(False)
        plt.subplots_adjust(wspace=0.03, hspace=0.28)
        plt.show()


# =============================================================================
# Figures 3, 8, 9 (full batch)
# =============================================================================

def fig3a_sensitivity_vs_bound(ctx: Ctx):
    cfg = ctx.cfg
    _seed(cfg.seed)
    with ctx.saver(["fig3a_sensitivity_vs_hp_bound", "fig3a_overflow_rate"]):
        out = plots.plot_empirical_trajectories_vs_hp_bound(
            ctx.Xtr, ctx.Ytr, indices=ctx.indices, w_init=ctx.w0(),
            lambd=ctx.lam, sigma1=cfg.sigma_learn, T=cfg.T, eta=ctx.eta,
            delta_s=1.0 / (2.0 * ctx.n), seeds=tuple(range(cfg.traj_seeds)),
            mode="trajectories", max_traj_per_index=cfg.traj_max_plot,
            alpha_traj=0.15, figsize=(10, 6))
    save_results(cfg, "fig3a", out)
    return out


def _per_index(ctx: Ctx, indices, names, ylogy, batch_size=None, lam=None, eta=None,
               T_opt=None, extra=None):
    cfg = ctx.cfg
    _seed(cfg.seed)
    kwargs = dict(extra or {})
    with ctx.saver(names):
        res = plots.plot_metric_vs_epsilon_per_index(
            ctx.Xtr, ctx.Ytr, ctx.Xte, ctx.Yte,          # metrics on the TEST images
            batch_size, list(indices), cfg.eps_list,
            ctx.device, ctx.p, ctx.d,
            ctx.lam if lam is None else lam,
            ctx.eta if eta is None else eta,
            ctx.m if lam is None else lam,
            T_opt=cfg.T if T_opt is None else T_opt, K_opt=cfg.K,
            sigma_1=cfg.sigma_learn, sigma2=None, n_trials=cfg.n_trials,
            show_progress=True, figsize=(10, 6), task="regression",
            xlogy=True, ylogy=ylogy, sigma_norm_by_epsmax=False, **kwargs)
    return res


def fig3b_fig9_privacy_utility(ctx: Ctx):
    """Fig. 3b (test RMSE vs eps) and Fig. 9 (sigma_unlearn vs eps): one run (cell 37)."""
    res = _per_index(ctx, ctx.indices, ["fig3b_privacy_utility", "fig9_sigma_unlearn"], ylogy=False)
    save_results(ctx.cfg, "fig3b_fig9", res)
    S = np.array([res[i]["sigma2_mean"] for i in ctx.indices])
    ratio = S.max(axis=0) / np.maximum(S.min(axis=0), 1e-300)
    print("sigma_unlearn max/min ratio per eps:",
          ", ".join(f"{e:.3g}: {r:.2f}" for e, r in zip(ctx.cfg.eps_list, ratio)))
    return res


def fig8_full_range(ctx: Ctx):
    """Fig. 8: same experiment on full-range indices, log-log (cell 35)."""
    res = _per_index(ctx, ctx.cfg.full_range_indices,
                     ["fig8a_rmse_loglog", "fig8b_sigma_loglog"], ylogy=True)
    save_results(ctx.cfg, "fig8", res)
    return res


# =============================================================================
# Figure 4 (ablations)
# =============================================================================

def fig4a_ablation_K(ctx: Ctx):
    cfg = ctx.cfg
    _seed(cfg.seed)
    with ctx.saver(["fig4a_ablation_K"]):
        res = plots.plot_ablation_K_fixeps_point_dependent(
            ctx.Xtr, ctx.Ytr, ctx.Xte, ctx.Yte, ctx.indices, cfg.K_list, cfg.eps_ablation,
            ctx.device, ctx.p, ctx.d, ctx.lam, ctx.eta, ctx.m,
            T_opt=cfg.T, sigma_1=cfg.sigma_learn, n_trials_pd=2 * cfg.n_trials_K,
            task="regression",                   # default of the function is "classification"
            figsize=(10, 6), save_dir=None)       # saved by FigureSaver (PNG + PDF)
    save_results(cfg, "fig4a", res)
    return res


def fig4b_ablation_T(ctx: Ctx):
    cfg = ctx.cfg
    _seed(cfg.seed)
    with ctx.saver(["fig4b_ablation_T"]):
        res = plots.plot_ablation_T_fixeps_point_dependent(
            ctx.Xtr, ctx.Ytr, ctx.Xte, ctx.Yte, ctx.indices, cfg.T_list, cfg.K, cfg.eps_ablation,
            ctx.device, ctx.p, ctx.d, ctx.lam, ctx.eta, ctx.m,
            sigma_1=cfg.sigma_learn, sigma2_pd=None, n_trials_pd=cfg.n_trials_T,
            task="regression", figsize=(10, 6), save_dir=None)
    save_results(cfg, "fig4b", res)
    return res


# =============================================================================
# Figure 5 (baselines)
# =============================================================================

def fig5a_vs_langevin(ctx: Ctx):
    cfg = ctx.cfg
    _seed(cfg.seed)
    with ctx.saver(["fig5a_pilu_vs_langevin", "fig5a_sigma"]):
        res = plots.plot_metric_vs_epsilon_clip_uniform_vs_langevin_accounting(
            ctx.Xtr, ctx.Ytr, ctx.Xte, ctx.Yte, ctx.indices, cfg.eps_list,
            ctx.device, ctx.p, ctx.d, ctx.lam, ctx.eta, ctx.m,
            T_opt=cfg.T, K_opt=cfg.K, sigma_1=cfg.sigma_learn, G_clip=cfg.clip_C,
            n_trials=cfg.n_trials, show_progress=True, figsize=(10, 6),
            task="regression", xlogy=True, ylogy=False)
    save_results(cfg, "fig5a", res)
    return res


def fig5b_vs_dpgd(ctx: Ctx):
    cfg = ctx.cfg
    _seed(cfg.seed)
    with ctx.saver(["fig5b_pilu_vs_dpgd"]):
        res = plots.plot_metric_vs_epsilon_pilu_dpgd_comparison(
            ctx.Xtr, ctx.Ytr, ctx.Xte, ctx.Yte, ctx.indices, cfg.eps_list,
            ctx.device, ctx.p, ctx.d, ctx.lam, ctx.eta, ctx.m,
            T_opt=cfg.T, K_opt=cfg.K, sigma_1=cfg.sigma_learn, sigma2_pilu=None,
            G_clip=cfg.clip_C, b=ctx.n, n_trials=cfg.n_trials, show_progress=True,
            figsize=(10, 6), task="regression", xlogy=True, ylogy=False)
    save_results(cfg, "fig5b", res)
    return res


# =============================================================================
# Figure 6 + Table 1 (cyclic mini-batch)
# =============================================================================

def fig6_minibatch(ctx: Ctx):
    cfg = ctx.cfg
    T_updates = {}
    for b in cfg.batch_sizes:
        n_b = math.ceil(ctx.n / b)
        lam_b = cfg.lam_over_n * ctx.n / n_b              # per-batch regularization
        eta_b = None if cfg.minibatch_eta == "batch" else 1.0 / (ctx.lam_max + lam_b)
        extra = {}
        if cfg.batch_target_test_rmse is not None:
            extra = {"batch_target_test_rmse": cfg.batch_target_test_rmse}
        print(f"\n--- b={b}: n_b={n_b}, lambda_b={lam_b:.4g}, "
              f"eta={'1/L_max (batch)' if eta_b is None else f'{eta_b:.4e}'}, "
              f"T_epochs={cfg.batch_T_epochs[b]}")
        res = _per_index(ctx, ctx.indices,
                         [f"fig6_b{b}_privacy_utility", f"fig6_b{b}_sigma"], ylogy=False,
                         batch_size=b, lam=lam_b, eta=eta_b,
                         T_opt=cfg.batch_T_epochs[b], extra=extra)
        save_results(cfg, f"fig6_b{b}", res)
        T_updates[b] = cfg.batch_T_epochs[b] * n_b
    table1_minibatch_cost(ctx, T_updates)
    return T_updates


# =============================================================================
# Figure 10 + Table 3 (Guo et al.)
# =============================================================================

def fig10_vs_guo(ctx: Ctx):
    cfg = ctx.cfg
    lam_guo = ctx.lam / ctx.n
    eta_guo = 1.0 / (ctx.lam_max + lam_guo * ctx.n)       # = eta (same objective scale)
    with ctx.saver(["fig10_pilu_vs_guo"]):
        res = benchmark.plot_epsilon_vs_T_ours_vs_guo(
            Xtr_t=ctx.Xtr, Ytr_t=ctx.Ytr, indices=ctx.indices, T_list=cfg.guo_T_list,
            DEVICE=ctx.device, p=ctx.p, d=ctx.d, lam_ours=ctx.lam, lam_guo=lam_guo,
            eta_ours=ctx.eta, eta_guo=eta_guo, m=ctx.lam,
            sigma1_ours=cfg.sigma_pilu_guo, sigma2_ours=cfg.sigma_pilu_guo,
            sigma_guo=cfg.sigma_guo, K_ours=cfg.K_guo, task="regression",
            seed=cfg.seed, logy=True, title=None)
    save_results(cfg, "fig10", res)
    return res


def table3_guo_residuals(ctx: Ctx):
    cfg = ctx.cfg
    lam_guo = ctx.lam / ctx.n
    eta_guo = 1.0 / (ctx.lam_max + lam_guo * ctx.n)
    idx = ctx.indices[cfg.guo_index_pos]
    with ctx.saver(["table3_guo_residual_curve"]):
        res = benchmark.guo_gradient_curve_vs_T_ridge_sum_like_github(
            X=ctx.Xtr, y=ctx.Ytr, weights=torch.ones(ctx.n, device=ctx.device), i=idx,
            lam=lam_guo, eta=eta_guo, T_max=max(cfg.guo_T_list),
            W_init=torch.zeros(ctx.p, device=ctx.device), std=cfg.sigma_guo,
            seed=cfg.seed, T_values=cfg.guo_T_list, plot=True, semilogy=True, title=None,
            include_clean_parameter_diagnostics=True)
    save_results(cfg, "table3", res)
    no_pert = res.get("grad_norms_after_guo_from_unperturbed_W")
    pert = res["grad_norms_after_guo"]
    lines = [f"${T}$ & ${a:.2f}$ & ${b:.2f}$ \\\\" for T, a, b in zip(res["T_values"], no_pert, pert)]
    write_text(cfg, "table3_guo_residuals.tex", "\n".join(lines))
    return res



# =============================================================================
# Figure 11, Tables 4 and 5: distribution of the per-instance gain over ALL training
# points (NYU-Depth, ridge, Theorem 4.3)
# =============================================================================

from scipy.special import ndtr as _ndtr, ndtri as _ndtri


def folded_normal_quantile(a, alpha, iters=8):
    """t such that P(|Z + a| > t) = alpha, Z ~ N(0, 1) (vectorized Newton, from below).

    Equals sqrt(ncx2.ppf(1 - alpha, df=1, nc=a**2)), i.e. the radius used in
    utils.noncentral_chi_radius for d = 1, up to ~1e-9 relative error.
    """
    a = np.abs(np.asarray(a, dtype=np.float64))
    alpha = np.broadcast_to(np.asarray(alpha, dtype=np.float64), a.shape)
    t = a - _ndtri(alpha)
    for _ in range(iters):
        f = _ndtr(a - t) + _ndtr(-t - a) - alpha
        fp = -(np.exp(-0.5 * (t - a) ** 2) + np.exp(-0.5 * (t + a) ** 2)) / math.sqrt(2.0 * math.pi)
        t = t - f / fp
    return t


def _mu_target(eps, delta):
    return float(utils.epsilon_to_mu(float(eps), float(delta)))


def _ecdf(ax, values, label=None, **kw):
    v = np.sort(np.asarray(values, dtype=float))
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", label=label, **kw)


def per_instance_sigmas_theorem43(ctx: Ctx, eps_list):
    """Vectorized Theorem 4.3 for all n points. Returns a dict of arrays."""
    cfg = ctx.cfg
    n, T, K = ctx.n, cfg.T, cfg.K
    eta, lam, m, sig = ctx.eta, ctx.lam, ctx.m, cfg.sigma_learn
    c = 1.0 - eta * m
    delta = 1.0 / n
    delta_m = delta_s = delta / 2.0
    alpha = delta_s / T

    t0 = time.time()
    X = ctx.Xtr.detach().cpu().double().numpy()
    y = ctx.Ytr.detach().cpu().double().numpy().reshape(-1)
    A = X.T @ X + lam * np.eye(X.shape[1])
    alph, U = np.linalg.eigh(A)                      # numpy LAPACK (torch eigh can hang on macOS)
    rho = 1.0 - eta * alph
    if rho.min() < -1e-6 or rho.max() >= 1.0:          # tolerance: eta comes from float32 svdvals
        _warn(f"eta*alpha outside (0, 1]: rho in [{rho.min():.3g}, {rho.max():.3g}]")
    rho = np.clip(rho, 0.0, None)
    b = U.T @ (X.T @ y)
    W = X @ U                                         # rows: U^T x_i
    xnorm = np.linalg.norm(X, axis=1)
    print(f"  eigendecomposition + projections: {time.time() - t0:.1f} s")

    k = np.arange(T)
    one_m_rho2 = 1.0 - rho ** 2
    G_mean = ((1.0 - rho[:, None] ** k[None, :]) / alph[:, None])          # (p, T); column 0 = 0
    G_var = ((1.0 - rho[:, None] ** (2 * k[None, :])) / one_m_rho2[:, None])  # (p, T); column 0 = 0
    w_N = c ** (T + K - 1 - k)                                              # weights of s_{i,k}
    D_prefix = np.cumsum(2.0 * eta * c ** (2 * (T + K - 1 - k)))            # sum_{k'<j}, j = 1..T

    N = np.empty(n)
    q_feas = np.empty(n)              # N_i * min_j N_{i,j} / D'_j  (condition (9): mu^2 sig^2 <= q_i)
    s_max = np.zeros(T)
    for start in range(0, n, cfg.gain_chunk):
        sl = slice(start, min(n, start + cfg.gain_chunk))
        u = (W[sl] * b[None, :]) @ G_mean - y[sl, None]                    # E[x_i^T theta_k] - y_i
        v = 2.0 * eta * sig ** 2 * ((W[sl] ** 2) @ G_var)                  # Var[x_i^T theta_k]
        r = np.empty_like(u)
        r[:, 0] = np.abs(u[:, 0])                                          # theta_0 deterministic
        sd = np.sqrt(np.maximum(v[:, 1:], 0.0))
        pos = sd > 0
        rr = np.abs(u[:, 1:]).copy()
        rr[pos] = sd[pos] * folded_normal_quantile(np.abs(u[:, 1:])[pos] / sd[pos], alpha)
        r[:, 1:] = rr
        s = eta * xnorm[sl, None] * r                                      # s_{i,k}, k = 0..T-1
        s_max = np.maximum(s_max, s.max(axis=0))
        prefix = np.cumsum(s * w_N[None, :], axis=1)                       # N_{i,j}, j = 1..T
        N[sl] = prefix[:, -1]
        q_feas[sl] = N[sl] * np.min(prefix / D_prefix[None, :], axis=1)
    print(f"  sensitivity bounds for {n} points: {time.time() - t0:.1f} s")

    prefix_bar = np.cumsum(s_max * w_N)
    N_bar = prefix_bar[-1]
    q_bar = N_bar * np.min(prefix_bar / D_prefix)
    S_learn = sig ** 2 * D_prefix[-1]
    S_unl = 2.0 * eta * np.sum(c ** (2 * np.arange(K)))

    out = {"N": N, "N_bar": N_bar, "s_max": s_max, "eps": list(eps_list),
           "sigma": {}, "sigma_unif": {}, "feasible": {}, "feasible_unif": {},
           "mu": {}, "c": c, "eta": eta, "lam": lam, "delta_m": delta_m, "delta_s": delta_s}
    for e in eps_list:
        mu = _mu_target(e, delta_m)
        out["mu"][e] = mu
        out["sigma"][e] = np.sqrt(np.maximum(N ** 2 / mu ** 2 - S_learn, 0.0) / S_unl)
        out["sigma_unif"][e] = float(np.sqrt(max(N_bar ** 2 / mu ** 2 - S_learn, 0.0) / S_unl))
        out["feasible"][e] = mu ** 2 * sig ** 2 <= q_feas
        out["feasible_unif"][e] = bool(mu ** 2 * sig ** 2 <= q_bar)

    # closed-form expected test MSE of the unlearned model (M_{-i} ~ M): a + b_l + b_u sigma^2
    Xte = ctx.Xte.detach().cpu().double().numpy()
    yte = ctx.Yte.detach().cpu().double().numpy().reshape(-1)
    Pte = Xte @ U
    q_r = np.mean(Pte ** 2, axis=0)
    m_TK = U @ ((1.0 - rho ** (T + K)) / alph * b)
    a = float(np.mean((Xte @ m_TK - yte) ** 2))
    b_l = float(np.sum(q_r * rho ** (2 * K) * 2.0 * eta * sig ** 2 * (1.0 - rho ** (2 * T)) / one_m_rho2))
    b_u = float(np.sum(q_r * 2.0 * eta * (1.0 - rho ** (2 * K)) / one_m_rho2))
    m_T = U @ ((1.0 - rho ** T) / alph * b)
    var_T = float(np.sum(q_r * 2.0 * eta * sig ** 2 * (1.0 - rho ** (2 * T)) / one_m_rho2))
    out.update({"mse_a": a, "mse_b_learn": b_l, "mse_b_unl": b_u,
                "rmse_learned_mean": float(np.sqrt(np.mean((Xte @ m_T - yte) ** 2) + var_T))})
    out["rmse_pred"] = {e: np.sqrt(a + b_l + b_u * out["sigma"][e] ** 2) for e in eps_list}
    out["rmse_pred_unif"] = {e: float(np.sqrt(a + b_l + b_u * out["sigma_unif"][e] ** 2)) for e in eps_list}
    return out


def _gain_summary_rows(gain, mask=None):
    g = gain if mask is None else gain[mask]
    qs = np.quantile(g, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0])
    fr = [float(np.mean(g >= t)) for t in (2, 5, 10)]
    return qs, fr


def gain_distribution_nyu(ctx: Ctx):
    """Fig. 11, Tables 4 and 5: per-instance gain over all NYU training points (Theorem 4.3)."""
    cfg = ctx.cfg
    #eps_list = list(cfg.gain_eps)
    eps_list = [1.0]
    res = per_instance_sigmas_theorem43(ctx, eps_list)

    # truncated set used in the paper (average gradient norm <= threshold)
    _, avg_norms = select_representative_indices(ctx)
    trunc = avg_norms <= cfg.grad_norm_threshold
    rep = list(ctx.indices)

    # ---- table: gain quantiles and fractions ----
    lines = []
    for e in eps_list:
        gain = res["sigma_unif"][e] / np.maximum(res["sigma"][e], 1e-300)
        res.setdefault("gain", {})[e] = gain
        for name, mask in (("all", None), ("trunc", trunc)):
            qs, fr = _gain_summary_rows(gain, mask)
            lines.append(f"${e:g}$ & {name} & " + " & ".join(f"${q:.2f}$" for q in qs[[0, 3, 7]]) +
                         " & " + " & ".join(f"${100 * f:.1f}\\%$" for f in fr) + " \\\\")
        nf = int((~res["feasible"][e]).sum())
        print(f"eps={e:g}: sigma_unif={res['sigma_unif'][e]:.4g}, median sigma_i="
              f"{np.median(res['sigma'][e]):.4g}, median gain={np.median(gain):.2f}, "
              f"gain>=2: {100 * np.mean(gain >= 2):.1f}%, condition (9) violated for {nf} points"
              f"{'' if res['feasible_unif'][e] else ' [and for the uniform calibration]'}")
    write_text(cfg, "table4_nyu_gain_distribution.tex",
               "% eps & set & gain min & median & max & frac>=2 & frac>=5 & frac>=10\n" + "\n".join(lines))

    # ---- figures ----
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    with ctx.saver(["fig11a_nyu_sigma_ecdf", "fig11b_nyu_gain_ecdf", "fig11c_nyu_predicted_rmse_ecdf"]):
        #fig, axes = plt.subplots(1, len(eps_list), figsize=(6 * len(eps_list), 5), sharey=True)
        fig, axes = plt.subplots(1, len(eps_list), figsize=(10 * len(eps_list), 6), sharey=True)
        for ax, e in zip(np.atleast_1d(axes), eps_list):
            _ecdf(ax, res["sigma"][e], color="0.35", lw=2, label="Per-instance")
            ax.axvline(res["sigma_unif"][e], color="k", ls="--", lw=2, label="Uniform")
            for j, i in enumerate(rep):                     # same colors as Fig. 3b / Fig. 9
                ax.plot(res["sigma"][e][i], np.mean(res["sigma"][e] <= res["sigma"][e][i]), "o",
                        color=colors[j % len(colors)], ms=9, label=f"i={i}")
            ax.set_xscale("log"); ax.set_xlabel(r"$\sigma_{\mathrm{unlearn}}$")
            #ax.set_title(rf"$\varepsilon={e:g}$")
        np.atleast_1d(axes)[0].set_ylabel("Fraction of training points")
        np.atleast_1d(axes)[-1].legend(loc="lower right")
        fig.tight_layout(); plt.show()

        fig, ax = plt.subplots(figsize=(10, 6))
        for j, e in enumerate(eps_list):
            _ecdf(ax, res["gain"][e], lw=2, label=rf"$\varepsilon={e:g}$")
        for t in (2, 5, 10):
            ax.axvline(t, color="gray", ls=":", lw=1)
        ax.set_xscale("log"); ax.set_xlabel(r"Gain $\sigma_{\mathrm{unif}}/\sigma_i$")
        ax.set_ylabel("Fraction of training points"); ax.legend()
        fig.tight_layout(); plt.show()

        fig, ax = plt.subplots(figsize=(10, 6))
        for j, e in enumerate(eps_list):
            _ecdf(ax, res["rmse_pred"][e], color=f"C{j}", lw=2, label=rf"Per-instance, $\varepsilon={e:g}$")
            ax.axvline(res["rmse_pred_unif"][e], color=f"C{j}", ls="--", lw=1.5)
        ax.axvline(res["rmse_learned_mean"], color="k", ls=":", lw=1.5, label="Learned model")
        ax.set_xscale("log"); ax.set_xlabel("Test RMSE after unlearning (m)")
        ax.set_ylabel("Fraction of training points"); ax.legend()
        fig.tight_layout(); plt.show()


    if cfg.gain_validate_mc:
        mc = []
        weights = torch.ones(ctx.n, device=ctx.device)
        for i in rep:
            mask = torch.arange(ctx.n, device=ctx.device) != i
            for e in cfg.gain_mc_eps:
                if e not in res["sigma"]:
                    continue
                sig_i = float(res["sigma"][e][i])
                vals = []
                for t in range(cfg.gain_mc_trials):
                    _seed(cfg.seed + 1000 * t + i)
                    w_l = plots._fullbatch_langevin_learn_state(ctx.Xtr, ctx.Ytr, weights, ctx.lam,
                                                               cfg.sigma_learn, cfg.T, ctx.w0(), ctx.eta,
                                                               "regression")
                    w_u = plots._fullbatch_langevin_unlearn_from_state(w_l, ctx.Xtr[mask], ctx.Ytr[mask],
                                                                       weights[mask], ctx.lam, sig_i,
                                                                       cfg.K, ctx.eta, "regression")
                    vals.append(plots._rmse_on_D(w_u, ctx.Xte, ctx.Yte))
                mc.append((i, e, float(np.mean(vals)), float(np.std(vals)),
                           float(res["rmse_pred"][e][i])))
        txt = ["% i & eps & MC test RMSE (mean, std) & closed-form prediction"]
        txt += [f"{i} & {e:g} & {mu:.3f} ({sd:.3f}) & {pr:.3f}" for i, e, mu, sd, pr in mc]
        write_text(cfg, "table5_nyu_rmse_check.txt", "\n".join(txt))
        res["mc_check"] = mc

    save_results(cfg, "fig11_table4_table5", res)
    return res


# =============================================================================
# Figures 12 to 14, Tables 6 to 9: Theorem 4.2 on a non-quadratic loss,
# multinomial logistic (softmax) regression on frozen DINOv2 features of CIFAR-10
# =============================================================================

def load_cifar10_features(cfg: Config, device: str, smoke: bool = False) -> dict:
    """Frozen DINOv2 class token of CIFAR-10 images (cached), standardized + bias."""
    if smoke:
        rng = np.random.default_rng(cfg.seed)
        n_tot, n_te, p0, k = 700, 200, 20, 10
        centers = rng.normal(size=(k, p0)) * 1.5
        ytr_all = rng.integers(0, k, n_tot); yte = rng.integers(0, k, n_te)
        Xtr_all = (centers[ytr_all] + rng.normal(size=(n_tot, p0))).astype(np.float32)
        Xte = (centers[yte] + rng.normal(size=(n_te, p0))).astype(np.float32)
        n_val = 100
    elif (z := _load_cache(_resolve(cfg.cifar_cache_path),
                           {"backbone": cfg.cifar_backbone, "img_size": cfg.img_size})) is not None:
        Xtr_all, ytr_all, Xte, yte = z["Xtr"], z["ytr"], z["Xte"], z["yte"]
        n_val = cfg.cifar_n_val
        print(f"CIFAR-10 features loaded from cache {_disp(_resolve(cfg.cifar_cache_path))}")
    else:
        from torchvision import datasets, transforms
        tfm = transforms.Compose([
            transforms.Resize((cfg.img_size, cfg.img_size)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        net = torch.hub.load("facebookresearch/dinov2", cfg.cifar_backbone, verbose=False).eval().to(device)

        def extract(train):
            # relative path: torchvision prints it when downloading (keeps outputs anonymous)
            ds = datasets.CIFAR10(os.path.relpath(_resolve(cfg.cifar_root)), train=train, download=True,
                                  transform=tfm)
            dl = torch.utils.data.DataLoader(ds, batch_size=cfg.cifar_extract_batch, shuffle=False,
                                             num_workers=0)
            feats, labels = [], []
            t0 = time.time()
            with torch.inference_mode():
                for j, (xb, yb) in enumerate(dl):
                    out = net.forward_features(xb.to(device))
                    feats.append(out["x_norm_clstoken"].float().cpu().numpy())
                    labels.append(yb.numpy())
                    if j % 50 == 0:
                        print(f"  {'train' if train else 'test'}: {j * cfg.cifar_extract_batch}/{len(ds)} "
                              f"({time.time() - t0:.0f} s)", flush=True)
            return np.concatenate(feats).astype(np.float32), np.concatenate(labels).astype(np.int64)

        print("extracting DINOv2 features of CIFAR-10 (first run only)...")
        Xtr_all, ytr_all = extract(True)
        Xte, yte = extract(False)
        cache = _resolve(cfg.cifar_cache_path)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, Xtr=Xtr_all, ytr=ytr_all, Xte=Xte, yte=yte,
                 meta=json.dumps({"backbone": cfg.cifar_backbone, "img_size": cfg.img_size}))
        print(f"CIFAR-10 features cached in {_disp(cache)}: later runs load them directly")
        n_val = cfg.cifar_n_val

    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(len(ytr_all))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    if cfg.cifar_n_train is not None and not smoke:
        tr_idx = tr_idx[:cfg.cifar_n_train]
    Xtr, ytr, Xva, yva = Xtr_all[tr_idx], ytr_all[tr_idx], Xtr_all[va_idx], ytr_all[va_idx]

    mean = Xtr.mean(axis=0, keepdims=True)
    std = np.clip(Xtr.std(axis=0, keepdims=True), 1e-8, None)

    def prep(X):
        Xs = (X - mean) / std
        return np.concatenate([Xs, np.ones((len(Xs), 1), dtype=np.float32)], axis=1).astype(np.float32)

    def onehot(y):
        Y = np.zeros((len(y), 10), dtype=np.float32)
        Y[np.arange(len(y)), y] = 1.0
        return Y

    out = {"device": device}
    for s, (X, yy) in {"tr": (Xtr, ytr), "va": (Xva, yva), "te": (Xte, yte)}.items():
        out[f"X{s}"] = torch.from_numpy(prep(X)).to(device)
        out[f"Y{s}"] = torch.from_numpy(onehot(yy)).to(device)      # one-hot: required by utils
        out[f"y{s}"] = torch.from_numpy(yy).to(device)
    out["n"], out["p"] = out["Xtr"].shape
    out["d"] = 10
    print(f"CIFAR-10: n={out['n']} train, {len(yva)} val, {len(yte)} test, p={out['p']}")
    return out


@torch.no_grad()
def _accuracy(theta, X, y):
    return float(((X @ theta).argmax(dim=1) == y).float().mean())


@torch.no_grad()
def train_softmax_theorem42(X, Y, lam, eta, T, c, track=True):
    """Deterministic full-batch GD on sum_i CE(theta^T x_i, y_i) + lam/2 ||theta||^2.

    Returns theta_T and, if track, the accumulators Ntilde_i = sum_{k<T} c^{T-1-k} Delta_{i,k}
    (Delta evaluated at theta_k, BEFORE the update) and s_bar_k = max_i Delta_{i,k}.
    """
    n, p = X.shape
    d = Y.shape[1]
    theta = torch.zeros(p, d, device=X.device, dtype=X.dtype)
    xnorm = torch.linalg.vector_norm(X, dim=1)
    Nt = torch.zeros(n, device=X.device, dtype=X.dtype)
    s_bar = np.zeros(T)
    for k in range(T):
        R = torch.softmax(X @ theta, dim=1) - Y
        if track:
            Delta = eta * xnorm * torch.linalg.vector_norm(R, dim=1)
            Nt = c * Nt + Delta
            s_bar[k] = float(Delta.max())
        theta = theta - eta * (X.T @ R + lam * theta)
    return theta, Nt.cpu().double().numpy(), s_bar


@torch.no_grad()
def softmax_unlearn_accuracy(theta_T, X, Y, i, sigmas, lam, eta, K, trials, seed, Xte, yte,
                             max_elems=3e7):
    """Test accuracy after K noisy gradient steps on D minus {i}, started at theta_T, for
    every noise level in `sigmas`: mean and standard deviation over `trials` noise draws.

    All (sigma, trial) pairs are advanced together. The Gaussian noise is drawn on CPU by
    NumPy, seeded by (seed, i, trial), and shared by all noise levels (common random
    numbers), so the result depends on the device only through floating-point rounding.
    """
    n, p = X.shape
    d = Y.shape[1]
    keep = torch.arange(n, device=X.device) != int(i)
    Xr, Yr = X[keep], Y[keep]
    nr = Xr.shape[0]
    sigmas = np.asarray(sigmas, dtype=np.float64).reshape(-1)
    per_chunk = max(1, int(max_elems // (n * d * trials)))        # noise levels advanced at once
    means, stds = [], []
    for start in range(0, len(sigmas), per_chunk):
        sig = sigmas[start:start + per_chunk]
        S = len(sig)
        B = S * trials                                               # column b = s * trials + t
        scale = torch.from_numpy(np.repeat(math.sqrt(2.0 * eta) * sig, trials).astype(np.float32)).to(
            device=X.device, dtype=X.dtype)
        th = theta_T[:, None, :].repeat(1, B, 1)                     # (p, B, d)
        rngs = [np.random.default_rng([int(seed), int(i), t]) for t in range(trials)]
        for _ in range(K):
            R = torch.softmax((Xr @ th.reshape(p, B * d)).reshape(nr, B, d), dim=2) - Yr[:, None, :]
            grad = (Xr.T @ R.reshape(nr, B * d)).reshape(p, B, d) + lam * th
            z = np.stack([r.standard_normal((p, d), dtype=np.float32) for r in rngs], axis=1)
            z = torch.from_numpy(z).to(device=X.device, dtype=X.dtype).repeat(1, S, 1)   # (p, B, d)
            th = th - eta * grad + scale[None, :, None] * z
        pred = (Xte @ th.reshape(p, B * d)).reshape(-1, B, d).argmax(dim=2)
        acc = (pred == yte[:, None]).float().mean(dim=0).reshape(S, trials).cpu().numpy().astype(np.float64)
        means.append(acc.mean(axis=1))
        stds.append(acc.std(axis=1, ddof=1) if trials > 1 else np.zeros(S))
    return np.concatenate(means), np.concatenate(stds)


class _Jobs:
    """Results of the finished training / Monte Carlo / retraining jobs of one experiment.

    With cfg.cifar_resume they are saved after each job, so that an interrupted run
    resumes where it stopped (the file is ignored if the settings have changed)."""

    def __init__(self, cfg: Config, name: str, signature: str):
        self.path = (Path(cfg.out_dir) / "results" / f"{name}_jobs.pkl") if cfg.cifar_resume else None
        self.signature, self.done = signature, {}
        if self.path is not None and self.path.exists():
            with open(self.path, "rb") as f:
                stored = pickle.load(f)
            if stored.get("signature") == signature:
                self.done = stored["done"]
                print(f"  resuming: {len(self.done)} finished jobs found in {_disp(self.path)}")

    def __call__(self, key: str, fn):
        if key not in self.done:
            self.done[key] = fn()
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "wb") as f:
                    pickle.dump({"signature": self.signature, "done": self.done}, f)
        return self.done[key]


def cifar_theorem42(ctx: Ctx):
    """Figs. 12-14, Tables 6-9: Theorem 4.2 on CIFAR-10 softmax regression (all training points)."""
    cfg = ctx.cfg
    data = load_cifar10_features(cfg, ctx.device, smoke=ctx.smoke)
    X, Y, n, p, d = data["Xtr"], data["Ytr"], data["n"], data["p"], data["d"]
    T, K, trials = cfg.cifar_T, cfg.cifar_K, cfg.cifar_n_trials
    sv = torch.linalg.svdvals(X.detach().cpu().float())
    lam_max = float(sv.max() ** 2)
    smooth = utils.classification_smoothness_factor(d)           # 1/2 for softmax
    delta = 1.0 / n
    eps_list = [float(e) for e in cfg.cifar_eps_list]
    pop_eps = [float(e) for e in cfg.cifar_pop_eps]
    jobs = _Jobs(cfg, "fig12_fig13_fig14", repr((n, p, d, T, K, cfg.seed, ctx.smoke, float(X.sum()))))

    # ---- lambda by validation of the learned (deterministic GD, T steps) model ----
    def validate(r):
        lam_r = r * n
        eta_r = 1.0 / (smooth * lam_max + lam_r)
        th, _, _ = train_softmax_theorem42(X, Y, lam_r, eta_r, T, 1.0 - eta_r * lam_r, track=False)
        return _accuracy(th, X, data["ytr"]), _accuracy(th, data["Xva"], data["yva"])

    rows = []
    for r in cfg.cifar_lam_grid:
        tr, va = jobs(f"lambda:{r:g}", lambda r=r: validate(r))
        rows.append((r, r * n, tr, va))
        print(f"  lambda/n={r:g}: train acc {tr:.4f}, val acc {va:.4f}")
    best = max(rows, key=lambda t: (t[3], t[0]))                  # ties -> larger lambda
    lam_over_n = cfg.cifar_lam_over_n if cfg.cifar_lam_over_n is not None else best[0]
    write_text(cfg, "table6_cifar_lambda_validation.tex", "\n".join(
        f"${r:g}$ & ${lam:.4g}$ & ${tr:.4f}$ & " + (rf"$\mathbf{{{va:.4f}}}$" if r == lam_over_n else f"${va:.4f}$")
        + r" \\" for r, lam, tr, va in rows))

    lam = lam_over_n * n
    eta = 1.0 / (smooth * lam_max + lam)
    c = 1.0 - eta * lam
    print(f"CIFAR-10: lambda = {lam_over_n:g} n, L = {smooth * lam_max + lam:.4g}, eta = {eta:.3e}, "
          f"c = {c:.6f}, eta*lam*T = {eta * lam * T:.2f}")

    # ---- single deterministic training run with all-points accumulators ----
    def train():
        t0 = time.time()
        th, Nt_, s_bar_ = train_softmax_theorem42(X, Y, lam, eta, T, c, track=True)
        return th.cpu().numpy(), Nt_, s_bar_, time.time() - t0

    theta_np, Nt, s_bar, t_train = jobs(f"train:{lam_over_n:g}", train)
    theta_T = torch.from_numpy(theta_np).to(X.device)
    acc_learned = _accuracy(theta_T, data["Xte"], data["yte"])
    acc_train = _accuracy(theta_T, X, data["ytr"])
    print(f"  training with accumulators: {t_train:.1f} s, learned model: test accuracy "
          f"{acc_learned:.4f}, training accuracy {acc_train:.4f}")

    cK = c ** K
    N = cK * Nt
    w_tr = c ** (T - 1 - np.arange(T))
    N_bar = cK * float(np.sum(w_tr * s_bar))
    R_x = float(torch.linalg.vector_norm(X, dim=1).max())
    N_lip = cK * float(np.sum(w_tr)) * eta * R_x * utils.classification_gradient_bound(d)
    S_unl = 2.0 * eta * float(np.sum(c ** (2 * np.arange(K))))

    def sigma_of(Nv, e):
        return Nv / (_mu_target(e, delta) * math.sqrt(S_unl))

    gain = N_bar / np.maximum(N, 1e-300)                         # independent of eps (Theorem 4.2)
    gain_lip = N_lip / np.maximum(N, 1e-300)
    qs, fr = _gain_summary_rows(gain)
    qs_l, fr_l = _gain_summary_rows(gain_lip)
    write_text(cfg, "table7_cifar_gain_distribution.tex",
               "% reference & gain min & q10 & q25 & median & q75 & q90 & q99 & max & frac>=2 & >=5 & >=10\n" +
               "worst training point & " + " & ".join(f"${q:.2f}$" for q in qs) + " & " +
               " & ".join(f"${100 * f:.1f}\\%$" for f in fr) + r" \\" + "\n" +
               "Lipschitz bound & " + " & ".join(f"${q:.2f}$" for q in qs_l) + " & " +
               " & ".join(f"${100 * f:.1f}\\%$" for f in fr_l) + r" \\")

    # ---- which points are hard: the ones the learned model does not fit ----
    P_tr = torch.softmax(X @ theta_T, dim=1)
    wrong = (P_tr.argmax(dim=1) != data["ytr"]).cpu().numpy()
    hard = gain < 2.0
    p_true = P_tr[torch.arange(n, device=X.device), data["ytr"]].cpu().numpy()
    from scipy.stats import spearmanr
    rho = float(spearmanr(N, 1.0 - p_true)[0])
    print(f"  {int(wrong.sum())} training points are misclassified by the learned model; "
          f"{int(hard.sum())} points have gain < 2, of which {100 * wrong[hard].mean():.1f}% are "
          f"misclassified; {100 * hard[wrong].mean() if wrong.any() else 0.0:.1f}% of the "
          f"misclassified points have gain < 2 (smallest gain of a correctly classified point: "
          f"{gain[~wrong].min():.2f}, largest gain of a misclassified point: "
          f"{gain[wrong].max() if wrong.any() else float('nan'):.2f}); Spearman correlation between "
          f"N_i and 1 - p(y_i | x_i) under the learned model: {rho:.3f}")

    # ---- representative points: upper quantiles of N; reference point: the median ----
    order = np.argsort(N)
    rep_q = [float(q) for q in cfg.cifar_quantiles]
    rep = [int(order[int(q * (n - 1))]) for q in rep_q]
    i_ref = int(order[(n - 1) // 2])          # deleted in the runs that depend on sigma only
    print("  representative points (quantiles of N_i):", dict(zip(rep_q, rep)),
          "gains:", [f"{gain[i]:.2f}" for i in rep])

    # ---- privacy-utility (Monte Carlo over the unlearning noise) ----
    def mc(name, i, sigmas, per_job=12):
        sigmas = np.asarray(sigmas, dtype=np.float64)
        parts = []
        for a in range(0, len(sigmas), per_job):                 # one job per group of noise levels
            part = sigmas[a:a + per_job]
            key = f"{name}:{i}:{lam_over_n:g}:{trials}:" + ",".join(f"{s:.6g}" for s in part)
            parts.append(jobs(key, lambda part=part: softmax_unlearn_accuracy(
                theta_T, X, Y, i, part, lam, eta, K, trials, cfg.seed, data["Xte"], data["yte"])))
        return np.concatenate([m for m, _ in parts]), np.concatenate([s for _, s in parts])

    t0 = time.time()
    pu = {"per_instance": {}}
    for i in rep:
        pu["per_instance"][i] = mc("point", i, [sigma_of(N[i], e) for e in eps_list])
    pu["uniform"] = mc("uniform", i_ref, [sigma_of(N_bar, e) for e in eps_list])
    pu["lipschitz"] = mc("lipschitz", i_ref, [sigma_of(N_lip, e) for e in eps_list])

    # ---- all training points: accuracy-versus-sigma curve, then one accuracy per point ----
    pop = None
    if cfg.cifar_sigma_grid > 2:
        hi = sigma_of(N_lip, min(eps_list + pop_eps))
        grid = np.concatenate([[0.0], np.geomspace(hi / 2000.0, hi, cfg.cifar_sigma_grid - 1)])
        g_mean, g_std = mc("grid", i_ref, grid)

        def acc_of_sigma(s):
            s = np.asarray(s, dtype=np.float64)
            inner = np.interp(np.log(np.maximum(s, grid[1])), np.log(grid[1:]), g_mean[1:])
            return np.where(s < grid[1], g_mean[0], inner)

        direct = [(sigma_of(N[i], e), a) for i in rep for e, a in zip(eps_list, pu["per_instance"][i][0])]
        direct += [(sigma_of(Nv, e), a) for key, Nv in (("uniform", N_bar), ("lipschitz", N_lip))
                   for e, a in zip(eps_list, pu[key][0])]
        dev = max(abs(float(acc_of_sigma(s)) - a) for s, a in direct)
        acc_all = {e: acc_of_sigma(sigma_of(N, e)) for e in sorted(set(eps_list) | set(pop_eps))}
        pop = {"sigma_grid": grid, "acc_grid": (g_mean, g_std), "acc_all": acc_all,
               "mean_curve": [float(acc_all[e].mean()) for e in eps_list],
               "acc_unif": {e: float(pu["uniform"][0][eps_list.index(e)]) if e in eps_list
                            else float(acc_of_sigma(sigma_of(N_bar, e))) for e in acc_all},
               "acc_lip": {e: float(pu["lipschitz"][0][eps_list.index(e)]) if e in eps_list
                           else float(acc_of_sigma(sigma_of(N_lip, e))) for e in acc_all},
               "max_abs_dev_vs_direct_mc": dev}
        print(f"  all-points accuracy: read off an accuracy-versus-sigma curve ({len(grid)} noise levels, "
              f"point i={i_ref} deleted), not by deleting each point; largest gap to the direct runs "
              f"above, which delete the actual point: {dev:.4f}")
        lines = ["% eps & uniform (Lipschitz) & uniform (worst point) & per-instance: mean over all "
                 "requests & accuracy reached by 50% / 90% / 99% of the requests & share of requests "
                 "losing at most 1 point"]
        for e in pop_eps:
            a = acc_all[e]
            lines.append(f"${e:g}$ & ${100 * pop['acc_lip'][e]:.1f}$ & ${100 * pop['acc_unif'][e]:.1f}$ & "
                         f"${100 * a.mean():.1f}$ & " +
                         " & ".join(f"${100 * np.quantile(a, 1 - q):.1f}$" for q in (0.5, 0.9, 0.99)) +
                         f" & ${100 * np.mean(a >= acc_learned - 0.01):.1f}\\%$ \\\\")
        write_text(cfg, "table9_cifar_accuracy_all_points.tex", "\n".join(lines))
    t_mc = time.time() - t0

    # ---- retraining check: realized displacement against its certified bound ----
    tight = []
    tq = sorted(set(float(q) for q in cfg.cifar_tight_quantiles) | set(rep_q)) if cfg.cifar_tight_quantiles else []
    for q in tq:
        i = int(order[int(q * (n - 1))])

        def retrain(i=i):
            keep = torch.arange(n, device=X.device) != i
            t0 = time.time()
            th_i, _, _ = train_softmax_theorem42(X[keep], Y[keep], lam, eta, T, c, track=False)
            return float(torch.linalg.vector_norm(theta_T - th_i)), time.time() - t0

        d_T, t_re = jobs(f"retrain:{i}:{lam_over_n:g}", retrain)
        tight.append((q, i, d_T, float(Nt[i])))
    if tight:
        ratios = np.array([b / a for _, _, a, b in tight])
        txt = ["% quantile of N_i & i & realized ||theta_T - theta_T^{-i}|| & certified bound & bound / realized"]
        txt += [f"{100 * q:g}\\% & {i} & {a:.3e} & {b:.3e} & {b / a:.2f}" for q, i, a, b in tight]
        write_text(cfg, "table8_cifar_retraining_check.txt", "\n".join(txt))
        print(f"  retraining check on {len(tight)} points: bound / realized displacement between "
              f"{ratios.min():.2f} and {ratios.max():.2f}; realized displacement varies by a factor "
              f"{max(a for _, _, a, _ in tight) / min(a for _, _, a, _ in tight):.0f} across points")

    # ---- figures ----
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    col = {i: colors[j % len(colors)] for j, i in enumerate(rep)}
    lab = {i: f"i={i} ({100 * q:g}%)" for q, i in zip(rep_q, rep)}
    names = ["fig12a_cifar_gain_ecdf", "fig13a_cifar_privacy_utility", "fig14_cifar_sigma"]
    names += ["fig12b_cifar_retraining_check"] if tight else []
    names += ["fig13b_cifar_accuracy_all_points"] if pop is not None else []
    with ctx.saver(names):
        fig, ax = plt.subplots(figsize=(10, 6))
        _ecdf(ax, gain, lw=2, color="0.35", label="vs worst training point")
        _ecdf(ax, gain_lip, lw=2, ls="--", color="0.6", label="vs Lipschitz bound")
        for i in rep:                                   # same colors as in the next figures
            ax.plot(gain[i], np.mean(gain <= gain[i]), "o", color=col[i], ms=9, label=lab[i])
        for t in (2, 5, 10):
            ax.axvline(t, color="gray", ls=":", lw=1)
        ax.set_xscale("log"); ax.set_xlabel(r"gain $\sigma_{\mathrm{unif}}/\sigma_i$")
        ax.set_ylabel("Fraction of training points"); ax.legend(loc="upper left")
        fig.tight_layout(); plt.show()

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axhline(acc_learned, color="gray", lw=1.5, label="learned model")
        for i in rep:
            ax.errorbar(eps_list, pu["per_instance"][i][0], yerr=pu["per_instance"][i][1], fmt="o-",
                        color=col[i], capsize=3, label=lab[i])
        if pop is not None:
            ax.plot(eps_list, pop["mean_curve"], "-", color="k", lw=3, alpha=0.75,
                    label="Mean over all requests")
        for key, ls, lb in (("Uniform", "--", "Uniform (worst point)"), ("Lipschitz", ":", "Uniform (Lipschitz)")):
            ax.errorbar(eps_list, pu[key][0], yerr=pu[key][1], fmt="s" + ls, color="k", capsize=3, label=lb)
        ax.set_xscale("log"); ax.set_xlabel(r"$\varepsilon$"); ax.set_ylabel("Final test accuracy")
        ax.legend(loc="lower right")
        fig.tight_layout(); plt.show()

        fig, ax = plt.subplots(figsize=(10, 6))
        for i in rep:
            ax.plot(eps_list, [sigma_of(N[i], e) for e in eps_list], "o-", color=col[i], label=lab[i])
        ax.plot(eps_list, [sigma_of(N_bar, e) for e in eps_list], "s--", color="k", label="Uniform (worst point)")
        ax.plot(eps_list, [sigma_of(N_lip, e) for e in eps_list], "s:", color="k", label="Uniform (Lipschitz)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$\varepsilon$"); ax.set_ylabel(r"$\sigma_{\mathrm{unlearn}}$")
        ax.legend(ncol=2, loc="lower left")
        fig.tight_layout(); plt.show()

        if tight:
            fig, ax = plt.subplots(figsize=(10, 6))
            a = np.array([t[2] for t in tight]); b = np.array([t[3] for t in tight])
            lo, hi_ = 0.5 * min(a.min(), b.min()), 2.0 * max(a.max(), b.max())
            ax.plot([lo, hi_], [lo, hi_], "--", color="k", lw=1.5, label="bound = realized")
            for q, i, ai, bi in tight:
                ax.plot(ai, bi, "o", ms=10, color=col.get(i, "0.45"))
                ax.annotate(f"{100 * q:g}%", (ai, bi), textcoords="offset points", xytext=(-9, 7),
                            ha="right")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi_); ax.set_ylim(lo, hi_)
            ax.set_xlabel(r"Realized $\|\theta_T-\theta_T^{-i}\|$ (retraining without $i$)")
            ax.set_ylabel(r"Certified bound $\sum_k c^{T-1-k}\Delta_{i,k}$")
            ax.legend(loc="lower right")
            fig.tight_layout(); plt.show()

        if pop is not None:
            fig, ax = plt.subplots(figsize=(10, 6))
            for j, e in enumerate(pop_eps):
                _ecdf(ax, 100 * pop["acc_all"][e], color=f"C{j}", lw=2, label=rf"Per-instance, $\varepsilon={e:g}$")
                ax.axvline(100 * pop["acc_unif"][e], color=f"C{j}", ls="--", lw=1.5)
            ax.plot([], [], color="0.4", ls="--", lw=1.5, label="Uniform (worst point), same color")
            ax.axvline(100 * acc_learned, color="k", ls=":", lw=1.5, label="Learned model")
            ax.set_yscale("log"); ax.set_ylim(0.5 / n, 1.5)
            ax.set_xlabel("Test accuracy after unlearning (%)")
            ax.set_ylabel("Fraction of training points"); ax.legend(loc="upper left")
            fig.tight_layout(); plt.show()

    print(f"  median gain vs worst point: {np.median(gain):.2f}, vs Lipschitz: {np.median(gain_lip):.2f}; "
          f"fraction with gain >= 2: {100 * np.mean(gain >= 2):.1f}%")
    res = {"lam_over_n": lam_over_n, "lam": lam, "eta": eta, "c": c, "T": T, "K": K,
           "N": N, "N_bar": N_bar, "N_lip": N_lip, "s_bar": s_bar, "gain": gain, "gain_lip": gain_lip,
           "rep": rep, "rep_quantiles": rep_q, "i_ref": i_ref, "eps_list": eps_list,
           "privacy_utility": pu, "acc_learned": acc_learned, "acc_train": acc_train,
           "misclassified": wrong, "spearman_N_fit": rho, "population": pop, "retraining_check": tight,
           "train_time_s": t_train, "mc_time_s": t_mc, "lambda_validation": rows}
    save_results(cfg, "fig12_fig13_fig14", res)
    return res


# =============================================================================
# Main
# =============================================================================

FIGURES = {
    "table2": table2_lambda_validation,
    "indices": select_representative_indices,
    "fig2": fig2_patches,
    "fig7": fig7_patch_predictions,
    "fig3a": fig3a_sensitivity_vs_bound,
    "fig3b": fig3b_fig9_privacy_utility,       # also produces Fig. 9
    "fig8": fig8_full_range,
    "fig4a": fig4a_ablation_K,
    "fig4b": fig4b_ablation_T,
    "fig5a": fig5a_vs_langevin,
    "fig5b": fig5b_vs_dpgd,
    "fig6": fig6_minibatch,                    # also produces Table 1
    "fig10": fig10_vs_guo,
    "table3": table3_guo_residuals,
    "gains_nyu": gain_distribution_nyu,        # Fig. 11, Tables 4 and 5 (Theorem 4.3, all points)
    "cifar": cifar_theorem42,                  # Figs. 12-14, Tables 6-9 (Theorem 4.2, CIFAR-10)
}
ALIASES = {"fig9": "fig3b", "table1": "fig6", "fig3": None, "fig4": None, "fig5": None, "appendix": None,
           "main": None,
           "fig11": "gains_nyu", "table4": "gains_nyu", "table5": "gains_nyu",
           "fig12": "cifar", "fig13": "cifar", "fig14": "cifar",
           "table6": "cifar", "table7": "cifar", "table8": "cifar", "table9": "cifar"}
GROUPS = {"fig3": ["fig3a", "fig3b"], "fig4": ["fig4a", "fig4b"], "fig5": ["fig5a", "fig5b"],
          "appendix": ["gains_nyu", "cifar"],
          "main": ["table2", "indices", "fig2", "fig7", "fig3a", "fig3b", "fig8", "fig4a", "fig4b",
                   "fig5a", "fig5b", "fig6", "fig10", "table3"]}


def run(cfg: Config, figs=("all",), smoke=False):
    set_style()
    device = resolve_device(cfg.device)
    print(f"device: {device}")
    _seed(cfg.seed)
    data = load_data(cfg, device, smoke=smoke)
    ctx = Ctx(cfg, data, smoke=smoke)
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.out_dir) / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))

    wanted = []
    for f in (FIGURES if "all" in figs else figs):
        f = f.lower()
        if f in GROUPS:
            wanted += GROUPS[f]
        elif f in ALIASES and ALIASES[f]:
            wanted.append(ALIASES[f])
        elif f in FIGURES:
            wanted.append(f)
        else:
            raise ValueError(f"unknown figure '{f}'; choose from {sorted(FIGURES) + sorted(ALIASES)}")
    wanted = list(dict.fromkeys(wanted))

    timings = {}
    for name in wanted:
        print(f"\n===== {name} =====")
        t0 = time.time()
        FIGURES[name](ctx)
        timings[name] = time.time() - t0
        print(f"[{name}] {timings[name]:.1f} s")

    (Path(cfg.out_dir) / "timings.json").write_text(json.dumps(timings, indent=2))
    (Path(cfg.out_dir) / "cs_failures.json").write_text(json.dumps(CS_FAILURES, indent=2))
    if CS_FAILURES:
        print(f"\nWARNING: {len(CS_FAILURES)} infeasible Cauchy-Schwarz allocations "
              f"(see cs_failures.json): the closed-form certificate is invalid there.")
    print(f"\nDone. Outputs in {_disp(cfg.out_dir)}")
    return ctx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figs", nargs="+", default=["all"],
                    help="figures/tables to produce (e.g. fig3b fig6 table2), default: all")
    ap.add_argument("--out", default=None, help="output folder")
    ap.add_argument("--mat", default=None, help="path to nyu_depth_v2_labeled.mat")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true", help="synthetic data, tiny settings")
    args = ap.parse_args(argv)

    cfg = smoke_config() if args.smoke else Config()
    if args.out:
        cfg.out_dir = args.out
    if args.mat:
        cfg.mat_path = args.mat
    if args.device:
        cfg.device = args.device
    run(cfg, figs=args.figs, smoke=args.smoke)


if __name__ == "__main__":
    main()
