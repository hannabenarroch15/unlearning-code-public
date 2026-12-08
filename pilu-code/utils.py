import copy, math
from scipy.optimize import brentq
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
import math
from scipy.optimize import minimize_scalar
from tqdm import tqdm
import json
from sklearn.linear_model import LogisticRegression
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import gaussian_kde
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve
from scipy.stats import norm
from itertools import cycle
import torch.nn.functional as F
from typing import Optional, Tuple
from scipy.optimize import brentq 
from scipy.stats import chi2
from scipy.stats import ncx2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KernelDensity
from matplotlib.lines import Line2D
import time
import os
try:
    from opacus import PrivacyEngine
    import opacus
except ImportError:
    PrivacyEngine = None
    opacus = None
import matplotlib.cm as cm
from matplotlib.lines import Line2D
import pandas as pd
from tqdm import tqdm
from typing import Dict, Optional, Sequence, Tuple


def epsilon_expression_new(
    T: int,
    K: int,
    sigma_hist,          # length T (training sigmas)
    sigma_new: float,    # scalar sigma for unlearning steps
    eta: float,          # shared step size for training and unlearning
    m: float,
    delta: float,
    sens               # length >= T+K (sensitivities timeline)
):
    """
    Constant step size shared by training and unlearning.

    Timeline length N_total = T + K:
      eta_1..eta_T           = eta
      eta_{T+1}..eta_{T+K}   = eta

    Uses weights_t = prod_{j>t} (1 - eta_j m).
    With 2 constants, weights are piecewise geometric and we can compute A,B in O(T+K)
    WITHOUT building eta_full or doing a suffix loop.
    """

    T = int(T); K = int(K)
    if T < 0 or K < 0:
        raise ValueError("T, K must be ≥ 0.")

    sigma_hist = np.asarray(sigma_hist, dtype=float)
    sens = np.asarray(sens, dtype=float)

    if sigma_hist.shape[0] != T:
        raise ValueError(f"sigma_hist must have length T={T}, got {sigma_hist.shape[0]}.")
    if sens.shape[0] < T + K:
        raise ValueError(f"sens must have length ≥ T+K={T+K}, got {sens.shape[0]}.")

    eta = float(eta)
    c_tr = 1.0 - eta * float(m)
    c_un = c_tr
    if c_tr <= 0.0 or c_un <= 0.0:
        raise ValueError("Need eta*m < 1 for contraction.")

    # ---------- Weights ----------
    # For t in training part (t = 1..T):
    #   w_t = c_tr^(T - t) * c_un^K
    # For t in unlearning part (t = T+1..T+K), let u = t-(T+1) in 0..K-1:
    #   w_t = c_un^(K-1-u)
    #
    # We'll work 0-indexed:
    # training indices i=0..T-1 correspond to t=i+1 => exponent (T-1-i)
    # unlearning indices j=0..K-1 correspond to u=j => exponent (K-1-j)

    c_un_pow_K = (c_un ** K) if K > 0 else 1.0

    # training weights vector: length T
    if T > 0:
        exp_tr = (T - 1) - np.arange(T, dtype=int)
        w_tr = (c_tr ** exp_tr) * c_un_pow_K
    else:
        w_tr = np.empty((0,), dtype=float)

    # unlearning weights vector: length K
    if K > 0:
        exp_un = (K - 1) - np.arange(K, dtype=int)
        w_un = (c_un ** exp_un)
    else:
        w_un = np.empty((0,), dtype=float)

    # ---------- Numerator A ----------
    # A = sum_{t=1}^{T} w_tr[t] * sens[t]  + sum_{t=T+1}^{T+K} w_un[u] * sens[T+u]
    A = 0.0
    if T > 0:
        A += float(np.dot(w_tr, sens[:T]))
    if K > 0:
        A += float(np.dot(w_un, sens[T:T+K]))

    # ---------- Denominator B ----------
    # Your convention: B2 = sum sigma_t^2 * w_t^2 (no eta inside)
    # Training part: sigma_hist[t]^2 * w_tr[t]^2
    # Unlearning part: sigma_new^2 * w_un[u]^2
    # B2 = 0.0
    # if T > 0:
    #     B2 += float(np.dot((sigma_hist ** 2), (w_tr ** 2)))
    # if K > 0:
    #     B2 += float((sigma_new ** 2) * np.sum(w_un ** 2))

    # Alternative if noise is sqrt(2*eta)*sigma: uncomment this and comment the B2 above.
    B2 = 0.0
    if T > 0:
        B2 += float(np.dot((2.0 * eta) * (sigma_hist ** 2), (w_tr ** 2)))
    if K > 0:
        B2 += float((2.0 * eta) * (sigma_new ** 2) * np.sum(w_un ** 2))

    if A == 0.0:
        return 0.0

    if B2 <= 0.0:
        return float("inf")

    B = float(np.sqrt(max(B2, 1e-300)))

    mu = abs(A) / B if B > 0.0 else float("inf")
    return solve_epsilon(delta_target=delta, mu=mu)

SQRT1_2 = 1.0 / math.sqrt(2.0)
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)

def _safe_log1p(x: float) -> float:
    # log(1+x) stable
    return math.log1p(x)

def _log_erfc(x: float) -> float:
    # log(erfc(x)) stable pour x>0
    # Approche simple: pour x<=25, on calcule directement; sinon, approx asymptotique.
    if x <= 25.0:
        v = math.erfc(x)
        if v <= 0.0:
            # secours: asymptotique
            return -x*x - math.log(x*math.sqrt(math.pi))
        return math.log(v)
    # Asymptotique: erfc(x) ~ (exp(-x^2) / (x*sqrt(pi))) * (1 - 1/(2x^2) + ...)
    return (-x*x) - math.log(x*math.sqrt(math.pi))

def log_phi_cdf(x: float) -> float:
    """
    log Φ(x) stable (Φ = cdf N(0,1)).
    Utilise: Φ(x) = 0.5 * erfc(-x/√2).
    Gère les grandes valeurs |x|.
    """
    if x < -10.0:
        # queue gauche: log Φ(x) ~ log φ(x) - log(-x) - log(1) ... (Mills ratio 1er ordre)
        # log φ(x) = -0.5 x^2 - 0.5 log(2π)
        return -0.5 * x * x - LOG_SQRT_2PI - math.log(-x)
    elif x > 10.0:
        # Φ(x) ≈ 1 - Φc(x), avec Φc(x)=0.5*erfc(x/√2) très petit
        # log Φ(x) ≈ log(1 - tiny) ≈ -tiny (mais safe via log1p)
        xc = x * SQRT1_2
        log_phic = math.log(0.5) + _log_erfc(xc)     # log Φc(x)
        phic = math.exp(log_phic)
        return _safe_log1p(-phic)                    # log(1 - Φc)
    else:
        # zone sûre: on peut calculer Φ et prendre log
        v = 0.5 * (1.0 + math.erf(x * SQRT1_2))
        # clamp min pour éviter log(0)
        return math.log(max(v, 1e-300))

def _logdiffexp(a: float, b: float) -> float:
    """
    log( exp(a) - exp(b) ) de manière stable; suppose a>b.
    """
    if b >= a:
        # numériquement 0 (ou négatif) : retourne -inf -> 0 après exp
        return float("-inf")
    return a + _safe_log1p(-math.exp(b - a))

def delta_of_epsilon_stable(epsilon: float, mu: float) -> float:
    """
    δ(ε; μ) = Φ(-ε/μ + μ/2) - e^ε Φ(-ε/μ - μ/2), calculé en log-espace.
    """
    a = -epsilon / mu
    z1 = a + 0.5 * mu
    z2 = a - 0.5 * mu

    logPhi1 = log_phi_cdf(z1)          # log Φ(z1)
    logPhi2 = log_phi_cdf(z2)          # log Φ(z2)
    # On veut: exp(logPhi1) - exp(epsilon + logPhi2)
    A = logPhi1
    B = epsilon + logPhi2

    if A <= B:
        # la différence est <=0; numériquement 0 (δ >= 0 de toute façon).
        return 0.0
    return math.exp(_logdiffexp(A, B))

def solve_epsilon(delta_target: float,
                  mu: float,
                  bracket: Tuple[float, float] = (1e-15, 400.0),
                  tol: float = 1e-10,
                  maxiter: int = 100) -> float:
    """
    Résout δ(ε; μ) = δ_target pour ε, avec δ calculée de façon stable.
    Expansion automatique du bracket si besoin.
    """
    if not (0.0 < delta_target < 1.0):
        raise ValueError("delta_target must be between 1e-300 et 1.")
    if mu <= 0.0:
        raise ValueError("mu must be positive.")

    f = lambda eps: delta_of_epsilon_stable(eps, mu) - delta_target
    lo, hi = bracket
    flo, fhi = f(lo), f(hi)

    if flo <= 0.0:
        return 0.0

    # Si pas de changement de signe, on agrandit hi (δ décroît en général avec ε)
    expand_factor = 2.0
    max_hi = 1e6
    it = 0
    while flo * fhi > 0.0 and hi < max_hi:
        hi *= expand_factor
        fhi = f(hi)
        it += 1
        if it > 25:
            break

    # Si toujours pas, on tente vers le bas sur lo
    while flo * fhi > 0.0 and lo > 1e-15:
        lo *= 0.5
        flo = f(lo)
        it += 1
        if it > 50:
            break

    if flo * fhi > 0.0:
        # Aucun croisement: soit δ(lo)<δ_target<δ(hi) n'est pas vrai,
        # soit δ est quasi plate. On retourne hi (limite) pour ne pas planter.
        return hi

    return brentq(f, lo, hi, xtol=tol, maxiter=maxiter)

def epsilon_to_mu(epsilon_target, delta_target, mu_lo=1e-12, mu_hi=10.0):
    """
    Solve delta_of_epsilon_stable(epsilon_target, mu) = delta_target for mu.
    """
    if epsilon_target <= 0:
        raise ValueError("epsilon_target must be > 0.")
    if not (0.0 < delta_target < 1.0):
        raise ValueError("delta_target must be in (0,1).")

    f = lambda mu: delta_of_epsilon_stable(epsilon_target, mu) - delta_target

    flo = f(mu_lo)
    fhi = f(mu_hi)

    while flo < 0 and mu_lo > 1e-18:
        mu_lo *= 0.1
        flo = f(mu_lo)

    while fhi > 0 and mu_hi < 1e8:
        mu_hi *= 2.0
        fhi = f(mu_hi)

    if flo * fhi > 0:
        raise RuntimeError(
            f"Could not bracket mu: f(mu_lo)={flo:.3e}, f(mu_hi)={fhi:.3e}"
        )

    return brentq(f, mu_lo, mu_hi, xtol=1e-12, maxiter=500)

class EpsilonRunner:
    def __init__(self,
                 T: int,
                 sens: np.ndarray,
                 eta: float,
                 m: float,
                 sigma_hist: list,   # length T
                 sigma_new: float,
                 delta: float):
        self.T = int(T)
        self.sens = np.asarray(sens, dtype=float)

        self.eta = float(eta)
        self.m = float(m)

        self.sigma_hist = np.asarray(sigma_hist, dtype=float)  # length T
        self.sigma_new = float(sigma_new)
        self.delta = float(delta)

        self._K = 0

        if self.sigma_hist.shape[0] != self.T:
            raise ValueError(f"sigma_hist must have length T={self.T}, got {self.sigma_hist.shape[0]}.")
        if self.sens.shape[0] < self.T:
            raise ValueError("sens must have length ≥ T (need s_1..s_T).")

    @property
    def K(self) -> int:
        return self._K

    def epsilon_current(self) -> float:
        return epsilon_expression_new(
            T=self.T,
            K=self._K,
            sigma_hist=self.sigma_hist,
            sigma_new=self.sigma_new,
            eta=self.eta,
            m=self.m,
            delta=self.delta,
            sens=self.sens
        )

    def step_increase_K(self, next_sens_value: float) -> None:
        self._K += 1
        idx = self.T + (self._K - 1)
        if self.sens.shape[0] <= idx:
            self.sens = np.concatenate([self.sens, np.asarray([next_sens_value], dtype=float)])
        else:
            self.sens[idx] = float(next_sens_value)

    def set_K(self, K: int) -> None:
        if K < 0:
            raise ValueError("K must be >= 0")
        needed = self.T + K
        if self.sens.shape[0] < needed:
            raise ValueError(f"sens must have length ≥ T + K (= {needed}) for set_K.")
        self._K = int(K)

# ============================================================
# 3) search_K_fast / search_sigma_fast : updated signatures
# ============================================================
def search_K_fast(T: int,
                  sigma_hist: list,
                  sigma_new: float,
                  sens: np.ndarray,
                  target_epsilon: float,
                  eta: float,
                  m: float,
                  delta: float,
                  K_max: int = 200) -> Optional[int]:

    sens_ext = np.asarray(sens, dtype=float)
    needed = T + K_max
    if sens_ext.shape[0] < needed:
        sens_ext = np.concatenate([sens_ext, np.zeros(needed - sens_ext.shape[0], dtype=float)])

    runner = EpsilonRunner(
        T=T,
        sens=sens_ext,
        eta=eta,
        m=m,
        sigma_hist=sigma_hist,
        sigma_new=sigma_new,
        delta=delta
    )

    base_idx = T

    runner.step_increase_K(next_sens_value=sens_ext[base_idx])
    if runner.epsilon_current() <= target_epsilon:
        return 1

    for K in range(2, K_max + 1):
        runner.step_increase_K(next_sens_value=sens_ext[base_idx + (K - 1)])
        if runner.epsilon_current() <= target_epsilon:
            return K
    return None

def search_sigma_fast(target_K: int, T: int,
                      sigma_hist: list, sens: np.ndarray,
                      epsilon: float,
                      eta: float,
                      m: float, delta: float,
                      lower: float = 1e-6, upper: float = 20.0,
                      tol: float = 1e-6, K_max: int = 1000) -> Optional[float]:

    def K_for_sigma2(sig2: float) -> Optional[int]:
        return search_K_fast(
            T=T,
            sigma_hist=sigma_hist,
            sigma_new=sig2,
            sens=sens,
            target_epsilon=epsilon,
            eta=eta,
            m=m,
            delta=delta,
            K_max=K_max
        )

    Ku = K_for_sigma2(upper)
    tries = 0
    while (Ku is None or Ku > target_K) and tries < 20:
        upper *= 2.0
        Ku = K_for_sigma2(upper)
        tries += 1
    if Ku is None or Ku > target_K:
        return None

    Kl = K_for_sigma2(lower)
    tries = 0
    while (Kl is not None and Kl <= target_K) and tries < 20 and lower > 1e-12:
        lower *= 0.5
        Kl = K_for_sigma2(lower)
        tries += 1

    if Kl is not None and Kl <= target_K:
        return lower

    while upper - lower > tol:
        mid = 0.5 * (lower + upper)
        Km = K_for_sigma2(mid)
        if Km is not None and Km <= target_K:
            upper = mid
        else:
            lower = mid
    return upper



# def _logsumexp(vals):
#     m = max(vals)
#     return m + math.log(sum(math.exp(v - m) for v in vals))

# def _log_binom(n, k):
#     # log( n choose k ) via lgamma
#     return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def effective_dp_steps(steps: int, n: int, b: int) -> int:
    if not (1 <= b <= n):
        raise ValueError("b must satisfy 1 <= b <= n")
    if b == n:
        return int(steps)
    M = math.ceil(n / b)   # batches per cycle
    return math.ceil(steps / M)

def epsilon_from_nu_rdp_gaussian(*, nu: float, steps: int, delta: float, n: int, b: int, alphas=None) -> float:
    """
    Unified accountant:
      - full batch if b == n
      - cyclic deterministic minibatch if b < n

    Uses the same Gaussian RDP formula, but with an effective number of steps.
    """
    if alphas is None:
        alphas = list(range(2, 65)) + [80, 100, 128, 160, 200, 256]

    if nu <= 0:
        return float("inf")
    if steps < 1 or not (0 < delta < 1):
        raise ValueError("Bad parameters.")
    if not (1 <= b <= n):
        raise ValueError("b must be in [1, n].")

    steps_eff = effective_dp_steps(steps, n, b)

    log_1_over_delta = math.log(1.0 / delta)
    best = float("inf")

    for a in alphas:
        eps_rdp_total = steps_eff * (a / (2.0 * nu * nu))
        eps = eps_rdp_total + log_1_over_delta / (a - 1.0)
        best = min(best, eps)

    return best

def calibrate_nu_for_epsilon(
    *, epsilon_max: float, delta: float, steps: int, n: int, b: int,
    nu_lo: float = 1e-4, nu_hi: float = 1e4, iters: int = 60
) -> float:
    if epsilon_max <= 0:
        raise ValueError("epsilon_max must be > 0")

    while epsilon_from_nu_rdp_gaussian(
        nu=nu_hi, steps=steps, delta=delta, n=n, b=b
    ) > epsilon_max:
        nu_hi *= 2.0
        if nu_hi > 1e8:
            raise RuntimeError("Could not find nu_hi making epsilon <= epsilon_max.")

    lo, hi = nu_lo, nu_hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        eps_mid = epsilon_from_nu_rdp_gaussian(
            nu=mid, steps=steps, delta=delta, n=n, b=b
        )
        if eps_mid <= epsilon_max:
            hi = mid
        else:
            lo = mid
    return hi

# -----------------------------
# Helpers: sigmoid + metrics
# -----------------------------
def _sigmoid(z):
    return torch.sigmoid(z)

def validate_task(task):
    if task not in ("regression", "classification"):
        raise ValueError("task must be 'regression' or 'classification'")

def validate_classification_sigma1(task, sigma1):
    validate_task(task)
    if task == "classification" and float(sigma1) != 0.0:
        raise ValueError("Our classification accounting requires sigma1=0.")

def split_total_delta(delta_total, sigma1):
    delta_total = float(delta_total)
    if not (0.0 < delta_total < 1.0):
        raise ValueError("delta must be in (0, 1).")
    if float(sigma1) == 0.0:
        return delta_total, 0.0
    return 0.5 * delta_total, 0.5 * delta_total

def resolve_delta_allocation(delta, sigma1, delta_s=None):
    if delta_s is None:
        return split_total_delta(delta, sigma1)
    delta = float(delta)
    delta_s = float(delta_s)
    if float(sigma1) == 0.0:
        return delta, 0.0
    if not (0.0 < delta < 1.0) or not (0.0 < delta_s < 1.0):
        raise ValueError("delta and delta_s must be in (0, 1).")
    return delta, delta_s

def classification_smoothness_factor(d_out):
    return 0.25 if int(d_out) == 1 else 0.5

def classification_gradient_bound(d_out):
    return 1.0 if int(d_out) == 1 else math.sqrt(2.0)

def classification_probs_from_logits(logits):
    if logits.dim() == 1:
        logits = logits.unsqueeze(1)
    if logits.shape[1] == 1:
        return torch.sigmoid(logits)
    return torch.softmax(logits, dim=1)

def classification_residual_from_logits(logits, y):
    if logits.dim() == 1:
        logits = logits.unsqueeze(1)
    if logits.shape[1] == 1:
        if y.dim() == 1:
            y01 = y.view(-1, 1).to(dtype=logits.dtype, device=logits.device)
        elif y.shape[1] == 1:
            y01 = y.to(dtype=logits.dtype, device=logits.device)
        else:
            y01 = y.argmax(dim=1, keepdim=True).to(dtype=logits.dtype, device=logits.device)
        return torch.sigmoid(logits) - y01

    if y.dim() == 1:
        y_prob = F.one_hot(y.long(), num_classes=logits.shape[1]).to(dtype=logits.dtype, device=logits.device)
    else:
        y_prob = y.to(dtype=logits.dtype, device=logits.device)
    return torch.softmax(logits, dim=1) - y_prob

def task_residual(w, X, y, task="regression"):
    validate_task(task)
    logits_or_pred = X @ w
    if logits_or_pred.dim() == 1:
        logits_or_pred = logits_or_pred.unsqueeze(1)
    if y.dim() == 1:
        y = y.unsqueeze(1)
    if task == "classification":
        return classification_residual_from_logits(logits_or_pred, y)
    return logits_or_pred - y

def logistic_sensitivity_value(w, xi, yi, wi, eta, xi_norm=None):
    logits = xi @ w
    if logits.dim() == 0:
        logits = logits.view(1)
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)
    yi_row = yi
    if yi_row.dim() == 0:
        yi_row = yi_row.view(1)
    if yi_row.dim() == 1:
        yi_row = yi_row.unsqueeze(0)
    r = classification_residual_from_logits(logits, yi_row).squeeze(0)
    r_norm = torch.linalg.vector_norm(r)
    if xi_norm is None:
        xi_norm = float(torch.linalg.vector_norm(xi).item())
    return float(float(eta) * float(wi) * float(xi_norm) * float(r_norm.item()))

@torch.no_grad()
def classification_accuracy(w, X, y):
    """
    Accuracy for binary logistic (d=1) or multiclass softmax (d>1).
    
    - w : (p,1) or (p,d)
    - X : (n,p)
    - y : (n,), (n,1), or one-hot (n,d)
    """
    device = w.device if torch.is_tensor(w) else X.device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device)
    w = torch.as_tensor(w, device=device, dtype=torch.float32)
    if w.dim() == 1:
        w = w.unsqueeze(1)

    logits = X @ w
    if logits.dim() == 1:
        logits = logits.unsqueeze(1)

    if logits.shape[1] == 1:
        y_pred = (logits[:, 0] >= 0.0).long()
        if y.dim() == 2 and y.shape[1] > 1:
            y_true = y.argmax(dim=1).long()
        else:
            y_true = (y.reshape(-1).float() >= 0.5).long()
    else:
        y_pred = logits.argmax(dim=1)
        if y.dim() == 2:
            y_true = y.argmax(dim=1).long()
        else:
            y_true = y.long()

    return (y_pred == y_true).float().mean().item()

def rmse(w, X, y):
    """
    Root mean squared error: sqrt( (1/n) * sum_i ||x_i^T w - y_i||^2 ).
    Shapes:
      X: (n, p)
      y: (n,) or (n, k)
      w: (p,) if y is (n,), else (p, k)
    """
    device = w.device
    X = X.to(device)
    y = y.to(device)
    w = w.to(device)

    n = X.shape[0]
    res = (X @ w).reshape(n, -1) - y.reshape(n, -1)   # (n, k)
    return res.pow(2).sum(dim=1).mean().sqrt().item()

# ---------------------------------------
# Langevin step (ridge vs logistic)
# ---------------------------------------
@torch.no_grad()
def langevin_step_weighted(w, X, y, weights, lambd, sigma, eta, task="regression"):
    # assume: all tensors already on same device/dtype
    R = task_residual(w, X, y, task)          # (n,d)
    grad = X.t() @ (weights[:, None] * R) + lambd * w

    if sigma == 0.0:
        return w - eta * grad, grad
    noise_scale = math.sqrt(2.0 * eta) * float(sigma)
    #noise_scale = float(sigma)
    w = w - eta * grad + noise_scale * torch.randn_like(w)
    return w, grad

@torch.no_grad()
def langevin_step_weighted_per_sample_clip(
    w, X, y, weights, lambd, sigma, eta, C,
    x_norms=None, eps=1e-12, task="regression"
):
    """
    EXACT same semantics as:
      g_i = x_i (weights_i * r_i)^T
      clip each g_i by Frobenius norm (== flatten L2 norm)
      sum_i g_i, add lambd*w, GD step, then add Langevin noise

    But avoids allocating (n,p,d_out).

    Key identity:
      || x_i (weights_i r_i)^T ||_F = |weights_i| * ||x_i||_2 * ||r_i||_2
    """
    # residuals (n, d_out)
    R = task_residual(w, X, y, task)

    # cacheable (n,) : compute once outside training loop if X fixed
    if x_norms is None:
        x_norms = torch.linalg.norm(X, dim=1)

    # (n,)
    r_norms = torch.linalg.norm(R, dim=1)

    # (n,) Frobenius norm of per-sample gradient under your flattening
    g_norms = (weights.abs() * x_norms * r_norms).clamp_min(eps)

    # (n,) clipping factors
    alpha = torch.clamp(float(C) / g_norms, max=1.0)

    # aggregate without (n,p,d_out):
    # sum_i alpha_i * x_i (weights_i r_i)^T = X^T @ ((alpha*weights)[:,None] * R)
    S = (alpha * weights).unsqueeze(1) * R       # (n, d_out)
    grad_data = X.T @ S                          # (p, d_out)

    grad = grad_data + float(lambd) * w
    w_next = w - float(eta) * grad

    if sigma != 0.0:
        noise_scale = math.sqrt(2.0 * float(eta)) * float(sigma)
        w_next = w_next + noise_scale * torch.randn_like(w)

    return w_next, grad

# ---- fast POINTWISE clipped Langevin step
def langevin_step_weighted_pointwise_bound(
    w, Xb, yb, wb, lambd, sigma, eta, G_clip, learning=True, task="regression"
):
    nb = Xb.shape[0]

    # residuals
    R = task_residual(w, Xb, yb, task)      # (nb, d)

    # per-example gradients: g_j = w_j x_j r_j^T
    # shape: (nb, p, d)
    g = wb[:, None, None] * Xb[:, :, None] * R[:, None, :]

    if learning : # Frobenius norm per example
        g_norm = torch.linalg.vector_norm(
            g.reshape(nb, -1), dim=1
        )  # (nb,)

        # Detection of threshold violation (no clipping)
        exceed_mask = g_norm > G_clip  # (nb,)

        if exceed_mask.any():
            # You can choose how verbose you want this to be
            print(
                f"[WARNING] G_clip dépassé pour "
                f"{exceed_mask.sum().item()}/{nb} gradients "
                f"(max = {g_norm.max().item():.4f}, G_clip = {G_clip})"
            )

    # aggregate + ridge
    grad = g.sum(dim=0) + lambd * w         # (p, d)

    # Langevin update
    if sigma == 0.0:
        return w - eta * grad, grad

    noise_scale = math.sqrt(2.0 * eta) * float(sigma)
    #noise_scale = float(sigma)
    w = w - eta * grad + noise_scale * torch.randn_like(w)
    return w, grad

# ------------------------------------------------------------
# DP-GD step (full batch), aligned with your weighted gradient
# ------------------------------------------------------------
@torch.no_grad()
def dp_gd_step_weighted(
    w, X, y, weights, lambd, eta,
        *, G_clip: float, nu: float,
        x_norms=None, eps: float = 1e-12,
        task: str = "regression"
    ):
    """
    Memory-efficient full-batch DP-GD step.

    Implements:
      g_i = x_i (weight_i * (x_i w - y_i))^T     (p, d_out) per sample
      g_i <- clip(g_i, G_clip)
      g = sum_i g_i
      g <- g + N(0, (nu*G_clip)^2 I)
      w <- w - eta * (g + lambd*w)

    Avoids materializing the full tensor of shape (n, p, d_out).

    Args:
      w:        (p, d_out)
      X:        (n, p)
      y:        (n, d_out)
      weights:  (n,)
      lambd:    ridge coefficient
      eta:      step size
      G_clip:   per-sample clipping norm
      nu:       Gaussian noise multiplier
      x_norms:  optional precomputed ||x_i||_2, shape (n,)
      eps:      numerical floor for norms
    """
    # Residuals: (n, d_out)
    R = task_residual(w, X, y, task)

    # Precompute or reuse ||x_i||
    if x_norms is None:
        x_norms = torch.linalg.vector_norm(X, dim=1)

    # ||r_i||
    r_norms = torch.linalg.vector_norm(R, dim=1)

    # ||g_i||_F = |weight_i| * ||x_i|| * ||r_i||
    g_norms = (weights.abs() * x_norms * r_norms).clamp_min(eps)

    # clipping factors alpha_i = min(1, G_clip / ||g_i||)
    factors = torch.clamp(float(G_clip) / g_norms, max=1.0)

    # Aggregate clipped gradients without building (n,p,d):
    # sum_i alpha_i * x_i (weight_i r_i)^T = X^T @ ((alpha_i * weight_i) r_i)
    S = (factors * weights).unsqueeze(1) * R      # (n, d_out)
    g = X.T @ S                                   # (p, d_out)

    # Gaussian DP noise on aggregated data-dependent gradient
    if nu != 0.0:
        g = g + torch.randn_like(g) * (float(nu) * float(G_clip))

    # Ridge term is data-independent, so added after DP aggregation
    w = w - float(eta) * (g + float(lambd) * w)
    return w, g

# ------------------------------------------------
# Per-sample gradients (pour sensibilités, ranking)
# ------------------------------------------------
def compute_gradients(w, X, y, device="cpu", task="regression"):
    """
    Renvoie les gradients par échantillon.
    - regression (RMSE): shape (n, d) ou (n, d, k)
    - logistic: shape (n, d)
    """
    w = w.to(device); X = X.to(device); y = y.to(device)

    # Compat multi-sorties: si y/w sont 2D -> (n,d,k), sinon (n,d)
    R = task_residual(w, X, y, task)
    if R.dim() == 1:
        # (n,d)
        grad_per_sample = X * R.unsqueeze(1)
    else:
        # (n,d,k)  via broadcasting
        grad_per_sample = X[:, :, None] * R[:, None, :]
    return grad_per_sample

def projected_mean_and_variance_along_x_vectorized(
    M, b, w0, x,
    eta: float,
    sigma_vec,
    T: int,
    *,
    use_conv1d: bool = True,
):
    """
    Version optimisée:
      - supprime la double boucle O(T^2) pour la variance
      - garde une seule boucle O(T) pour la moyenne (scan) et pour q_k
      - variance via convolution (conv1d) ou via matmul Toeplitz-lite

    Retour:
      mus  : (T, d)  moyenne de x^T theta_t, t = 0..T-1 (avant la mise a jour du pas t)
      vars_: (T,)    variance de x^T theta_t (vars_[0] = 0, theta_0 deterministe)
    """
    device = M.device
    dtype  = M.dtype

    # --- Cast & checks ---
    x  = torch.as_tensor(x, device=device, dtype=dtype).view(-1)            # (p,)
    b  = torch.as_tensor(b, device=device, dtype=dtype)                     # (p,d)
    w0 = torch.as_tensor(w0, device=device, dtype=dtype)                    # (p,d)

    sigma_vec = torch.as_tensor(sigma_vec, device=device, dtype=dtype).view(-1)
    if sigma_vec.numel() < T:
        raise ValueError(f"sigma_vec must have length ≥ T (= {T}), got {sigma_vec.numel()}.")

    sigma_sq = (sigma_vec[:T] ** 2)                                         # (T,)

    p, d = w0.shape

    # --- 1) q_k = || (M^T)^k x ||^2, k=0..T-1 (O(T) matvecs) ---
    q = torch.empty(T, device=device, dtype=dtype)
    v = x.clone()
    Mt = M.transpose(0, 1)
    for k in range(T):
        q[k] = torch.dot(v, v)
        v = Mt @ v

    # --- 2) mean scan: m_t = M m_{t-1} + eta b, mus[t-1] = x^T m_t ---
    mus = torch.empty(T, d, device=device, dtype=dtype)
    m_t = w0

    for t in range(T):
        m_t = M @ m_t + eta * b
        mus[t] = x @ m_t

    # --- 3) vars via convolution: var[t] = 2*eta * sum_{j=0..t} sigma_sq[j] * q[t-j] ---
    # This is the standard causal convolution of sigma_sq with q.
    if use_conv1d:
        # conv1d does cross-correlation, so we flip the kernel to get convolution.
        # We want out[t] = sum_j sigma_sq[j] * q[t-j]
        # => out = conv(q, flip(sigma_sq)) with left padding (causal).
        q_ = q.view(1, 1, -1)                                               # (1,1,T)
        k_ = torch.flip(sigma_sq, dims=(0,)).view(1, 1, -1)                 # (1,1,T)
        # Left pad by (T-1) to make it causal and keep length T
        q_pad = F.pad(q_, (T - 1, 0))                                       # (1,1,2T-1)
        out = F.conv1d(q_pad, k_)                                           # (1,1,T)
        conv = out.view(-1)                                                 # (T,)
    else:
        # fallback vectorized via Toeplitz-like lower-triangular build (O(T^2) memory/time)
        # Not recommended for large T; kept for completeness.
        idx = torch.arange(T, device=device)
        # L[t,j] = q[t-j] if j<=t else 0
        tj = idx[:, None] - idx[None, :]
        L = torch.where(tj >= 0, q[tj.clamp(min=0)], torch.zeros((), device=device, dtype=dtype))
        conv = L @ sigma_sq

    vars_ = (2.0 * eta) * conv
    #vars_ = conv

    # Shift to the iterate at which the sensitivity of step t is evaluated:
    # Delta_{i,t} uses theta_t, the state BEFORE the update of step t (t = 0..T-1).
    # theta_0 = w0 is deterministic (zero variance); the moments of theta_t, t >= 1,
    # are those of the t-th update computed above.
    mus_pre = torch.empty_like(mus)
    mus_pre[0] = x @ w0
    mus_pre[1:] = mus[:-1]
    vars_pre = torch.zeros_like(vars_)
    vars_pre[1:] = vars_[:-1]
    return mus_pre, vars_pre

def noncentral_chi_radius(mu_r_norm: float, var_s: float,
                          delta_k: float, d: int) -> float:
    """
    Rayon R_k tel que P(||r|| <= R_k) >= 1 - delta_k
    où r ~ N(mu_r, var_s I_d).

    Utilise le quantile exact de la loi χ² non centrale :
      ||r||^2 / var_s ~ χ'^2_d(λ^2) avec λ^2 = ||mu_r||^2 / var_s.
    """
    if var_s <= 0:
        # variance quasi nulle -> r ≈ mu_r deterministe
        return mu_r_norm

    # paramètre de noncentralité λ^2
    lambda_sq = (mu_r_norm ** 2) / var_s

    # quantile 1 - delta_k de la χ² non centrale
    # on clip delta_k pour éviter les problèmes numériques extrêmes
    delta_k = float(np.clip(delta_k, 1e-16, 1 - 1e-16))
    q = ncx2.ppf(1.0 - delta_k, df=d, nc=lambda_sq)

    # rayon final
    return math.sqrt(var_s * q)

@torch.no_grad()
def compute_mean_residual_matrix_ridge(
    X,
    y,
    weights,
    lambd,
    T,
    w_init,
    eta,
    device=None,
    return_numpy=True,
):
    """
    Compute the deterministic mean residuals
        r_{i,t}^{mean} = x_i^T m_t - y_i
    for all points i and times t=0,...,T-1
    under ridge/Langevin mean dynamics:
        m_{t+1} = M m_t + eta B

    Parameters
    ----------
    X : torch.Tensor or np.ndarray, shape (n,p)
    y : torch.Tensor or np.ndarray, shape (n,) or (n,d)
    weights : torch.Tensor or np.ndarray, shape (n,)
        Used to define the weighted ridge mean dynamics:
            A = X^T diag(weights) X + lambd I
            B = X^T diag(weights) y
    lambd : float
    T : int
    w_init : torch.Tensor or np.ndarray, shape (p,) or (p,d)
    eta : float
    device : torch.device or None
    return_numpy : bool

    Returns
    -------
    resid_mat : np.ndarray or torch.Tensor
        If y is scalar: shape (n, T)
        If y is vector-valued: shape (n, T, d)
    """
    if T <= 0:
        raise ValueError("T must be >= 1.")

    if device is None:
        if isinstance(w_init, torch.Tensor):
            device = w_init.device
        else:
            device = torch.device("cpu")

    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape

    if y.dim() == 1:
        y = y.unsqueeze(1)
    d_out = y.shape[1]

    w_init = torch.as_tensor(w_init, device=device, dtype=torch.float32)
    if w_init.dim() == 1:
        w_init = w_init.unsqueeze(1)

    if w_init.shape != (p, d_out):
        raise ValueError(
            f"w_init must have shape ({p}, {d_out}) or ({p},), got {tuple(w_init.shape)}."
        )

    # Weighted ridge mean dynamics
    # A = X^T diag(weights) X + lambd I
    # B = X^T diag(weights) y
    Xw = X * weights.unsqueeze(1)                  # (n,p)
    I_p = torch.eye(p, device=device, dtype=torch.float32)
    A = X.T @ Xw + float(lambd) * I_p              # (p,p)
    B = X.T @ (weights.unsqueeze(1) * y)           # (p,d)
    M = I_p - float(eta) * A                       # (p,p)

    m_t = w_init.clone()

    if d_out == 1:
        resid_mat = torch.empty((n, T), device="cpu", dtype=torch.float32)
    else:
        resid_mat = torch.empty((n, T, d_out), device="cpu", dtype=torch.float32)

    for t in range(T):
        m_t = M @ m_t + float(eta) * B             # (p,d)
        pred_t = X @ m_t                           # (n,d)
        resid_t = pred_t - y                       # (n,d)

        if d_out == 1:
            resid_mat[:, t] = resid_t[:, 0].detach().cpu()
        else:
            resid_mat[:, t, :] = resid_t.detach().cpu()

    if return_numpy:
        return resid_mat.numpy()
    return resid_mat
