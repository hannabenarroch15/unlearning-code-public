from utils import *
import math
import numpy as np
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
from tqdm import tqdm
from matplotlib.lines import Line2D

# ============================================================
# Small helpers
# ============================================================

def _as_2d_y(y, device=None):
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    if y.dim() == 1:
        y = y.unsqueeze(1)
    return y

def _as_y_for_task(y, task="regression", device=None):
    if task == "regression":
        return _as_2d_y(y, device=device)
    if task != "classification":
        raise ValueError("task must be 'regression' or 'classification'")

    y = torch.as_tensor(y, device=device)
    if y.dim() == 1:
        y_long = y.long()
        num_classes = int(y_long.max().item()) + 1 if y_long.numel() else 1
        if num_classes <= 2:
            return y_long.to(dtype=torch.float32).unsqueeze(1)
        return F.one_hot(y_long, num_classes=num_classes).to(dtype=torch.float32)
    if y.dim() == 2:
        return y.to(dtype=torch.float32)
    raise ValueError(f"y must be 1D or 2D, got shape {tuple(y.shape)}")

def _as_2d_w(w, device=None):
    w = torch.as_tensor(w, device=device, dtype=torch.float32)
    if w.dim() == 1:
        w = w.unsqueeze(1)
    return w

def _classification_accuracy_ridge_onehot(W, X, y):
    return float(classification_accuracy(W, X, y))

def _rmse_ridge(W, X, y):
    n = X.shape[0]
    resid = (X @ W).reshape(n, -1) - y.reshape(n, -1)
    return float(resid.pow(2).sum(dim=1).mean().sqrt().item())


def _solve_spd(H, B):
    H = H.to(dtype=torch.float32)
    B = B.to(device=H.device, dtype=torch.float32)
    if H.device.type == "mps":
        sol = torch.linalg.solve(H.cpu(), B.cpu())
        return sol.to(device=H.device)
    return torch.linalg.solve(H, B)


def _cg_solve_spd(hvp, b, *, tol=1e-6, max_iter=None):
    b = b.reshape(-1).to(dtype=torch.float32)
    if max_iter is None:
        max_iter = min(500, max(20, b.numel()))

    x = torch.zeros_like(b)
    r = b - hvp(x)
    p_vec = r.clone()
    rs_old = torch.dot(r, r)
    b_norm = torch.linalg.vector_norm(b).clamp_min(1e-12)

    if float(torch.sqrt(rs_old).item()) <= float(tol) * float(b_norm.item()):
        return x, {"iterations": 0, "rel_residual": 0.0, "converged": True}

    converged = False
    rel_residual = float("inf")
    it_done = 0
    for it in range(int(max_iter)):
        Ap = hvp(p_vec)
        denom = torch.dot(p_vec, Ap)
        if abs(float(denom.item())) <= 1e-30:
            it_done = it
            break

        alpha = rs_old / denom
        x = x + alpha * p_vec
        r = r - alpha * Ap

        rs_new = torch.dot(r, r)
        rel_residual = float((torch.sqrt(rs_new) / b_norm).item())
        it_done = it + 1
        if rel_residual <= float(tol):
            converged = True
            break

        beta = rs_new / rs_old.clamp_min(1e-30)
        p_vec = r + beta * p_vec
        rs_old = rs_new

    return x, {
        "iterations": int(it_done),
        "rel_residual": float(rel_residual),
        "converged": bool(converged),
        "max_iter": int(max_iter),
    }


@torch.no_grad()
def classification_loss_mean_objpert(W, X, y, weights, lam, b=None):
    """
    Mean logistic objective + objective perturbation:
      binary:    weighted BCEWithLogits
      multiclass: weighted softmax cross entropy
    plus (lam/2)||W||_F^2 + <b,W>/n.
    """
    X = torch.as_tensor(X, device=W.device, dtype=torch.float32)
    y = _as_y_for_task(y, task="classification", device=W.device)
    weights = torch.as_tensor(weights, device=W.device, dtype=torch.float32)
    W = _as_2d_w(W, device=W.device)

    n = X.shape[0]
    logits = X @ W
    if logits.dim() == 1:
        logits = logits.unsqueeze(1)

    if logits.shape[1] == 1:
        if y.dim() == 2 and y.shape[1] > 1:
            y01 = y.argmax(dim=1, keepdim=True).to(dtype=logits.dtype)
        else:
            y01 = y.reshape(-1, 1).to(dtype=logits.dtype)
        losses = F.binary_cross_entropy_with_logits(logits, y01, reduction="none").reshape(-1)
    else:
        if y.dim() == 1:
            y_prob = F.one_hot(y.long(), num_classes=logits.shape[1]).to(dtype=logits.dtype, device=logits.device)
        else:
            y_prob = y.to(dtype=logits.dtype, device=logits.device)
        losses = -(y_prob * F.log_softmax(logits, dim=1)).sum(dim=1)

    obj = (weights * losses).sum() / n + 0.5 * float(lam) * W.pow(2).sum()
    if b is not None:
        obj = obj + (b * W).sum() / n
    return obj


@torch.no_grad()
def classification_grad_github_style(W, X, y, weights, lam):
    """
    Unnormalized gradient for logistic classification:
      sum_i weights_i x_i (p(W,x_i)-y_i)^T + lam * |X| * W.
    """
    X = torch.as_tensor(X, device=W.device, dtype=torch.float32)
    y = _as_y_for_task(y, task="classification", device=W.device)
    weights = torch.as_tensor(weights, device=W.device, dtype=torch.float32)
    W = _as_2d_w(W, device=W.device)

    R = task_residual(W, X, y, task="classification")
    n_loc = X.shape[0]
    return X.T @ (weights[:, None] * R) + float(lam) * n_loc * W


@torch.no_grad()
def classification_hvp_github_style(W, X, weights, lam, V):
    X = torch.as_tensor(X, device=W.device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=W.device, dtype=torch.float32)
    W = _as_2d_w(W, device=W.device)
    V = _as_2d_w(V, device=W.device)

    logits = X @ W
    Z = X @ V
    if logits.dim() == 1:
        logits = logits.unsqueeze(1)
    if Z.dim() == 1:
        Z = Z.unsqueeze(1)

    if logits.shape[1] == 1:
        probs = torch.sigmoid(logits)
        JZ = probs * (1.0 - probs) * Z
    else:
        probs = torch.softmax(logits, dim=1)
        centered = Z - (probs * Z).sum(dim=1, keepdim=True)
        JZ = probs * centered

    n_loc = X.shape[0]
    return X.T @ (weights[:, None] * JZ) + float(lam) * n_loc * V


@torch.no_grad()
def binary_logistic_hessian_github_style(W, X, weights, lam):
    X = torch.as_tensor(X, device=W.device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=W.device, dtype=torch.float32)
    W = _as_2d_w(W, device=W.device)
    if W.shape[1] != 1:
        raise ValueError("binary_logistic_hessian_github_style requires d_out=1.")

    logits = X @ W
    probs = torch.sigmoid(logits).reshape(-1)
    curv = weights * probs * (1.0 - probs)
    n_loc, p = X.shape
    I_p = torch.eye(p, device=X.device, dtype=torch.float32)
    return X.T @ (curv[:, None] * X) + float(lam) * n_loc * I_p


@torch.no_grad()
def guo_grad_github_style(W, X, y, weights, lam, task="regression"):
    if task == "regression":
        return ridge_grad_github_style(W, X, y, weights, lam)
    if task == "classification":
        return classification_grad_github_style(W, X, y, weights, lam)
    raise ValueError("task must be 'regression' or 'classification'")


@torch.no_grad()
def gd_step_guo_objpert_github_style(W, X, y, weights, lam, eta, b=None, task="regression"):
    grad = guo_grad_github_style(W, X, y, weights, lam, task=task)
    if b is not None:
        grad = grad + b
    return W - float(eta) * grad, grad


@torch.no_grad()
def guo_lipschitz_strong_convexity_github_style(X, weights, lam, d_out, task="regression"):
    X = torch.as_tensor(X, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=X.device, dtype=torch.float32)
    n_loc, p = X.shape

    X_eval = X.detach().cpu().to(dtype=torch.float64)
    w_eval = weights.detach().cpu().to(dtype=torch.float64)
    gram = X_eval.T @ (w_eval[:, None] * X_eval)
    gram = 0.5 * (gram + gram.T)
    eigmax = torch.linalg.eigvalsh(gram).max()
    m = float(lam) * n_loc

    if task == "classification":
        L = classification_smoothness_factor(d_out) * float(eigmax.item()) + m
        return {
            "m": float(m),
            "L": float(L),
            "lambda_max_weighted_XtX": float(eigmax.item()),
            "classification_smoothness_factor": float(classification_smoothness_factor(d_out)),
        }

    if task == "regression":
        L = float(eigmax.item()) + m
        return {
            "m": float(m),
            "L": float(L),
            "lambda_max_weighted_XtX": float(eigmax.item()),
        }

    raise ValueError("task must be 'regression' or 'classification'")


# ============================================================
# Ridge version aligned with the GitHub style
#
# GitHub logic:
# - train a perturbed objective with a fixed vector b
# - no per-step Gaussian noise added to parameters
# - Newton removal uses:
#       Delta = H_ret^{-1} grad_i
#       w <- w + Delta
#
# Here we mirror that for ridge regression / one-hot ridge classifier.
# ============================================================

@torch.no_grad()
def ridge_loss_mean_objpert(W, X, y, weights, lam, b=None):
    """
    Mean objective + objective perturbation:
        f(W) = (1/(2n)) sum_i weights_i ||x_i^T W - y_i||^2
               + (lam/2) ||W||^2
               + <b, W>/n
    """
    n = X.shape[0]
    resid = X @ W - y
    data_term = 0.5 * (weights[:, None] * resid.pow(2)).sum() / n
    reg_term = 0.5 * lam * W.pow(2).sum()
    obj = data_term + reg_term
    if b is not None:
        obj = obj + (b * W).sum() / n
    return obj


@torch.no_grad()
def ridge_grad_github_style(W, X, y, weights, lam):
    """
    Unnormalized gradient in the exact style of the GitHub logistic helper:
    it returns n * grad(mean-objective without b).

    For ridge:
        sum_i weights_i x_i (x_i^T W - y_i) + lam * n * W

    Note:
    - This intentionally mirrors their convention:
      lr_grad(w, X, y, lam) = data_grad_sum + lam * |X| * w
    - No b here, because in the GitHub removal step they do NOT include b
      inside grad_i.
    """
    X = torch.as_tensor(X, device=W.device, dtype=torch.float32)
    y = _as_2d_y(y, device=W.device)
    weights = torch.as_tensor(weights, device=W.device, dtype=torch.float32)
    W = _as_2d_w(W, device=W.device)

    resid = X @ W - y
    n_loc = X.shape[0]
    return X.T @ (weights[:, None] * resid) + lam * n_loc * W


@torch.no_grad()
def ridge_hessian_github_style(X, weights, lam):
    """
    Unnormalized Hessian of the mean ridge objective, matching the GitHub scaling:
        H = X^T diag(weights) X + lam * n * I
    """
    X = torch.as_tensor(X, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=X.device, dtype=torch.float32)
    n_loc, p = X.shape
    I_p = torch.eye(p, device=X.device, dtype=torch.float32)
    return X.T @ (weights[:, None] * X) + lam * n_loc * I_p


@torch.no_grad()
def gd_step_ridge_objpert_github_style(W, X, y, weights, lam, eta, b=None):
    """
    One deterministic GD step on the perturbed mean objective.

    Since ridge_grad_github_style returns n * grad(without b),
    the true perturbed gradient step is:

        W <- W - eta * ( grad_sum + b )

    because grad_sum + b = n * grad(full mean objective with perturbation).
    """
    grad = ridge_grad_github_style(W, X, y, weights, lam)
    if b is not None:
        grad = grad + b
    W_next = W - eta * grad
    return W_next, grad


@torch.no_grad()
def guo_newton_step_ridge_like_github(
    W,
    X,
    y,
    weights,
    i,
    lam,
):
    """
    Ridge analogue of the GitHub removal step:

        H_ret = Hessian on retained set
        grad_i = gradient on the singleton removed point
        Delta = H_ret^{-1} grad_i
        W_new = W + Delta

    IMPORTANT:
    This includes the singleton regularization term lam * 1 * W
    inside grad_i, because that is what the GitHub code effectively does
    through lr_grad(single point, lam).
    """
    device = W.device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = _as_2d_y(y, device=device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
    W = _as_2d_w(W, device=device)

    n = X.shape[0]
    i = int(i)

    mask = torch.arange(n, device=device) != i
    X_ret = X[mask]
    y_ret = y[mask]
    w_ret = weights[mask]

    xi = X[i:i+1]            # (1,p)
    yi = y[i:i+1]            # (1,d)
    wi = weights[i:i+1]      # (1,)

    H_ret = ridge_hessian_github_style(X_ret, w_ret, lam)
    grad_i = ridge_grad_github_style(W, xi, yi, wi, lam)   # singleton version, like them

    Delta = _solve_spd(H_ret, grad_i)
    W_new = W + Delta

    return W_new, Delta, grad_i, H_ret


@torch.no_grad()
def guo_newton_step_like_github(
    W,
    X,
    y,
    weights,
    i,
    lam,
    *,
    task="regression",
    cg_tol=1e-6,
    cg_max_iter=None,
):
    if task == "regression":
        return (*guo_newton_step_ridge_like_github(W, X, y, weights, i, lam), None)
    if task != "classification":
        raise ValueError("task must be 'regression' or 'classification'")

    device = W.device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = _as_y_for_task(y, task="classification", device=device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
    W = _as_2d_w(W, device=device)

    n = X.shape[0]
    i = int(i)
    mask = torch.arange(n, device=device) != i
    X_ret = X[mask]
    y_ret = y[mask]
    weights_ret = weights[mask]

    xi = X[i:i+1]
    yi = y[i:i+1]
    wi = weights[i:i+1]

    grad_i = classification_grad_github_style(W, xi, yi, wi, lam)
    d_out = W.shape[1]

    if d_out == 1:
        solve_device = torch.device("cpu") if device.type == "mps" else device
        W_s = W.to(solve_device)
        X_s = X_ret.to(solve_device)
        weights_s = weights_ret.to(solve_device)
        H_ret_s = binary_logistic_hessian_github_style(W_s, X_s, weights_s, lam)
        Delta_s = _solve_spd(H_ret_s, grad_i.to(solve_device))
        Delta = Delta_s.to(device=device)
        H_ret = H_ret_s.to(device=device) if device.type != "mps" else H_ret_s
        return W + Delta, Delta, grad_i, H_ret, {
            "solver": "direct_binary_hessian",
            "classification": "binary",
        }

    solve_device = device
    W_s = W.to(solve_device)
    X_s = X_ret.to(solve_device)
    weights_s = weights_ret.to(solve_device)
    rhs = grad_i.to(solve_device).reshape(-1)

    def hvp_flat(v_flat):
        V = v_flat.view_as(W_s)
        return classification_hvp_github_style(W_s, X_s, weights_s, lam, V).reshape(-1)

    delta_flat, info = _cg_solve_spd(
        hvp_flat,
        rhs,
        tol=float(cg_tol),
        max_iter=cg_max_iter,
    )
    Delta = delta_flat.view_as(W_s).to(device=device)
    info = dict(info)
    info.update({
        "solver": "conjugate_gradient_hvp",
        "classification": "multiclass",
    })
    return W + Delta, Delta, grad_i, None, info


# ============================================================
# Finite-T version, but now actually aligned with the GitHub style
# ============================================================

@torch.no_grad()
def train_then_guo_finite_T_like_github_old(
    X,
    y,
    weights,
    i,
    lam,
    std,
    T,
    eta,
    *,
    task="regression",
    delta=1e-5,
    seed=None,
    display=True,
):
    """
    Finite-T ridge baseline aligned with the GitHub structure:

      1) sample ONE objective perturbation vector b ~ std * N(0,I)
      2) train on full data for T deterministic GD steps on perturbed objective
      3) apply ONE Guo-style Newton step from W_T
      4) evaluate true retained gradient residual

    Returns
    -------
    dict
    """
    device = X.device if torch.is_tensor(X) else torch.device("cpu")
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = _as_y_for_task(y, task=task, device=device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape
    d_out = y.shape[1]

    if seed is not None:
        g = torch.Generator(device=device)
        g.manual_seed(seed)
        b = std * torch.randn((p, d_out), device=device, generator=g)
    else:
        b = std * torch.randn((p, d_out), device=device)

    mask = torch.arange(n, device=device) != int(i)
    X_ret = X[mask]
    y_ret = y[mask]
    weights_ret = weights[mask]

    W = torch.zeros((p, d_out), device=device, dtype=torch.float32)

    train_curve = []
    ret_curve = []

    # train on full perturbed objective
    for t in range(T):
        W, grad_full = gd_step_guo_objpert_github_style(
            W, X, y, weights, lam, eta, b=b, task=task
        )

        if task == "classification":
            train_curve.append(_classification_accuracy_ridge_onehot(W, X, y))
            ret_curve.append(_classification_accuracy_ridge_onehot(W, X_ret, y_ret))
        elif task == "regression":
            train_curve.append(_rmse_ridge(W, X, y))
            ret_curve.append(_rmse_ridge(W, X_ret, y_ret))
        else:
            raise ValueError("task must be 'regression' or 'classification'")

    W_T = W.clone()

    # one Guo step, like GitHub
    W_guo, Delta, grad_i, H_ret, newton_info = guo_newton_step_like_github(
        W_T, X, y, weights, i, lam, task=task
    )

    # true retained gradient residual
    # here I compute the true gradient of the retained perturbed objective:
    #   grad_sum_ret + b
    grad_ret_after = guo_grad_github_style(W_guo, X_ret, y_ret, weights_ret, lam, task=task) + b
    grad_ret_norm = float(torch.linalg.norm(grad_ret_after).item())

    # also useful diagnostics
    grad_full_at_WT = guo_grad_github_style(W_T, X, y, weights, lam, task=task) + b
    grad_ret_at_WT = guo_grad_github_style(W_T, X_ret, y_ret, weights_ret, lam, task=task) + b

    grad_full_at_WT_norm = float(torch.linalg.norm(grad_full_at_WT).item())
    grad_ret_at_WT_norm = float(torch.linalg.norm(grad_ret_at_WT).item())
    delta_norm = float(torch.linalg.norm(Delta).item())

    # post-unlearning metric
    if task == "classification":
        post_metric = _classification_accuracy_ridge_onehot(W_guo, X_ret, y_ret)
    else:
        post_metric = _rmse_ridge(W_guo, X_ret, y_ret)

    # very rough proxy only
    epsilon_proxy = None
    if std > 0:
        c = math.sqrt(2.0 * math.log(1.5 / delta))
        epsilon_proxy = c * grad_ret_norm / std

    out = {
        "W_T": W_T.detach().cpu(),
        "W_guo": W_guo.detach().cpu(),
        "b": b.detach().cpu(),
        "Delta": Delta.detach().cpu(),
        "grad_i": grad_i.detach().cpu(),
        "H_ret": H_ret.detach().cpu() if torch.is_tensor(H_ret) else None,
        "newton_info": newton_info,
        "grad_ret_after": grad_ret_after.detach().cpu(),
        "grad_ret_norm": grad_ret_norm,
        "grad_full_at_WT_norm": grad_full_at_WT_norm,
        "grad_ret_at_WT_norm": grad_ret_at_WT_norm,
        "delta_norm": delta_norm,
        "post_metric": post_metric,
        "train_curve": train_curve,
        "ret_curve": ret_curve,
        "epsilon_proxy": epsilon_proxy,
        "warning": (
            "This is finite-T and task-aware. It mirrors the GitHub structure, "
            "but the epsilon value is only a rough proxy, not a certificate."
        ),
    }

    if display:
        print(f"T = {T}")
        print(f"||grad full perturbed objective at W_T||      = {grad_full_at_WT_norm:.6e}")
        print(f"||grad retained perturbed objective at W_T||  = {grad_ret_at_WT_norm:.6e}")
        print(f"||Delta||                                     = {delta_norm:.6e}")
        print(f"||grad retained perturbed objective at W_guo||= {grad_ret_norm:.6e}")
        if epsilon_proxy is not None:
            print(f"epsilon proxy = {epsilon_proxy:.6e}")
        print(f"post metric on retained set = {post_metric}")

        plt.figure(figsize=(9, 5))
        plt.plot(train_curve, label="full train metric during learning")
        plt.plot(ret_curve, label="retained-set metric during learning")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    return out

@torch.no_grad()
def train_then_guo_finite_T_like_github(
    X,
    y,
    weights,
    i,
    lam,
    std,
    T,
    eta,
    *,
    task="regression",
    delta=1e-5,
    rho=1e-5,
    seed=None,
    display=True,
):
    device = X.device if torch.is_tensor(X) else torch.device("cpu")
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = _as_y_for_task(y, task=task, device=device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape
    d_out = y.shape[1]

    # objective perturbation b ~ N(0, std^2 I)
    if seed is not None:
        g = torch.Generator(device=device)
        g.manual_seed(seed)
        b = std * torch.randn((p, d_out), device=device, generator=g)
    else:
        b = std * torch.randn((p, d_out), device=device)

    mask = torch.arange(n, device=device) != int(i)
    X_ret = X[mask]
    y_ret = y[mask]
    weights_ret = weights[mask]

    W = torch.zeros((p, d_out), device=device, dtype=torch.float32)

    train_curve = []
    ret_curve = []

    # ------------------------------------------------------------
    # 1) finite-T training on full perturbed objective
    # ------------------------------------------------------------
    for _ in range(T):
        W, _ = gd_step_guo_objpert_github_style(
            W, X, y, weights, lam, eta, b=b, task=task
        )

        if task == "classification":
            train_curve.append(_classification_accuracy_ridge_onehot(W, X, y))
            ret_curve.append(_classification_accuracy_ridge_onehot(W, X_ret, y_ret))
        elif task == "regression":
            train_curve.append(_rmse_ridge(W, X, y))
            ret_curve.append(_rmse_ridge(W, X_ret, y_ret))
        else:
            raise ValueError("task must be 'regression' or 'classification'")

    W_T = W.clone()

    # ------------------------------------------------------------
    # 2) one Guo-style Newton removal step
    # ------------------------------------------------------------
    W_guo, Delta, grad_i, H_ret, newton_info = guo_newton_step_like_github(
        W_T, X, y, weights, i, lam, task=task
    )

    # ------------------------------------------------------------
    # 3) measured retained perturbed gradient residual
    # ------------------------------------------------------------
    grad_ret_after = guo_grad_github_style(
        W_guo, X_ret, y_ret, weights_ret, lam, task=task
    ) + b
    grad_ret_norm = float(torch.linalg.norm(grad_ret_after).item())

    grad_full_at_WT = guo_grad_github_style(W_T, X, y, weights, lam, task=task) + b
    grad_ret_at_WT = guo_grad_github_style(W_T, X_ret, y_ret, weights_ret, lam, task=task) + b

    grad_full_at_WT_norm = float(torch.linalg.norm(grad_full_at_WT).item())
    grad_ret_at_WT_norm = float(torch.linalg.norm(grad_ret_at_WT).item())
    mismatch = float(torch.linalg.norm(grad_ret_after - grad_full_at_WT).item())

        # ------------------------------------------------------------
    # 4) simple high-probability spectral optimization bound
    # float32 version
    # ------------------------------------------------------------
    spectral_residual_bound = None
    epsilon_spectral_bound = None
    cert_details = None
    delta_total = None

    if std > 0:
        constants = guo_lipschitz_strong_convexity_github_style(
            X, weights, lam, d_out, task=task
        )
        mu = float(constants["m"])
        L_smooth = float(constants["L"])

        if mu <= 0:
            raise ValueError("Hessian is not positive definite. Check lam > 0.")

        eta_mu = float(eta) * mu
        eta_L = float(eta) * L_smooth

        # Simple contraction bound.
        # Valid cleanly when eta <= 1/L.
        contraction = max(0.0, 1.0 - eta_mu) ** T

        # Bound the optimum by ||grad objective at 0|| / m plus the perturbation.
        W_zero = torch.zeros_like(W)
        grad0_norm = torch.linalg.norm(
            guo_grad_github_style(W_zero, X, y, weights, lam, task=task)
        )

        # High-probability bound on ||b||_F.
        # b has shape (p, d_out), so dimension is p*d_out.
        b_hp_bound = float(std) * (
            math.sqrt(p * d_out) + math.sqrt(2.0 * math.log(1.0 / rho))
        )

        theta_star_bound = (grad0_norm + b_hp_bound) / mu

        spectral_residual_bound_t = L_smooth * contraction * theta_star_bound
        spectral_residual_bound = float(spectral_residual_bound_t.item())

        c = math.sqrt(2.0 * math.log(1.5 / delta))
        epsilon_spectral_bound = c * spectral_residual_bound / std

        delta_total = delta + rho

        cert_details = {
            "mu": float(mu),
            "m": float(mu),
            "L": float(L_smooth),
            "eta_mu": eta_mu,
            "eta_L": eta_L,
            "condition_number": float(L_smooth / mu),
            "contraction": float(contraction),
            "grad0_norm": float(grad0_norm.item()),
            "b_hp_bound": float(b_hp_bound),
            "theta_star_bound": float(theta_star_bound.item()),
            "rho": rho,
            "delta": delta,
            "delta_total": delta_total,
            **constants,
        }
    # ------------------------------------------------------------
    # 5) epsilon from measured residual
    # ------------------------------------------------------------
    epsilon_measured = None
    if std > 0:
        c = math.sqrt(2.0 * math.log(1.5 / delta))
        epsilon_measured = c * grad_ret_norm / std

    ratio_spectral_measured = None
    if (
        epsilon_measured is not None
        and epsilon_measured > 0
        and epsilon_spectral_bound is not None
    ):
        ratio_spectral_measured = epsilon_spectral_bound / epsilon_measured

    # ------------------------------------------------------------
    # Post-unlearning metric
    # ------------------------------------------------------------
    if task == "classification":
        post_metric = _classification_accuracy_ridge_onehot(W_guo, X_ret, y_ret)
    else:
        post_metric = _rmse_ridge(W_guo, X_ret, y_ret)

    out = {
        "W_T": W_T.detach().cpu(),
        "W_guo": W_guo.detach().cpu(),
        "b": b.detach().cpu(),
        "Delta": Delta.detach().cpu(),
        "grad_i": grad_i.detach().cpu(),
        "H_ret": H_ret.detach().cpu() if torch.is_tensor(H_ret) else None,
        "newton_info": newton_info,

        "grad_ret_after": grad_ret_after.detach().cpu(),
        "grad_ret_norm": grad_ret_norm,
        "grad_full_at_WT_norm": grad_full_at_WT_norm,
        "grad_ret_at_WT_norm": grad_ret_at_WT_norm,
        "mismatch_grad_ret_after_vs_grad_full_WT": mismatch,

        "epsilon_measured": epsilon_measured,
        "spectral_residual_bound": spectral_residual_bound,
        "epsilon_spectral_bound": epsilon_spectral_bound,
        "ratio_spectral_measured": ratio_spectral_measured,
        "delta_total": delta_total,
        "cert_details": cert_details,

        "post_metric": post_metric,
        "train_curve": train_curve,
        "ret_curve": ret_curve,

        "warning": (
            "epsilon_measured uses the observed retained residual and is not a "
            "trajectory-independent certificate. epsilon_spectral_bound uses a "
            "simple high-probability spectral optimization bound; its failure "
            "probability is delta + rho."
        ),
    }

    if display:
        print(f"T = {T}")
        print(f"||grad full perturbed objective at W_T||       = {grad_full_at_WT_norm:.6e}")
        print(f"||grad retained perturbed objective at W_T||   = {grad_ret_at_WT_norm:.6e}")
        print(f"||grad retained perturbed objective at W_guo|| = {grad_ret_norm:.6e}")
        print(f"||grad_ret_after - grad_full_at_WT||           = {mismatch:.6e}")

        print("\n--- epsilon comparison ---")
        if epsilon_measured is not None:
            print(f"epsilon from measured residual                 = {epsilon_measured:.6e}")

        if epsilon_spectral_bound is not None:
            print(f"spectral residual bound Delta_T                = {spectral_residual_bound:.6e}")
            print(f"epsilon from spectral bound                    = {epsilon_spectral_bound:.6e}")
            print(f"failure probability                            = delta + rho = {delta_total:.2e}")

        if ratio_spectral_measured is not None:
            print(f"spectral / measured epsilon ratio              = {ratio_spectral_measured:.6e}")

        if cert_details is not None:
            print("\n--- spectral bound details ---")
            print(f"mu                                             = {cert_details['mu']:.6e}")
            print(f"L                                              = {cert_details['L']:.6e}")
            print(f"eta * mu                                       = {cert_details['eta_mu']:.6e}")
            print(f"eta * L                                        = {cert_details['eta_L']:.6e}")
            print(f"condition number L/mu                          = {cert_details['condition_number']:.6e}")
            print(f"contraction (1 - eta*mu)^T                     = {cert_details['contraction']:.6e}")
            print(f"||grad objective at 0||                        = {cert_details['grad0_norm']:.6e}")
            print(f"HP bound on ||b||                              = {cert_details['b_hp_bound']:.6e}")
            print(f"theta_star_bound                               = {cert_details['theta_star_bound']:.6e}")

        print(f"\npost metric on retained set = {post_metric}")

        plt.figure(figsize=(9, 5))
        plt.plot(train_curve, label="full train metric during learning")
        plt.plot(ret_curve, label="retained-set metric during learning")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    return out


# ============================================================
# Convenience wrapper
# ============================================================

@torch.no_grad()
def pipeline_guo_finite_T_like_github(
    lam,
    Xtr_t,
    Ytr_t,
    std,
    index,
    T_opt,
    delta,
    device,
    *,
    task="regression",
    rho=1e-5,
    display=True,
    seed=None,
):
    Xtr_t = torch.as_tensor(Xtr_t, device=device, dtype=torch.float32)
    Ytr_t = _as_y_for_task(Ytr_t, task=task, device=device)

    n, p = Xtr_t.shape
    d_out = Ytr_t.shape[1]
    weights = torch.ones(n, device=device, dtype=torch.float32)

    constants = guo_lipschitz_strong_convexity_github_style(
        Xtr_t, weights, lam, d_out, task=task
    )
    L = float(constants["L"])
    m = float(constants["m"])
    eta = 1.0 / L

    if display:
        print(f"n={n}, p={p}, d={d_out}, m={m:.6e}, L={L:.6e}, eta={eta:.6e}")

    return train_then_guo_finite_T_like_github(
        Xtr_t,
        Ytr_t,
        weights,
        index,
        lam,
        std,
        T_opt,
        eta,
        task=task,
        delta=delta,
        rho=rho,
        seed=seed,
        display=display,
    )


# ============================================================
# Helper: epsilon de NOTRE méthode Langevin pour un T donné
# ============================================================

@torch.no_grad()
def compute_ours_epsilon_fixed_sigma_vs_T(
    X, y, weights, i,
    lambd, sigma1, T, K,
    w_init, eta, m,
    delta, delta_s=None,
    sigma2=None,
    task="regression",
):
    """
    Epsilon de notre méthode:
      - dynamique Langevin pendant l'apprentissage,
      - bruit sigma2 au désapprentissage,
      - accounting ours via epsilon_expression_new.

    En classification, sigma1 est forcément 0 et les sensibilités viennent
    des résidus observés, pas des bornes haute probabilité.
    """
    device = w_init.device

    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = _as_y_for_task(y, task=task, device=device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape
    i = int(i)
    d_out = y.shape[1]

    validate_classification_sigma1(task, sigma1)
    delta, delta_s = resolve_delta_allocation(delta, sigma1, delta_s)
    use_residual_sens = float(sigma1) == 0.0 or task == "classification"

    w_init = torch.as_tensor(w_init, device=device, dtype=torch.float32)
    if w_init.dim() == 1:
        w_init = w_init.unsqueeze(1)

    if sigma2 is None:
        sigma2 = float(sigma1)

    xi = X[i]
    yi = y[i]
    wi = weights[i]
    wi_float = float(wi.item()) if torch.is_tensor(wi) else float(wi)
    xi_norm = float(torch.linalg.vector_norm(xi).item())

    sens_bounds_95 = np.zeros(int(T) + int(K), dtype=np.float64)

    if use_residual_sens:
        w = w_init.clone()
        for t in range(int(T)):
            w_prev = w                 # Delta_{i,t} evaluated at theta_t
            w, _ = langevin_step_weighted(
                w, X, y, weights, lambd, sigma1, eta, task=task
            )
            r_t = task_residual(
                w_prev, xi.unsqueeze(0), yi.unsqueeze(0), task=task
            ).squeeze(0)
            sens_bounds_95[t] = (
                float(eta)
                * wi_float
                * xi_norm
                * float(torch.linalg.vector_norm(r_t).item())
            )
    else:
        I_p = torch.eye(p, device=device, dtype=torch.float32)
        W = weights.unsqueeze(1)
        WX = W * X
        Wy = W * y

        A = (X.T @ WX) + float(lambd) * I_p
        b_vec = X.T @ Wy
        M = I_p - float(eta) * A

        delta_k = float(delta_s) / float(max(int(T), 1))
        mus, vars_ = projected_mean_and_variance_along_x_vectorized(
            M, b_vec, w_init, xi, eta, np.ones(int(T)) * float(sigma1), int(T)
        )

        for t in range(int(T)):
            mu_s = mus[t]
            var_s = float(vars_[t].item()) if torch.is_tensor(vars_[t]) else float(vars_[t])
            var_s = max(var_s, 0.0)

            mu_r = mu_s - yi
            mu_r_norm = float(torch.linalg.vector_norm(mu_r).item())
            r_bound_t = noncentral_chi_radius(
                mu_r_norm=mu_r_norm,
                var_s=var_s,
                delta_k=delta_k,
                d=d_out,
            )
            sens_bounds_95[t] = float(eta) * wi_float * xi_norm * float(r_bound_t)

    sigmas1 = np.ones(int(T), dtype=np.float64) * float(sigma1)

    return float(
        epsilon_expression_new(
            T=int(T),
            K=int(K),
            sigma_hist=sigmas1,
            sigma_new=float(sigma2),
            eta=float(eta),
            m=float(m),
            delta=float(delta),
            sens=sens_bounds_95,
        )
    )


# ============================================================
# Helper: epsilon proxy Guo en fonction de T
# ============================================================

@torch.no_grad()
def compute_guo_epsilon_proxy_vs_T(
    X, y, weights, i,
    lambd, std, T, eta,
    delta,
    task="regression",
    seed=None,
):
    """
    Utilise le wrapper finite-T Guo/GitHub-style et renvoie l'epsilon proxy.
    """
    out = train_then_guo_finite_T_like_github(
        X=X,
        y=y,
        weights=weights,
        i=i,
        lam=lambd,
        std=std,
        T=T,
        eta=eta,
        task=task,
        delta=delta,
        seed=seed,
        display=False,
    )
    eps = out.get("epsilon_proxy", None)
    if eps is None:
        eps = out.get("epsilon_measured", None)
    if eps is None:
        eps = out.get("epsilon_spectral_bound", None)
    return float(eps) if eps is not None else np.nan


# ============================================================
# Plot principal : epsilon vs T, Guo uniquement
# ============================================================

def plot_epsilon_vs_T_guo(
    Xtr_t,
    Ytr_t,
    indices,
    T_list,
    DEVICE,
    lam_guo,
    eta_guo,
    sigma_guo,
    *,
    delta=None,
    task="classification",
    seed=None,
    show_progress=True,
    figsize=(10, 6),
    title=None,
    logy=False,
):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    Xtr_t = torch.as_tensor(Xtr_t, device=DEVICE, dtype=torch.float32)
    Ytr_t = _as_y_for_task(Ytr_t, task=task, device=DEVICE)

    n = Xtr_t.shape[0]
    weights = torch.ones(n, device=DEVICE, dtype=torch.float32)
    delta_guo = float(delta) if delta is not None else 1.0 / n

    T_list = [int(T) for T in T_list]
    indices = [int(i) for i in indices]
    results_guo = {}

    idx_iter = indices if not show_progress else tqdm(indices, desc="Indices", leave=True)

    for idx in idx_iter:
        eps_guo = []
        T_iter = T_list if not show_progress else tqdm(T_list, desc=f"i={idx}", leave=False)

        for T in T_iter:
            eps_g = compute_guo_epsilon_proxy_vs_T(
                X=Xtr_t,
                y=Ytr_t,
                weights=weights,
                i=idx,
                lambd=lam_guo,
                std=float(sigma_guo),
                T=int(T),
                eta=float(eta_guo),
                delta=float(delta_guo),
                task=task,
                seed=None if seed is None else int(seed + 1000 * idx + T),
            )
            eps_guo.append(float(eps_g))

        results_guo[idx] = {
            "T_list": np.array(T_list, dtype=int),
            "epsilon": np.array(eps_guo, dtype=float),
        }

    fig, ax = plt.subplots(figsize=figsize)
    for idx in indices:
        ax.plot(
            results_guo[idx]["T_list"],
            results_guo[idx]["epsilon"],
            "o--",
            label=f"i={idx}",
        )

    ax.set_xlabel(r"Learning steps $T$")
    ax.set_ylabel(r"$\varepsilon$")
    if logy:
        ax.set_yscale("log")
        ax.set_xscale("log")
    if title is not None:
        ax.set_title(title)
    ax.legend(title="Removed point", loc="best", frameon=True)
    fig.tight_layout()
    plt.show()

    return results_guo


def plot_epsilon_vs_T_ours_vs_guo(
    Xtr_t,
    Ytr_t,
    indices,
    T_list,
    DEVICE,
    p,
    d,
    lam_ours,
    lam_guo,
    eta_ours,
    eta_guo,
    m,
    sigma1_ours,
    sigma2_ours,
    sigma_guo,
    *,
    K_ours=1,
    delta=None,
    delta_s=None,
    task="classification",
    seed=None,
    show_progress=True,
    figsize=(10, 6),
    title=None,
    logy=False,
):
    """
    Compare notre méthode Langevin/accounting ours à Guo.

    Ce n'est pas l'accounting Langevin baseline: la courbe Ours utilise
    notre formule epsilon_expression_new avec des sensibilités issues de la
    dynamique Langevin.
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    Xtr_t = torch.as_tensor(Xtr_t, device=DEVICE, dtype=torch.float32)
    Ytr_t = _as_y_for_task(Ytr_t, task=task, device=DEVICE)

    n, p_x = Xtr_t.shape
    d_out = Ytr_t.shape[1]
    weights = torch.ones(n, device=DEVICE, dtype=torch.float32)

    if delta is None:
        delta = 1.0 / n
    delta_guo = float(delta)

    if task == "classification":
        sigma1_ours = 0.0

    W0 = torch.zeros((p_x, d_out), device=DEVICE, dtype=torch.float32)
    if d_out == 1:
        W0 = W0.squeeze(1)

    T_list = [int(T) for T in T_list]
    indices = [int(idx) for idx in indices]

    results_ours = {}
    results_guo = {}

    guo_idx = indices[0]
    eps_guo_shared = []
    T_iter_guo = T_list if not show_progress else tqdm(T_list, desc="Guo", leave=False)
    for T in T_iter_guo:
        eps_g = compute_guo_epsilon_proxy_vs_T(
            X=Xtr_t,
            y=Ytr_t,
            weights=weights,
            i=guo_idx,
            lambd=lam_guo,
            std=float(sigma_guo),
            T=int(T),
            eta=float(eta_guo),
            delta=float(delta_guo),
            task=task,
            seed=None if seed is None else int(seed + T),
        )
        eps_guo_shared.append(float(eps_g))

    guo_curve = {
        "T_list": np.array(T_list, dtype=int),
        "epsilon": np.array(eps_guo_shared, dtype=float),
    }
    for idx in indices:
        results_guo[idx] = guo_curve

    idx_iter = indices if not show_progress else tqdm(indices, desc="Indices", leave=True)

    for idx in idx_iter:
        eps_ours = []
        T_iter = T_list if not show_progress else tqdm(T_list, desc=f"i={idx}", leave=False)

        for T in T_iter:
            eps_o = compute_ours_epsilon_fixed_sigma_vs_T(
                X=Xtr_t,
                y=Ytr_t,
                weights=weights,
                i=idx,
                lambd=lam_ours,
                sigma1=float(sigma1_ours),
                T=int(T),
                K=int(K_ours),
                w_init=W0,
                eta=float(eta_ours),
                m=float(m),
                delta=float(delta),
                delta_s=None if delta_s is None else float(delta_s),
                sigma2=sigma2_ours,
                task=task,
            )
            eps_ours.append(float(eps_o))

        results_ours[idx] = {
            "T_list": np.array(T_list, dtype=int),
            "epsilon": np.array(eps_ours, dtype=float),
        }

    fig, ax = plt.subplots(figsize=figsize)
    for idx in indices:
        ax.plot(
            results_ours[idx]["T_list"],
            results_ours[idx]["epsilon"],
            "o-",
            label=f"i={idx}",
        )

    ax.plot(
        guo_curve["T_list"],
        guo_curve["epsilon"],
        "o--",
        color="black",
        label=None,
    )

    ax.set_xlabel(r"Learning steps $T$")
    ax.set_ylabel(r"$\varepsilon$")
    if logy:
        ax.set_yscale("log")
        ax.set_xscale("log")
    if title is not None:
        ax.set_title(title)

    leg1 = ax.legend(title="Removed point", loc="upper left", frameon=True)
    style_handles = [
        Line2D([0], [0], color="black", linestyle="-", marker="o", label=fr"PILU ($K={K_ours}$)"),
        Line2D([0], [0], color="black", linestyle="--", marker="o", label="Guo"),
    ]
    leg2 = ax.legend(handles=style_handles, loc="upper right", frameon=True)
    ax.add_artist(leg1)

    fig.tight_layout()
    plt.show()

    return results_ours, results_guo


def graph_epsilon_vs_T_guo(
    results_guo,
    indices,
    *,
    figsize=(10, 6),
    title=None,
    logy=False,
    guo_std=None,
):
    fig, ax = plt.subplots(figsize=figsize)

    for idx in indices:
        idx = int(idx)
        ax.plot(
            results_guo[idx]["T_list"],
            results_guo[idx]["epsilon"],
            "o--",
            label=f"i={idx}",
        )

    ax.set_xlabel(r"Learning steps $T$")
    ax.set_ylabel(r"$\varepsilon$")
    if logy:
        ax.set_yscale("log")
        ax.set_xscale("log")
    if title is not None:
        ax.set_title(title)

    ax.legend(title="Removed point", loc="best", frameon=True)
    fig.tight_layout()
    plt.savefig("MNIST_sweepT_Guo.pdf", bbox_inches="tight")
    plt.show()


def graph_epsilon_vs_T_ours_vs_guo(
    results_ours,
    results_guo,
    indices,
    *,
    figsize=(10, 6),
    title=None,
    logy=False,
    K_ours=1,
    guo_std=None,
):
    fig, ax = plt.subplots(figsize=figsize)

    for idx in indices:
        idx = int(idx)
        ax.plot(
            results_ours[idx]["T_list"],
            results_ours[idx]["epsilon"],
            "o-",
            label=f"i={idx}",
        )

    guo_key = int(indices[0])
    ax.plot(
        results_guo[guo_key]["T_list"],
        results_guo[guo_key]["epsilon"],
        "o--",
        color="black",
        label=None,
    )

    ax.set_xlabel(r"Learning steps $T$")
    ax.set_ylabel(r"$\varepsilon$")
    if logy:
        ax.set_yscale("log")
        ax.set_xscale("log")
    if title is not None:
        ax.set_title(title)

    leg1 = ax.legend(title="Removed point", loc="upper left", frameon=True)
    label_guo = "Guo Newton step" if guo_std is None else "Guo Newton step"
    style_handles = [
        Line2D([0], [0], color="black", linestyle="-", marker="o", label=fr"PILU ($K={K_ours}$)"),
        Line2D([0], [0], color="black", linestyle="--", marker="o", label=label_guo),
    ]
    leg2 = ax.legend(handles=style_handles, loc="upper right", frameon=True)
    ax.add_artist(leg1)

    fig.tight_layout()
    plt.savefig("NYUV2_sweepT_ours_vs_Guo.pdf", bbox_inches="tight")
    plt.show()


@torch.no_grad()
def guo_gradient_curve_vs_T_ridge_sum_like_github(
    X,
    y,
    weights,
    i,
    lam,
    eta,
    T_max,
    W_init=None,
    *,
    std=0.0,
    seed=None,
    T_values=None,
    plot=True,
    semilogy=True,
    return_all=False,
    title="Gradient residual norm of Guo-style Newton step vs training horizon T",
    include_unperturbed_diagnostics=True,
    include_clean_parameter_diagnostics=None,
    task="regression",
    cg_tol=1e-6,
    cg_max_iter=None,
):
    """
    Gradient-residual curve vs T for the Guo/Newton baseline.
    Uses the GitHub-style unnormalized objective-perturbation convention,
    with ridge loss for regression and logistic loss for classification.

    Convention
    ----------
    Objective perturbation:
        f_b(W) =
            mean weighted task loss
            + (lam/2) ||W||^2
            + <b, W>/n

    GitHub-style gradient helper returns:
        n * grad(mean objective without b)
        = task data gradient sum + lam * n * W

    Training step:
        W <- W - eta * (grad_sum_full(W) + b)

    Guo/Newton removal:
        H_ret is the retained-set task Hessian plus lam * (n-1) I
        grad_i = grad_sum_singleton(W)
        Delta = H_ret^{-1} grad_i
        W_guo = W + Delta

    Residual measured after removal:
        || grad_sum_ret(W_guo) + b ||_F

    Parameters
    ----------
    X, y, weights : tensors or arrays
    i             : index to remove
    lam           : regularization coefficient
    eta           : step size for the UNNORMALIZED GitHub-style gradient
    T_max         : maximum number of learning steps
    W_init        : optional initial parameter, shape (p,) or (p,d)
    std           : standard deviation of the objective perturbation b
                    b ~ std * N(0, I)
    seed          : optional random seed for b
    T_values      : horizons at which to evaluate the Guo step.
                    If None, evaluates every T in {0,...,T_max}.
    plot          : whether to plot
    semilogy      : whether to use log-scale on y-axis
    return_all    : whether to return stored W_T and W_guo trajectories
    title         : plot title
    include_unperturbed_diagnostics :
                    additionally records residuals without +b, useful to compare
                    with non-objective-perturbation diagnostics. These are
                    evaluated at the parameters trained with objective
                    perturbation.
    include_clean_parameter_diagnostics :
                    additionally trains a second trajectory with b=None and
                    records ordinary gradients after the Guo step from those
                    unperturbed parameters. If None, follows
                    include_unperturbed_diagnostics.

    Returns
    -------
    dict with:
        "T_values"
        "grad_norms_after_guo"
        "grad_norms_full_at_WT"
        "grad_norms_retained_at_WT"
        "delta_norms"
        "b"
        "W_after_last"
        optionally:
            "grad_norms_after_guo_unperturbed"
            "grad_norms_full_at_WT_unperturbed"
            "grad_norms_retained_at_WT_unperturbed"
            "grad_norms_after_guo_from_unperturbed_W"
            "grad_norms_full_at_WT_from_unperturbed_W"
            "grad_norms_retained_at_WT_from_unperturbed_W"
            "W_T_traj"
            "W_guo_traj"
    """

    # ------------------------------------------------------------
    # Device / dtype / shapes
    # ------------------------------------------------------------
    if torch.is_tensor(X):
        device = X.device
    elif W_init is not None and torch.is_tensor(W_init):
        device = W_init.device
    else:
        device = torch.device("cpu")

    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = _as_y_for_task(y, task=task, device=device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape
    d_out = y.shape[1]
    i = int(i)

    if W_init is None:
        W = torch.zeros((p, d_out), device=device, dtype=torch.float32)
    else:
        W = _as_2d_w(W_init, device=device).clone().to(device=device, dtype=torch.float32)
    W_clean = W.clone()

    if include_clean_parameter_diagnostics is None:
        include_clean_parameter_diagnostics = bool(include_unperturbed_diagnostics)
    else:
        include_clean_parameter_diagnostics = bool(include_clean_parameter_diagnostics)

    # ------------------------------------------------------------
    # Objective perturbation vector b
    # ------------------------------------------------------------
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        b = std * torch.randn((p, d_out), device=device, generator=gen)
    else:
        b = std * torch.randn((p, d_out), device=device)

    # ------------------------------------------------------------
    # Retained set
    # ------------------------------------------------------------
    mask = torch.arange(n, device=device) != i
    X_ret = X[mask]
    y_ret = y[mask]
    weights_ret = weights[mask]

    # ------------------------------------------------------------
    # T grid
    # ------------------------------------------------------------
    if T_values is None:
        T_values = np.arange(T_max + 1, dtype=int)
    else:
        T_values = np.asarray(T_values, dtype=int)

    if np.any(T_values < 0) or np.any(T_values > T_max):
        raise ValueError("All T_values must lie in [0, T_max].")

    T_set = set(T_values.tolist())

    # ------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------
    out_map = {}

    W_T_traj = [] if return_all else None
    W_guo_traj = [] if return_all else None
    W_T_clean_traj = [] if (return_all and include_clean_parameter_diagnostics) else None
    W_guo_clean_traj = [] if (return_all and include_clean_parameter_diagnostics) else None

    # ------------------------------------------------------------
    # Helper: evaluate Guo step at current W
    # ------------------------------------------------------------
    def _evaluate_at_current_W(W_current):
        W_guo, Delta, grad_i, H_ret, newton_info = guo_newton_step_like_github(
            W_current,
            X,
            y,
            weights,
            i,
            lam,
            task=task,
            cg_tol=cg_tol,
            cg_max_iter=cg_max_iter,
        )

        # GitHub-style perturbed residuals
        grad_after = guo_grad_github_style(
            W_guo, X_ret, y_ret, weights_ret, lam, task=task
        ) + b

        grad_full_at_WT = guo_grad_github_style(
            W_current, X, y, weights, lam, task=task
        ) + b

        grad_ret_at_WT = guo_grad_github_style(
            W_current, X_ret, y_ret, weights_ret, lam, task=task
        ) + b

        record = {
            "grad_after": float(torch.linalg.norm(grad_after).item()),
            "grad_full_at_WT": float(torch.linalg.norm(grad_full_at_WT).item()),
            "grad_ret_at_WT": float(torch.linalg.norm(grad_ret_at_WT).item()),
            "delta_norm": float(torch.linalg.norm(Delta).item()),
            "W_guo": W_guo,
            "newton_info": newton_info,
        }

        if include_unperturbed_diagnostics:
            grad_after_unpert = guo_grad_github_style(
                W_guo, X_ret, y_ret, weights_ret, lam, task=task
            )
            grad_full_at_WT_unpert = guo_grad_github_style(
                W_current, X, y, weights, lam, task=task
            )
            grad_ret_at_WT_unpert = guo_grad_github_style(
                W_current, X_ret, y_ret, weights_ret, lam, task=task
            )

            record.update({
                "grad_after_unperturbed": float(torch.linalg.norm(grad_after_unpert).item()),
                "grad_full_at_WT_unperturbed": float(torch.linalg.norm(grad_full_at_WT_unpert).item()),
                "grad_ret_at_WT_unperturbed": float(torch.linalg.norm(grad_ret_at_WT_unpert).item()),
            })

        return record

    def _evaluate_at_clean_W(W_current):
        W_guo, Delta, grad_i, H_ret, newton_info = guo_newton_step_like_github(
            W_current,
            X,
            y,
            weights,
            i,
            lam,
            task=task,
            cg_tol=cg_tol,
            cg_max_iter=cg_max_iter,
        )

        grad_after = guo_grad_github_style(
            W_guo, X_ret, y_ret, weights_ret, lam, task=task
        )
        grad_full_at_WT = guo_grad_github_style(
            W_current, X, y, weights, lam, task=task
        )
        grad_ret_at_WT = guo_grad_github_style(
            W_current, X_ret, y_ret, weights_ret, lam, task=task
        )

        return {
            "grad_after_from_unperturbed_W": float(torch.linalg.norm(grad_after).item()),
            "grad_full_at_WT_from_unperturbed_W": float(torch.linalg.norm(grad_full_at_WT).item()),
            "grad_ret_at_WT_from_unperturbed_W": float(torch.linalg.norm(grad_ret_at_WT).item()),
            "delta_norm_from_unperturbed_W": float(torch.linalg.norm(Delta).item()),
            "W_guo_from_unperturbed_W": W_guo,
            "newton_info_from_unperturbed_W": newton_info,
        }

    # ------------------------------------------------------------
    # Evaluate T = 0 if needed
    # ------------------------------------------------------------
    if 0 in T_set:
        rec = _evaluate_at_current_W(W)
        if include_clean_parameter_diagnostics:
            rec.update(_evaluate_at_clean_W(W_clean))
        out_map[0] = rec

        if return_all:
            W_T_traj.append(W.detach().cpu().clone())
            W_guo_traj.append(rec["W_guo"].detach().cpu().clone())
            if include_clean_parameter_diagnostics:
                W_T_clean_traj.append(W_clean.detach().cpu().clone())
                W_guo_clean_traj.append(rec["W_guo_from_unperturbed_W"].detach().cpu().clone())

    # ------------------------------------------------------------
    # Training loop on full perturbed objective
    # ------------------------------------------------------------
    for t in range(1, T_max + 1):
        W, grad_full = gd_step_guo_objpert_github_style(
            W,
            X,
            y,
            weights,
            lam,
            eta,
            b=b,
            task=task,
        )
        if include_clean_parameter_diagnostics:
            W_clean, _grad_full_clean = gd_step_guo_objpert_github_style(
                W_clean,
                X,
                y,
                weights,
                lam,
                eta,
                b=None,
                task=task,
            )

        if t in T_set:
            rec = _evaluate_at_current_W(W)
            if include_clean_parameter_diagnostics:
                rec.update(_evaluate_at_clean_W(W_clean))
            out_map[t] = rec

            if return_all:
                W_T_traj.append(W.detach().cpu().clone())
                W_guo_traj.append(rec["W_guo"].detach().cpu().clone())
                if include_clean_parameter_diagnostics:
                    W_T_clean_traj.append(W_clean.detach().cpu().clone())
                    W_guo_clean_traj.append(rec["W_guo_from_unperturbed_W"].detach().cpu().clone())

    # ------------------------------------------------------------
    # Reorder according to T_values
    # ------------------------------------------------------------
    grad_norms_after_guo = np.array(
        [out_map[int(T)]["grad_after"] for T in T_values],
        dtype=float,
    )

    grad_norms_full_at_WT = np.array(
        [out_map[int(T)]["grad_full_at_WT"] for T in T_values],
        dtype=float,
    )

    grad_norms_retained_at_WT = np.array(
        [out_map[int(T)]["grad_ret_at_WT"] for T in T_values],
        dtype=float,
    )

    delta_norms = np.array(
        [out_map[int(T)]["delta_norm"] for T in T_values],
        dtype=float,
    )

    # Optional diagnostics without b
    if include_unperturbed_diagnostics:
        grad_norms_after_guo_unperturbed = np.array(
            [out_map[int(T)]["grad_after_unperturbed"] for T in T_values],
            dtype=float,
        )

        grad_norms_full_at_WT_unperturbed = np.array(
            [out_map[int(T)]["grad_full_at_WT_unperturbed"] for T in T_values],
            dtype=float,
        )

        grad_norms_retained_at_WT_unperturbed = np.array(
            [out_map[int(T)]["grad_ret_at_WT_unperturbed"] for T in T_values],
            dtype=float,
        )

    if include_clean_parameter_diagnostics:
        grad_norms_after_guo_from_unperturbed_W = np.array(
            [out_map[int(T)]["grad_after_from_unperturbed_W"] for T in T_values],
            dtype=float,
        )

        grad_norms_full_at_WT_from_unperturbed_W = np.array(
            [out_map[int(T)]["grad_full_at_WT_from_unperturbed_W"] for T in T_values],
            dtype=float,
        )

        grad_norms_retained_at_WT_from_unperturbed_W = np.array(
            [out_map[int(T)]["grad_ret_at_WT_from_unperturbed_W"] for T in T_values],
            dtype=float,
        )

        delta_norms_from_unperturbed_W = np.array(
            [out_map[int(T)]["delta_norm_from_unperturbed_W"] for T in T_values],
            dtype=float,
        )

    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------
    if plot:
        plt.figure(figsize=(10, 6))

        if semilogy:
            plt.semilogy(
                T_values,
                grad_norms_after_guo,
                marker="o",
                label=r"$\|\nabla f^{b}_{D\setminus\{i\}}(W_T^{\mathrm{Guo}})\|$",
            )
        else:
            plt.plot(
                T_values,
                grad_norms_after_guo,
                marker="o",
                label=r"$\|\nabla f^{b}_{D\setminus\{i\}}(W_T^{\mathrm{Guo}})\|$",
            )

        plt.xlabel("T (number of learning steps on D)")
        plt.ylabel("Gradient residual norm")
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------
    # Output
    # ------------------------------------------------------------
    results = {
        "T_values": T_values,
        "grad_norms_after_guo": grad_norms_after_guo,
        "grad_norms_full_at_WT": grad_norms_full_at_WT,
        "grad_norms_retained_at_WT": grad_norms_retained_at_WT,
        "delta_norms": delta_norms,
        "b": b.detach().cpu(),
        "W_after_last": out_map[int(T_values[-1])]["W_guo"].detach().cpu(),
        "std": std,
        "eta": eta,
        "lam": lam,
        "task": task,
        "warning": (
            "This follows the GitHub-style objective-perturbation convention. "
            "The residual is measured as grad_sum_retained + b. "
            "Remember that eta multiplies the unnormalized gradient."
        ),
    }

    if include_unperturbed_diagnostics:
        results.update({
            "grad_norms_after_guo_unperturbed": grad_norms_after_guo_unperturbed,
            "grad_norms_full_at_WT_unperturbed": grad_norms_full_at_WT_unperturbed,
            "grad_norms_retained_at_WT_unperturbed": grad_norms_retained_at_WT_unperturbed,
        })

    if include_clean_parameter_diagnostics:
        results.update({
            "grad_norms_after_guo_from_unperturbed_W": grad_norms_after_guo_from_unperturbed_W,
            "grad_norms_full_at_WT_from_unperturbed_W": grad_norms_full_at_WT_from_unperturbed_W,
            "grad_norms_retained_at_WT_from_unperturbed_W": grad_norms_retained_at_WT_from_unperturbed_W,
            "delta_norms_from_unperturbed_W": delta_norms_from_unperturbed_W,
            "W_after_last_from_unperturbed_W": (
                out_map[int(T_values[-1])]["W_guo_from_unperturbed_W"].detach().cpu()
            ),
        })

    if return_all:
        results["W_T_traj"] = W_T_traj
        results["W_guo_traj"] = W_guo_traj
        if include_clean_parameter_diagnostics:
            results["W_T_from_unperturbed_W_traj"] = W_T_clean_traj
            results["W_guo_from_unperturbed_W_traj"] = W_guo_clean_traj

    return results
