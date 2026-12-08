from utils import *
from batch import (
    build_batches_fixed_order,
    find_t_i,
    batch_ridge_grad,
    langevin_step_weighted_batch,
    projected_mu_vi_at_ti,
    sensitivity_bounds,
    build_sparse_sens_steps,
    max_contraction_over_batches,
)


def _as_2d_y(y, device):
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    return y.unsqueeze(1) if y.dim() == 1 else y

def _metric_value(theta, X, Y, task):
    with torch.no_grad():
        if task == "classification":
            return float(classification_accuracy(theta, X, Y))
        if task == "regression":
            return float(rmse(theta, X, Y))
        raise ValueError("task must be 'classification' or 'regression'")

def _use_residual_sensitivity(task, sigma1):
    validate_task(task)
    validate_classification_sigma1(task, sigma1)
    return float(sigma1) == 0.0 or task == "classification"

def _sigma_hist(T, sigma1):
    return np.ones(int(T), dtype=np.float64) * float(sigma1)

def _choose_sigma2(T, K, sigma1, sens, epsilon_max, eta, m, delta, sigma2):
    if sigma2 is not None:
        return float(sigma2)

    sigmas1 = _sigma_hist(T, sigma1)
    if float(sigma1) != 0.0:
        eps_same = epsilon_expression_new(
            T, K, sigmas1, float(sigma1),
            eta, m, delta, sens
        )
        if eps_same <= float(epsilon_max):
            return float(sigma1)

    sigma2_out = search_sigma_fast(
        K, T, sigmas1, sens, epsilon_max,
        eta, m, delta
    )
    if sigma2_out is None:
        raise RuntimeError("Could not find sigma2 satisfying epsilon_max.")
    return float(sigma2_out)

def _point_sensitivity(theta, xi, yi, wi, eta, xi_norm, task):
    wi = float(wi.item()) if torch.is_tensor(wi) else float(wi)
    r = task_residual(theta, xi.unsqueeze(0), yi.unsqueeze(0), task).squeeze(0)
    return float(float(eta) * wi * float(xi_norm) * float(torch.linalg.vector_norm(r).item()))

def check_cs_feasibility(s_i, T, K, c, tol=1e-10):
    """
    Check whether the unconstrained Cauchy--Schwarz shift schedule is feasible.
    The feasibility of the shift constraints depends only on the shifts and
    contraction, not on learning/unlearning noise levels.
    """
    s_i = np.asarray(s_i, dtype=float)
    T = int(T)
    K = int(K)
    if s_i.shape[0] != T:
        raise ValueError(f"s_i must have length T={T}, got {s_i.shape[0]}.")

    total = T + K
    b = np.zeros(total, dtype=float)
    b[:T] = s_i

    powers = float(c) ** (total - 1 - np.arange(total))
    N = np.sum(powers * b)
    D = np.sum(powers**2)
    if D <= 0:
        raise ValueError("D must be positive.")

    a_cs = (N / D) * powers
    z_cs = np.zeros(total + 1, dtype=float)
    upper_violations = np.zeros(total, dtype=float)
    lower_violations = np.zeros(total, dtype=float)

    for k in range(total):
        available = float(c) * z_cs[k] + b[k]
        lower_violations[k] = max(0.0, -a_cs[k])
        upper_violations[k] = max(0.0, a_cs[k] - available)
        z_cs[k + 1] = available - a_cs[k]

    endpoint_error = abs(z_cs[-1])
    feasible = (
        np.all(lower_violations <= tol)
        and np.all(upper_violations <= tol)
        and endpoint_error <= 100 * tol
    )
    mu_cs = abs(N) / np.sqrt(D)

    return (
        bool(feasible),
        float(mu_cs),
        a_cs,
        z_cs,
        float(z_cs.min()),
        float(upper_violations.max()),
        float(lower_violations.max()),
        float(endpoint_error),
    )

def _plot_cs_feasibility_failure(cs_feasibility, s_i, T, K, c, title_prefix):
    feasible, mu_cs, a_cs, z_cs, min_z, max_upper, max_lower, endpoint_error = cs_feasibility
    if feasible:
        return

    s_i = np.asarray(s_i, dtype=float)
    T = int(T)
    K = int(K)
    total = T + K
    b = np.zeros(total, dtype=float)
    b[:T] = s_i[:T]

    steps = np.arange(total)
    available = float(c) * z_cs[:-1] + b
    upper_violation = np.maximum(0.0, a_cs - available)
    lower_violation = np.maximum(0.0, -a_cs)

    fig, axes = plt.subplots(3, 1, figsize=(9, 8))
    fig.suptitle(
        f"{title_prefix} failed | "
        f"mu_cs={mu_cs:.3g}, min_z={min_z:.3g}, "
        f"upper={max_upper:.2e}, lower={max_lower:.2e}, "
        f"endpoint={endpoint_error:.2e}"
    )

    axes[0].plot(steps, a_cs, marker="o", markersize=3, label="a_cs")
    axes[0].plot(steps, available, marker=".", linewidth=1.5, label="c z_k + b_k")
    axes[0].axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    axes[0].axvline(T - 0.5, color="black", linestyle=":", alpha=0.5)
    axes[0].set_ylabel("shift")
    axes[0].legend()

    axes[1].plot(np.arange(total + 1), z_cs, marker="o", markersize=3, label="z_cs")
    axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    axes[1].axvline(T, color="black", linestyle=":", alpha=0.5)
    axes[1].set_ylabel("state")
    axes[1].legend()

    axes[2].plot(steps, upper_violation, marker="o", markersize=3, label="upper violation")
    axes[2].plot(steps, lower_violation, marker="o", markersize=3, label="lower violation")
    axes[2].scatter([total], [endpoint_error], marker="x", s=70, label="endpoint error")
    axes[2].set_yscale("symlog", linthresh=1e-12)
    axes[2].set_xlabel("step")
    axes[2].set_ylabel("violation")
    axes[2].legend()

    plt.tight_layout()
    plt.show()

def plot_multiple_sensitivities(
    X, y, weights, list_i,
    lambd, sigma1, T,
     w_init, eta,
    delta=None,
    delta_s=None,

    task="regression",
    display=True,
):
    """
    Global-time training + *sequential* targeted unlearning
    with per-instance Gaussian sensitivity.
    """
    device = w_init.device

    # Put tensors on device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
    if y.dim() == 1:
        y = y.unsqueeze(1)

    n, p = X.shape
    if delta is None:
        delta = 1.0 / n if delta_s is None else delta_s
    _, delta_s = resolve_delta_allocation(delta, sigma1, delta_s)
    use_residual_sens = _use_residual_sensitivity(task, sigma1)

    if not use_residual_sens:
        I_p = torch.eye(p, device=device)
        A = X.T @ X + lambd * I_p
        b_vec = X.T @ y
        M = I_p - eta * A

    # Remaining original indices (we will remove points globally from the dataset)
    remaining_indices = torch.arange(n, device=device)


    indices = torch.arange(X.shape[0], device=device)
    mask = ~torch.isin(indices, torch.tensor(list_i, device=device))
    X_prime = X[mask]
    y_prime = y[mask]

    # Real training trajectory (we only keep current w, not the whole list, for memory)
    w_real = w_init.clone().to(device)
    w_real_list = [w_real]

    # Global time index and arrays
    t_global = 0

    #global_sens_bounds = np.zeros(T_total_max)
    global_sens_bounds = []

    # sigma schedule (if needed by your epsilon_expression_new)
    sigma_schedule = np.zeros(T, dtype=np.float32)

    accs_all_i = []

    # ---------------------------
    # PHASE 0: base training on D
    # ---------------------------
    if display:
        print(f"[PHASE 0] Base training on full D for T={T} steps with sigma1.")

    for t in range(T):
        # Langevin step on full D with sigma1
        w_real, _ = langevin_step_weighted(
            w_real, X, y, weights, lambd, sigma1, eta, task=task
        )
        w_real_list.append(w_real)
        sigma_schedule[t_global] = sigma1
        t_global += 1
        accs_all_i.append(_metric_value(w_real, X_prime, y_prime, task))

    for unlearn_pos_i, i_current in enumerate(list_i):

        xi = X[i_current]          # (p,)
        yi = y[i_current]          # (d,)

        xi_norm = torch.norm(xi).item()
        d_out = yi.shape[0]

        sens_i = []

        if use_residual_sens:
            for tu in range(1, T+1):
                sens_i.append(_point_sensitivity(
                    w_real_list[tu - 1], xi, yi, weights[i_current], eta, xi_norm, task
                ))
        else:
            delta_k = delta_s / T

            mus_K, vars_K = projected_mean_and_variance_along_x_vectorized(
                M, b_vec, w_init, xi, eta, sigma_schedule, T
            )

            for tu in range(1, T+1):

                mu_s = mus_K[tu - 1]              # (d,)
                var_s = max(vars_K[tu - 1].item(), 0.0)

                # r_t = x_i^T w_t - y_i
                mu_r = mu_s - yi               # (d,)
                mu_r_norm = torch.norm(mu_r).item()

                # Rayon exact pour ||r_{i,tu}||
                r_bound_z = noncentral_chi_radius(
                    mu_r_norm=mu_r_norm,
                    var_s=var_s,
                    delta_k=delta_k,
                    d=d_out
                )

                # ||g_{i,t}|| = ||x_i|| * ||r_t||
                g_bound_z = xi_norm * r_bound_z

                # borne 95% sur la "sensibilité" à l'itération t
                sens_t_z = eta * weights[i_current] * g_bound_z
                sens_i.append(sens_t_z.detach().cpu().numpy())

        global_sens_bounds.append(sens_i)

    if display:
        print(list_i)
        for i in range(len(global_sens_bounds)):
            plt.plot(global_sens_bounds[i], label=f"i={list_i[i]}")
        plt.title ("Residual sensitivity" if use_residual_sens else r"$(1-\delta_s)$-confidence sensitivity bound")
        plt.xlabel('Iterations (k)')
        plt.legend()
        plt.show()

    return global_sens_bounds

@torch.no_grad()
def plot_empirical_trajectories_vs_hp_bound(
    X, y,
    *,
    indices,
    w_init,
    lambd: float,
    sigma1: float,
    T: int,
    eta: float,
    delta: float = None,
    delta_s: float = None,
    seeds=tuple(range(20)),
    sigma_vec=None,                     # if None: constant sigma1 over learn
    weights=None,                       # if None: ones
    mode="trajectories",                # "trajectories" or "ci"
    max_traj_per_index=12,              # how many raw trajectories to draw per i (mode="trajectories")
    ci=(0.05, 0.95),                    # quantile band (mode="ci")
    alpha_traj=0.20,
    lw_traj=1.0,
    lw_bound=2.5,
    figsize=(9, 5),
    title_prefix="",
    show_overflow_panel=True,
    task="regression",
):
    """
    Plots, for each i in indices, either:
      - multiple empirical trajectories Δ_{i,k} across different seeds (mode="trajectories"), or
      - an empirical quantile band for Δ_{i,k} across seeds (mode="ci"),
    along with the high-probability bound s_{i,k}.

    Definitions (weights assumed 1 by default):
      Δ_{i,k} := eta * ||x_i|| * ||r_{i,k}||,  r_{i,k} = x_i^T w_k - y_i
      s_{i,k} := eta * ||x_i|| * r_bound(mu_{i,k}, v_{i,k}, δ_k)
      with δ_k = δ_s / T.
    """
    device = w_init.device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    if y.dim() == 1:
        y = y.unsqueeze(1)
    n, p = X.shape
    d_out = y.shape[1]
    if delta is None:
        delta = 1.0 / n if delta_s is None else delta_s
    _, delta_s = resolve_delta_allocation(delta, sigma1, delta_s)
    use_residual_sens = _use_residual_sensitivity(task, sigma1)

    if weights is None:
        weights = torch.ones(n, device=device, dtype=torch.float32)
    else:
        weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    # w_init -> (p, d_out)
    w_init = w_init.to(device)
    if w_init.dim() == 1:
        w_init = w_init.unsqueeze(1)
    if w_init.shape != (p, d_out):
        raise ValueError(f"w_init has shape {tuple(w_init.shape)}, expected {(p, d_out)}")

    indices = [int(i) for i in indices]
    seeds = [int(s) for s in seeds]

    if mode not in ("trajectories", "ci"):
        raise ValueError("mode must be 'trajectories' or 'ci'.")

    # sigma schedule
    if sigma_vec is None:
        sigma_vec = np.ones(T, dtype=np.float32) * float(sigma1)
    else:
        sigma_vec = np.asarray(sigma_vec, dtype=np.float32).reshape(-1)
        if sigma_vec.size < T:
            raise ValueError(f"sigma_vec must have length >= T={T}, got {sigma_vec.size}")

    if not use_residual_sens:
        # Matrices for HP bound (ridge regression case)
        I_p = torch.eye(p, device=device, dtype=torch.float32)
        A = (X.T @ X) + float(lambd) * I_p
        b_vec = (X.T @ y)
        M = I_p - float(eta) * A

        delta_k = float(delta_s) / float(T)
    else:
        M, b_vec, delta_k = None, None, 0.0

    # ---- compute empirical trajectories Δ_{i,k} for each seed, and bound s_{i,k} ----
    emp = {}     # i -> (R, T)
    bounds = {}  # i -> (T,)

    def empirical_curve(i, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)

        w = w_init.clone()
        xi = X[i]
        yi = y[i]
        xi_norm = float(torch.linalg.vector_norm(xi).item())

        deltas = np.empty(T, dtype=np.float32)
        for k in range(T):
            # Delta_{i,k} is evaluated at theta_k, before the update of step k
            deltas[k] = _point_sensitivity(w, xi, yi, weights[i], eta, xi_norm, task)
            w, _ = langevin_step_weighted(w, X, y, weights, lambd, float(sigma1), float(eta), task=task)
        return deltas

    def hp_bound(i):
        if use_residual_sens:
            return empirical_curve(i, seeds[0])

        xi = X[i]
        yi = y[i]
        xi_norm = float(torch.linalg.vector_norm(xi).item())

        mus, vars_ = projected_mean_and_variance_along_x_vectorized(
            M, b_vec, w_init, xi, float(eta), sigma_vec, int(T)
        )

        s = np.empty(T, dtype=np.float32)
        for k in range(T):
            mu_s = mus[k]
            var_s = float(vars_[k].item()) if torch.is_tensor(vars_[k]) else float(vars_[k])
            var_s = max(var_s, 0.0)

            mu_r = mu_s - yi
            mu_r_norm = float(torch.linalg.vector_norm(mu_r).item())

            r_bound = noncentral_chi_radius(
                mu_r_norm=mu_r_norm,
                var_s=var_s,
                delta_k=delta_k,
                d=d_out
            )
            s[k] = float(eta) * xi_norm * float(r_bound)
        return s

    for i in tqdm(indices, desc="Indices", position=0, leave=True):
        emp[i] = np.stack([empirical_curve(i, s) for s in seeds], axis=0)
        bounds[i] = hp_bound(i)

    # ---- plotting ----
    k_grid = np.arange(T)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    plt.figure(figsize=figsize)
    ax = plt.gca()

    for j, i in enumerate(indices):
        c = colors[j % len(colors)]

        # high-prob bound
        ax.plot(
            k_grid, bounds[i],
            color=c, linewidth=lw_bound, linestyle="--",
            label=f"i={i}"
        )

        if mode == "trajectories":
            # draw raw trajectories (subset to keep readable)
            R = emp[i].shape[0]
            R_plot = min(R, int(max_traj_per_index))
            for r in range(R_plot):
                ax.plot(k_grid, emp[i][r], color=c, alpha=alpha_traj, linewidth=lw_traj)
        else:
            # quantile band
            qlo, qhi = ci
            lo = np.quantile(emp[i], qlo, axis=0)
            hi = np.quantile(emp[i], qhi, axis=0)
            ax.fill_between(k_grid, lo, hi, color=c, alpha=0.18, label=f"emp {qlo:.0%}–{qhi:.0%} (i={i})")

    ax.set_xlabel("Iteration k")
    ax.set_ylabel(r"$\Delta_{i,k}$ and HP bound $s_{i,k}^{\delta_s}$")
    ttl = "Empirical sensitivities vs high-probability bound"
    #if title_prefix:
        #ttl = f"{title_prefix} — {ttl}"
    #ax.set_title(ttl + rf"  (δ_s={delta_s:g}, δ_k=δ_s/T)")
    #ax.set_title(ttl)
    #ax.grid(True, alpha=0.25)

    # Legend can get huge; keep compact
    ax.legend(ncol=1, loc="upper right")
    plt.show()

    # ---- optional: overflow panel (still useful to see if HP bound is calibrated) ----
    if show_overflow_panel:
        plt.figure(figsize=figsize)
        ax2 = plt.gca()
        for j, i in enumerate(indices):
            c = colors[j % len(colors)]
            overflow = (emp[i] > bounds[i][None, :]).mean(axis=0)
            ax2.plot(k_grid, overflow, color=c, linewidth=2.0, label=f"i={i}")
        ax2.set_xlabel("Iteration k")
        ax2.set_ylabel(r"Overflow rate  $\Pr(\Delta_{i,k} > s_{i,k})$")
        ttl2 = "Overflow rate across seeds"
        if title_prefix:
            ttl2 = f"{title_prefix} — {ttl2}"
        ax2.set_title(ttl2 + rf"  (allocated δ_s={delta_s:g})")
        ax2.grid(True, alpha=0.25)
        ax2.legend()
        plt.show()

    return {
        "indices": indices,
        "seeds": seeds,
        "T": int(T),
        "eta": float(eta),
        "sigma1": float(sigma1),
        "delta_s": float(delta_s),
        "delta_k": float(delta_k),
        "emp": emp,          # dict i -> (R,T)
        "bounds": bounds,    # dict i -> (T,)
        "mode": mode,
        "ci": ci,
    }

@torch.no_grad()
def plot_sensitivity_heatmap_all_points_sorted(
    X, y,
    *,
    w_init,
    lambd: float,
    sigma1: float,
    T: int,
    eta: float,
    delta: float = None,
    delta_s: float = None,
    indices=None,
    sigma_vec=None,
    figsize=(7, 4.5),
    cmap="viridis",
    log_scale=True,
    vmin=None,
    vmax=None,
    sort_by="max",
    task="regression",
):
    device = w_init.device
    dtype = w_init.dtype

    X = torch.as_tensor(X, device=device, dtype=dtype)
    y = torch.as_tensor(y, device=device, dtype=dtype)
    if y.dim() == 1:
        y = y.unsqueeze(1)

    n, p = X.shape
    d_out = y.shape[1]
    if delta is None:
        delta = 1.0 / n if delta_s is None else delta_s
    _, delta_s = resolve_delta_allocation(delta, sigma1, delta_s)
    use_residual_sens = _use_residual_sensitivity(task, sigma1)

    if indices is None:
        indices = list(range(n))
    else:
        indices = [int(i) for i in indices]

    if sigma_vec is None:
        sigma_vec = np.full(T, float(sigma1), dtype=np.float32)
    else:
        sigma_vec = np.asarray(sigma_vec, dtype=np.float32)
        if sigma_vec.size < T:
            raise ValueError(f"sigma_vec must have length >= T, got {sigma_vec.size} < {T}")

    H = np.empty((len(indices), T), dtype=np.float64)
    influence = np.empty(len(indices), dtype=np.float64)

    if use_residual_sens:
        weights = torch.ones(n, device=device, dtype=dtype)
        w = w_init.clone().to(device)
        if w.dim() == 1:
            w = w.unsqueeze(1)
        xi_norms = torch.linalg.vector_norm(X, dim=1)

        for k in tqdm(range(T), desc="Computing residual s_{i,k}"):
            for row, i in enumerate(indices):
                H[row, k] = _point_sensitivity(
                    w, X[i], y[i], 1.0, eta, float(xi_norms[i].item()), task
                )
            w, _ = langevin_step_weighted(w, X, y, weights, lambd, sigma1, eta, task=task)

        for row in range(len(indices)):
            if sort_by == "max":
                influence[row] = H[row].max()
            elif sort_by == "final":
                influence[row] = H[row, -1]
            else:
                raise ValueError("sort_by must be 'max' or 'final'.")
    else:
        I_p = torch.eye(p, device=device, dtype=dtype)
        A = (X.T @ X) + lambd * I_p
        b_vec = X.T @ y
        M = I_p - eta * A

        delta_k = float(delta_s) / float(T)
        delta_k_clip = float(np.clip(delta_k, 1e-16, 1 - 1e-16))

        for row, i in enumerate(tqdm(indices, desc="Computing s_{i,k}")):
            xi = X[i]                      # (p,)
            yi = y[i]                      # (d,)

            xi_norm = torch.linalg.vector_norm(xi)   # tensor GPU

            mus, vars_ = projected_mean_and_variance_along_x_vectorized(
                M, b_vec, w_init, xi, eta, sigma_vec, T
            )  # mus: (T,d), vars_: (T,)

            # residual means on GPU
            mu_r = mus - yi.unsqueeze(0)                       # (T,d)
            mu_r_norms = torch.linalg.vector_norm(mu_r, dim=1)  # (T,)

            # one single transfer to CPU per point
            mu_r_norms_np = mu_r_norms.detach().cpu().numpy()
            vars_np = vars_.detach().cpu().numpy()
            xi_norm_np = float(xi_norm.detach().cpu().item())

            # vectorized exact noncentral-chi radius
            lambda_sq = np.zeros_like(vars_np, dtype=np.float64)
            positive = vars_np > 0
            lambda_sq[positive] = (mu_r_norms_np[positive] ** 2) / vars_np[positive]

            q = np.empty_like(vars_np, dtype=np.float64)
            q[positive] = ncx2.ppf(1.0 - delta_k_clip, df=d_out, nc=lambda_sq[positive])

            r_bounds = np.empty_like(vars_np, dtype=np.float64)
            r_bounds[positive] = np.sqrt(vars_np[positive] * q[positive])
            r_bounds[~positive] = mu_r_norms_np[~positive]

            H[row, :] = eta * xi_norm_np * r_bounds

            if sort_by == "max":
                influence[row] = H[row].max()
            elif sort_by == "final":
                influence[row] = H[row, -1]
            else:
                raise ValueError("sort_by must be 'max' or 'final'.")

    order_idx = np.argsort(-influence)
    H = H[order_idx]
    influence = influence[order_idx]
    sorted_indices = [indices[i] for i in order_idx]

    H_plot = np.log10(H + 1e-15) if log_scale else H

    plt.figure(figsize=figsize)
    im = plt.imshow(
        H_plot,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    plt.colorbar(
        im,
        label=r"$\log_{10}(s_{i,k}^{\delta_s})$" if log_scale else r"$s_{i,k}^{\delta_s}$"
    )
    plt.xlabel("Iteration k")
    plt.ylabel("Data points (sorted by influence)")
    plt.tight_layout()
    plt.show()

    return H, sorted_indices, influence

def train_langevin_minimal_unlearn(
    X, y, weights, i,
    lambd, sigma1, T, K,
    epsilon_max, w_init, eta, m,
    delta, delta_s=None,
    sigma2=None,
    task="regression",
    check_cs=True,
):
    """
    Minimal + fast:
      - computes only what is needed to return (w_unlearned, sigma2)
      - no plots, no retrained path, no exact path, no trajectory storage
      - still computes sensitivity bounds over learning phase (0..T-1) to calibrate sigma2

    Requires the following functions from your codebase:
      - langevin_step_weighted(w, X, y, weights, lambd, sigma, eta)
      - projected_mean_and_variance_along_x(M, b_vec, w_init, xi, eta, sigmas, T)
      - noncentral_chi_radius(mu_r_norm, var_s, delta_k, d)
      - epsilon_expression_new(T, K, sigmas1, sigma2, eta, m, delta, sens_bounds_95)
      - search_sigma_fast(K, T, sigmas1, sens_bounds_95, epsilon_max, eta, m, delta)

    Returns:
      w_unlearned (np.ndarray)  shape (p,) if d_out==1 else (p,d_out)
      sigma2 (float)
    """
    device = w_init.device

    # ---- cast tensors + shapes
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape
    i = int(i)

    # y -> (n, d_out)
    if y.dim() == 1:
        y = y.unsqueeze(1)
    d_out = y.shape[1]
    delta, delta_s = resolve_delta_allocation(delta, sigma1, delta_s)
    use_residual_sens = _use_residual_sensitivity(task, sigma1)
    need_sens = (sigma2 is None) or bool(check_cs)

    # w_init -> (p, d_out)
    w = w_init.to(device)
    if w.dim() == 1:
        w = w.unsqueeze(1)
    if w.shape != (p, d_out):
        raise ValueError(f"w_init has shape {tuple(w.shape)}, expected {(p, d_out)}")

    # ---- build D\{i} once
    mask = torch.arange(n, device=device) != i
    X_prime = X[mask]
    y_prime = y[mask]
    weights_prime = weights[mask]

    xi = X[int(i)]                            # (p,)
    yi = y[int(i)]                            # (d,)
    wi = weights[int(i)]
    wi_float = float(wi.item()) if torch.is_tensor(wi) else float(wi)
    xi_norm = float(torch.norm(xi).item())

    if need_sens and not use_residual_sens:
        # ---------------------
        # Precompute constants for bound computation
        # ---------------------
        I_p = torch.eye(p, device=device, dtype=torch.float32)

        W = weights.unsqueeze(1)                  # (n,1)
        WX = W * X                                # (n,p)
        Wy = W * y                                # (n,d)

        A = (X.T @ WX) + lambd * I_p              # (p,p) = X^T Diag(w) X + lambda I
        b_vec = (X.T @ Wy)                        # (p,d) = X^T Diag(w) y
        M = I_p - eta * A                   # (p,p)

        delta_k = float(delta_s) / float(T)

        # Precompute projected mean/var along xi for the WEIGHTED dynamics
        mus, vars_ = projected_mean_and_variance_along_x_vectorized(
            M, b_vec, w, xi, eta, np.ones(T) * sigma1, T
        )
    else:
        mus, vars_, delta_k = None, None, 0.0

    # Sensitivity bound array only needed for calibration/checking.
    sens_bounds_95 = np.zeros(T+K, dtype=np.float64)

    # ---- learning phase: run T steps on full D, and compute bound at each t
    for t in range(T):
        # 1) Langevin step (learn); the sensitivity of step t is evaluated at theta_t = w_prev
        w_prev = w
        w, _ = langevin_step_weighted(w, X, y, weights, lambd, sigma1, eta, task=task)

        if need_sens:
            if use_residual_sens:
                sens_bounds_95[t] = _point_sensitivity(w_prev, xi, yi, wi_float, eta, xi_norm, task)
            else:
                # 2) sensitivity bound at time t (same logic as your original)
                mu_s = mus[t]  # (d_out,)
                var_s = float(vars_[t].item()) if torch.is_tensor(vars_[t]) else float(vars_[t])
                var_s = max(var_s, 0.0)

                mu_r = mu_s - yi
                mu_r_norm = float(torch.linalg.vector_norm(mu_r).item())

                r_bound_t = noncentral_chi_radius(
                    mu_r_norm=mu_r_norm,
                    var_s=var_s,
                    delta_k=delta_k,
                    d=d_out
                )

                # Delta bound for the update (with your weighting convention)
                sens_bounds_95[t] = eta * wi_float * xi_norm * float(r_bound_t)

    w_learned = w.detach().cpu().numpy()
    if d_out == 1:
        w_learned = w_learned.squeeze(1)

    # ---- choose sigma2 (same policy as your original)
    if check_cs:
        cs_c = 1.0 - float(eta) * float(m)
        cs_feasibility = check_cs_feasibility(
            sens_bounds_95[:T],
            T,
            K,
            cs_c,
        )
        train_langevin_minimal_unlearn.last_cs_feasibility = cs_feasibility
        if not cs_feasibility[0]:
            _plot_cs_feasibility_failure(
                cs_feasibility,
                sens_bounds_95[:T],
                T,
                K,
                cs_c,
                title_prefix=f"CS feasibility, i={i}",
            )
    else:
        train_langevin_minimal_unlearn.last_cs_feasibility = None
    sigma2 = _choose_sigma2(T, K, sigma1, sens_bounds_95, epsilon_max, eta, m, delta, sigma2)

    # ---- unlearning phase: K steps on D\{i} with sigma2
    # for _ in range(1):
    #     w, _ = langevin_step_weighted(w, X_prime, y_prime, weights_prime, lambd, sigma2, eta)

    # for _ in range(2, K+1):
    #     w, _ = langevin_step_weighted(w, X_prime, y_prime, weights_prime, lambd, 0, eta)

    for _ in range(K):
        w, _ = langevin_step_weighted(w, X_prime, y_prime, weights_prime, lambd, sigma2, eta, task=task)

    # ---- output
    w_unlearned = w.detach().cpu().numpy()
    if d_out == 1:
        w_unlearned = w_unlearned.squeeze(1)

    return w_learned, w_unlearned, sigma2

def train_langevin_minimal_unlearn_group(
    X, y, weights, indices_delete,
    lambd, sigma1, T, K,
    epsilon_max, w_init, eta, m,
    delta, delta_s=None,
    sigma2=None,
    task="regression",
):
    device = w_init.device

    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape

    if y.dim() == 1:
        y = y.unsqueeze(1)
    d_out = y.shape[1]
    delta, delta_s = resolve_delta_allocation(delta, sigma1, delta_s)
    use_residual_sens = _use_residual_sensitivity(task, sigma1)

    w = w_init.to(device)
    if w.dim() == 1:
        w = w.unsqueeze(1)
    if w.shape != (p, d_out):
        raise ValueError(f"w_init has shape {tuple(w.shape)}, expected {(p, d_out)}")

    if torch.is_tensor(indices_delete):
        indices_delete = indices_delete.detach().cpu().tolist()
    indices_delete = sorted(set(int(i) for i in indices_delete))

    if len(indices_delete) == 0:
        raise ValueError("indices_delete must contain at least one index.")
    if min(indices_delete) < 0 or max(indices_delete) >= n:
        raise ValueError("indices_delete contains out-of-range indices.")

    group_size = len(indices_delete)

    keep_mask = torch.ones(n, device=device, dtype=torch.bool)
    keep_mask[indices_delete] = False

    X_prime = X[keep_mask]
    y_prime = y[keep_mask]
    weights_prime = weights[keep_mask]

    idx_t = torch.as_tensor(indices_delete, device=device, dtype=torch.long)
    X_group = X[idx_t]
    y_group = y[idx_t]
    w_group = weights[idx_t]
    x_group_norms = torch.linalg.vector_norm(X_group, dim=1)

    sigmas1 = np.ones(T) * sigma1
    sens_bounds_95 = np.zeros(T + K, dtype=np.float64)

    if not use_residual_sens:
        I_p = torch.eye(p, device=device, dtype=torch.float32)

        W = weights.unsqueeze(1)
        WX = W * X
        Wy = W * y

        A = (X.T @ WX) + lambd * I_p
        b_vec = (X.T @ Wy)
        M = I_p - eta * A

        delta_k = float(delta_s) / float(max(T * group_size, 1))

        # Precompute projected stats once per deleted point
        precomp = []
        for j in range(group_size):
            xi = X_group[j]
            yi = y_group[j]
            wi = float(w_group[j].item())
            xi_norm = float(x_group_norms[j].item())

            mus, vars_ = projected_mean_and_variance_along_x_vectorized(
                M, b_vec, w, xi, eta, sigmas1, T
            )

            precomp.append({
                "yi": yi,
                "wi": wi,
                "xi_norm": xi_norm,
                "mus": mus,
                "vars": vars_,
            })
    else:
        precomp, delta_k = [], 0.0

    # Learning + group sensitivity tracking
    for t in range(T):
        w_prev = w                     # sensitivity of step t evaluated at theta_t
        w, _ = langevin_step_weighted(w, X, y, weights, lambd, sigma1, eta, task=task)

        sens_t = 0.0
        if use_residual_sens:
            for j in range(group_size):
                sens_t += _point_sensitivity(
                    w_prev, X_group[j], y_group[j], w_group[j],
                    eta, float(x_group_norms[j].item()), task
                )
        else:
            for item in precomp:
                mu_s = item["mus"][t]
                var_s = item["vars"][t]
                var_s = float(var_s.item()) if torch.is_tensor(var_s) else float(var_s)
                var_s = max(var_s, 0.0)

                mu_r = mu_s - item["yi"]
                mu_r_norm = float(torch.linalg.vector_norm(mu_r).item())

                r_bound_t = noncentral_chi_radius(
                    mu_r_norm=mu_r_norm,
                    var_s=var_s,
                    delta_k=delta_k,
                    d=d_out,
                )

                sens_t += eta * item["wi"] * item["xi_norm"] * float(r_bound_t)

        sens_bounds_95[t] = sens_t

    cs_c = 1.0 - float(eta) * float(m)
    cs_feasibility = check_cs_feasibility(
        sens_bounds_95[:T],
        T,
        K,
        cs_c,
    )
    train_langevin_minimal_unlearn_group.last_cs_feasibility = cs_feasibility
    if not cs_feasibility[0]:
        _plot_cs_feasibility_failure(
            cs_feasibility,
            sens_bounds_95[:T],
            T,
            K,
            cs_c,
            title_prefix=f"CS feasibility group, size={group_size}",
        )

    sigma2 = _choose_sigma2(T, K, sigma1, sens_bounds_95, epsilon_max, eta, m, delta, sigma2)

    for _ in range(K):
        w, _ = langevin_step_weighted(
            w, X_prime, y_prime, weights_prime, lambd, sigma2, eta, task=task
        )

    w_unlearned = w.detach().cpu().numpy()
    if d_out == 1:
        w_unlearned = w_unlearned.squeeze(1)

    return w_unlearned, sigma2

def train_langevin_minimal_unlearn_per_sample_clip(
    X, y, weights, i,
    lambd, sigma1, T, K,
    epsilon_max, w_init, eta, m,
    delta, C,
    sigma2=None,
    accounting="uniform",
    alpha_grid=None,
    S_langevin=1,
    task="regression",
    check_cs=True,
):
    device = w_init.device

    # ---- cast tensors + shapes
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape
    i = int(i)

    # y -> (n, d_out)
    if y.dim() == 1:
        y = y.unsqueeze(1)
    d_out = y.shape[1]
    validate_task(task)
    if accounting not in ("uniform", "langevin"):
        raise ValueError("accounting must be 'uniform' or 'langevin'.")
    if accounting == "uniform":
        validate_classification_sigma1(task, sigma1)

    # w_init -> (p, d_out)
    w = w_init.to(device)
    if w.dim() == 1:
        w = w.unsqueeze(1)
    if w.shape != (p, d_out):
        raise ValueError(f"w_init has shape {tuple(w.shape)}, expected {(p, d_out)}")

    # ---- build D\{i} once
    mask = torch.arange(n, device=device) != i
    X_prime = X[mask]
    y_prime = y[mask]
    weights_prime = weights[mask]

    xi = X[i]                               # (p,)
    yi = y[i]                               # (d_out,)
    wi = float(weights[i].item())
    x_norms = torch.linalg.vector_norm(X, dim=1)
    x_prime_norms = x_norms[mask]
    xi_norm = float(x_norms[i].item())

    # Sensitivity bound array only needed up to T (learning phase)
    sens_bounds_95 = np.zeros(T+K, dtype=np.float64)

    if accounting == "langevin":
        if sigma2 is None:
            sigma_common = _search_sigma_langevin_unlearning_accounting(
                epsilon_max=epsilon_max,
                T=T,
                K=K,
                delta=delta,
                eta=eta,
                m=m,
                M_lip=C,
                S=S_langevin,
                sigma_start=1e-6,
                alpha_grid=alpha_grid,
            )
        else:
            sigma_common = float(sigma2)
        sigma1 = float(sigma_common)
        sigma2 = float(sigma_common)
    elif accounting != "uniform":
        raise ValueError("accounting must be 'uniform' or 'langevin'.")

    # ---- learning phase: run T steps on full D, and compute bound at each t
    for t in range(T):
        # 1) Langevin step (learn)
        w, _ = langevin_step_weighted_per_sample_clip(
            w, X, y, weights, lambd, sigma1, eta, C,
            x_norms=x_norms,
            task=task,
        )

        # Δ bound for the update (with your weighting convention)
        sens_bounds_95[t] = eta * wi * C

    if accounting == "uniform" and check_cs:
        cs_c = 1.0 - float(eta) * float(m)
        cs_feasibility = check_cs_feasibility(
            sens_bounds_95[:T],
            T,
            K,
            cs_c,
        )
        train_langevin_minimal_unlearn_per_sample_clip.last_cs_feasibility = cs_feasibility
        if not cs_feasibility[0]:
            _plot_cs_feasibility_failure(
                cs_feasibility,
                sens_bounds_95[:T],
                T,
                K,
                cs_c,
                title_prefix=f"CS feasibility uniform clip, i={i}",
            )
    elif accounting == "uniform":
        train_langevin_minimal_unlearn_per_sample_clip.last_cs_feasibility = None
    else:
        train_langevin_minimal_unlearn_per_sample_clip.last_cs_feasibility = None

    # ---- choose sigma2
    if sigma2 is None:
        if accounting == "uniform":
            sigma2 = _choose_sigma2(
                T, K, sigma1, sens_bounds_95, epsilon_max,
                eta, m, delta, sigma2
            )
        else:
            raise ValueError("accounting must be 'uniform' or 'langevin'.")

    # ---- unlearning phase: K steps on D\{i} with sigma2
    for _ in range(K):
        w, _ = langevin_step_weighted_per_sample_clip(
            w, X_prime, y_prime, weights_prime, lambd, sigma2, eta, C,
            x_norms=x_prime_norms,
            task=task,
        )

    # ---- output
    w_unlearned = w.detach().cpu().numpy()
    if d_out == 1:
        w_unlearned = w_unlearned.squeeze(1)

    return w_unlearned, sigma2


def _epsilon_langevin_unlearning_accounting(
    sigma,
    *,
    T,
    K,
    delta,
    eta,
    m,
    M_lip,
    S=1,
    alpha_grid=None,
):
    """
    Algorithm 5 from Chien et al., single-request case:
      min_alpha exp(-2 K sigma^2 eta / (alpha C_LSI))
                * 4 alpha S^2 M^2 / (m sigma^2)
                + log(1/delta) / (alpha - 1)

    Uses the strongly-convex LSI choice C_LSI = 2 sigma^2 / m,
    so the decay is exp(-K eta m / alpha).
    """
    sigma = float(sigma)
    if sigma <= 0.0:
        return float("inf")
    if m <= 0.0:
        raise ValueError("m must be positive for Langevin accounting.")
    if not (0.0 < float(delta) < 1.0):
        raise ValueError("delta must be in (0, 1).")

    if alpha_grid is None:
        g1 = np.linspace(2.0, 20.0, 80)
        g2 = np.linspace(20.0, 200.0, 80)
        g3 = np.logspace(np.log10(200.0), np.log10(50000.0), 120)
        alpha_grid = np.unique(np.concatenate([g1, g2, g3]))

    sigma_sq = sigma ** 2
    log_delta = math.log(1.0 / float(delta))
    best = float("inf")

    for alpha in alpha_grid:
        alpha = float(alpha)
        if alpha <= 1.0:
            continue
        decay = math.exp(-float(K) * float(eta) * float(m) / alpha)
        eps0 = (
            alpha * float(eta) * (float(S) ** 2) * (float(M_lip) ** 2)
            * (1 - math.exp(-float(T) * float(eta) * float(m)))
            / (4 * sigma_sq * (1 - math.exp(-float(eta) * float(m))))
        )
        eps = decay * eps0 + log_delta / (alpha - 1.0)
        best = min(best, float(eps))

    return best


def _search_sigma_langevin_unlearning_accounting(
    *,
    epsilon_max,
    T,
    K,
    delta,
    eta,
    m,
    M_lip,
    S,
    sigma_start,
    alpha_grid=None,
    lower=1e-6,
    upper=20.0,
    tol=1e-6,
):
    def eps_for(sig):
        return _epsilon_langevin_unlearning_accounting(
            sig,
            T=T,
            K=K,
            delta=delta,
            eta=eta,
            m=m,
            M_lip=M_lip,
            S=S,
            alpha_grid=alpha_grid,
        )

    upper = max(float(upper), float(sigma_start), float(lower) * 2.0)
    tries = 0
    while eps_for(upper) > float(epsilon_max) and tries < 40:
        upper *= 2.0
        tries += 1
    if eps_for(upper) > float(epsilon_max):
        raise RuntimeError("Could not find sigma for Langevin-unlearning accounting.")

    lo = float(lower)
    hi = float(upper)
    while hi - lo > float(tol):
        mid = 0.5 * (lo + hi)
        if eps_for(mid) <= float(epsilon_max):
            hi = mid
        else:
            lo = mid
    return float(hi)

def _epsilon_from_nu_gdp_steps(*, nu, steps, delta):
    nu = float(nu)
    steps = int(steps)
    delta = float(delta)
    if nu <= 0.0:
        return float("inf")
    if steps < 1 or not (0.0 < delta < 1.0):
        raise ValueError("Bad GDP parameters.")

    mu = math.sqrt(float(steps)) / nu
    return float(solve_epsilon(delta_target=delta, mu=mu))


def _calibrate_nu_gdp_steps(
    *, epsilon_max, delta, steps,
    nu_lo=1e-8, nu_hi=1.0, tol=1e-6,
):
    epsilon_max = float(epsilon_max)
    if epsilon_max <= 0.0:
        raise ValueError("epsilon_max must be > 0.")

    while _epsilon_from_nu_gdp_steps(nu=nu_hi, steps=steps, delta=delta) > epsilon_max:
        nu_hi *= 2.0
        if nu_hi > 1e8:
            raise RuntimeError("Could not find nu_hi making GDP epsilon <= epsilon_max.")

    lo, hi = float(nu_lo), float(nu_hi)
    while hi - lo > float(tol):
        mid = 0.5 * (lo + hi)
        eps_mid = _epsilon_from_nu_gdp_steps(nu=mid, steps=steps, delta=delta)
        if eps_mid <= epsilon_max:
            hi = mid
        else:
            lo = mid
    return float(hi)


# ------------------------------------------------------------
# Training wrapper matching your train_langevin_minimal_unlearn
# ------------------------------------------------------------
def train_langevin_minimal_DP_GD(
    X, y, weights,
    lambd,  T, K,          # K kept for API compatibility; not used for this DP-GD baseline
    epsilon_max, w_init, eta, # m unused here (your epsilon_expression uses it; DP-GD accountant doesn't)
    delta,
    G_clip,
    b,
    nu=None,
    display=True,
    task="regression",
):
    """
    DP-GD baseline with exactly T noisy updates and per-sample clipping norm G_clip.

    Returns:
      w_unlearned (np.ndarray)
    """
    device = w_init.device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape
    if y.dim() == 1:
        y = y.unsqueeze(1)
    d_out = y.shape[1]
    validate_task(task)

    batches = build_batches_fixed_order(n, int(b))
    M = len(batches)

    w = w_init.to(device)
    if w.dim() == 1:
        w = w.unsqueeze(1)
    if w.shape != (p, d_out):
        raise ValueError(f"w_init has shape {tuple(w.shape)}, expected {(p, d_out)}")

    steps_total = int(T)
    if steps_total <= 0:
        raise ValueError("T must be positive.")
    steps_accounted = steps_total

    if nu is None:
        nu = _calibrate_nu_gdp_steps(
            epsilon_max=float(epsilon_max),
            delta=float(delta),
            steps=steps_accounted,
        )
    else:
        nu = float(nu)

    for step in range(steps_total):
        bidx = batches[step % M]
        w, _ = dp_gd_step_weighted(
            w, X[bidx], y[bidx], weights[bidx], lambd, eta,
            G_clip=float(G_clip), nu=nu, task=task,
        )

    w_out = w.detach().cpu().numpy()
    if d_out == 1:
        w_out = w_out.squeeze(1)

    eps_bound = _epsilon_from_nu_gdp_steps(
        nu=nu,
        steps=steps_accounted,
        delta=float(delta),
    )

    info = {
        "accountant": "GDP",
        "nu": nu,
        "mu_gdp": math.sqrt(float(steps_accounted)) / float(nu),
        "epsilon_bound": eps_bound,
        "delta": float(delta),
        "steps_total": steps_total,
        "steps_accounted": steps_accounted,
        "K_unused": int(K),
        "G_clip": float(G_clip),
    }
    if display:
        print(info)

    return w_out

def _search_nu_dpgd_last_iterate_gdp(
    *,
    epsilon_max,
    T,
    K=0,
    delta,
    eta,
    m,
    G_clip,
    lower=1e-8,
    upper=1.0,
    tol=1e-6,
):
    """
    Calibrate the DP-GD noise multiplier for a clipped last iterate using the
    shifted-interpolation/GDP accountant over T DP-GD updates.
    """
    steps_total = int(T)
    if steps_total <= 0:
        raise ValueError("T must be positive.")

    sens = np.full(steps_total, float(eta) * float(G_clip), dtype=np.float64)

    def eps_for(nu):
        sigma_equiv = float(nu) * float(G_clip) * math.sqrt(float(eta) / 2.0)
        sigma_hist = np.full(steps_total, sigma_equiv, dtype=np.float64)
        return float(epsilon_expression_new(
            T=steps_total,
            K=0,
            sigma_hist=sigma_hist,
            sigma_new=sigma_equiv,
            eta=float(eta),
            m=float(m),
            delta=float(delta),
            sens=sens,
        ))

    hi = max(float(upper), float(lower) * 2.0)
    tries = 0
    while eps_for(hi) > float(epsilon_max) and tries < 60:
        hi *= 2.0
        tries += 1
    if eps_for(hi) > float(epsilon_max):
        raise RuntimeError("Could not find nu for DP-GD last-iterate GDP accounting.")

    lo = float(lower)
    while hi - lo > float(tol):
        mid = 0.5 * (lo + hi)
        if eps_for(mid) <= float(epsilon_max):
            hi = mid
        else:
            lo = mid
    return float(hi)


def _search_nu_dpgd_last_iterate_shifted(**kwargs):
    return _search_nu_dpgd_last_iterate_gdp(**kwargs)


def train_dpgd_last_iterate_shifted(
    X, y, weights,
    lambd, T,
    epsilon_max, w_init, eta, m,
    delta,
    G_clip,
    K=0,
    nu=None,
    task="regression",
):
    """
    Clipped DP-GD for exactly T updates, calibrated with GDP accounting.
    """
    device = w_init.device

    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape
    if y.dim() == 1:
        y = y.unsqueeze(1)
    d_out = y.shape[1]
    validate_task(task)

    w = w_init.to(device)
    if w.dim() == 1:
        w = w.unsqueeze(1)
    if w.shape != (p, d_out):
        raise ValueError(f"w_init has shape {tuple(w.shape)}, expected {(p, d_out)}")

    if nu is None:
        nu = _search_nu_dpgd_last_iterate_gdp(
            epsilon_max=epsilon_max,
            T=T,
            K=K,
            delta=delta,
            eta=eta,
            m=m,
            G_clip=G_clip,
        )
    nu = float(nu)

    steps_total = int(T)
    if steps_total <= 0:
        raise ValueError("T must be positive.")

    for _ in range(steps_total):
        w, _ = dp_gd_step_weighted(
            w, X, y, weights, lambd, eta,
            G_clip=float(G_clip), nu=nu, task=task,
        )

    w_out = w.detach().cpu().numpy()
    if d_out == 1:
        w_out = w_out.squeeze(1)

    return w_out, nu


def train_langevin_minimal_minibatch(
    X,
    Y,
    weights,
    i,
    batch_size,
    T_epochs,
    K_epochs,
    lambd,
    sigma1,
    epsilon_max,
    delta,
    delta_s=None,
    theta0=None,
    sigma2=None,
    eta=None,
    task="classification",
    eval_each_epoch=True,
    check_cs=True,
):
    device = X.device if torch.is_tensor(X) else (theta0.device if torch.is_tensor(theta0) else torch.device("cpu"))
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    Y = torch.as_tensor(Y, device=device, dtype=torch.float32)
    Y = _as_2d_y(Y, device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape
    d = Y.shape[1]
    delta, delta_s = resolve_delta_allocation(delta, sigma1, delta_s)
    validate_classification_sigma1(task, sigma1)
    if theta0 is None:
        theta0 = torch.zeros(p, d, device=device, dtype=torch.float32)
    else:
        theta0 = torch.as_tensor(theta0, device=device, dtype=torch.float32)
        if theta0.dim() == 1:
            theta0 = theta0.unsqueeze(1)

    batches = build_batches_fixed_order(n, int(batch_size))
    M = len(batches)
    t_i = find_t_i(batches, int(i))

    if eta is None:
        eta = max_contraction_over_batches(
            X, weights, batch_size, lambd, task=task, d_out=d
        )
    else:
        eta = float(eta)
    m_eff = float(lambd)
    need_sens = (sigma2 is None) or bool(check_cs)

    x_i_norm = float(torch.linalg.vector_norm(X[int(i)]).item())
    if need_sens and task == "regression":
        mu_hist, v_hist, _, _ = projected_mu_vi_at_ti(
            X, Y, weights, int(i),
            batch_size=int(batch_size),
            eta=eta,
            lambd=float(lambd),
            sigma_learn=float(sigma1),
            T=int(T_epochs),
            theta0=theta0,
        )
        sens_big = sensitivity_bounds(mu_hist, v_hist, x_i_norm, eta, delta_s)
    else:
        sens_big = np.zeros(int(T_epochs), dtype=np.float64)

    T_steps = int(T_epochs) * int(M)

    mask = torch.arange(n, device=device) != int(i)
    Xp, Yp, Wp = X[mask], Y[mask], weights[mask]

    theta = theta0.clone()
    learn_hist = []
    for epoch in range(int(T_epochs)):
        for t, bidx in enumerate(batches, start=1):
            if need_sens and task == "classification" and t == t_i:
                sens_big[epoch] = logistic_sensitivity_value(
                    theta, X[int(i)], Y[int(i)], weights[int(i)], eta, x_i_norm
                )
            theta, _ = langevin_step_weighted_batch(
                theta, X[bidx], Y[bidx], weights[bidx], lambd, sigma1, eta, task=task
            )
        if eval_each_epoch:
            learn_hist.append(_metric_value(theta, X, Y, task))
    theta_learned = theta.clone()

    if need_sens:
        sens_steps = build_sparse_sens_steps(sens_big, T_epochs, K_epochs, M, t_i)
    else:
        sens_steps = None

    if check_cs:
        cs_c = 1.0 - float(eta) * float(m_eff)
        cs_feasibility = check_cs_feasibility(
            sens_steps[:T_steps],
            T_steps,
            K_epochs,
            cs_c,
        )
        train_langevin_minimal_minibatch.last_cs_feasibility = cs_feasibility
        if not cs_feasibility[0]:
            _plot_cs_feasibility_failure(
                cs_feasibility,
                sens_steps[:T_steps],
                T_steps,
                K_epochs,
                cs_c,
                title_prefix=f"CS feasibility minibatch, i={i}",
            )
    else:
        train_langevin_minimal_minibatch.last_cs_feasibility = None

    if sigma2 is None:
        sigma_hist = np.ones(T_steps, dtype=np.float64) * float(sigma1)
        if float(sigma1) != 0.0:
            eps_same = epsilon_expression_new(
                T=T_steps,
                K=K_epochs,
                sigma_hist=sigma_hist,
                sigma_new=float(sigma1),
                eta=float(eta),
                m=float(m_eff),
                delta=float(delta),
                sens=sens_steps,
            )
        else:
            eps_same = float("inf")
        if eps_same <= float(epsilon_max):
            sigma2 = float(sigma1)
        else:
            sigma2 = search_sigma_fast(
                target_K=K_epochs,
                T=T_steps,
                sigma_hist=list(sigma_hist),
                sens=sens_steps,
                epsilon=float(epsilon_max),
                eta=float(eta),
                m=float(m_eff),
                delta=float(delta),
            )
            if sigma2 is None:
                raise RuntimeError("Could not find sigma2 satisfying epsilon_max.")
            sigma2 = float(sigma2)

    unlearn_hist = []

    # nombre d'époques complètes + éventuellement une fraction
    full_epochs = K_epochs // M
    rem_steps = K_epochs % M

    for epoch in range(full_epochs):
        for t, bidx in enumerate(batches, start=1):
            if t == t_i:
                bidx = bidx[bidx != int(i)]
                if bidx.numel() == 0:
                    continue
            theta, _ = langevin_step_weighted_batch(
                theta, X[bidx], Y[bidx], weights[bidx], lambd, sigma2, eta, task=task
            )
            if eval_each_epoch:
                unlearn_hist.append(_metric_value(theta, Xp, Yp, task))

    # fraction d'époque finale
    if rem_steps > 0:
        for t, bidx in enumerate(batches[:rem_steps], start=1):
            if t == t_i:
                bidx = bidx[bidx != int(i)]
                if bidx.numel() == 0:
                    continue
            theta, _ = langevin_step_weighted_batch(
                theta, X[bidx], Y[bidx], weights[bidx], lambd, sigma2, eta, task=task
            )
            if eval_each_epoch:
                unlearn_hist.append(_metric_value(theta, Xp, Yp, task))

    if need_sens:
        eps_final = float(
            epsilon_expression_new(
                T=T_steps,
                K=K_epochs,
                sigma_hist=np.ones(T_steps, dtype=np.float64) * float(sigma1),
                sigma_new=float(sigma2),
                eta=float(eta),
                m=float(m_eff),
                delta=float(delta),
                sens=sens_steps,
            )
        )
    else:
        eps_final = np.nan

    return theta.clone().detach().cpu().numpy(), float(sigma2)

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------

@torch.no_grad()
def _point_rmse_at_i(Wmat, X_t, Y_t, i):
    """
    Distance euclidienne ||x_i W - y_i||_2 au seul index i.
    Wmat : (d, k), X_t : (n, d), Y_t : (n, k)
    """
    pred_i = X_t[i].cpu().numpy() @ Wmat          # (k,)
    err_i = pred_i - Y_t[i].cpu().numpy()         # (k,)
    return np.linalg.norm(err_i)

@torch.no_grad()
def _acc_on_D(w, X_t, y_t):
    #return classification_accuracy(w, X_t, y_t).cpu().item()
    logits = X_t.cpu().numpy() @ w
    if logits.ndim == 1:
        logits = logits[:, None]

    y_np = y_t.cpu().numpy()
    if logits.shape[1] == 1:
        y_pred = (logits[:, 0] >= 0.0).astype(int)
        if y_np.ndim == 2 and y_np.shape[1] > 1:
            y_true = np.argmax(y_np, axis=1)
        else:
            y_true = (y_np.reshape(-1) >= 0.5).astype(int)
    else:
        y_pred = np.argmax(logits, axis=1)
        if y_t.dim() == 2:              # one-hot
            y_true = np.argmax(y_np, axis=1)
        else:                         # labels entiers
            y_true = y_np

    return (y_pred == y_true).mean()

@torch.no_grad()
def _point_misclass_at_i(w, X_t, y_t, i, device="cpu"):
    """
    Pointwise multiclasse analogue à softplus(-y z) en binaire :
        softplus( -(z_true - max z_other) )
    = proche de 0 si bien classé avec marge
    = grand si mal classé
    """
    xi = X_t[i].to(device)           # (p,)
    yi = y_t[i].to(device)            # (10,)

    logits = xi @ w        # (10,)
    c = yi.argmax().item()

    z_true = logits[c]
    z_others = torch.cat([logits[:c], logits[c+1:]])
    margin = z_true - z_others.max()

    return float(torch.nn.functional.softplus(-margin).item())

@torch.no_grad()
def _rmse_on_D(W, X_t, Y_t):
    """
    RMSE: sqrt(mean_i ||x_i W - y_i||_2^2).

    W   : (p,) ou (p,k)
    X_t : (n,p)
    Y_t : (n,) ou (n,k)
    Retourne un float.
    """
    X = X_t.cpu().numpy()
    n = X.shape[0]
    Y = Y_t.cpu().numpy().reshape(n, -1)

    W = np.asarray(W)
    if W.ndim == 1:
        W = W.reshape(-1, 1)

    pred = (X @ W).reshape(n, -1)
    err = pred - Y

    return float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))

@torch.no_grad()
def _fullbatch_point_sens_bounds(
    X, y, weights, i,
    lambd, sigma1, T, K,
    w_init, eta, m, delta,
    task,
    check_cs=True,
    title_prefix=None,
):
    device = w_init.device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
    if y.dim() == 1:
        y = y.unsqueeze(1)

    n, p = X.shape
    i = int(i)
    T = int(T)
    K = int(K)
    d_out = y.shape[1]
    delta, delta_s = resolve_delta_allocation(delta, sigma1)
    use_residual_sens = _use_residual_sensitivity(task, sigma1)

    w0 = w_init.to(device)
    if w0.dim() == 1:
        w0 = w0.unsqueeze(1)
    if w0.shape != (p, d_out):
        raise ValueError(f"w_init has shape {tuple(w0.shape)}, expected {(p, d_out)}")

    xi = X[i]
    yi = y[i]
    wi = weights[i]
    wi_float = float(wi.item()) if torch.is_tensor(wi) else float(wi)
    xi_norm = float(torch.linalg.vector_norm(xi).item())
    sens_bounds = np.zeros(T + K, dtype=np.float64)

    if use_residual_sens:
        w = w0.clone()
        for t in range(T):
            # Delta_{i,t} at theta_t, before the update of step t
            sens_bounds[t] = _point_sensitivity(w, xi, yi, wi_float, eta, xi_norm, task)
            w, _ = langevin_step_weighted(w, X, y, weights, lambd, sigma1, eta, task=task)
    else:
        I_p = torch.eye(p, device=device, dtype=torch.float32)
        W = weights.unsqueeze(1)
        WX = W * X
        Wy = W * y
        A = (X.T @ WX) + lambd * I_p
        b_vec = X.T @ Wy
        M = I_p - eta * A
        delta_k = float(delta_s) / float(T)

        mus, vars_ = projected_mean_and_variance_along_x_vectorized(
            M, b_vec, w0, xi, eta, np.ones(T) * sigma1, T
        )
        for t in range(T):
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
            sens_bounds[t] = float(eta) * wi_float * xi_norm * float(r_bound_t)

    if check_cs:
        cs_c = 1.0 - float(eta) * float(m)
        cs_feasibility = check_cs_feasibility(sens_bounds[:T], T, K, cs_c)
        _fullbatch_point_sens_bounds.last_cs_feasibility = cs_feasibility
        if not cs_feasibility[0]:
            _plot_cs_feasibility_failure(
                cs_feasibility,
                sens_bounds[:T],
                T,
                K,
                cs_c,
                title_prefix=title_prefix or f"CS feasibility, i={i}",
            )
    else:
        _fullbatch_point_sens_bounds.last_cs_feasibility = None

    return sens_bounds, float(delta)

@torch.no_grad()
def _fullbatch_langevin_learn_state(
    X, y, weights,
    lambd, sigma1, T,
    w_init, eta,
    task,
):
    device = w_init.device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
    if y.dim() == 1:
        y = y.unsqueeze(1)

    w = w_init.to(device).clone()
    if w.dim() == 1:
        w = w.unsqueeze(1)

    for _ in range(int(T)):
        w, _ = langevin_step_weighted(w, X, y, weights, lambd, sigma1, eta, task=task)
    return w

@torch.no_grad()
def _fullbatch_langevin_learn_states(
    X, y, weights,
    lambd, sigma1, T_list,
    w_init, eta,
    task,
):
    T_list = sorted(set(int(T) for T in T_list))
    if not T_list:
        return {}

    device = w_init.device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
    if y.dim() == 1:
        y = y.unsqueeze(1)

    w = w_init.to(device).clone()
    if w.dim() == 1:
        w = w.unsqueeze(1)

    out = {}
    targets = set(T_list)
    if 0 in targets:
        out[0] = w.clone()

    for t in range(1, max(T_list) + 1):
        w, _ = langevin_step_weighted(w, X, y, weights, lambd, sigma1, eta, task=task)
        if t in targets:
            out[t] = w.clone()
    return out

@torch.no_grad()
def _fullbatch_langevin_unlearn_from_state(
    w_learned,
    X_prime, y_prime, weights_prime,
    lambd, sigma2, K, eta,
    task,
):
    w = w_learned.clone()
    for _ in range(int(K)):
        w, _ = langevin_step_weighted(
            w, X_prime, y_prime, weights_prime,
            lambd, sigma2, eta, task=task
        )
    w_out = w.detach().cpu().numpy()
    if w_out.ndim == 2 and w_out.shape[1] == 1:
        w_out = w_out.squeeze(1)
    return w_out

@torch.no_grad()
def _clip_langevin_learn_state(
    X, y, weights,
    lambd, sigma, T,
    w_init, eta, C,
    task,
):
    device = w_init.device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
    if y.dim() == 1:
        y = y.unsqueeze(1)

    w = w_init.to(device).clone()
    if w.dim() == 1:
        w = w.unsqueeze(1)

    x_norms = torch.linalg.vector_norm(X, dim=1)
    for _ in range(int(T)):
        w, _ = langevin_step_weighted_per_sample_clip(
            w, X, y, weights, lambd, sigma, eta, C,
            x_norms=x_norms,
            task=task,
        )
    return w

@torch.no_grad()
def _clip_langevin_unlearn_from_state(
    w_learned,
    X_prime, y_prime, weights_prime,
    lambd, sigma2, K, eta, C,
    task,
):
    w = w_learned.clone()
    x_prime_norms = torch.linalg.vector_norm(X_prime, dim=1)
    for _ in range(int(K)):
        w, _ = langevin_step_weighted_per_sample_clip(
            w, X_prime, y_prime, weights_prime,
            lambd, sigma2, eta, C,
            x_norms=x_prime_norms,
            task=task,
        )
    w_out = w.detach().cpu().numpy()
    if w_out.ndim == 2 and w_out.shape[1] == 1:
        w_out = w_out.squeeze(1)
    return w_out

@torch.no_grad()
def _minibatch_point_sens_steps(
    X, Y, weights, i,
    batch_size,
    T_epochs,
    K_steps,
    lambd,
    sigma1,
    delta,
    theta0,
    eta=None,
    task="classification",
    check_cs=True,
    title_prefix=None,
):
    device = theta0.device if torch.is_tensor(theta0) else (X.device if torch.is_tensor(X) else torch.device("cpu"))
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    Y = torch.as_tensor(Y, device=device, dtype=torch.float32)
    Y = _as_2d_y(Y, device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape
    d = Y.shape[1]
    i = int(i)
    T_epochs = int(T_epochs)
    K_steps = int(K_steps)
    delta, delta_s = resolve_delta_allocation(delta, sigma1)
    validate_classification_sigma1(task, sigma1)

    theta0 = torch.as_tensor(theta0, device=device, dtype=torch.float32)
    if theta0.dim() == 1:
        theta0 = theta0.unsqueeze(1)

    batches = build_batches_fixed_order(n, int(batch_size))
    M = len(batches)
    t_i = find_t_i(batches, i)
    eta_eff = (
        max_contraction_over_batches(X, weights, batch_size, lambd, task=task, d_out=d)
        if eta is None else float(eta)
    )
    m_eff = float(lambd)
    x_i_norm = float(torch.linalg.vector_norm(X[i]).item())

    if task == "regression":
        mu_hist, v_hist, _, _ = projected_mu_vi_at_ti(
            X, Y, weights, i,
            batch_size=int(batch_size),
            eta=eta_eff,
            lambd=float(lambd),
            sigma_learn=float(sigma1),
            T=T_epochs,
            theta0=theta0,
        )
        sens_big = sensitivity_bounds(mu_hist, v_hist, x_i_norm, eta_eff, delta_s)
    else:
        sens_big = np.zeros(T_epochs, dtype=np.float64)
        theta = theta0.clone()
        for epoch in range(T_epochs):
            for t, bidx in enumerate(batches, start=1):
                if t == t_i:
                    sens_big[epoch] = logistic_sensitivity_value(
                        theta, X[i], Y[i], weights[i], eta_eff, x_i_norm
                    )
                theta, _ = langevin_step_weighted_batch(
                    theta, X[bidx], Y[bidx], weights[bidx],
                    lambd, sigma1, eta_eff, task=task,
                )

    T_steps = T_epochs * M
    sens_steps = build_sparse_sens_steps(sens_big, T_epochs, K_steps, M, t_i)

    if check_cs:
        cs_c = 1.0 - float(eta_eff) * float(m_eff)
        cs_feasibility = check_cs_feasibility(
            sens_steps[:T_steps],
            T_steps,
            K_steps,
            cs_c,
        )
        _minibatch_point_sens_steps.last_cs_feasibility = cs_feasibility
        if not cs_feasibility[0]:
            _plot_cs_feasibility_failure(
                cs_feasibility,
                sens_steps[:T_steps],
                T_steps,
                K_steps,
                cs_c,
                title_prefix=title_prefix or f"CS feasibility minibatch, i={i}",
            )
    else:
        _minibatch_point_sens_steps.last_cs_feasibility = None

    return sens_steps, float(delta), float(eta_eff), float(m_eff), int(T_steps), batches, int(t_i)

@torch.no_grad()
def _minibatch_point_sens_steps_many_fast(
    X, Y, weights, indices,
    batch_size,
    T_epochs,
    K_steps,
    lambd,
    sigma1,
    delta,
    theta0,
    eta=None,
    task="regression",
    check_cs=True,
    title_prefix=None,
):
    """
    Fast regression path for several deletion indices.

    It propagates the deterministic mean trajectory once, records the residuals
    before each point's batch, and uses the global contraction to upper-bound
    the projected variance. This keeps the privacy bound conservative while
    avoiding one expensive mean/variance pass per removed point.
    """
    if task != "regression":
        raise ValueError("Fast batched sensitivity is currently implemented for regression only.")

    device = theta0.device if torch.is_tensor(theta0) else (X.device if torch.is_tensor(X) else torch.device("cpu"))
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    Y = torch.as_tensor(Y, device=device, dtype=torch.float32)
    Y = _as_2d_y(Y, device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, _p = X.shape
    d = Y.shape[1]
    indices = [int(idx) for idx in indices]
    T_epochs = int(T_epochs)
    K_steps = int(K_steps)
    delta, delta_s = resolve_delta_allocation(delta, sigma1)
    validate_classification_sigma1(task, sigma1)

    theta = torch.as_tensor(theta0, device=device, dtype=torch.float32).clone()
    if theta.dim() == 1:
        theta = theta.unsqueeze(1)

    batches = build_batches_fixed_order(n, int(batch_size))
    M = len(batches)
    eta_eff = (
        max_contraction_over_batches(X, weights, batch_size, lambd, task=task, d_out=d)
        if eta is None else float(eta)
    )
    m_eff = float(lambd)
    T_steps = T_epochs * M
    c = 1.0 - float(eta_eff) * float(m_eff)
    c2 = float(c) * float(c)
    noise_coeff = 2.0 * float(eta_eff) * (float(sigma1) ** 2)
    delta_k = float(delta_s) / max(1, T_epochs)

    idx_by_t = {}
    xnorm_by_idx = {}
    sens_big_by_idx = {}
    t_i_by_idx = {}
    for idx in indices:
        t_i = find_t_i(batches, idx)
        t_i_by_idx[idx] = int(t_i)
        idx_by_t.setdefault(int(t_i), []).append(idx)
        xnorm_by_idx[idx] = float(torch.linalg.vector_norm(X[idx]).item())
        sens_big_by_idx[idx] = np.zeros(T_epochs, dtype=np.float64)

    def _geom_sum_c2(num_steps):
        num_steps = int(num_steps)
        if num_steps <= 0 or noise_coeff == 0.0:
            return 0.0
        if abs(1.0 - c2) < 1e-12:
            return float(num_steps)
        return float((1.0 - (c2 ** num_steps)) / (1.0 - c2))

    for epoch in range(T_epochs):
        for t, bidx in enumerate(batches, start=1):
            step_count = epoch * M + (t - 1)
            for idx in idx_by_t.get(t, []):
                xi_norm = xnorm_by_idx[idx]
                mu = (X[idx] @ theta) - Y[idx]
                mu_norm = float(torch.linalg.vector_norm(mu).item())
                v_bound = noise_coeff * (xi_norm ** 2) * _geom_sum_c2(step_count)
                radius = noncentral_chi_radius(mu_norm, v_bound, delta_k, d)
                sens_big_by_idx[idx][epoch] = float(eta_eff) * xi_norm * radius

            theta, _ = langevin_step_weighted_batch(
                theta, X[bidx], Y[bidx], weights[bidx],
                lambd, 0.0, eta_eff, task=task,
            )

    out = {}
    cs_by_idx = {}
    for idx in indices:
        sens_steps = build_sparse_sens_steps(
            sens_big_by_idx[idx], T_epochs, K_steps, M, t_i_by_idx[idx]
        )
        if check_cs:
            cs_feasibility = check_cs_feasibility(
                sens_steps[:T_steps],
                T_steps,
                K_steps,
                c,
            )
            cs_by_idx[idx] = cs_feasibility
            if not cs_feasibility[0]:
                prefix = title_prefix or "CS feasibility minibatch"
                _plot_cs_feasibility_failure(
                    cs_feasibility,
                    sens_steps[:T_steps],
                    T_steps,
                    K_steps,
                    c,
                    title_prefix=f"{prefix}, i={idx}",
                )
        out[idx] = (
            sens_steps,
            float(delta),
            float(eta_eff),
            float(m_eff),
            int(T_steps),
            batches,
            int(t_i_by_idx[idx]),
        )

    _minibatch_point_sens_steps_many_fast.last_cs_feasibility = cs_by_idx if check_cs else None
    return out

def _minibatch_choose_sigma2(
    *,
    T_steps,
    K_steps,
    sigma1,
    sens_steps,
    epsilon_max,
    eta,
    m_eff,
    delta,
    sigma2=None,
):
    if sigma2 is not None:
        return float(sigma2)

    sigma_hist = np.ones(int(T_steps), dtype=np.float64) * float(sigma1)
    if float(sigma1) != 0.0:
        eps_same = epsilon_expression_new(
            T=int(T_steps),
            K=int(K_steps),
            sigma_hist=sigma_hist,
            sigma_new=float(sigma1),
            eta=float(eta),
            m=float(m_eff),
            delta=float(delta),
            sens=sens_steps,
        )
    else:
        eps_same = float("inf")

    if eps_same <= float(epsilon_max):
        return float(sigma1)

    sigma2_out = search_sigma_fast(
        target_K=int(K_steps),
        T=int(T_steps),
        sigma_hist=list(sigma_hist),
        sens=sens_steps,
        epsilon=float(epsilon_max),
        eta=float(eta),
        m=float(m_eff),
        delta=float(delta),
    )
    if sigma2_out is None:
        raise RuntimeError("Could not find sigma2 satisfying epsilon_max.")
    return float(sigma2_out)

@torch.no_grad()
def _minibatch_langevin_learn_state(
    X, Y, weights,
    batch_size,
    T_epochs,
    lambd,
    sigma1,
    theta0,
    eta,
    task,
):
    device = theta0.device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    Y = torch.as_tensor(Y, device=device, dtype=torch.float32)
    Y = _as_2d_y(Y, device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    theta = torch.as_tensor(theta0, device=device, dtype=torch.float32).clone()
    if theta.dim() == 1:
        theta = theta.unsqueeze(1)

    batches = build_batches_fixed_order(X.shape[0], int(batch_size))
    for _epoch in range(int(T_epochs)):
        for bidx in batches:
            theta, _ = langevin_step_weighted_batch(
                theta, X[bidx], Y[bidx], weights[bidx],
                lambd, sigma1, eta, task=task,
            )
    return theta

@torch.no_grad()
def _minibatch_langevin_continue_states(
    theta_states,
    X, Y, weights,
    batch_size,
    extra_epochs,
    lambd,
    sigma1,
    eta,
    task,
):
    extra_epochs = int(extra_epochs)
    if extra_epochs <= 0:
        return theta_states

    if len(theta_states) == 0:
        return theta_states

    device = theta_states[0].device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    Y = torch.as_tensor(Y, device=device, dtype=torch.float32)
    Y = _as_2d_y(Y, device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    batches = build_batches_fixed_order(X.shape[0], int(batch_size))
    for _epoch in range(extra_epochs):
        for trial_idx, theta in enumerate(theta_states):
            for bidx in batches:
                theta, _ = langevin_step_weighted_batch(
                    theta, X[bidx], Y[bidx], weights[bidx],
                    lambd, sigma1, eta, task=task,
                )
            theta_states[trial_idx] = theta
    return theta_states

@torch.no_grad()
def _minibatch_langevin_unlearn_from_state(
    theta_learned,
    X, Y, weights,
    i,
    batch_size,
    K_steps,
    lambd,
    sigma2,
    eta,
    task,
):
    device = theta_learned.device
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    Y = torch.as_tensor(Y, device=device, dtype=torch.float32)
    Y = _as_2d_y(Y, device)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    theta = theta_learned.clone()
    batches = build_batches_fixed_order(X.shape[0], int(batch_size))
    t_i = find_t_i(batches, int(i))

    full_epochs = int(K_steps) // len(batches)
    rem_steps = int(K_steps) % len(batches)

    for _epoch in range(full_epochs):
        for t, bidx in enumerate(batches, start=1):
            if t == t_i:
                bidx = bidx[bidx != int(i)]
                if bidx.numel() == 0:
                    continue
            theta, _ = langevin_step_weighted_batch(
                theta, X[bidx], Y[bidx], weights[bidx],
                lambd, sigma2, eta, task=task,
            )

    if rem_steps > 0:
        for t, bidx in enumerate(batches[:rem_steps], start=1):
            if t == t_i:
                bidx = bidx[bidx != int(i)]
                if bidx.numel() == 0:
                    continue
            theta, _ = langevin_step_weighted_batch(
                theta, X[bidx], Y[bidx], weights[bidx],
                lambd, sigma2, eta, task=task,
            )

    theta_out = theta.detach().cpu().numpy()
    if theta_out.ndim == 2 and theta_out.shape[1] == 1:
        theta_out = theta_out.squeeze(1)
    return theta_out

fullbatch_point_sens_bounds = _fullbatch_point_sens_bounds
fullbatch_langevin_learn_state = _fullbatch_langevin_learn_state
fullbatch_langevin_learn_states = _fullbatch_langevin_learn_states
fullbatch_langevin_unlearn_from_state = _fullbatch_langevin_unlearn_from_state
clip_langevin_learn_state = _clip_langevin_learn_state
clip_langevin_unlearn_from_state = _clip_langevin_unlearn_from_state
minibatch_point_sens_steps = _minibatch_point_sens_steps
minibatch_point_sens_steps_many_fast = _minibatch_point_sens_steps_many_fast
minibatch_choose_sigma2 = _minibatch_choose_sigma2
minibatch_langevin_learn_state = _minibatch_langevin_learn_state
minibatch_langevin_unlearn_from_state = _minibatch_langevin_unlearn_from_state

# -----------------------------------------------------------
# Plot benchmarks different methods
#------------------------------------------------------------

def plot_metric_vs_epsilon_per_index(
    Xtr_t, Ytr_t, Xva_t, yva_t,
    batch_size,
    indices,
    eps_list,
    DEVICE, p, d,
    lam, eta, m,
    T_opt=200, K_opt=10,
    sigma_1=0.2, sigma2=None,
    n_trials=5,
    show_progress=True,
    figsize=(10, 6),
    title=None,
    seed=None,
    task="regression",
    display=False,
    *,
    xlogy: bool = False,              # <-- NEW: log-scale for sigma plot
    ylogy: bool = True,
    sigma_norm_by_epsmax: bool = True,    # <-- NEW: normalized sigma curves
    sigma_ratio_ref_idx: int | None = None,  # <-- NEW: ratios to a reference index
    epsmax_is_last: bool = True,          # if eps_list sorted, last is eps_max
    batch_target_test_rmse: float | None = None,
    batch_target_rmse_tolerance: float = 0.0,
    batch_target_T_step: int = 1,
    batch_target_max_T_epochs: int | None = None,
):
    """
    Plots:
      - metric (RMSE or accuracy) vs epsilon, for each removed index
      - sigma2_out vs epsilon, for each removed index (optionally in log-y)
      - optional: sigma2 normalized by sigma2(eps_max) to test multiplicative invariance
      - optional: sigma2 ratios to a reference index across epsilon to test "multiple" property
      - minibatch regression only: if batch_target_test_rmse is provided, train
        until it is reached, then use that final T for sensitivity and unlearning.
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    if task == "classification":
        metric = _acc_on_D
        ylabel = "Final test accuracy"
        loc="lower right"
        default_title = "Final test accuracy vs epsilon (per removed index)"
    else:
        metric = _rmse_on_D
        ylabel = "Final test RMSE"
        loc="upper right"
        default_title = "Final test RMSE vs epsilon (per removed index)"
    title = title or default_title

    if task == "classification":
        Xva_np = Xva_t.detach().cpu().numpy() if torch.is_tensor(Xva_t) else np.asarray(Xva_t)
        yva_np = yva_t.detach().cpu().numpy() if torch.is_tensor(yva_t) else np.asarray(yva_t)

        def metric_eval(w):
            logits = Xva_np @ np.asarray(w)
            if logits.ndim == 1:
                logits = logits[:, None]
            if logits.shape[1] == 1:
                y_pred = (logits[:, 0] >= 0.0).astype(int)
                if yva_np.ndim == 2 and yva_np.shape[1] > 1:
                    y_true = np.argmax(yva_np, axis=1)
                else:
                    y_true = (yva_np.reshape(-1) >= 0.5).astype(int)
            else:
                y_pred = np.argmax(logits, axis=1)
                y_true = np.argmax(yva_np, axis=1) if yva_np.ndim == 2 else yva_np
            return float((y_pred == y_true).mean())
    else:
        Xva_np = Xva_t.detach().cpu().numpy() if torch.is_tensor(Xva_t) else np.asarray(Xva_t)
        n_va = Xva_np.shape[0]
        yva_np = (
            yva_t.detach().cpu().numpy().reshape(n_va, -1)
            if torch.is_tensor(yva_t)
            else np.asarray(yva_t).reshape(n_va, -1)
        )

        def metric_eval(w):
            W = np.asarray(w)
            if W.ndim == 1:
                W = W.reshape(-1, 1)
            pred = (Xva_np @ W).reshape(n_va, -1)
            err = pred - yva_np
            return float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))

    # ---------- constantes DP ----------
    n = Xtr_t.shape[0]
    delta_total = 1.0 / n

    eps_list = [float(e) for e in eps_list]
    indices = [int(idx) for idx in indices]
    weights_init = torch.ones(n, device=DEVICE)
    W0_base = torch.zeros(p, d, device=DEVICE)
    Xtr_fast = torch.as_tensor(Xtr_t, device=DEVICE, dtype=torch.float32)
    Ytr_fast = torch.as_tensor(Ytr_t, device=DEVICE, dtype=torch.float32)
    if Ytr_fast.dim() == 1:
        Ytr_fast = Ytr_fast.unsqueeze(1)

    def _fresh_w0():
        return W0_base.clone()

    results = {}
    learned_metric_all = []
    batch_sens_cache = None
    batch_learned_states = None

    if batch_size is not None and task == "regression":
        batch_batches = build_batches_fixed_order(n, int(batch_size))
        eta_eff_batch = (
            max_contraction_over_batches(
                Xtr_fast, weights_init, batch_size, lam, task=task, d_out=d
            )
            if eta is None else float(eta)
        )
        T_epochs_current = int(T_opt)
        if T_epochs_current <= 0:
            raise ValueError("T_opt must be positive for minibatch training.")

        first_idx = int(indices[0])

        trial_iter = range(n_trials)
        if show_progress:
            trial_iter = tqdm(trial_iter, desc="Batch learning trials", position=0, leave=True)
        batch_learned_states = [
            minibatch_langevin_learn_state(
                Xtr_fast, Ytr_fast, weights_init,
                batch_size,
                T_epochs_current,
                lam,
                sigma_1,
                _fresh_w0(),
                eta_eff_batch,
                task,
            )
            for _trial in trial_iter
        ]

        def _batch_learned_metric_summary():
            vals = [
                metric_eval(theta.detach().cpu().numpy())
                for theta in batch_learned_states
            ]
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            return vals, mean, std

        learned_metric_vals, learned_mean, learned_std = _batch_learned_metric_summary()
        target_rmse = (
            None if batch_target_test_rmse is None
            else float(batch_target_test_rmse)
        )
        if target_rmse is not None:
            T_step = max(1, int(batch_target_T_step))
            if batch_target_max_T_epochs is None:
                T_max = max(T_epochs_current + T_step, 10 * T_epochs_current)
            else:
                T_max = int(batch_target_max_T_epochs)
            if T_max < T_epochs_current:
                raise ValueError("batch_target_max_T_epochs must be >= int(T_opt).")

            while learned_mean > target_rmse + float(batch_target_rmse_tolerance):
                if T_epochs_current >= T_max:
                    raise RuntimeError(
                        f"Batch target test RMSE {target_rmse:.6g} was not reached: "
                        f"{learned_mean:.6g} at T_epochs={T_epochs_current} "
                        f"(T_updates={T_epochs_current * len(batch_batches)})."
                    )

                next_T = min(T_epochs_current + T_step, T_max)
                if show_progress:
                    print(
                        f"Batch training {ylabel}: {learned_mean:.6g} "
                        f"at T_epochs={T_epochs_current}; continuing to "
                        f"T_epochs={next_T} (target={target_rmse:.6g})"
                    )
                batch_learned_states = _minibatch_langevin_continue_states(
                    batch_learned_states,
                    Xtr_fast, Ytr_fast, weights_init,
                    batch_size,
                    next_T - T_epochs_current,
                    lam,
                    sigma_1,
                    eta_eff_batch,
                    task,
                )
                T_epochs_current = next_T
                learned_metric_vals, learned_mean, learned_std = _batch_learned_metric_summary()

        T_opt = T_epochs_current
        batch_sens_cache = minibatch_point_sens_steps_many_fast(
            Xtr_fast, Ytr_fast, weights_init, indices,
            batch_size,
            T_opt,
            K_opt,
            lam,
            sigma_1,
            delta_total,
            _fresh_w0(),
            eta=eta_eff_batch,
            task=task,
            check_cs=True,
            title_prefix="CS feasibility minibatch",
        )
        learned_metric_vals = [
            metric_eval(theta.detach().cpu().numpy())
            for theta in batch_learned_states
        ]
        learned_metric_all.extend(learned_metric_vals)
        learned_mean = float(np.mean(learned_metric_vals))
        learned_std = (
            float(np.std(learned_metric_vals, ddof=1))
            if len(learned_metric_vals) > 1 else 0.0
        )
        print(
            f"Batch training final {ylabel}: "
            f"{learned_mean:.6g} ± {learned_std:.3g} "
            f"(n_trials={len(learned_metric_vals)}, "
            f"batch_size={batch_size}, T_final_epochs={int(T_opt)}, "
            f"T_final_updates={int(T_opt) * len(batch_sens_cache[first_idx][5])})"
        )

    idx_iter = indices if not show_progress else tqdm(indices, desc="Indices", position=0, leave=True)

    for idx in idx_iter:
        mse_by_eps = {float(eps): [] for eps in eps_list}
        sig2_by_eps = {float(eps): [] for eps in eps_list}

        if batch_size is None:
            W0 = _fresh_w0()
            sens_bounds, delta_account = fullbatch_point_sens_bounds(
                Xtr_fast, Ytr_fast, weights_init, int(idx),
                lam, sigma_1, T_opt, K_opt,
                W0, eta, m,
                delta_total,
                task=task,
                check_cs=True,
                title_prefix=f"CS feasibility, i={idx}",
            )
            sigma2_by_eps = {
                float(eps): _choose_sigma2(
                    T_opt, K_opt, sigma_1, sens_bounds, float(eps),
                    eta, m, delta_account, sigma2
                )
                for eps in eps_list
            }

            mask = torch.arange(n, device=DEVICE) != int(idx)
            X_prime = Xtr_fast[mask]
            y_prime = Ytr_fast[mask]
            weights_prime = weights_init[mask]

            for _trial in range(n_trials):
                w_learned_t = fullbatch_langevin_learn_state(
                    Xtr_fast, Ytr_fast, weights_init,
                    lam, sigma_1, T_opt,
                    _fresh_w0(), eta,
                    task,
                )

                for eps in eps_list:
                    sigma2_out = float(sigma2_by_eps[float(eps)])
                    w_unlearned = fullbatch_langevin_unlearn_from_state(
                        w_learned_t,
                        X_prime, y_prime, weights_prime,
                        lam, sigma2_out, K_opt, eta,
                        task,
                    )
                    mse_by_eps[float(eps)].append(metric_eval(w_unlearned))
                    sig2_by_eps[float(eps)].append(sigma2_out)
        else:
            if batch_sens_cache is not None:
                (
                    sens_steps,
                    delta_account,
                    eta_eff,
                    m_eff,
                    T_steps,
                    _batches,
                    _t_i,
                ) = batch_sens_cache[int(idx)]
            else:
                (
                    sens_steps,
                    delta_account,
                    eta_eff,
                    m_eff,
                    T_steps,
                    _batches,
                    _t_i,
                ) = minibatch_point_sens_steps(
                    Xtr_fast, Ytr_fast, weights_init, int(idx),
                    batch_size,
                    T_opt,
                    K_opt,
                    lam,
                    sigma_1,
                    delta_total,
                    _fresh_w0(),
                    eta=eta,
                    task=task,
                    check_cs=True,
                    title_prefix=f"CS feasibility minibatch, i={idx}",
                )
            sigma2_by_eps = {
                float(eps): minibatch_choose_sigma2(
                    T_steps=T_steps,
                    K_steps=K_opt,
                    sigma1=sigma_1,
                    sens_steps=sens_steps,
                    epsilon_max=float(eps),
                    eta=eta_eff,
                    m_eff=m_eff,
                    delta=delta_account,
                    sigma2=sigma2,
                )
                for eps in eps_list
            }

            for trial_idx in range(n_trials):
                if batch_learned_states is not None:
                    theta_learned = batch_learned_states[trial_idx]
                else:
                    theta_learned = minibatch_langevin_learn_state(
                        Xtr_fast, Ytr_fast, weights_init,
                        batch_size,
                        T_opt,
                        lam,
                        sigma_1,
                        _fresh_w0(),
                        eta_eff,
                        task,
                    )

                for eps in eps_list:
                    sigma2_out = float(sigma2_by_eps[float(eps)])
                    w_unlearned = minibatch_langevin_unlearn_from_state(
                        theta_learned,
                        Xtr_fast, Ytr_fast, weights_init,
                        int(idx),
                        batch_size,
                        K_opt,
                        lam,
                        sigma2_out,
                        eta_eff,
                        task,
                    )

                    val_metric = metric_eval(w_unlearned)
                    mse_by_eps[float(eps)].append(val_metric)
                    sig2_by_eps[float(eps)].append(float(sigma2_out))

        results[idx] = {
            "eps_list": np.array(eps_list, dtype=float),
            "mse_trials": {k: np.array(v, dtype=float) for k, v in mse_by_eps.items()},
            "mse_mean": np.array([np.mean(mse_by_eps[float(e)]) for e in eps_list], dtype=float),
            "mse_std":  np.array([(np.std(mse_by_eps[float(e)], ddof=1) if n_trials > 1 else 0.0) for e in eps_list], dtype=float),
            "sigma2_trials": {k: np.array(v, dtype=float) for k, v in sig2_by_eps.items()},
            "sigma2_mean": np.array([np.mean(sig2_by_eps[float(e)]) for e in eps_list], dtype=float),
            "sigma2_std":  np.array([(np.std(sig2_by_eps[float(e)], ddof=1) if n_trials > 1 else 0.0) for e in eps_list], dtype=float),
        }

    #learned_metric_mean = float(np.mean(learned_metric_all))
    #learned_metric_std = float(np.std(learned_metric_all, ddof=1) if len(learned_metric_all) > 1 else 0.0)

    # ---------- PLOT: metric vs epsilon ----------
    plt.figure(figsize=figsize)
    for idx in indices:
        eps = results[idx]["eps_list"]
        m_mean = results[idx]["mse_mean"]
        m_std  = results[idx]["mse_std"]
        plt.errorbar(eps, m_mean, yerr=m_std, fmt='o-', capsize=3, label=f"i={idx}")

    plt.xlabel(r"$\varepsilon$")
    plt.ylabel(ylabel)
    if xlogy:
        plt.xscale("log")
    if ylogy:
        plt.yscale("log")

    if task == "classification":
        plt.ylim(0.0, 1.0)

    plt.tight_layout()
    plt.legend(title="Removed point", loc=loc, frameon=True)
    plt.show()

    # ---------- PLOT: sigma2 vs epsilon (log-y option) ----------
    plt.figure(figsize=figsize)
    for idx in indices:
        eps = results[idx]["eps_list"]
        s_mean = results[idx]["sigma2_mean"]
        s_std  = results[idx]["sigma2_std"]

        # avoid log(0) issues visually (shouldn't happen, but safe)
        s_mean_safe = np.maximum(s_mean, 1e-300)

        plt.errorbar(eps, s_mean_safe, yerr=s_std, fmt='o-', capsize=3, label=f"i={idx}")

    #plt.title(r"$\sigma_\mathrm{unlearn}$ vs $\epsilon$ (per removed index)")
    plt.xlabel(r"$\varepsilon$")
    plt.ylabel(r"$\sigma_\mathrm{unlearn}$")
    if xlogy:
        plt.xscale("log")
    if ylogy:
        plt.yscale("log")
    plt.tight_layout()
    plt.legend()
    plt.show()

    # ---------- OPTIONAL: normalized sigma curves by sigma(eps_max) ----------
    if sigma_norm_by_epsmax:
        epsmax = eps_list[-1] if epsmax_is_last else max(eps_list)

        plt.figure(figsize=figsize)
        for idx in indices:
            eps = results[idx]["eps_list"]
            s_mean = results[idx]["sigma2_mean"]
            # pick sigma at epsmax (using exact match in eps_list)
            jmax = int(np.where(np.isclose(eps, epsmax))[0][0])
            denom = max(s_mean[jmax], 1e-300)
            s_norm = np.maximum(s_mean / denom, 1e-300)
            plt.plot(eps, s_norm, marker="o", linewidth=2, label=f"i={idx}")

        #plt.title(r"Normalized $\sigma_\mathrm{unlearn}(\epsilon)/\sigma_\mathrm{unlearn}(\epsilon_{\max})$")
        plt.xlabel(r"$\epsilon$")
        plt.ylabel(r"ratio")
        plt.yscale("log")   # log here is very informative too
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.legend()
        plt.show()

    # ---------- OPTIONAL: ratios to a reference index ----------
    if sigma_ratio_ref_idx is not None:
        ref = int(sigma_ratio_ref_idx)
        if ref not in [int(ii) for ii in indices]:
            raise ValueError("sigma_ratio_ref_idx must be one of `indices` to plot ratios.")

        eps = results[ref]["eps_list"]
        s_ref = np.maximum(results[ref]["sigma2_mean"], 1e-300)

        plt.figure(figsize=figsize)
        for idx in indices:
            #idx = int(idx)
            s_i = np.maximum(results[idx]["sigma2_mean"], 1e-300)
            ratio = s_i / s_ref
            plt.plot(eps, ratio, marker="o", linewidth=2, label=f"i={idx} / ref={ref}")

        #plt.title(r"Ratios $\sigma_i(\epsilon)/\sigma_{\mathrm{ref}}(\epsilon)$ (multiples test)")
        plt.xlabel(r"$\epsilon$")
        plt.ylabel("ratio")
        plt.yscale("log")  # if ratios constant, you’ll see flat lines; log helps wide ranges
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.legend()
        plt.show()

    return results


def plot_metric_vs_epsilon_clip_uniform_vs_langevin_accounting(
    Xtr_t, Ytr_t, Xva_t, yva_t,
    indices,
    eps_list,
    DEVICE, p, d,
    lam, eta, m,
    T_opt=300, K_opt=30,
    sigma_1=0.01,
    sigma2_per_instance=None,
    sigma2_uniform=None,
    sigma2_langevin=None,
    G_clip=0.5,
    n_trials=10,
    show_progress=True,
    figsize=(10, 6),
    title=None,
    seed=None,
    task="regression",
    plot_sigma=False,
    xlogy=True,
    ylogy=False,
    sigma_logy=True,
    alpha_grid=None,
    S_langevin=1,
):
    """
    Compare three unlearning certificates on the same plot:
      1) per-instance: epsilon_expression_new with the computed s_ik bounds
      2) clipped uniform: epsilon_expression_new with s_ik = eta * G_clip
      3) clipped Langevin: Algorithm 5 accounting with C_LSI = 2 sigma^2 / m

    Returns: (results_per_instance, results_uniform, results_langevin)
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    if task == "classification":
        metric = _acc_on_D
        ylabel = "Final test accuracy"
        loc_point = "lower right"
        loc_method = "lower left"
        default_title = f"Clipped Langevin accounting comparison, C={G_clip}"
    else:
        metric = _rmse_on_D
        ylabel = "Final test RMSE"
        loc_point = "upper right"
        loc_method = "upper left"
        default_title = f"Clipped Langevin accounting comparison, C={G_clip}"
    title = title or default_title

    n = Xtr_t.shape[0]
    delta_total = 1.0 / n
    eps_list = [float(e) for e in eps_list]
    weights_init = torch.ones(n, device=DEVICE)
    W0_base = torch.zeros(p, device=DEVICE) if d == 1 else torch.zeros(p, d, device=DEVICE)
    Xtr_fast = torch.as_tensor(Xtr_t, device=DEVICE, dtype=torch.float32)
    Ytr_fast = torch.as_tensor(Ytr_t, device=DEVICE, dtype=torch.float32)
    if Ytr_fast.dim() == 1:
        Ytr_fast = Ytr_fast.unsqueeze(1)

    uniform_sens = np.zeros(int(T_opt) + int(K_opt), dtype=np.float64)
    uniform_sens[:int(T_opt)] = float(eta) * float(G_clip)
    uniform_cs_c = 1.0 - float(eta) * float(m)
    uniform_cs_feasibility = check_cs_feasibility(
        uniform_sens[:int(T_opt)],
        int(T_opt),
        int(K_opt),
        uniform_cs_c,
    )
    plot_metric_vs_epsilon_clip_uniform_vs_langevin_accounting.last_uniform_cs_feasibility = uniform_cs_feasibility
    if not uniform_cs_feasibility[0]:
        _plot_cs_feasibility_failure(
            uniform_cs_feasibility,
            uniform_sens[:int(T_opt)],
            int(T_opt),
            int(K_opt),
            uniform_cs_c,
            title_prefix="CS feasibility uniform clip",
        )

    sigma_uniform_by_eps = {}
    sigma_langevin_by_eps = {}
    for eps in eps_list:
        sigma_uniform_by_eps[eps] = _choose_sigma2(
            int(T_opt),
            int(K_opt),
            float(sigma_1),
            uniform_sens,
            eps,
            float(eta),
            float(m),
            float(delta_total),
            sigma2_uniform,
        )
        if sigma2_langevin is None:
            sigma_langevin_by_eps[eps] = _search_sigma_langevin_unlearning_accounting(
                epsilon_max=eps,
                T=int(T_opt),
                K=int(K_opt),
                delta=float(delta_total),
                eta=float(eta),
                m=float(m),
                M_lip=float(G_clip),
                S=S_langevin,
                sigma_start=1e-6,
                alpha_grid=alpha_grid,
            )
        else:
            sigma_langevin_by_eps[eps] = float(sigma2_langevin)

    results_per_instance = {}
    metric_uniform_all = {eps: [] for eps in eps_list}
    metric_langevin_all = {eps: [] for eps in eps_list}
    sigma_uniform_all = {eps: [] for eps in eps_list}
    sigma_langevin_all = {eps: [] for eps in eps_list}
    idx_iter = indices if not show_progress else tqdm(indices, desc="Indices", position=0, leave=True)

    def _agg(dct):
        mean = np.array([np.mean(dct[eps]) for eps in eps_list], dtype=float)
        std = np.array([
            np.std(dct[eps], ddof=1) if n_trials > 1 else 0.0
            for eps in eps_list
        ], dtype=float)
        return mean, std

    for idx in idx_iter:
        idx = int(idx)
        metric_per_instance = {eps: [] for eps in eps_list}
        sigma_per_instance = {eps: [] for eps in eps_list}

        W0 = W0_base.clone()
        sens_bounds, delta_account = fullbatch_point_sens_bounds(
            Xtr_fast, Ytr_fast, weights_init, idx,
            lam, sigma_1, T_opt, K_opt,
            W0, eta, m,
            delta_total,
            task=task,
            check_cs=True,
            title_prefix=f"CS feasibility, i={idx}",
        )
        sigma_per_instance_by_eps = {
            eps: _choose_sigma2(
                T_opt, K_opt, sigma_1, sens_bounds, eps,
                eta, m, delta_account, sigma2_per_instance,
            )
            for eps in eps_list
        }

        mask = torch.arange(n, device=DEVICE) != idx
        X_prime = Xtr_fast[mask]
        y_prime = Ytr_fast[mask]
        weights_prime = weights_init[mask]

        for _trial in range(n_trials):
            w_pilu_learned = fullbatch_langevin_learn_state(
                Xtr_fast, Ytr_fast, weights_init,
                lam, sigma_1, T_opt,
                W0_base.clone(), eta,
                task,
            )
            w_uniform_learned = clip_langevin_learn_state(
                Xtr_fast, Ytr_fast, weights_init,
                lam, sigma_1, T_opt,
                W0_base.clone(), eta, G_clip,
                task,
            )

            for eps in eps_list:
                sig_per_instance = float(sigma_per_instance_by_eps[eps])
                w_per_instance = fullbatch_langevin_unlearn_from_state(
                    w_pilu_learned,
                    X_prime, y_prime, weights_prime,
                    lam, sig_per_instance, K_opt, eta,
                    task,
                )
                metric_per_instance[eps].append(float(metric(w_per_instance, Xva_t, yva_t)))
                sigma_per_instance[eps].append(float(sig_per_instance))

                sig_uniform = float(sigma_uniform_by_eps[eps])
                w_uniform = clip_langevin_unlearn_from_state(
                    w_uniform_learned,
                    X_prime, y_prime, weights_prime,
                    lam, sig_uniform, K_opt, eta, G_clip,
                    task,
                )
                metric_uniform_all[eps].append(float(metric(w_uniform, Xva_t, yva_t)))
                sigma_uniform_all[eps].append(float(sig_uniform))

                sig_langevin = float(sigma_langevin_by_eps[eps])
                w_langevin_learned = clip_langevin_learn_state(
                    Xtr_fast, Ytr_fast, weights_init,
                    lam, sig_langevin, T_opt,
                    W0_base.clone(), eta, G_clip,
                    task,
                )
                w_langevin = clip_langevin_unlearn_from_state(
                    w_langevin_learned,
                    X_prime, y_prime, weights_prime,
                    lam, sig_langevin, K_opt, eta, G_clip,
                    task,
                )
                metric_langevin_all[eps].append(float(metric(w_langevin, Xva_t, yva_t)))
                sigma_langevin_all[eps].append(float(sig_langevin))

        per_instance_mean, per_instance_std = _agg(metric_per_instance)
        per_instance_smean, per_instance_sstd = _agg(sigma_per_instance)

        results_per_instance[idx] = {
            "eps_list": np.array(eps_list, dtype=float),
            "metric_mean": per_instance_mean, "metric_std": per_instance_std,
            "sigma2_mean": per_instance_smean, "sigma2_std": per_instance_sstd,
        }

    uniform_mean, uniform_std = _agg(metric_uniform_all)
    langevin_mean, langevin_std = _agg(metric_langevin_all)
    uniform_smean, uniform_sstd = _agg(sigma_uniform_all)
    langevin_smean, langevin_sstd = _agg(sigma_langevin_all)

    results_uniform = {
        "eps_list": np.array(eps_list, dtype=float),
        "metric_mean": uniform_mean, "metric_std": uniform_std,
        "sigma2_mean": uniform_smean, "sigma2_std": uniform_sstd,
    }
    results_langevin = {
        "eps_list": np.array(eps_list, dtype=float),
        "metric_mean": langevin_mean, "metric_std": langevin_std,
        "sigma2_mean": langevin_smean, "sigma2_std": langevin_sstd,
    }

    fig, ax = plt.subplots(figsize=figsize)
    for idx in indices:
        idx = int(idx)
        eps = results_per_instance[idx]["eps_list"]
        eb = ax.errorbar(
            eps, results_per_instance[idx]["metric_mean"],
            yerr=results_per_instance[idx]["metric_std"],
            fmt="o-", capsize=3, label=f"i={idx}",
        )

    eps = results_uniform["eps_list"]
    ax.errorbar(
        eps, results_uniform["metric_mean"],
        yerr=results_uniform["metric_std"],
        fmt="s--", color="black", capsize=3, label=None,
    )
    ax.errorbar(
        eps, results_langevin["metric_mean"],
        yerr=results_langevin["metric_std"],
        fmt="^:", color="black", capsize=3, label=None,
    )

    #ax.set_title(title)
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel(ylabel)
    if xlogy:
        ax.set_xscale("log")
    if ylogy:
        ax.set_yscale("log")
    if task == "classification":
        ax.set_ylim(0.0, 1.0)

    leg1 = ax.legend(title="Removed point", loc=loc_point, frameon=True)
    style_handles = [
        Line2D([0], [0], color="black", linestyle="-", marker="o", label=r"PILU"),
        Line2D([0], [0], color="black", linestyle="--", marker="o", label="Clip + our accounting"),
        Line2D([0], [0], color="black", linestyle=":", marker="o", label="Clip + Langevin accounting"),
    ]
    leg2 = ax.legend(handles=style_handles, loc=loc_method, frameon=True)
    ax.add_artist(leg1)
    fig.tight_layout()
    plt.show()

    if plot_sigma:
        fig, ax = plt.subplots(figsize=figsize)
        for idx in indices:
            idx = int(idx)
            eps = results_per_instance[idx]["eps_list"]
            eb = ax.errorbar(
                eps, np.maximum(results_per_instance[idx]["sigma2_mean"], 1e-300),
                yerr=results_per_instance[idx]["sigma2_std"],
                fmt="o-", capsize=3, label=f"i={idx}",
            )

        eps = results_uniform["eps_list"]
        ax.errorbar(
            eps, np.maximum(results_uniform["sigma2_mean"], 1e-300),
            yerr=results_uniform["sigma2_std"],
            fmt="s--", color="black", capsize=3, label=None,
        )
        ax.errorbar(
            eps, np.maximum(results_langevin["sigma2_mean"], 1e-300),
            yerr=results_langevin["sigma2_std"],
            fmt="^:", color="black", capsize=3, label=None,
        )

        ax.set_xlabel(r"$\varepsilon$")
        ax.set_ylabel(r"$\sigma_\mathrm{unlearn}$")
        if xlogy:
            ax.set_xscale("log")
        if sigma_logy:
            ax.set_yscale("log")
        leg1 = ax.legend(title="Removed point", loc="best", frameon=True)
        leg2 = ax.legend(handles=style_handles, loc="upper right", frameon=True)
        ax.add_artist(leg1)
        fig.tight_layout()
        plt.show()

    return results_per_instance, results_uniform, results_langevin


def plot_metric_vs_epsilon_pilu_dpgd_comparison(
    Xtr_t, Ytr_t, Xva_t, yva_t,
    indices,
    eps_list,
    DEVICE, p, d,
    lam, eta, m,
    T_opt=800, K_opt=80,
    sigma_1=0.01,
    sigma2_pilu=None,
    G_clip=24,
    b=None,
    n_trials=10,
    show_progress=True,
    figsize=(10, 6),
    title=None,
    seed=None,
    task="regression",
    xlogy=True,
    ylogy=False,
):
    """
    Single-figure comparison:
      - PILU: one curve per requested removed point.
      - DP-GD last iterate: T clipped noisy-GD updates, GDP accounting.
      - DP-GD composition: T clipped DP-GD updates, GDP composition accounting.

    Returns:
      (results_pilu, results_dpgd_last_iterate, results_dpgd_composition)
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    if task == "classification":
        metric = _acc_on_D
        ylabel = "Final test accuracy"
        loc_point = "lower right"
        loc_method = "lower left"
        default_title = f"PILU vs DP-GD baselines, C={G_clip}"
    else:
        metric = _rmse_on_D
        ylabel = "Final test RMSE"
        loc_point = "upper right"
        loc_method = "upper left"
        default_title = f"PILU vs DP-GD baselines, C={G_clip}"
    title = title or default_title

    n = Xtr_t.shape[0]
    b = n if b is None else int(b)
    delta_total = 1.0 / n
    eps_list = [float(e) for e in eps_list]
    indices = [int(idx) for idx in indices]
    weights_init = torch.ones(n, device=DEVICE)
    W0_base = torch.zeros(p, device=DEVICE) if d == 1 else torch.zeros(p, d, device=DEVICE)
    Xtr_fast = torch.as_tensor(Xtr_t, device=DEVICE, dtype=torch.float32)
    Ytr_fast = torch.as_tensor(Ytr_t, device=DEVICE, dtype=torch.float32)
    if Ytr_fast.dim() == 1:
        Ytr_fast = Ytr_fast.unsqueeze(1)
    nu_last_by_eps = {}
    nu_comp_by_eps = {}
    for eps in eps_list:
        nu_last_by_eps[eps] = _search_nu_dpgd_last_iterate_gdp(
            epsilon_max=eps,
            T=T_opt,
            K=K_opt,
            delta=delta_total,
            eta=eta,
            m=m,
            G_clip=G_clip,
        )
        nu_comp_by_eps[eps] = _calibrate_nu_gdp_steps(
            epsilon_max=eps,
            delta=delta_total,
            steps=int(T_opt),
        )

    def _fresh_weights():
        return weights_init

    def _fresh_w0():
        return W0_base.clone()

    def _agg(dct):
        mean = np.array([np.mean(dct[eps]) for eps in eps_list], dtype=float)
        std = np.array([
            np.std(dct[eps], ddof=1) if len(dct[eps]) > 1 else 0.0
            for eps in eps_list
        ], dtype=float)
        return mean, std

    results_pilu = {}

    idx_iter = indices if not show_progress else tqdm(indices, desc="PILU points", position=0, leave=True)
    for idx in idx_iter:
        metric_pilu = {eps: [] for eps in eps_list}
        sigma_pilu = {eps: [] for eps in eps_list}

        sens_bounds, delta_account = fullbatch_point_sens_bounds(
            Xtr_fast, Ytr_fast, _fresh_weights(), idx,
            lam, sigma_1, T_opt, K_opt,
            _fresh_w0(), eta, m,
            delta_total,
            task=task,
            check_cs=True,
            title_prefix=f"CS feasibility, i={idx}",
        )
        sigma_pilu_by_eps = {
            eps: _choose_sigma2(
                T_opt, K_opt, sigma_1, sens_bounds, eps,
                eta, m, delta_account, sigma2_pilu,
            )
            for eps in eps_list
        }

        mask = torch.arange(n, device=DEVICE) != idx
        X_prime = Xtr_fast[mask]
        y_prime = Ytr_fast[mask]
        weights_prime = _fresh_weights()[mask]

        for _trial in range(n_trials):
            w_pilu_learned = fullbatch_langevin_learn_state(
                Xtr_fast, Ytr_fast, _fresh_weights(),
                lam, sigma_1, T_opt,
                _fresh_w0(), eta,
                task,
            )
            for eps in eps_list:
                sig_pilu = float(sigma_pilu_by_eps[eps])
                w_pilu = fullbatch_langevin_unlearn_from_state(
                    w_pilu_learned,
                    X_prime, y_prime, weights_prime,
                    lam, sig_pilu, K_opt, eta,
                    task,
                )
                metric_pilu[eps].append(float(metric(w_pilu, Xva_t, yva_t)))
                sigma_pilu[eps].append(float(sig_pilu))

        pilu_mean, pilu_std = _agg(metric_pilu)
        pilu_smean, pilu_sstd = _agg(sigma_pilu)

        results_pilu[idx] = {
            "eps_list": np.array(eps_list, dtype=float),
            "metric_mean": pilu_mean, "metric_std": pilu_std,
            "sigma2_mean": pilu_smean, "sigma2_std": pilu_sstd,
        }

    metric_dpgd_last_all = {eps: [] for eps in eps_list}
    nu_dpgd_last_all = {eps: [] for eps in eps_list}
    metric_dpgd_composition_all = {eps: [] for eps in eps_list}

    eps_iter = eps_list if not show_progress else tqdm(eps_list, desc="DP-GD baselines", position=0, leave=True)
    for eps in eps_iter:
        nu_last_for_eps = nu_last_by_eps[eps]
        nu_comp_for_eps = nu_comp_by_eps[eps]
        for _ in range(n_trials):
            w_last, nu_last = train_dpgd_last_iterate_shifted(
                Xtr_t, Ytr_t, _fresh_weights(),
                lam, T_opt, eps, _fresh_w0(), eta, m,
                delta_total,
                G_clip=G_clip,
                K=K_opt,
                nu=nu_last_for_eps,
                task=task,
            )
            metric_dpgd_last_all[eps].append(float(metric(w_last, Xva_t, yva_t)))
            nu_dpgd_last_all[eps].append(float(nu_last))

            w_comp = train_langevin_minimal_DP_GD(
                Xtr_t, Ytr_t, _fresh_weights(),
                lam, T_opt, K_opt, eps, _fresh_w0(), eta,
                delta_total,
                G_clip=G_clip,
                b=b,
                nu=nu_comp_for_eps,
                display=False,
                task=task,
            )
            metric_dpgd_composition_all[eps].append(float(metric(w_comp, Xva_t, yva_t)))

    dpgd_last_mean, dpgd_last_std = _agg(metric_dpgd_last_all)
    dpgd_last_nu_mean, dpgd_last_nu_std = _agg(nu_dpgd_last_all)
    dpgd_composition_mean, dpgd_composition_std = _agg(metric_dpgd_composition_all)

    results_dpgd_last_iterate = {
        "eps_list": np.array(eps_list, dtype=float),
        "metric_mean": dpgd_last_mean, "metric_std": dpgd_last_std,
        "nu_mean": dpgd_last_nu_mean, "nu_std": dpgd_last_nu_std,
    }
    results_dpgd_composition = {
        "eps_list": np.array(eps_list, dtype=float),
        "metric_mean": dpgd_composition_mean, "metric_std": dpgd_composition_std,
    }

    fig, ax = plt.subplots(figsize=figsize)

    for idx in indices:
        eps = results_pilu[idx]["eps_list"]
        ax.errorbar(
            eps, results_pilu[idx]["metric_mean"],
            yerr=results_pilu[idx]["metric_std"],
            fmt="o-", capsize=3, label=f"i={idx}",
        )

    eps = results_dpgd_last_iterate["eps_list"]
    ax.errorbar(
        eps, results_dpgd_last_iterate["metric_mean"],
        yerr=results_dpgd_last_iterate["metric_std"],
        fmt="s--", color="black", capsize=3, label=None,
    )
    ax.errorbar(
        eps, results_dpgd_composition["metric_mean"],
        yerr=results_dpgd_composition["metric_std"],
        fmt="D-.", color="black", capsize=3, label=None,
    )

    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel(ylabel)
    #if title is not None:
        #ax.set_title(title)
    if xlogy:
        ax.set_xscale("log")
    if ylogy:
        ax.set_yscale("log")
    if task == "classification":
        ax.set_ylim(0.0, 1.0)

    leg1 = ax.legend(title="PILU point", loc=loc_point, frameon=True)
    style_handles = [
        Line2D([0], [0], color="black", linestyle="-", marker="o", label="PILU"),
        Line2D([0], [0], color="black", linestyle="--", marker="s", label="DP-GD last iterate"),
        Line2D([0], [0], color="black", linestyle="-.", marker="D", label="DP-GD composition"),
    ]
    leg2 = ax.legend(handles=style_handles, loc=loc_method, frameon=True)
    ax.add_artist(leg1)
    fig.tight_layout()
    plt.show()

    return results_pilu, results_dpgd_last_iterate, results_dpgd_composition


def plot_metric_vs_epsilon_pd_vs_DP_GD(
    Xtr_t, Ytr_t, Xva_t, yva_t,
    indices,
    eps_list,
    DEVICE, p, d,
    lam, eta, m,
    T_opt=300, K_opt=30,
    sigma_1=0.01,
    sigma2_pd=None,
    G_clip=0.5,
    b=200,
    n_trials_pd=20,
    n_trials_uniform=10,
    show_progress=True,
    figsize=(10, 6),
    title=None,
    seed=None,
    task="classification",
    xlogy: bool = True,              # <-- NEW: log-scale for sigma plot
    ylogy: bool = False,
):
    """
    Same plot, same color per i:
      - PD (train_langevin_minimal_unlearn): solid line
      - Uniform/clipping (train_langevin_minimal_DP_GD): dashed line

    Legend:
      - One label per i (on PD only)
      - Separate style legend indicates PD vs Uniform
    Returns: (results_pd, results_uniform)
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    # metric
    if task == "classification":
        metric = _acc_on_D
        ylabel = "Final test accuracy"
        loc_point = "lower right"
        loc_method = "lower left"
        default_title = f"Per-instance vs DP-GD unlearning with C={G_clip}"
    else:
        metric = _rmse_on_D
        ylabel = "Final test RMSE"
        loc_point = "upper right"
        loc_method = "upper left"
        default_title = f"Per-instance vs DP-GD unlearning with C={G_clip}"
    title = title or default_title

    n = Xtr_t.shape[0]
    eps_list = [float(e) for e in eps_list]

    delta_total = 1.0 / n

    results_pd, results_uni = {}, {}

    idx_iter = indices if not show_progress else tqdm(indices, desc="Indices", position=0, leave=True)

    uni_by_eps = {eps: [] for eps in eps_list}

    for idx in idx_iter:
        idx = int(idx)

        pd_by_eps  = {eps: [] for eps in eps_list}
        pd_sig_by_eps  = {eps: [] for eps in eps_list}

        # ---- PD runs ----
        for eps in eps_list:
            for _ in range(n_trials_pd):
                weights_init = torch.ones(n, device=DEVICE)
                W0 = torch.zeros(p, d, device=DEVICE)

                if b==n:

                    w_learned, w_pd, sigma2_out_pd = train_langevin_minimal_unlearn(
                        Xtr_t, Ytr_t, weights_init, idx,
                        lam, sigma_1, T_opt, K_opt, float(eps), W0, eta, m,
                        delta_total,
                        sigma2=sigma2_pd,
                        task=task,
                        )

                else :

                    w_pd, sigma2_out_pd = train_langevin_minimal_minibatch(
                        Xtr_t, Ytr_t, weights_init, int(idx), b,
                        T_opt, K_opt, lam, sigma_1, float(eps), delta_total,
                        theta0=W0,
                        sigma2=sigma2_pd,
                        eta=eta,
                        task=task,
                    )

                pd_by_eps[eps].append(float(metric(w_pd, Xva_t, yva_t)))
                pd_sig_by_eps[eps].append(float(sigma2_out_pd))

        def _agg(dct, trials):
            mean = np.array([np.mean(dct[eps]) for eps in eps_list], dtype=float)
            std  = np.array([(np.std(dct[eps], ddof=1) if trials > 1 else 0.0) for eps in eps_list], dtype=float)
            return mean, std

        pd_mean, pd_std = _agg(pd_by_eps, n_trials_pd)
        pd_smean, pd_sstd = _agg(pd_sig_by_eps, n_trials_pd)

        results_pd[idx] = {
            "eps_list": np.array(eps_list, dtype=float),
            "metric_mean": pd_mean, "metric_std": pd_std,
            "sigma2_mean": pd_smean, "sigma2_std": pd_sstd,
        }

    # ---- Uniform runs ----
    for eps in tqdm(eps_list, desc="Epsilon"):
        for _ in range(n_trials_uniform):
            weights_init = torch.ones(n, device=DEVICE)
            W0 = torch.zeros(p, device=DEVICE) if d == 1 else torch.zeros(p, d, device=DEVICE)

            w_uni = train_langevin_minimal_DP_GD(
                Xtr_t, Ytr_t, weights_init,
                lam, T_opt, K_opt, float(eps), W0, eta,
                delta_total, G_clip=G_clip, b=b, display=False, task=task
            )
            uni_by_eps[eps].append(float(metric(w_uni, Xva_t, yva_t)))

    uni_mean, uni_std = _agg(uni_by_eps, n_trials_uniform)

    results_uni = {
        "eps_list": np.array(eps_list, dtype=float),
        "metric_mean": uni_mean, "metric_std": uni_std,
    }

    # =========================
    # PLOT: metric vs epsilon
    # =========================
    fig, ax = plt.subplots(figsize=figsize)

    for idx in indices:
        idx = int(idx)
        eps = results_pd[idx]["eps_list"]

        # PD (solid) with label
        eb_pd = ax.errorbar(
            eps,
            results_pd[idx]["metric_mean"],
            yerr=results_pd[idx]["metric_std"],
            fmt="o-",
            capsize=3,
            label=f"i={idx}",
        )
        color = eb_pd.lines[0].get_color()

    # Uniform (dashed) same color, no label
    ax.errorbar(
        eps,
        results_uni["metric_mean"],
        yerr=results_uni["metric_std"],
        fmt="o--",
        color="black",
        capsize=3,
        label=None,
    )

    #ax.set_title(title)
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel(ylabel)
    #ax.set_xscale("linear")
    if xlogy:
        plt.xscale("log")
    if ylogy:
        plt.yscale("log")

    if task == "classification":
        ax.set_ylim(0.0, 1.0)

    # Legend 1: indices (one entry per i)
    leg1 = ax.legend(title="Removed point", loc=loc_point, frameon=True)

    # Legend 2: line styles (PD vs Uniform)
    style_handles = [
        Line2D([0], [0], color="black", linestyle="-", marker="o", label="PILU"),
        Line2D([0], [0], color="black", linestyle="--", marker="o", label="DP-GD"),
    ]
    leg2 = ax.legend(handles=style_handles, loc=loc_method, frameon=True)
    ax.add_artist(leg1)

    fig.tight_layout()
    plt.show()

    return results_pd, results_uni

def graph_metric_vs_epsilon_pd_vsDPGD(results_pd,
        results_uni, indices, figsize=(10, 6), task="classification",):

    if task == "classification":
        metric = _acc_on_D
        ylabel = "Final test accuracy"
    else:
        metric = _rmse_on_D
        ylabel = "Final test RMSE"
    # =========================
    # PLOT: metric vs epsilon
    # =========================
    fig, ax = plt.subplots(figsize=figsize)

    for idx in indices:
        idx = int(idx)
        eps = results_pd[idx]["eps_list"]

        # PD (solid) with label
        eb_pd = ax.errorbar(
            eps,
            results_pd[idx]["metric_mean"],
            yerr=results_pd[idx]["metric_std"],
            fmt="o-",
            capsize=3,
            label=f"i={idx}",
        )
        color = eb_pd.lines[0].get_color()

    # Uniform (dashed) same color, no label
    ax.errorbar(
        eps,
        results_uni["metric_mean"],
        yerr=results_uni["metric_std"],
        fmt="o--",
        color="black",
        capsize=3,
        label=None,
    )

    #ax.set_title(title)
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel(ylabel)
    ax.set_xscale("linear")

    if task == "classification":
        ax.set_ylim(0.0, 1.0)

    # Legend 1: indices (one entry per i)
    leg1 = ax.legend(title="Removed point", loc="lower right", frameon=True)

    # Legend 2: line styles (PD vs Uniform)
    style_handles = [
        Line2D([0], [0], color="black", linestyle="-", marker="o", label="PILU"),
        Line2D([0], [0], color="black", linestyle="--", marker="o", label="DP-GD"),
    ]
    leg2 = ax.legend(handles=style_handles, loc="lower left", frameon=True)
    ax.add_artist(leg1)

    fig.tight_layout()
    plt.savefig("MNIST_tradeoff_ours_vs_DPGD.pdf", bbox_inches="tight")

    plt.show()

def plot_ablation_K_fixeps_point_dependent(
    Xtr_t, Ytr_t, Xva_t, yva_t,
    indices,
    K_list,
    eps_fixed,
    DEVICE, p, d,
    lam, eta, m,
    T_opt=300,
    sigma_1=0.01,
    sigma2_pd=None,
    n_trials_pd=20,
    show_progress=True,
    figsize=(10, 6),
    title=None,
    seed=None,
    task="classification",
    save_dir="plots",
    filename="ablation_K_fixeps_PD_metric.png",
    xlogy: bool = False,              # <-- NEW: log-scale for sigma plot
    ylogy: bool = False,
):
    """
    Point-dependent ablation on K at fixed epsilon.
    Produces a single plot: final metric vs K.
    """

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    # metric
    if task == "classification":
        metric = _acc_on_D
        ylabel = "Final test accuracy"
        loc="lower right"
        default_title = rf"Ablation on $K$ at fixed $\epsilon={eps_fixed}$ (point-dependent)"
    else:
        metric = _rmse_on_D
        ylabel = "Final test RMSE"
        loc="upper right"
        default_title = rf"Ablation on $K$ at fixed $\epsilon={eps_fixed}$ (point-dependent)"
    title = title or default_title

    n = Xtr_t.shape[0]
    K_list = [int(K) for K in K_list]
    indices = [int(idx) for idx in indices]
    eps_fixed = float(eps_fixed)

    delta_total = 1.0 / n
    weights_init = torch.ones(n, device=DEVICE)
    W0_base = torch.zeros(p, d, device=DEVICE)
    Xtr_fast = torch.as_tensor(Xtr_t, device=DEVICE, dtype=torch.float32)
    Ytr_fast = torch.as_tensor(Ytr_t, device=DEVICE, dtype=torch.float32)
    if Ytr_fast.dim() == 1:
        Ytr_fast = Ytr_fast.unsqueeze(1)

    def _fresh_w0():
        return W0_base.clone()

    results_pd = {}

    idx_iter = indices if not show_progress else tqdm(indices, desc="Indices")

    for idx in idx_iter:
        idx = int(idx)
        metric_by_K = {K: [] for K in K_list}

        max_K = max(K_list)
        sens_bounds, delta_account = fullbatch_point_sens_bounds(
            Xtr_fast, Ytr_fast, weights_init, idx,
            lam, sigma_1, T_opt, max_K,
            _fresh_w0(), eta, m,
            delta_total,
            task=task,
            check_cs=False,
        )
        sigma2_by_K = {}
        for K_opt in K_list:
            cs_c = 1.0 - float(eta) * float(m)
            cs_feasibility = check_cs_feasibility(
                sens_bounds[:T_opt],
                T_opt,
                K_opt,
                cs_c,
            )
            plot_ablation_K_fixeps_point_dependent.last_cs_feasibility = cs_feasibility
            if not cs_feasibility[0]:
                _plot_cs_feasibility_failure(
                    cs_feasibility,
                    sens_bounds[:T_opt],
                    T_opt,
                    K_opt,
                    cs_c,
                    title_prefix=f"CS feasibility, i={idx}, K={K_opt}",
                )
            sigma2_by_K[K_opt] = _choose_sigma2(
                T_opt, K_opt, sigma_1, sens_bounds,
                eps_fixed, eta, m, delta_account, sigma2_pd,
            )

        mask = torch.arange(n, device=DEVICE) != idx
        X_prime = Xtr_fast[mask]
        y_prime = Ytr_fast[mask]
        weights_prime = weights_init[mask]

        for _trial in range(n_trials_pd):
            w_learned = fullbatch_langevin_learn_state(
                Xtr_fast, Ytr_fast, weights_init,
                lam, sigma_1, T_opt,
                _fresh_w0(), eta,
                task,
            )
            for K_opt in K_list:
                w_pd = fullbatch_langevin_unlearn_from_state(
                    w_learned,
                    X_prime, y_prime, weights_prime,
                    lam, float(sigma2_by_K[K_opt]), K_opt, eta,
                    task,
                )

                metric_by_K[K_opt].append(float(metric(w_pd, Xva_t, yva_t)))

        mean = np.array([np.mean(metric_by_K[K]) for K in K_list])
        std  = np.array([
            np.std(metric_by_K[K], ddof=1) if n_trials_pd > 1 else 0.0
            for K in K_list
        ])

        results_pd[idx] = {
            "K_list": np.array(K_list),
            "metric_mean": mean,
            "metric_std": std,
        }

    # =========================
    # Plot: metric vs K
    # =========================
    fig, ax = plt.subplots(figsize=figsize)

    for idx in indices:
        idx = int(idx)
        ax.errorbar(
            results_pd[idx]["K_list"],
            results_pd[idx]["metric_mean"],
            yerr=results_pd[idx]["metric_std"],
            fmt="o-",
            capsize=3,
            label=f"i={idx}",
        )

    #ax.set_title(title)
    ax.set_xlabel(r"Unlearning steps $K$")
    ax.set_ylabel(ylabel)
    #if task == "classification":
        #ax.set_ylim(0.0, 1.0)

    if xlogy:
        plt.xscale("log")
    if ylogy:
        plt.yscale("log")

    ax.legend(title="Removed point", loc=loc, frameon=True)
    fig.tight_layout()

    if save_dir is not None:          # save_dir=None: the caller saves the figure itself
        path = os.path.join(save_dir, filename)
        fig.savefig(path, dpi=200)
    plt.show()

    if save_dir is not None:
        print(f"[saved] {path}")
    return results_pd

def plot_ablation_T_fixeps_point_dependent(
    Xtr_t, Ytr_t, Xva_t, yva_t,
    indices,
    T_list,
    K_fixed,
    eps_fixed,
    DEVICE, p, d,
    lam, eta, m,
    sigma_1=0.01,
    sigma2_pd=None,
    n_trials_pd=20,
    show_progress=True,
    figsize=(10, 6),
    title=None,
    seed=None,
    task="classification",
    save_dir="plots",
    filename="ablation_T_fixeps_PD_metric.png",
    xlogy: bool = False,              # <-- NEW: log-scale for sigma plot
    ylogy: bool = False,
):
    """
    Point-dependent ablation on T at fixed K and fixed epsilon.
    Produces a single plot: final metric vs T.
    Also adds the metric of the learned model at end of training.
    """

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    if task == "classification":
        metric = _acc_on_D
        ylabel = "Final test accuracy"
        loc="lower left"
        default_title = rf"Ablation on $T$ at fixed $K={K_fixed}$ and $\epsilon={eps_fixed}$ (point-dependent)"
    else:
        metric = _rmse_on_D
        ylabel = "Final test RMSE"
        loc="upper right"
        default_title = rf"Ablation on $T$ at fixed $K={K_fixed}$ and $\epsilon={eps_fixed}$ (point-dependent)"
    title = title or default_title

    n = Xtr_t.shape[0]
    T_list = [int(T) for T in T_list]
    indices = [int(idx) for idx in indices]
    K_fixed = int(K_fixed)
    eps_fixed = float(eps_fixed)

    delta_total = 1.0 / n
    weights_init = torch.ones(n, device=DEVICE)
    W0_base = torch.zeros(p, d, device=DEVICE)
    Xtr_fast = torch.as_tensor(Xtr_t, device=DEVICE, dtype=torch.float32)
    Ytr_fast = torch.as_tensor(Ytr_t, device=DEVICE, dtype=torch.float32)
    if Ytr_fast.dim() == 1:
        Ytr_fast = Ytr_fast.unsqueeze(1)

    def _fresh_w0():
        return W0_base.clone()

    results_pd = {}

    # global learned baseline, indexed by T
    learned_metric_by_T = {T: [] for T in T_list}

    idx_iter = indices if not show_progress else tqdm(indices, desc="Indices")

    for idx in idx_iter:
        idx = int(idx)
        metric_by_T = {T: [] for T in T_list}

        sigma2_by_T = {}
        for T_opt in T_list:
            sens_bounds, delta_account = fullbatch_point_sens_bounds(
                Xtr_fast, Ytr_fast, weights_init, idx,
                lam, sigma_1, T_opt, K_fixed,
                _fresh_w0(), eta, m,
                delta_total,
                task=task,
                check_cs=True,
                title_prefix=f"CS feasibility, i={idx}, T={T_opt}",
            )
            sigma2_by_T[T_opt] = _choose_sigma2(
                T_opt, K_fixed, sigma_1, sens_bounds,
                eps_fixed, eta, m, delta_account, sigma2_pd,
            )

        mask = torch.arange(n, device=DEVICE) != idx
        X_prime = Xtr_fast[mask]
        y_prime = Ytr_fast[mask]
        weights_prime = weights_init[mask]

        for _trial in range(n_trials_pd):
            learned_states = fullbatch_langevin_learn_states(
                Xtr_fast, Ytr_fast, weights_init,
                lam, sigma_1, T_list,
                _fresh_w0(), eta,
                task,
            )
            for T_opt in T_list:
                w_learned = learned_states[T_opt]
                w_pd = fullbatch_langevin_unlearn_from_state(
                    w_learned,
                    X_prime, y_prime, weights_prime,
                    lam, float(sigma2_by_T[T_opt]), K_fixed, eta,
                    task,
                )
                w_learned_np = w_learned.detach().cpu().numpy()
                if w_learned_np.ndim == 2 and w_learned_np.shape[1] == 1:
                    w_learned_np = w_learned_np.squeeze(1)

                metric_by_T[T_opt].append(float(metric(w_pd, Xva_t, yva_t)))
                learned_metric_by_T[T_opt].append(float(metric(w_learned_np, Xva_t, yva_t)))

        mean = np.array([np.mean(metric_by_T[T]) for T in T_list])
        std = np.array([
            np.std(metric_by_T[T], ddof=1) if n_trials_pd > 1 else 0.0
            for T in T_list
        ])

        results_pd[idx] = {
            "T_list": np.array(T_list),
            "metric_mean": mean,
            "metric_std": std,
        }

    learned_metric_mean = np.array([
        np.mean(learned_metric_by_T[T]) for T in T_list
    ])
    learned_metric_std = np.array([
        np.std(learned_metric_by_T[T], ddof=1) if len(learned_metric_by_T[T]) > 1 else 0.0
        for T in T_list
    ])

    results_pd["_learned_baseline"] = {
        "T_list": np.array(T_list),
        "metric_mean": learned_metric_mean,
        "metric_std": learned_metric_std,
    }

    fig, ax = plt.subplots(figsize=figsize)

    for idx in indices:
        idx = int(idx)
        ax.errorbar(
            results_pd[idx]["T_list"],
            results_pd[idx]["metric_mean"],
            yerr=results_pd[idx]["metric_std"],
            fmt="o-",
            capsize=3,
            label=f"i={idx}",
        )

    ax.errorbar(
        T_list,
        learned_metric_mean,
        yerr=learned_metric_std,
        fmt="--",
        capsize=3,
        color="black",
        linewidth=2,
        label="Learned model",
    )

    ax.set_xlabel(r"Learning steps $T$")
    ax.set_ylabel(ylabel)
    #if task == "classification":
        #ax.set_ylim(0.0, 1.0)

    if xlogy:
        plt.xscale("log")
    if ylogy:
        plt.yscale("log")

    ax.legend(title=None, frameon=True, loc=loc)
    fig.tight_layout()

    if save_dir is not None:          # save_dir=None: the caller saves the figure itself
        path = os.path.join(save_dir, filename)
        fig.savefig(path, dpi=200)
    plt.show()

    if save_dir is not None:
        print(f"[saved] {path}")
    return results_pd, learned_metric_mean, learned_metric_std

def plot_metric_vs_epsilon_ours_vs_scratchK(
    Xtr_t, Ytr_t, Xva_t, yva_t,
    indices,
    eps_list,
    DEVICE, p, d,
    lam, eta, m,
    T_opt=300, K_opt=30,
    sigma_1=0.01,
    sigma2_pd=None,
    n_trials_pd=20,
    n_trials_baseline=20,
    show_progress=True,
    figsize=(10, 6),
    title=None,
    seed=None,
    task="classification",
):
    """
    Compare:
      - our method: T_opt learning on D + K_opt unlearning on D\\{i}, depending on epsilon
      - fixed baseline: from w_init, train on D\\{i} for K_opt steps only, with noise sigma_1

    The baseline is epsilon-independent, so it is drawn as a horizontal line.
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    if task == "classification":
        metric = _acc_on_D
        ylabel = "Final test accuracy"
        default_title = "Our unlearning vs scratch training on $D\\setminus\\{i\\}$ for $K$ steps"
    else:
        metric = _rmse_on_D
        ylabel = "Final test RMSE"
        default_title = "Our unlearning vs scratch training on $D\\setminus\\{i\\}$ for $K$ steps"

    title = title or default_title

    n = Xtr_t.shape[0]
    eps_list = [float(eps) for eps in eps_list]

    delta_total = 1.0 / n

    results_pd = {}
    baseline_vals = []

    idx_iter = indices if not show_progress else tqdm(indices, desc="Indices", leave=True)

    for idx in idx_iter:
        idx = int(idx)

        pd_by_eps = {eps: [] for eps in eps_list}

        # -----------------------------
        # Our method: depends on epsilon
        # -----------------------------
        for eps in eps_list:
            for _ in range(n_trials_pd):
                weights_init = torch.ones(n, device=DEVICE)
                W0 = torch.zeros(p, device=DEVICE) if d == 1 else torch.zeros(p, d, device=DEVICE)

                w_learned, w_pd, _sigma2_out_pd = train_langevin_minimal_unlearn(
                    Xtr_t, Ytr_t, weights_init, idx,
                    lam, sigma_1, T_opt, K_opt, float(eps), W0,
                    eta, m,
                    delta_total,
                    sigma2=sigma2_pd,
                    task=task,
                )

                pd_by_eps[eps].append(float(metric(w_pd, Xva_t, yva_t)))

        pd_mean = np.array([np.mean(pd_by_eps[eps]) for eps in eps_list], dtype=float)
        pd_std  = np.array([
            np.std(pd_by_eps[eps], ddof=1) if n_trials_pd > 1 else 0.0
            for eps in eps_list
        ], dtype=float)

        results_pd[idx] = {
            "eps_list": np.array(eps_list, dtype=float),
            "metric_mean": pd_mean,
            "metric_std": pd_std,
        }

        # -----------------------------------------
        # Fixed baseline: scratch on D\{i}, K steps,
        # with small noise sigma_1
        # -----------------------------------------
        vals_baseline = []
        for _ in range(n_trials_baseline):
            weights_init = torch.ones(n, device=DEVICE)
            W0 = torch.zeros(p, device=DEVICE) if d == 1 else torch.zeros(p, d, device=DEVICE)

            w_base = _train_from_init_on_removed_dataset(
                Xtr_t, Ytr_t, weights_init, idx,
                lambd=lam,
                n_steps=K_opt,
                w_init=W0,
                eta=eta,
                sigma=sigma_1,
                task=task,
            )
            vals_baseline.append(float(metric(w_base, Xva_t, yva_t)))

        baseline_vals.append(np.mean(vals_baseline))

    baseline = {
        "mean": float(np.mean(baseline_vals)),
        "std": float(np.std(baseline_vals, ddof=1)) if len(baseline_vals) > 1 else 0.0,
        "per_index": np.array(baseline_vals, dtype=float),
    }

    # =========================
    # Plot
    # =========================
    fig, ax = plt.subplots(figsize=figsize)

    for idx in indices:
        idx = int(idx)
        eps = results_pd[idx]["eps_list"]
        ax.errorbar(
            eps,
            results_pd[idx]["metric_mean"],
            yerr=results_pd[idx]["metric_std"],
            fmt="o-",
            capsize=3,
            label=f"i={idx}",
        )

    ax.axhline(
        baseline["mean"],
        color="black",
        linestyle="--",
        linewidth=2.2,
    )

    if baseline["std"] > 0:
        ax.fill_between(
            eps_list,
            baseline["mean"] - baseline["std"],
            baseline["mean"] + baseline["std"],
            color="black",
            alpha=0.08,
        )

    ax.set_title(title)
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel(ylabel)

    if task == "classification":
        ax.set_ylim(0.0, 1.0)

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="black", linestyle="--", linewidth=2.2,
                          label=r"scratch on $D\setminus\{i\}$, $K$ steps, noise $\sigma_1$"))
    ax.legend(handles=handles, loc="best")

    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.show()

    return results_pd, baseline
