from utils import *

def _use_residual_sensitivity(task, sigma1):
    validate_task(task)
    validate_classification_sigma1(task, sigma1)
    return float(sigma1) == 0.0 or task == "classification"

def _sigma_hist(T, sigma1):
    return np.ones(int(T), dtype=np.float64) * float(sigma1)

def _epsilon_learning_value(tt, sigma1, eta, m, delta, sens, task):
    if _use_residual_sensitivity(task, sigma1):
        return np.nan
    return epsilon_expression_new(
        tt, 0, _sigma_hist(tt, sigma1), 0.0,
        eta, m, delta, sens
    )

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

def _point_sensitivity(w, xi, yi, wi, eta, xi_norm, task):
    wi = float(wi.item()) if torch.is_tensor(wi) else float(wi)
    r = task_residual(w, xi.unsqueeze(0), yi.unsqueeze(0), task).squeeze(0)
    return float(float(eta) * float(wi) * float(xi_norm) * float(torch.linalg.vector_norm(r).item()))

def check_cs_feasibility(
    s_i,
    T,
    K,
    c,
    tol=1e-10,
):
    """
    Check whether the unconstrained Cauchy--Schwarz shift schedule is feasible.

    s_i: array of length T containing s_{i,k} for k=0,...,T-1.
    The feasibility of the shift constraints depends only on the shifts and
    contraction, not on the learning/unlearning noise levels.

    Returns the same tuple as the NYU_SUN notebook helper:
      feasible, mu_cs, a_cs, z_cs, min_z,
      max_upper_violation, max_lower_violation, endpoint_error.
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

def _sensitivity_bound_label(task, sigma1):
    if _use_residual_sensitivity(task, sigma1):
        return "Residual sensitivity used for accounting"
    return r"$(1-\delta_s)$-confidence sensitivity bound"

def train_langevin(
    X, y, weights, i, lambd, sigma1, T, K,
    epsilon_max, w_init, eta, m, delta, delta_s=None, b=None, sigma2=None,
    task="regression", display=True,
):
    """
    Faster version of train_langevin:
      - single fused loop over T for learned + exact + retrained + sensitivity logs
      - keeps plots, empirical sensitivity, retrained, etc.
    Robust to y being (n,) or (n,d) and w_init being (p,) or (p,d).
    """
    device = w_init.device

    # ---------------------
    # Cast tensors + enforce shapes
    # ---------------------
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape

    # Ensure y is (n,d)
    if y.dim() == 1:
        y = y.unsqueeze(1)  # (n,1)
    d_out = y.shape[1]
    delta, delta_s = resolve_delta_allocation(delta, sigma1, delta_s)
    use_residual_sens = _use_residual_sensitivity(task, sigma1)

    # Ensure w_init is (p,d)
    w_init = w_init.to(device)
    if w_init.dim() == 1:
        w_init = w_init.unsqueeze(1)  # (p,1)
    elif w_init.dim() == 2:
        if w_init.shape[0] != p:
            raise ValueError(f"w_init has shape {tuple(w_init.shape)} but expected (p,d) with p={p}.")
        if w_init.shape[1] != d_out:
            # allow mismatch if user passes (p,1) and y is (n,d) etc.
            raise ValueError(f"w_init second dim {w_init.shape[1]} != d_out={d_out}.")
    else:
        raise ValueError("w_init must be shape (p,) or (p,d).")

    # ---------------------
    # Build D\{i} once
    # ---------------------
    mask = torch.arange(n, device=device) != int(i)
    X_prime = X[mask]
    y_prime = y[mask]
    weights_prime = weights[mask]

    # ---------------------
    # Init weights + logs (on device, convert once at end)
    # ---------------------
    w = w_init.clone()
    w_exact = w_init.clone()
    w_retrained = w_init.clone()

    w_list_learned = torch.empty((T + 1, p, d_out), device=device, dtype=torch.float32)
    w_list_learned_exact = torch.empty((T + 1, p, d_out), device=device, dtype=torch.float32)
    w_list_retrained = torch.empty((T + 1, p, d_out), device=device, dtype=torch.float32)
    w_list_learned[0] = w
    w_list_learned_exact[0] = w_exact
    w_list_retrained[0] = w_retrained

    accs = []

    xi = X[int(i)]                            # (p,)
    yi = y[int(i)]                            # (d,)
    wi = weights[int(i)]
    wi_float = float(wi.item()) if torch.is_tensor(wi) else float(wi)
    xi_norm = float(torch.norm(xi).item())

    if not use_residual_sens:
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
            M, b_vec, w_init, xi, eta, np.ones(T) * sigma1, T
        )
    else:
        mus, vars_, delta_k = None, None, 0.0

    bounds_grad_95 = np.zeros(T+K, dtype=np.float64)
    sens_bounds_95 = np.zeros(T+K, dtype=np.float64)
    sens_unlearned_retrained = np.zeros(T+K, dtype=np.float64)
    sens_unlearned_retrained_exact = np.zeros(T+K, dtype=np.float64)
    x_norms_grad_avg = torch.linalg.vector_norm(X, dim=1)
    grad_norm_sum = torch.zeros(n, device=device, dtype=X.dtype)

    # -----------------------
    # Fused loop over T
    # ---------------------
    for t in range(T):
        # Sensitivities of step t are evaluated at theta_t, before the update
        w_prev, w_exact_prev = w, w_exact
        # Learned (stochastic)
        w, _ = langevin_step_weighted(w, X, y, weights, lambd, sigma1, eta, task=task)
        w_list_learned[t + 1] = w
        residuals_for_avg = task_residual(w, X, y, task)
        grad_norm_sum += x_norms_grad_avg * torch.linalg.vector_norm(residuals_for_avg, dim=1)

        # Learned exact (sigma=0)
        w_exact, _= langevin_step_weighted(w_exact, X, y, weights, lambd, 0.0, eta, task=task)
        w_list_learned_exact[t + 1] = w_exact

        # Retrained on D\{i} for T steps (sigma1)
        w_retrained, _ = langevin_step_weighted(w_retrained, X_prime, y_prime, weights_prime, lambd, sigma1, eta, task=task)
        w_list_retrained[t + 1] = w_retrained

        # Objective curve
        if task == "classification":
            accs.append(classification_accuracy(w, X, y))
        elif task == "regression":
            accs.append(rmse(w, X, y))
        else:
            raise ValueError("task must be 'regression' or 'classification'")

        # ---- empirical sensitivity at step t ----
        sens_unlearned_retrained[t] = _point_sensitivity(w_prev, xi, yi, wi_float, eta, xi_norm, task)
        sens_unlearned_retrained_exact[t] = _point_sensitivity(w_exact_prev, xi, yi, wi_float, eta, xi_norm, task)

        if use_residual_sens:
            sens_bounds_95[t] = sens_unlearned_retrained[t]
            bounds_grad_95[t] = sens_bounds_95[t] / max(float(eta) * wi_float, 1e-300)
        else:
            # ---- bound sensitivity at step t ----
            mu_s = mus[t]  # (d,)
            var_s = float(vars_[t].item()) if torch.is_tensor(vars_[t]) else float(vars_[t])
            var_s = max(var_s, 0.0)

            mu_r = mu_s - yi
            mu_r_norm = float(torch.norm(mu_r).item())

            r_bound_t = noncentral_chi_radius(
                mu_r_norm=mu_r_norm,
                var_s=var_s,
                delta_k=delta_k,
                d=d_out
            )

            g_bound_95 = xi_norm * r_bound_t
            bounds_grad_95[t] = g_bound_95
            sens_bounds_95[t] = float((eta * wi * g_bound_95).item())

    if display:
        metric_name = "Training final accuracy" if task == "classification" else "Training final RMSE"
        print(metric_name, accs[-1])

    # ---------------------
    # Save intermediate outputs after T
    # ---------------------
    w_retrained_1 = w_retrained.detach().cpu().numpy()
    w_learned = w.detach().cpu().numpy()


    # c = float(1.0 - float(eta) * float(m))
    # if c <= 0.0:
    #     raise ValueError("Need eta*m < 1 for contraction.")
    # score_weights_np = c ** (float(T + K - 1) - np.arange(int(T), dtype=np.float64))
    # rank_dtype = torch.float32 if device.type == "mps" else torch.float64

    # with torch.no_grad():
    #     score_weights_t = torch.as_tensor(score_weights_np, device=device, dtype=rank_dtype)
    #     x_norms = torch.linalg.vector_norm(X, dim=1).to(dtype=rank_dtype)
    #     weights_rank = weights.to(dtype=rank_dtype)
    #     influence_scores = torch.zeros(n, device=device, dtype=rank_dtype)
    #     for k in range(int(T)):
    #         residuals_k = task_residual(w_list_learned[k + 1], X, y, task)
    #         residual_norms = torch.linalg.vector_norm(residuals_k, dim=1).to(dtype=rank_dtype)
    #         s_k = float(eta) * weights_rank * x_norms * residual_norms
    #         influence_scores += score_weights_t[k] * s_k

    # sorted_indices = valid_indices[torch.argsort(influence_scores[valid_indices])]

    # quantiles = [0.0, 0.25, 0.5, 0.75, 1.0]
    # nnorm = sorted_indices.numel()
    # repr_indices = [sorted_indices[int(q * (nnorm - 1))].item() for q in quantiles]

        # Representative indices (unchanged)
    #gradients = compute_gradients(w, X, y, device=device)
    #norms = torch.linalg.vector_norm(gradients, ord=2, dim=tuple(range(1, gradients.dim())))
    #sorted_indices = torch.argsort(norms)

    # Representative indices: rank points by their average individual
    # gradient norm over the learned iterates w_1, ..., w_T.
    norms = grad_norm_sum / float(T)

    valid_indices = torch.where(norms <= 60.0)[0]
    if not len(valid_indices):
        raise ValueError("Aucun point ne vérifie la norme moyenne de gradient <= 10000.")

    sorted_indices = valid_indices[torch.argsort(norms[valid_indices])]
    quantiles = [0., 0.25, 0.5, 0.75, 1.]
    repr_indices = [
        sorted_indices[int(q * (len(sorted_indices) - 1))].item()
        for q in quantiles
    ]

    if display:
        print("Nombre d'indices valides :", len(valid_indices))
    for q, idx in zip(quantiles, repr_indices):
        print(f"{q:.0%} → index {idx}, norme moyenne = {norms[idx].item():.4f}")

    # if display:
    #     print("Indices représentatifs et leurs scores d'influence :")
    #     for q, idx in zip(quantiles, repr_indices):
    #         label = {0.0: "Min", 1.0: "Max"}.get(q, f"{int(q*100)}%-tile")
    #         print(
    #             f"{label} → index {idx}, "
    #            # f"score = {influence_scores[idx].item():.4e}, "
    #             f"norme finale = {norms[idx].item():.4f}"
    #         )

    # Epsilon curve for training phase (k=0), only if display
    epss_unlearned_retrained_curve = None
    if display:
        epss_unlearned_retrained_curve = []
        for tt in range(1, T + 1):
            epss_unlearned_retrained_curve.append(
                _epsilon_learning_value(tt, sigma1, eta, m, delta, sens_bounds_95, task)
            )

    # ---------------------
    # Choose sigma2
    # ---------------------
    cs_c = 1.0 - float(eta) * float(m)
    cs_feasibility = check_cs_feasibility(
        sens_bounds_95[:T],
        T,
        K,
        cs_c,
    )
    train_langevin.last_cs_feasibility = cs_feasibility
    if not cs_feasibility[0]:
        _plot_cs_feasibility_failure(
            cs_feasibility,
            sens_bounds_95[:T],
            T,
            K,
            cs_c,
            title_prefix=f"CS feasibility, i={i}",
        )
    sigma2 = _choose_sigma2(T, K, sigma1, sens_bounds_95, epsilon_max, eta, m, delta, sigma2)

    if display:
        print(f"sigma_2 : {sigma2}")
        feasible, mu_cs, _, _, min_z, max_upper, max_lower, endpoint_error = cs_feasibility
        print(
            "CS feasibility:",
            f"feasible={feasible}",
            f"mu_cs={mu_cs:.6g}",
            f"min_z={min_z:.6g}",
            f"max_upper_violation={max_upper:.3e}",
            f"max_lower_violation={max_lower:.3e}",
            f"endpoint_error={endpoint_error:.3e}",
        )

    # ---------------------
    # Unlearning + retrained for K steps
    # ---------------------
    epss_unlearned_retrained = []
    for k in range(1, K + 1):
        w, _= langevin_step_weighted(w, X_prime, y_prime, weights_prime, lambd, sigma2, eta, task=task)
        w_retrained, _ = langevin_step_weighted(w_retrained, X_prime, y_prime, weights_prime, lambd, sigma2, eta, task=task)

        # sample a mini-batch uniformly at random (without replacement)
        #idx = torch.randint(low=0, high=n, size=(b,), device=X_prime.device)
        #Xb = X_prime[idx]
        #yb = y_prime[idx]
        #wb = weights_prime[idx]

        # do one stochastic Langevin step on the batch
        #w, _ = langevin_step_weighted(w, Xb, yb, wb, lambd, sigma2, eta)
        #w_retrained, _ = langevin_step_weighted(w_retrained, Xb, yb, wb, lambd, sigma2, eta)

        epss_unlearned_retrained.append(
            epsilon_expression_new(T, k, _sigma_hist(T, sigma1), sigma2, eta, m, delta, sens_bounds_95)
        )

        if task == "classification":
            accs.append(classification_accuracy(w, X_prime, y_prime))
        elif task == "regression":
            accs.append(rmse(w, X_prime, y_prime))
        else:
            raise ValueError("task must be 'regression' or 'classification'")

    # Final weights
    w_unlearned = w.detach().cpu().numpy()
    w_retrained_2 = w_retrained.detach().cpu().numpy()

    # Last objective on D\{i}
    if task == "classification":
        last_objective = classification_accuracy(w, X_prime, y_prime)
    elif task == "regression":
        last_objective = rmse(w, X_prime, y_prime)
    else:
        raise ValueError("task must be 'regression' or 'classification'")

    # ---------------------
    # Display (keep all plots)
    # ---------------------
    if display:
        if len(epss_unlearned_retrained) > 0:
            print("epsilon", epss_unlearned_retrained[-1])

        if epss_unlearned_retrained_curve is not None:
            plt.plot(epss_unlearned_retrained_curve+epss_unlearned_retrained[:])
            plt.xlabel("Iterations (k)")
            plt.title(f"Epsilon during learning and unlearning phase, i={i}")
            plt.show()

        plt.plot(accs)
        plt.title(f"Accuracy, i={i}" if task == "classification" else f"RMSE, i={i}")
        plt.xlabel("Iterations")
        plt.show()

        plt.plot(sens_unlearned_retrained[:T], label="Empirical sensitivity (Langevin GD)")
        plt.plot(sens_unlearned_retrained_exact[:T], label="Exact sensitivity (deterministic GD)")
        plt.plot(sens_bounds_95[:T], label=_sensitivity_bound_label(task, sigma1))
        plt.legend()
        plt.title(f"Adapted sensibility (i={i})")
        plt.xlabel("Iterations")
        plt.show()

    # Optional: squeeze outputs for d_out==1 to match old conventions
    if d_out == 1:
        w_learned = w_learned.squeeze(1)
        w_unlearned = w_unlearned.squeeze(1)
        w_retrained_1 = w_retrained_1.squeeze(1)
        w_retrained_2 = w_retrained_2.squeeze(1)

    return (
        w_learned, w_unlearned, w_retrained_1, w_retrained_2,
        epss_unlearned_retrained, accs, X_prime, y_prime, sigma2, last_objective, sorted_indices, sens_bounds_95
    )

def train_langevin_per_sample_clip(
    X, y, weights, i, lambd, sigma1, T, K,
    epsilon_max, w_init, eta,
    m, delta, C, sigma2=None,
    task="regression", display=True,
):
    """
    Faster version of train_langevin:
      - single fused loop over T for learned + exact + retrained + sensitivity logs
      - keeps plots, empirical sensitivity, retrained, etc.
    Robust to y being (n,) or (n,d) and w_init being (p,) or (p,d).
    """
    device = w_init.device

    # ---------------------
    # Cast tensors + enforce shapes
    # ---------------------
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    n, p = X.shape

    # Ensure y is (n,d)
    if y.dim() == 1:
        y = y.unsqueeze(1)  # (n,1)
    d_out = y.shape[1]
    validate_classification_sigma1(task, sigma1)

    # Ensure w_init is (p,d)
    w_init = w_init.to(device)
    if w_init.dim() == 1:
        w_init = w_init.unsqueeze(1)  # (p,1)
    elif w_init.dim() == 2:
        if w_init.shape[0] != p:
            raise ValueError(f"w_init has shape {tuple(w_init.shape)} but expected (p,d) with p={p}.")
        if w_init.shape[1] != d_out:
            # allow mismatch if user passes (p,1) and y is (n,d) etc.
            raise ValueError(f"w_init second dim {w_init.shape[1]} != d_out={d_out}.")
    else:
        raise ValueError("w_init must be shape (p,) or (p,d).")

    # ---------------------
    # Build D\{i} once
    # ---------------------
    mask = torch.arange(n, device=device) != int(i)
    X_prime = X[mask]
    y_prime = y[mask]
    weights_prime = weights[mask]

    # ---------------------
    # Init weights + logs (on device, convert once at end)
    # ---------------------
    w = w_init.clone()
    w_exact = w_init.clone()
    w_retrained = w_init.clone()

    w_list_learned = torch.empty((T + 1, p, d_out), device=device, dtype=torch.float32)
    w_list_learned_exact = torch.empty((T + 1, p, d_out), device=device, dtype=torch.float32)
    w_list_retrained = torch.empty((T + 1, p, d_out), device=device, dtype=torch.float32)
    w_list_learned[0] = w
    w_list_learned_exact[0] = w_exact
    w_list_retrained[0] = w_retrained

    accs = []

    xi = X[int(i)]                         # (p,)
    yi = y[int(i)]                         # (d,)
    wi = weights[int(i)]
    wi_float = float(wi.item()) if torch.is_tensor(wi) else float(wi)
    xi_norm = float(torch.norm(xi).item())

    sens_bounds_95 = np.zeros(T+K, dtype=np.float64)
    sens_unlearned_retrained = np.zeros(T+K, dtype=np.float64)
    sens_unlearned_retrained_exact = np.zeros(T+K, dtype=np.float64)

    # ---------------------
    # Fused loop over T
    # ---------------------
    for t in range(T):
        # Sensitivities of step t are evaluated at theta_t, before the update
        w_prev, w_exact_prev = w, w_exact
        # Learned (stochastic)
        w, _ = langevin_step_weighted_per_sample_clip(w, X, y, weights, lambd, sigma1, eta, C, task=task)
        w_list_learned[t + 1] = w

        # Learned exact (sigma=0)
        w_exact, _= langevin_step_weighted_per_sample_clip(w_exact, X, y, weights, lambd, 0.0, eta, C, task=task)
        w_list_learned_exact[t + 1] = w_exact

        # Retrained on D\{i} for T steps (sigma1)
        w_retrained, _ = langevin_step_weighted_per_sample_clip(w_retrained, X_prime, y_prime, weights_prime, lambd, sigma1, eta, C, task=task)
        w_list_retrained[t + 1] = w_retrained

        # Objective curve
        if task == "classification":
            accs.append(classification_accuracy(w, X, y))
        elif task == "regression":
            accs.append(rmse(w, X, y))
        else:
            raise ValueError("task must be 'regression' or 'classification'")

        sens_bounds_95[t] = float(eta) * wi_float * float(C)

        # ---- empirical sensitivity at step t ----
        sens_unlearned_retrained[t] = _point_sensitivity(w_prev, xi, yi, wi_float, eta, xi_norm, task)
        sens_unlearned_retrained_exact[t] = _point_sensitivity(w_exact_prev, xi, yi, wi_float, eta, xi_norm, task)

    # ---------------------
    # Save intermediate outputs after T
    # ---------------------
    w_retrained_1 = w_retrained.detach().cpu().numpy()
    w_learned = w.detach().cpu().numpy()

    # Representative indices (unchanged)
    gradients = compute_gradients(w, X, y, device=device, task=task)
    norms = torch.linalg.vector_norm(gradients, ord=2, dim=tuple(range(1, gradients.dim())))
    sorted_indices = torch.argsort(norms)
    nnorm = norms.size(0)
    quantiles = [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]
    repr_indices = [sorted_indices[int(q * (nnorm - 1))].item() for q in quantiles]

    if display:
        print("Indices représentatifs et leurs normes :")
        for q, idx in zip(quantiles, repr_indices):
            label = {0.0: "Min", 1.0: "Max"}.get(q, f"{int(q*100)}%-tile")
            print(f"{label} → index {idx}, norme = {norms[idx].item():.4f}")

    # Epsilon curve for training phase (k=0), only if display
    epss_unlearned_retrained_curve = None
    if display:
        epss_unlearned_retrained_curve = []
        for tt in range(1, T + 1):
            if float(sigma1) == 0.0:
                epss_unlearned_retrained_curve.append(np.nan)
            else:
                epss_unlearned_retrained_curve.append(
                    epsilon_expression_new(
                        tt, 0, _sigma_hist(tt, sigma1), 0.0,
                        eta, m, delta, sens_bounds_95
                    )
                )

    # ---------------------
    # Choose sigma2
    # ---------------------
    cs_c = 1.0 - float(eta) * float(m)
    cs_feasibility = check_cs_feasibility(
        sens_bounds_95[:T],
        T,
        K,
        cs_c,
    )
    train_langevin_per_sample_clip.last_cs_feasibility = cs_feasibility
    if not cs_feasibility[0]:
        _plot_cs_feasibility_failure(
            cs_feasibility,
            sens_bounds_95[:T],
            T,
            K,
            cs_c,
            title_prefix=f"CS feasibility uniform clip, i={i}",
        )
    sigma2 = _choose_sigma2(T, K, sigma1, sens_bounds_95, epsilon_max, eta, m, delta, sigma2)

    if display:
        print(f"sigma_2 : {sigma2}")
        feasible, mu_cs, _, _, min_z, max_upper, max_lower, endpoint_error = cs_feasibility
        print(
            "CS feasibility:",
            f"feasible={feasible}",
            f"mu_cs={mu_cs:.6g}",
            f"min_z={min_z:.6g}",
            f"max_upper_violation={max_upper:.3e}",
            f"max_lower_violation={max_lower:.3e}",
            f"endpoint_error={endpoint_error:.3e}",
        )

    # ---------------------
    # Unlearning + retrained for K steps
    # ---------------------
    epss_unlearned_retrained = []
    for k in range(1, K + 1):
        w, _= langevin_step_weighted_per_sample_clip(w, X_prime, y_prime, weights_prime, lambd, sigma2, eta, C, task=task)
        w_retrained, _ = langevin_step_weighted_per_sample_clip(w_retrained, X_prime, y_prime, weights_prime, lambd, sigma2, eta, C, task=task)

        epss_unlearned_retrained.append(
            epsilon_expression_new(T, k, _sigma_hist(T, sigma1), sigma2, eta, m, delta, sens_bounds_95)
        )

        if task == "classification":
            accs.append(classification_accuracy(w, X_prime, y_prime))
        elif task == "regression":
            accs.append(rmse(w, X_prime, y_prime))
        else:
            raise ValueError("task must be 'regression' or 'classification'")

    # Final weights
    w_unlearned = w.detach().cpu().numpy()
    w_retrained_2 = w_retrained.detach().cpu().numpy()

    # Last objective on D\{i}
    if task == "classification":
        last_objective = classification_accuracy(w, X_prime, y_prime)
    elif task == "regression":
        last_objective = rmse(w, X_prime, y_prime)
    else:
        raise ValueError("task must be 'regression' or 'classification'")

    # ---------------------
    # Display (keep all plots)
    # ---------------------
    if display:
        if len(epss_unlearned_retrained) > 0:
            print("epsilon", epss_unlearned_retrained[-1])

        if epss_unlearned_retrained_curve is not None:
            plt.plot(epss_unlearned_retrained_curve+epss_unlearned_retrained[:])
            plt.xlabel("Iterations (k)")
            plt.title(f"Epsilon during learning and unlearning phase, i={i}")
            plt.show()

        plt.plot(accs)
        plt.title(f"Accuracy, i={i}" if task == "classification" else f"RMSE, i={i}")
        plt.xlabel("Iterations")
        plt.show()

        plt.plot(sens_unlearned_retrained[:T], label="Empirical sensitivity (Langevin GD)")
        plt.plot(sens_unlearned_retrained_exact[:T], label="Exact sensitivity (deterministic GD)")
        plt.plot(sens_bounds_95[:T], label="Uniform clipped sensitivity bound")
        plt.legend()
        plt.title(f"Adapted sensibility (i={i})")
        plt.xlabel("Iterations")
        plt.show()

    # Optional: squeeze outputs for d_out==1 to match old conventions
    if d_out == 1:
        w_learned = w_learned.squeeze(1)
        w_unlearned = w_unlearned.squeeze(1)
        w_retrained_1 = w_retrained_1.squeeze(1)
        w_retrained_2 = w_retrained_2.squeeze(1)

    return (
        w_learned, w_unlearned, w_retrained_1, w_retrained_2,
        epss_unlearned_retrained, X_prime, y_prime, sigma2, last_objective, sorted_indices
    )

def sorted_gradients_after_training(
    X, y, lambd, sigma1, T, device,
    task="regression", display=True,
):

    n, p = X.shape
    n, d = y.shape
    validate_task(task)

    # torch.linalg.svdvals is not implemented on MPS for some ops (see error).
    # Compute SVD on CPU when running on MPS as a fallback.
    if X.device.type == "mps":
        svals = torch.linalg.svdvals(X.cpu())       # valeurs singulières (CPU)
    else:
        svals = torch.linalg.svdvals(X)             # valeurs singulières (native device)

    # Convert to Python floats to avoid formatting/ device-mismatch issues later
    lambda_max_XtX = float((svals.max() ** 2).item())

    if task == "classification":
        L = classification_smoothness_factor(d) * lambda_max_XtX + lambd
    else:
        L = lambda_max_XtX + lambd
    m = lambd

    eta = 1.0 / L

    weights =  torch.ones(n).to(device)
    w_init = torch.zeros(p, d, device=device)

    # ---------------------
    # Cast tensors + enforce shapes
    # ---------------------
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    # Ensure y is (n,d)
    if y.dim() == 1:
        y = y.unsqueeze(1)  # (n,1)
    d_out = y.shape[1]

    # Ensure w_init is (p,d)
    w_init = w_init.to(device)
    if w_init.dim() == 1:
        w_init = w_init.unsqueeze(1)  # (p,1)
    elif w_init.dim() == 2:
        if w_init.shape[0] != p:
            raise ValueError(f"w_init has shape {tuple(w_init.shape)} but expected (p,d) with p={p}.")
        if w_init.shape[1] != d_out:
            # allow mismatch if user passes (p,1) and y is (n,d) etc.
            raise ValueError(f"w_init second dim {w_init.shape[1]} != d_out={d_out}.")
    else:
        raise ValueError("w_init must be shape (p,) or (p,d).")

    # ---------------------
    # Init weights + logs (on device, convert once at end)
    # ---------------------
    w = w_init.clone()

    w_list_learned = torch.empty((T + 1, p, d_out), device=device, dtype=torch.float32)
    w_list_learned[0] = w

    # ---------------------
    # Fused loop over T
    # ---------------------
    for t in range(T):
        # Learned (stochastic)
        w, _ = langevin_step_weighted(w, X, y, weights, lambd, sigma1, eta, task=task)
        w_list_learned[t + 1] = w

    # Representative indices (unchanged)
    gradients = compute_gradients(w, X, y, device=device, task=task)
    norms = torch.linalg.vector_norm(gradients, ord=2, dim=tuple(range(1, gradients.dim())))
    sorted_indices = torch.argsort(norms)
    sorted_indices_list = [sorted_indices[q].item() for q in range(n)]
    nnorm = norms.size(0)
    quantiles = [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]
    repr_indices = [sorted_indices[int(q * (nnorm - 1))].item() for q in quantiles]

    if display:
        print("Indices représentatifs et leurs normes :")
        for q, idx in zip(quantiles, repr_indices):
            label = {0.0: "Min", 1.0: "Max"}.get(q, f"{int(q*100)}%-tile")
            print(f"{label} → index {idx}, norme = {norms[idx].item():.4f}")


    return (
        sorted_indices_list, repr_indices
    )

def pipeline(
    lam_omit, Xtr_t, Ytr_t, sigma_1_omit, index, T_opt, K_opt,
    delta, delta_s=None, device=None, epsilon_max=None, b=None,
    sigma_2_omit=None, display=True, task="regression"
):

    n, p = Xtr_t.shape
    n, d = Ytr_t.shape
    if (
        b is None
        and epsilon_max is not None
        and device is not None
        and delta_s is not None
        and not isinstance(delta_s, (int, float, np.number))
    ):
        b = epsilon_max
        epsilon_max = device
        device = delta_s
        delta_s = None
    if device is None or epsilon_max is None or b is None:
        raise ValueError("pipeline requires device, epsilon_max, and b.")
    validate_classification_sigma1(task, sigma_1_omit)
    delta, delta_s = resolve_delta_allocation(delta, sigma_1_omit, delta_s)

    # torch.linalg.svdvals is not implemented on MPS for some ops (see error).
    # Compute SVD on CPU when running on MPS as a fallback.
    if Xtr_t.device.type == "mps":
        svals = torch.linalg.svdvals(Xtr_t.cpu())       # valeurs singulières (CPU)
    else:
        svals = torch.linalg.svdvals(Xtr_t)             # valeurs singulières (native device)

    # Convert to Python floats to avoid formatting/ device-mismatch issues later
    lambda_max_XtX = float((svals.max() ** 2).item())
    lambda_min_XtX = float((svals.min() ** 2).item())

    if task == "classification":
        L_omit = classification_smoothness_factor(d) * lambda_max_XtX + lam_omit
        m_omit = lam_omit
    else:
        L_omit = lambda_max_XtX + lam_omit
        m_omit = lambda_min_XtX + lam_omit

    eta = 1.0 / L_omit
    c = 1.0 - eta * m_omit

    W = torch.zeros(p, d, device=device)
    weights_omit =  torch.ones(n).to(device)

    if display:
        print(
            f"n = {n}, "
            f"weighted strong convexity lower bound m = {m_omit:.4e}, "
            f"weighted smoothness L = {L_omit:.4e}, "
            f"step η = {eta:.4e}, "
            f"contraction c ≈ {c:.6f}"
        )

    w_learned, w_unlearned, w_retrained_1, w_retrained_2, \
        epss, accs, X_prime, y_prime, sigma2, last_objective, \
            indices, sens= train_langevin(
                Xtr_t,
                Ytr_t,
                weights_omit,
                index,
                lam_omit,
                sigma_1_omit,
                T_opt,
                K_opt,
                epsilon_max,
                W,
                eta,
                m_omit,
                delta,
                delta_s,
                b,
                sigma2 = sigma_2_omit,
                display=display,
                task=task)

    if display :
        print("Final objective:", last_objective)

    return w_learned, w_unlearned, w_retrained_1, w_retrained_2, epss, accs, X_prime, y_prime, sigma2, last_objective, indices, sens

def pipeline_per_sample_clip(lam_omit, Xtr_t, Ytr_t, sigma_1_omit, index, T_opt, K_opt, delta, device, epsilon_max, C, sigma_2_omit = None, display=True, task="regression"):

    n, p = Xtr_t.shape
    n, d = Ytr_t.shape
    validate_classification_sigma1(task, sigma_1_omit)

    # torch.linalg.svdvals is not implemented on MPS for some ops (see error).
    # Compute SVD on CPU when running on MPS as a fallback.
    if Xtr_t.device.type == "mps":
        svals = torch.linalg.svdvals(Xtr_t.cpu())       # valeurs singulières (CPU)
    else:
        svals = torch.linalg.svdvals(Xtr_t)             # valeurs singulières (native device)

    # Convert to Python floats to avoid formatting/ device-mismatch issues later
    lambda_max_XtX = float((svals.max() ** 2).item())

    if task == "classification":
        L_omit = classification_smoothness_factor(d) * lambda_max_XtX + lam_omit
    else:
        L_omit = lambda_max_XtX + lam_omit
    m_omit = lam_omit

    eta = 1.0 / L_omit
    c = 1.0 - eta * m_omit

    if display :
        print(
            f"n = {n}, Strong convexity m = {m_omit:.4e}, "
            f"smoothness L = {L_omit:.4e}, step η = {eta:.4e}, "
            f"contraction c ≈ {c:.6f}"
        )

    weights_omit =  torch.ones(n).to(device)

    W = torch.zeros(p, d, device=device)

    w_learned, w_unlearned, w_retrained_1, w_retrained_2, epss, \
        X_prime, y_prime, sigma2, last_objective, indices = train_langevin_per_sample_clip(
                Xtr_t,
                Ytr_t,
                weights_omit,
                index,
                lam_omit,
                sigma_1_omit,
                T_opt,
                K_opt,
                epsilon_max,
                W,
                eta,
                m_omit,
                delta,
                C,
                sigma2 = sigma_2_omit,
                display=display,
                task=task)

    if display :
        print("Final objective:", last_objective)

    return w_learned, w_unlearned, w_retrained_1, w_retrained_2, epss, X_prime, y_prime, sigma2, last_objective, indices

import numpy as np
import torch
from scipy import linalg, integrate, optimize


# ============================================================
# Utilities
# ============================================================

def to_numpy_cpu(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


def sym(A):
    return 0.5 * (A + A.T)


def ridge_matrices(X, Y, weights, lambd):
    """
    Weighted multi-output ridge:
        f(W) = 1/2 sum_j weights_j ||x_j^T W - y_j||^2 + lambd/2 ||W||_F^2
    """
    n, p = X.shape
    if Y.ndim == 1:
        Y = Y[:, None]

    Wsqrt = weights[:, None]
    A = X.T @ (Wsqrt * X) + lambd * np.eye(p)
    B = X.T @ (Wsqrt * Y)
    return sym(A), B


def propagate_mean(mean0, M, drift, steps):
    """
    mean_{t+1} = M mean_t + drift
    """
    mean = mean0.copy()
    for _ in range(steps):
        mean = M @ mean + drift
    return mean


def cov_from_symmetric_M(M, eta, sigma, steps, tol=1e-12):
    """
    If Sigma_0=0 and
        Sigma_{t+1} = M Sigma_t M^T + 2 eta sigma^2 I,
    with M symmetric, then
        Sigma_t = 2 eta sigma^2 sum_{s=0}^{t-1} M^{2s}.
    """
    p = M.shape[0]
    if steps == 0 or sigma == 0:
        return np.zeros((p, p), dtype=np.float64)

    evals, U = np.linalg.eigh(sym(M))
    r2 = evals ** 2

    geom = np.empty_like(r2)
    close = np.abs(1.0 - r2) < tol
    geom[close] = steps
    geom[~close] = (1.0 - r2[~close] ** steps) / (1.0 - r2[~close])

    diag = 2.0 * eta * sigma**2 * geom
    return sym((U * diag) @ U.T)


def symmetric_power(M, power):
    if power == 0:
        return np.eye(M.shape[0])
    evals, U = np.linalg.eigh(sym(M))
    return sym((U * (evals ** power)) @ U.T)


def make_spd_cholesky(Sigma, jitter=1e-10, max_tries=8):
    """
    Stable Cholesky with tiny jitter.
    """
    Sigma = sym(Sigma)
    p = Sigma.shape[0]
    scale = max(float(np.trace(Sigma) / p), 1.0)

    for k in range(max_tries):
        try:
            S = Sigma + (10**k) * jitter * scale * np.eye(p)
            c, lower = linalg.cho_factor(S, lower=True, check_finite=False)
            logdet = 2.0 * np.sum(np.log(np.diag(c)))
            return S, (c, lower), logdet
        except linalg.LinAlgError:
            pass

    raise np.linalg.LinAlgError("Covariance is not numerically SPD even after jitter.")


# ============================================================
# Exact final Gaussian laws
# ============================================================

def exact_final_gaussian_laws(
    X, Y, i, lambd, sigma1, sigma2, T, K,
    eta=None,
    weights=None,
    w_init=None,
):
    """
    Returns:
        mean_P, Sigma_P, mean_Q, Sigma_Q

    P = law of learn-on-D then unlearn-on-D\\i
    Q = law of learn-on-D\\i then same unlearning-on-D\\i

    Covariance convention:
        vec(W) ~ N(vec(mean), I_d kron Sigma).
    """
    X = to_numpy_cpu(X)
    Y = to_numpy_cpu(Y)
    if Y.ndim == 1:
        Y = Y[:, None]

    n, p = X.shape
    d = Y.shape[1]

    if weights is None:
        weights = np.ones(n)
    else:
        weights = to_numpy_cpu(weights).reshape(-1)

    if w_init is None:
        w_init = np.zeros((p, d))
    else:
        w_init = to_numpy_cpu(w_init)
        if w_init.ndim == 1:
            w_init = w_init[:, None]

    mask = np.ones(n, dtype=bool)
    mask[int(i)] = False

    Xr = X[mask]
    Yr = Y[mask]
    wr = weights[mask]

    A_D, B_D = ridge_matrices(X, Y, weights, lambd)
    A_R, B_R = ridge_matrices(Xr, Yr, wr, lambd)

    # Same convention as your pipeline: eta = 1 / L_full
    if eta is None:
        L_full = np.linalg.eigvalsh(A_D).max()
        eta = 1.0 / L_full

    I = np.eye(p)

    M_D_learn = sym(I - eta * A_D)
    M_R_learn = sym(I - eta * A_R)
    M_R_unlearn = sym(I - eta * A_R)

    # Means after learning
    mean_D_T = propagate_mean(
        w_init,
        M_D_learn,
        eta * B_D,
        T,
    )

    mean_R_T = propagate_mean(
        w_init,
        M_R_learn,
        eta * B_R,
        T,
    )

    # Covariances after learning
    Sigma_D_T = cov_from_symmetric_M(M_D_learn, eta, sigma1, T)
    Sigma_R_T = cov_from_symmetric_M(M_R_learn, eta, sigma1, T)

    # Propagate both through K unlearning steps on D\\i
    mean_P = propagate_mean(
        mean_D_T,
        M_R_unlearn,
        eta * B_R,
        K,
    )

    mean_Q = propagate_mean(
        mean_R_T,
        M_R_unlearn,
        eta * B_R,
        K,
    )

    M_K = symmetric_power(M_R_unlearn, K)
    Sigma_unlearn_noise = cov_from_symmetric_M(M_R_unlearn, eta, sigma2, K)

    Sigma_P = sym(M_K @ Sigma_D_T @ M_K.T + Sigma_unlearn_noise)
    Sigma_Q = sym(M_K @ Sigma_R_T @ M_K.T + Sigma_unlearn_noise)

    return mean_P, Sigma_P, mean_Q, Sigma_Q


# ============================================================
# Log-likelihood ratio as Gaussian quadratic form
# ============================================================

def llr_quadratic_representation_under(
    mean_side, Sigma_side,
    mean_P, Sigma_P,
    mean_Q, Sigma_Q,
):
    """
    Represents L(W)=log dP/dQ(W) under W ~ N(mean_side, I_d kron Sigma_side).

    If W = mean_side + C Z, Z ~ N(0, I_p) columnwise, then

        L = const + sum_t [ z_t^T A z_t + b_t^T z_t ].

    We diagonalize A. The characteristic function only needs:
        eigenvalues of A,
        sum over output dimensions of beta_j^2,
        const.
    """
    p, d = mean_P.shape

    Sigma_P, chol_P, logdet_P = make_spd_cholesky(Sigma_P)
    Sigma_Q, chol_Q, logdet_Q = make_spd_cholesky(Sigma_Q)
    Sigma_side, chol_side, _ = make_spd_cholesky(Sigma_side)

    C = linalg.cholesky(Sigma_side, lower=True, check_finite=False)

    aP = mean_side - mean_P
    aQ = mean_side - mean_Q

    PrecP_aP = linalg.cho_solve(chol_P, aP, check_finite=False)
    PrecQ_aQ = linalg.cho_solve(chol_Q, aQ, check_finite=False)

    const = -0.5 * d * (logdet_P - logdet_Q)
    const += -0.5 * np.sum(aP * PrecP_aP)
    const +=  0.5 * np.sum(aQ * PrecQ_aQ)

    # Linear term in whitened coordinates
    B_lin = C.T @ (PrecQ_aQ - PrecP_aP)  # shape (p,d)

    # Quadratic term in whitened coordinates
    PrecP_C = linalg.cho_solve(chol_P, C, check_finite=False)
    PrecQ_C = linalg.cho_solve(chol_Q, C, check_finite=False)
    A_quad = 0.5 * sym(C.T @ (PrecQ_C - PrecP_C))

    eigvals, U = np.linalg.eigh(A_quad)
    beta = U.T @ B_lin
    beta2_sum = np.sum(beta**2, axis=1)

    return eigvals, beta2_sum, const, d


def cdf_quadratic_form_imhof(
    x,
    eigvals,
    beta2_sum,
    const,
    d,
    epsabs=1e-8,
    epsrel=1e-8,
    limit=500,
):
    """
    Gil-Pelaez / Imhof inversion for
        Y = const + z^T A z + b^T z.
    Returns F_Y(x).

    This is numerical, but much tighter than naive Monte Carlo in small-delta tails.
    """
    eigvals = np.asarray(eigvals, dtype=np.float64)
    beta2_sum = np.asarray(beta2_sum, dtype=np.float64)

    def integrand(t):
        if t == 0:
            return 0.0

        denom = 1.0 - 2.0j * t * eigvals

        log_phi = 1.0j * t * const
        log_phi += -0.5 * d * np.sum(np.log(denom))
        log_phi += -0.5 * (t**2) * np.sum(beta2_sum / denom)

        val = np.exp(-1.0j * t * x + log_phi)
        return np.imag(val) / t

    integral, err = integrate.quad(
        integrand,
        0.0,
        np.inf,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=limit,
    )

    F = 0.5 - integral / np.pi
    return float(np.clip(F, 0.0, 1.0))


def hockey_stick_delta_from_reps(epsilon, rep_P, rep_Q):
    """
    delta_{P||Q}(epsilon)
    """
    eigP, betaP, constP, dP = rep_P
    eigQ, betaQ, constQ, dQ = rep_Q

    FP = cdf_quadratic_form_imhof(epsilon, eigP, betaP, constP, dP)
    FQ = cdf_quadratic_form_imhof(epsilon, eigQ, betaQ, constQ, dQ)

    tail_P = max(0.0, 1.0 - FP)
    tail_Q = max(0.0, 1.0 - FQ)

    val = tail_P - np.exp(epsilon) * tail_Q
    return float(max(val, 0.0))


def epsilon_hockey_stick_one_sided(
    mean_P, Sigma_P,
    mean_Q, Sigma_Q,
    delta_target,
    eps_upper_init=1.0,
):
    """
    Computes the tight one-sided epsilon:
        inf eps : delta_{P||Q}(eps) <= delta_target.
    """
    rep_P = llr_quadratic_representation_under(
        mean_P, Sigma_P,
        mean_P, Sigma_P,
        mean_Q, Sigma_Q,
    )

    rep_Q = llr_quadratic_representation_under(
        mean_Q, Sigma_Q,
        mean_P, Sigma_P,
        mean_Q, Sigma_Q,
    )

    def delta_eps(eps):
        return hockey_stick_delta_from_reps(eps, rep_P, rep_Q)

    d0 = delta_eps(0.0)
    if d0 <= delta_target:
        return 0.0, d0

    hi = eps_upper_init
    while delta_eps(hi) > delta_target:
        hi *= 2.0
        if hi > 200:
            raise RuntimeError("Could not bracket epsilon. Check numerical stability.")

    eps_star = optimize.brentq(
        lambda e: delta_eps(e) - delta_target,
        0.0,
        hi,
        xtol=1e-5,
        rtol=1e-5,
        maxiter=60,
    )

    return float(eps_star), float(delta_eps(eps_star))


def epsilon_hockey_stick_symmetric(
    mean_P, Sigma_P,
    mean_Q, Sigma_Q,
    delta_target,
):
    """
    Symmetric DP-style epsilon:
        max(eps_{P||Q}, eps_{Q||P})
    """
    eps_PQ, delta_PQ = epsilon_hockey_stick_one_sided(
        mean_P, Sigma_P,
        mean_Q, Sigma_Q,
        delta_target,
    )

    eps_QP, delta_QP = epsilon_hockey_stick_one_sided(
        mean_Q, Sigma_Q,
        mean_P, Sigma_P,
        delta_target,
    )

    return {
        "epsilon_P_to_Q": eps_PQ,
        "delta_at_epsilon_P_to_Q": delta_PQ,
        "epsilon_Q_to_P": eps_QP,
        "delta_at_epsilon_Q_to_P": delta_QP,
        "epsilon_symmetric": max(eps_PQ, eps_QP),
    }


# ============================================================
# Direct comparison with your pipeline output
# ============================================================

def plot_final_gaussian_laws_1d(
    mean_P,
    Sigma_P,
    mean_Q,
    Sigma_Q,
    projection="mean_diff",
    top_coords=20,
    num_grid=600,
    title_prefix="Final Gaussian laws",
):
    """
    Visualize P and Q.

    Since vec(W) ~ N(vec(mean), I_d kron Sigma), a 1D projection
        s = <u, vec(W)>
    is Gaussian with:
        mean = <u, vec(mean)>
        var  = sum_k u_k^T Sigma u_k
    where u_k is the p-vector corresponding to output coordinate k.
    """

    import matplotlib.pyplot as plt
    from scipy.stats import norm

    mean_P = np.asarray(mean_P, dtype=np.float64)
    mean_Q = np.asarray(mean_Q, dtype=np.float64)
    Sigma_P = sym(np.asarray(Sigma_P, dtype=np.float64))
    Sigma_Q = sym(np.asarray(Sigma_Q, dtype=np.float64))

    p, d = mean_P.shape

    diff = mean_P - mean_Q
    diff_flat = diff.reshape(-1)

    norm_diff = np.linalg.norm(diff_flat)

    if projection == "mean_diff":
        if norm_diff < 1e-14:
            # Fallback: if means are almost identical, project on largest covariance-difference direction
            evals, U = np.linalg.eigh(sym(Sigma_P - Sigma_Q))
            u_p = U[:, np.argmax(np.abs(evals))]
            U_proj = np.zeros((p, d))
            U_proj[:, 0] = u_p
            U_proj /= np.linalg.norm(U_proj.reshape(-1))
            projection_name = "largest covariance-difference direction"
        else:
            U_proj = diff / norm_diff
            projection_name = "mean-difference direction"

    elif projection == "first_output_mean_diff":
        diff0 = diff[:, 0]
        n0 = np.linalg.norm(diff0)
        if n0 < 1e-14:
            raise ValueError("Mean difference on first output is numerically zero.")
        U_proj = np.zeros((p, d))
        U_proj[:, 0] = diff0 / n0
        projection_name = "first-output mean-difference direction"

    else:
        raise ValueError("Unknown projection. Use 'mean_diff' or 'first_output_mean_diff'.")

    # Projection means
    mP = float(np.sum(U_proj * mean_P))
    mQ = float(np.sum(U_proj * mean_Q))

    # Projection variances under covariance I_d kron Sigma
    vP = 0.0
    vQ = 0.0
    for k in range(d):
        uk = U_proj[:, k]
        vP += float(uk.T @ Sigma_P @ uk)
        vQ += float(uk.T @ Sigma_Q @ uk)

    vP = max(vP, 1e-18)
    vQ = max(vQ, 1e-18)

    sP = np.sqrt(vP)
    sQ = np.sqrt(vQ)

    xmin = min(mP - 5 * sP, mQ - 5 * sQ)
    xmax = max(mP + 5 * sP, mQ + 5 * sQ)
    grid = np.linspace(xmin, xmax, num_grid)

    plt.figure(figsize=(7, 4))
    plt.plot(grid, norm.pdf(grid, loc=mP, scale=sP), label="P projected")
    plt.plot(grid, norm.pdf(grid, loc=mQ, scale=sQ), label="Q projected")
    plt.axvline(mP, linestyle="--", alpha=0.7)
    plt.axvline(mQ, linestyle="--", alpha=0.7)
    plt.title(f"{title_prefix}: 1D projection on {projection_name}")
    plt.xlabel(r"$\langle u, \mathrm{vec}(W)\rangle$")
    plt.ylabel("density")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Plot largest mean-coordinate differences
    abs_diff = np.abs(diff_flat)
    top = min(top_coords, abs_diff.size)
    idx = np.argsort(abs_diff)[-top:][::-1]

    mean_P_flat = mean_P.reshape(-1)
    mean_Q_flat = mean_Q.reshape(-1)

    x = np.arange(top)

    plt.figure(figsize=(8, 4))
    plt.plot(x, mean_P_flat[idx], marker="o", label="mean P")
    plt.plot(x, mean_Q_flat[idx], marker="o", label="mean Q")
    plt.title(f"{title_prefix}: top {top} mean-coordinate differences")
    plt.xlabel("coordinates sorted by |mean_P - mean_Q|")
    plt.ylabel("mean value")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\n===== Gaussian visualization summary =====")
    print(f"Projection                         = {projection_name}")
    print(f"||mean_P - mean_Q||_F              = {norm_diff:.6e}")
    print(f"Projected mean P                   = {mP:.6e}")
    print(f"Projected mean Q                   = {mQ:.6e}")
    print(f"Projected std P                    = {sP:.6e}")
    print(f"Projected std Q                    = {sQ:.6e}")
    print(f"Projected separation |mP-mQ|/std   = {abs(mP-mQ) / max(sP, sQ):.6e}")

    return {
        "projection": U_proj,
        "projected_mean_P": mP,
        "projected_mean_Q": mQ,
        "projected_std_P": sP,
        "projected_std_Q": sQ,
        "mean_gap_frobenius": norm_diff,
    }

def compare_hockey_stick_with_accounting(
    Xtr_t,
    Ytr_t,
    index,
    lambd,
    sigma1,
    sigma2,
    T,
    K,
    epss_accounting,
    delta_target,
    weights=None,
    w_init=None,
    plot_gaussians=True,
    projection="mean_diff",
    top_coords=20,
):
    """
    Run this after your pipeline.

    epss_accounting[-1] is your shifted-interpolation epsilon at final K.
    delta_target should usually be the same accounting delta passed to epsilon_expression_new.
    """
    mean_P, Sigma_P, mean_Q, Sigma_Q = exact_final_gaussian_laws(
        X=Xtr_t,
        Y=Ytr_t,
        i=index,
        lambd=lambd,
        sigma1=sigma1,
        sigma2=sigma2,
        T=T,
        K=K,
        weights=weights,
        w_init=w_init,
    )

    eps_hs_one, delta_check = epsilon_hockey_stick_one_sided(
        mean_P,
        Sigma_P,
        mean_Q,
        Sigma_Q,
        delta_target=delta_target,
    )

    hs_sym = epsilon_hockey_stick_symmetric(
        mean_P,
        Sigma_P,
        mean_Q,
        Sigma_Q,
        delta_target=delta_target,
    )

    eps_accounting_final = epss_accounting[-1]

    print("\n===== Final-law Gaussian oracle =====")
    print(f"delta_target                 = {delta_target:.4e}")
    print(f"shifted-interpolation eps     = {eps_accounting_final:.6f}")
    print(f"hockey-stick eps P||Q         = {eps_hs_one:.6f}")
    print(f"delta_HS(eps) check           = {delta_check:.4e}")
    print(f"hockey-stick eps symmetric    = {hs_sym['epsilon_symmetric']:.6f}")
    print(f"  reverse eps Q||P            = {hs_sym['epsilon_Q_to_P']:.6f}")

    if eps_hs_one < eps_accounting_final:
        print("=> One-sided HS oracle is tighter than your accounting.")
    else:
        print("=> One-sided HS oracle is not tighter here, or numerical integration is conservative.")

    viz = None
    if plot_gaussians:
        viz = plot_final_gaussian_laws_1d(
            mean_P=mean_P,
            Sigma_P=Sigma_P,
            mean_Q=mean_Q,
            Sigma_Q=Sigma_Q,
            projection=projection,
            top_coords=top_coords,
            title_prefix=f"Final laws, index={index}, K={K}, lambda={lambd}",
        )

    return {
        "epsilon_accounting": eps_accounting_final,
        "epsilon_hockey_stick_one_sided": eps_hs_one,
        "epsilon_hockey_stick_symmetric": hs_sym["epsilon_symmetric"],
        "details_symmetric": hs_sym,
        "mean_P": mean_P,
        "Sigma_P": Sigma_P,
        "mean_Q": mean_Q,
        "Sigma_Q": Sigma_Q,
        "visualization": viz,
    }

import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd


def _eta_m_like_pipeline(Xtr_t, lambd):
    """
    Reproduit le calcul de eta et m dans ton pipeline.
    """
    if Xtr_t.device.type == "mps":
        svals = torch.linalg.svdvals(Xtr_t.cpu())
    else:
        svals = torch.linalg.svdvals(Xtr_t)

    lambda_max_XtX = float((svals.max() ** 2).item())
    lambda_min_XtX = float((svals.min() ** 2).item())

    L = lambda_max_XtX + lambd
    m = lambda_min_XtX + lambd

    eta = 1.0 / L

    return eta, m


def plot_epsilon_vs_sigma2_shifted_vs_hockey(
    Xtr_t,
    Ytr_t,
    index,
    lambd,
    sigma1,
    T,
    K,
    sens,
    sigma2_grid=None,
    n_grid=20,
    sigma2_min=None,
    sigma2_max=None,
    delta_accounting=None,
    delta_hs=None,
    hs_mode="one_sided",   # "one_sided" ou "symmetric"
    log_x=True,
    log_y=False,
    title=None,
    return_df=True,
):
    """
    Trace epsilon(sigma2) pour :
      1) shifted-interpolation accounting, via epsilon_expression_new ;
      2) hockey-stick exact entre les lois gaussiennes finales.

    Hypothèse : les fonctions suivantes existent déjà dans ton notebook :
      - epsilon_expression_new
      - exact_final_gaussian_laws
      - epsilon_hockey_stick_one_sided
      - epsilon_hockey_stick_symmetric

    Paramètres importants :
      sens : le dernier objet renvoyé par ton pipeline.
      delta_accounting : delta utilisé dans epsilon_expression_new.
      delta_hs : delta_target utilisé pour hockey-stick.

    Par défaut :
      delta_accounting = 1 / n
      delta_hs = 1 / n
    comme dans ton usage typique.
    """

    n = Xtr_t.shape[0]

    if delta_accounting is None:
        delta_accounting = 1.0 / n

    if delta_hs is None:
        delta_hs = 1.0 / n

    eta, m = _eta_m_like_pipeline(Xtr_t, lambd)

    if sigma2_grid is None:
        if sigma2_min is None:
            sigma2_min = sigma1 / 10.0
        if sigma2_max is None:
            sigma2_max = sigma1 * 50.0

        if log_x:
            sigma2_grid = np.geomspace(sigma2_min, sigma2_max, n_grid)
        else:
            sigma2_grid = np.linspace(sigma2_min, sigma2_max, n_grid)
    else:
        sigma2_grid = np.asarray(sigma2_grid, dtype=float)

    eps_shifted = []
    eps_hs = []
    hs_failures = []

    for sigma2 in sigma2_grid:
        # 1) Epsilon shifted interpolation / train Langevin accounting
        eps_acc = epsilon_expression_new(
            T,
            K,
            np.ones(T) * sigma1,
            float(sigma2),
            eta,
            m,
            delta_accounting,
            sens,
        )
        eps_shifted.append(float(eps_acc))

        # 2) Epsilon hockey-stick exact sur les lois finales
        try:
            mean_P, Sigma_P, mean_Q, Sigma_Q = exact_final_gaussian_laws(
                X=Xtr_t,
                Y=Ytr_t,
                i=index,
                lambd=lambd,
                sigma1=sigma1,
                sigma2=float(sigma2),
                T=T,
                K=K,
                eta=eta,
            )

            if hs_mode == "one_sided":
                eps_hs_sigma, _ = epsilon_hockey_stick_one_sided(
                    mean_P,
                    Sigma_P,
                    mean_Q,
                    Sigma_Q,
                    delta_target=delta_hs,
                )

            elif hs_mode == "symmetric":
                hs_res = epsilon_hockey_stick_symmetric(
                    mean_P,
                    Sigma_P,
                    mean_Q,
                    Sigma_Q,
                    delta_target=delta_hs,
                )
                eps_hs_sigma = hs_res["epsilon_symmetric"]

            else:
                raise ValueError("hs_mode must be 'one_sided' or 'symmetric'.")

            eps_hs.append(float(eps_hs_sigma))

        except Exception as e:
            eps_hs.append(np.nan)
            hs_failures.append((float(sigma2), repr(e)))

    df = pd.DataFrame({
        "sigma2": sigma2_grid,
        "epsilon_shifted_interpolation": eps_shifted,
        "epsilon_hockey_stick": eps_hs,
        "ratio_shifted_over_hs": np.asarray(eps_shifted) / np.asarray(eps_hs),
    })

    plt.figure(figsize=(7.5, 4.5))

    if log_y:
        plt.yscale("log")

    plt.plot(
        df["sigma2"],
        df["epsilon_shifted_interpolation"],
        marker="o",
        label=fr"shifted interpolation, $\delta={delta_accounting:.2e}$",
    )

    plt.plot(
        df["sigma2"],
        df["epsilon_hockey_stick"],
        marker="s",
        label=fr"hockey-stick {hs_mode}, $\delta={delta_hs:.2e}$",
    )

    if log_x:
        plt.xscale("log")

    plt.xlabel(r"$\sigma_2$")
    plt.ylabel(r"$\varepsilon$")
    plt.title(
        title
        if title is not None
        else fr"$\varepsilon$ vs $\sigma_2$, index={index}, T={T}, K={K}, $\lambda={lambd}$"
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

    if len(hs_failures) > 0:
        print("Certaines valeurs hockey-stick ont échoué numériquement :")
        for s2, err in hs_failures[:5]:
            print(f"  sigma2={s2:.4e} -> {err}")
        if len(hs_failures) > 5:
            print(f"  ... et {len(hs_failures) - 5} autres.")

    if return_df:
        return df

def plot_epsilon_vs_sigma1_shifted_vs_hockey(
    Xtr_t,
    Ytr_t,
    index,
    lambd,
    sigma2,
    T,
    K,
    sens,
    sigma1_grid=None,
    n_grid=20,
    sigma1_min=None,
    sigma1_max=None,
    delta_accounting=None,
    delta_hs=None,
    hs_mode="one_sided",   # "one_sided" ou "symmetric"
    log_x=True,
    log_y=False,
    title=None,
    return_df=True,
):
    """
    Trace epsilon(sigma1) pour :
      1) shifted-interpolation accounting, via epsilon_expression_new ;
      2) hockey-stick exact entre les lois gaussiennes finales.

    Ici :
      - sigma1 varie : bruit d'apprentissage initial ;
      - sigma2 est fixé : bruit de désapprentissage.

    Hypothèse : les fonctions suivantes existent déjà dans ton notebook :
      - epsilon_expression_new
      - exact_final_gaussian_laws
      - epsilon_hockey_stick_one_sided
      - epsilon_hockey_stick_symmetric

    Paramètres importants :
      sens : le dernier objet renvoyé par ton pipeline.
      delta_accounting : delta utilisé dans epsilon_expression_new.
      delta_hs : delta_target utilisé pour hockey-stick.

    Par défaut :
      delta_accounting = 1 / n
      delta_hs = 1 / n
    comme dans ton usage typique.
    """

    n = Xtr_t.shape[0]

    if delta_accounting is None:
        delta_accounting = 1.0 / n

    if delta_hs is None:
        delta_hs = 1.0 / n

    eta, m = _eta_m_like_pipeline(Xtr_t, lambd)

    if sigma1_grid is None:
        if sigma1_min is None:
            sigma1_min = sigma2 / 50.0
        if sigma1_max is None:
            sigma1_max = sigma2 * 10.0

        if log_x:
            sigma1_grid = np.geomspace(sigma1_min, sigma1_max, n_grid)
        else:
            sigma1_grid = np.linspace(sigma1_min, sigma1_max, n_grid)
    else:
        sigma1_grid = np.asarray(sigma1_grid, dtype=float)

    eps_shifted = []
    eps_hs = []
    hs_failures = []

    for sigma1 in sigma1_grid:
        sigma1 = float(sigma1)

        # 1) Epsilon shifted interpolation / train Langevin accounting
        eps_acc = epsilon_expression_new(
            T,
            K,
            np.ones(T) * sigma1,
            float(sigma2),
            eta,
            m,
            delta_accounting,
            sens,
        )
        eps_shifted.append(float(eps_acc))

        # 2) Epsilon hockey-stick exact sur les lois finales
        try:
            mean_P, Sigma_P, mean_Q, Sigma_Q = exact_final_gaussian_laws(
                X=Xtr_t,
                Y=Ytr_t,
                i=index,
                lambd=lambd,
                sigma1=sigma1,
                sigma2=float(sigma2),
                T=T,
                K=K,
                eta=eta,
            )

            if hs_mode == "one_sided":
                eps_hs_sigma, _ = epsilon_hockey_stick_one_sided(
                    mean_P,
                    Sigma_P,
                    mean_Q,
                    Sigma_Q,
                    delta_target=delta_hs,
                )

            elif hs_mode == "symmetric":
                hs_res = epsilon_hockey_stick_symmetric(
                    mean_P,
                    Sigma_P,
                    mean_Q,
                    Sigma_Q,
                    delta_target=delta_hs,
                )
                eps_hs_sigma = hs_res["epsilon_symmetric"]

            else:
                raise ValueError("hs_mode must be 'one_sided' or 'symmetric'.")

            eps_hs.append(float(eps_hs_sigma))

        except Exception as e:
            eps_hs.append(np.nan)
            hs_failures.append((sigma1, repr(e)))

    eps_shifted_arr = np.asarray(eps_shifted, dtype=float)
    eps_hs_arr = np.asarray(eps_hs, dtype=float)

    df = pd.DataFrame({
        "sigma1": sigma1_grid,
        "sigma2_fixed": float(sigma2),
        "epsilon_shifted_interpolation": eps_shifted_arr,
        "epsilon_hockey_stick": eps_hs_arr,
        "ratio_shifted_over_hs": eps_shifted_arr / eps_hs_arr,
    })

    plt.figure(figsize=(7.5, 4.5))

    if log_y:
        plt.yscale("log")

    plt.plot(
        df["sigma1"],
        df["epsilon_shifted_interpolation"],
        marker="o",
        label=fr"shifted interpolation, $\delta={delta_accounting:.2e}$",
    )

    plt.plot(
        df["sigma1"],
        df["epsilon_hockey_stick"],
        marker="s",
        label=fr"hockey-stick {hs_mode}, $\delta={delta_hs:.2e}$",
    )

    if log_x:
        plt.xscale("log")

    plt.xlabel(r"$\sigma_1$")
    plt.ylabel(r"$\varepsilon$")
    plt.title(
        title
        if title is not None
        else fr"$\varepsilon$ vs $\sigma_1$, index={index}, T={T}, K={K}, $\lambda={lambd}, \sigma_2={sigma2}$"
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

    if len(hs_failures) > 0:
        print("Certaines valeurs hockey-stick ont échoué numériquement :")
        for s1, err in hs_failures[:5]:
            print(f"  sigma1={s1:.4e} -> {err}")
        if len(hs_failures) > 5:
            print(f"  ... et {len(hs_failures) - 5} autres.")

    if return_df:
        return df
