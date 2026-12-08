from utils import *

###### BATCH — VERSION FINALE ######

# ============================================================
# 0) Fixed-order batching (shuffle=False)
# ============================================================

def build_batches_fixed_order(n: int, batch_size: int):
    idx = torch.arange(n)
    return [idx[s:s + batch_size] for s in range(0, n, batch_size)]

def find_t_i(batches, i: int) -> int:
    i = int(i)
    for t, b in enumerate(batches, start=1):
        if (b == i).any():
            return t
    raise ValueError("Index i not found in any batch.")


# ============================================================
# 1) Batch ridge deterministic mean update (SUM loss)
# ============================================================

def batch_ridge_grad(theta, Xb, Yb, wb, lambd: float):
    R = Xb @ theta - Yb
    return Xb.T @ (wb[:, None] * R) + lambd * theta

def batch_task_grad(theta, Xb, Yb, wb, lambd: float, task: str = "regression"):
    R = task_residual(theta, Xb, Yb, task)
    return Xb.T @ (wb[:, None] * R) + lambd * theta

def apply_batch_mean_map(theta, Xb, Yb, wb, eta: float, lambd: float):
    return theta - eta * batch_ridge_grad(theta, Xb, Yb, wb, lambd)


# ============================================================
# 2) Batch Langevin step
# ============================================================

def langevin_step_weighted_batch(theta, Xb, Yb, wb, lambd, sigma, eta, task="regression"):
    grad = batch_task_grad(theta, Xb, Yb, wb, lambd, task=task)
    if float(sigma) == 0.0:
        return theta - eta * grad, grad
    noise = math.sqrt(2.0 * eta) * float(sigma) * torch.randn_like(theta)
    #noise = float(sigma) * torch.randn_like(theta)
    return theta - eta * grad + noise, grad


# ============================================================
# 3) Projected variance propagation
# ============================================================

def propagate_rows_through_batch_map(V_rows, Xb, wb, eta: float, lambd: float):
    if V_rows is None:
        return None
    VXt = V_rows @ Xb.T
    return V_rows - eta * ((VXt * wb[None, :]) @ Xb) - eta * lambd * V_rows

def update_projected_variance_after_step(V_rows, xi, Xb, wb, eta, lambd, sigma_sq):
    p = xi.numel()
    V_rows = propagate_rows_through_batch_map(V_rows, Xb, wb, eta, lambd)
    V_rows = xi.view(1, p).clone() if V_rows is None else torch.cat([V_rows, xi.view(1, p)], 0)
    q = (V_rows * V_rows).sum(dim=1)
    v_new = (2.0 * eta) * sigma_sq * q.sum()
    #v_new = sigma_sq * q.sum()
    return V_rows, v_new


# ============================================================
# 4) mu_i,k and v_i,k after batch t_i (ONE per big iter)
# ============================================================

def projected_mu_vi_at_ti(
    X, Y, weights, i: int,
    *, batch_size: int, eta: float, lambd: float,
    sigma_learn: float, T: int, theta0=None
):
    device, dtype = X.device, X.dtype
    X = torch.as_tensor(X, device=device, dtype=dtype)
    Y = torch.as_tensor(Y, device=device, dtype=dtype)
    weights = torch.as_tensor(weights, device=device, dtype=dtype)
    if Y.dim() == 1:
        Y = Y.unsqueeze(1)

    n, p = X.shape
    d = Y.shape[1]
    if theta0 is None:
        theta0 = torch.zeros(p, d, device=device, dtype=dtype)

    batches = build_batches_fixed_order(n, batch_size)
    M = len(batches)                 # = ceil(n/batch_size)
    t_i = find_t_i(batches, i)       # 1..M

    xi, yi = X[int(i)], Y[int(i)]
    m = theta0.clone()
    V_rows = None
    v_current = torch.zeros((), device=device, dtype=dtype)
    sigma_sq = float(sigma_learn) ** 2

    mu_hist = torch.empty((T, d), device=device, dtype=dtype)
    v_hist  = torch.empty((T,), device=device, dtype=dtype)

    if t_i == 1:
        mu_hist[0] = (xi @ m) - yi
        v_hist[0]  = v_current

    for k in range(int(T)):
        for t in range(1, M + 1):
            bidx = batches[t - 1]
            m = apply_batch_mean_map(m, X[bidx], Y[bidx], weights[bidx], eta, lambd)
            V_rows, v_current = update_projected_variance_after_step(
                V_rows, xi, X[bidx], weights[bidx], eta, lambd, sigma_sq
            )
            if t == t_i-1:
                mu_hist[k] = (xi @ m) - yi
                v_hist[k]  = v_current

            if t==M and t_i==1 and k!=T-1:
                mu_hist[k+1] = (xi @ m) - yi
                v_hist[k+1]  = v_current

    return mu_hist, v_hist, t_i, M


# ============================================================
# 5) Sensitivity bounds (ONE per big iter)
# ============================================================

def noncentral_chi_radius(mu_r_norm, var_s, delta_k, d):
    if var_s <= 1e-30:
        return mu_r_norm
    lam_sq = (mu_r_norm ** 2) / var_s
    q = ncx2.ppf(1.0 - delta_k, df=d, nc=lam_sq)
    return math.sqrt(var_s * q)

def sensitivity_bounds(mu_hist, v_hist, x_i_norm, eta, delta_s):
    mu_hist = torch.as_tensor(mu_hist)
    v_hist = torch.as_tensor(v_hist)
    T, d = mu_hist.shape
    delta_k = float(delta_s) / float(T)

    s = np.zeros(T, dtype=np.float64)
    for k in range(T):
        mu_norm = float(torch.linalg.vector_norm(mu_hist[k]).item())
        v = float(v_hist[k].item())
        R = noncentral_chi_radius(mu_norm, v, delta_k, d)
        s[k] = float(eta * x_i_norm * R)
    return s


# ============================================================
# 6) Contraction c_max over batches
# ============================================================

def batch_L(Xb, wb, lambd, task="regression", d_out=None):
    device = Xb.device
    if device.type == "mps":
        svals = torch.linalg.svdvals((torch.sqrt(wb)[:, None] * Xb).cpu()).to(device)
    else:
        svals = torch.linalg.svdvals(torch.sqrt(wb)[:, None] * Xb)
    factor = classification_smoothness_factor(d_out) if task == "classification" else 1.0
    Lb = factor * float((svals.max() ** 2).item()) + float(lambd)
    return Lb

def max_contraction_over_batches(X, weights, batch_size, lambd, task="regression", d_out=None):
    batches = build_batches_fixed_order(X.shape[0], batch_size)
    Lmax = 0.0
    m = lambd
    for b in batches:
        Lb = batch_L(X[b], weights[b], lambd, task=task, d_out=d_out)
        Lmax = max(Lmax, Lb)

    eta = 1.0 / Lmax  # fixed, conservative
    return eta


# ============================================================
# 7) Build sparse sensitivity vector over (T+K)*M small-steps
# ============================================================

def build_sparse_sens_steps(sens_big, T, K, M, t_i):
    """
    sens_steps length = (T+K)*M
    nonzero only at indices k*M + (t_i-1) for k=0..T-1
    """
    N = int(T) * int(M) + int(K)
    sens_steps = np.zeros(N, dtype=np.float64)
    off = int(t_i) - 1
    for k in range(int(T)):
        sens_steps[k * int(M) + off] = float(sens_big[k])
    return sens_steps


# ============================================================
# 8) Epsilon curve over ALL (T+K)*M small-steps
# ============================================================

def epsilon_curve_all_steps(
    *, T, K, M,
    sigma1, sigma2,
    eta, m_eff, delta,
    sens_steps
):
    T = int(T); K = int(K); M = int(M)
    N_learn = T * M
    N_unlearn = K
    N_total = N_learn + N_unlearn

    sens_steps = np.asarray(sens_steps, dtype=np.float64)
    if sens_steps.shape[0] < N_total:
        sens_steps = np.concatenate([sens_steps, np.zeros(N_total - sens_steps.shape[0])])

    eps = np.zeros(N_total, dtype=np.float64)

    # learning: undefined when sigma1=0.
    if float(sigma1) == 0.0:
        eps[1:min(N_learn + 1, N_total)] = np.nan
    else:
        for s in range(1, N_learn + 1):
            eps[s] = epsilon_expression_new(
                T=s, K=0,
                sigma_hist=np.ones(s, dtype=np.float64) * float(sigma1),
                sigma_new=0.0,
                eta=float(eta),
                m=float(m_eff), delta=float(delta),
                sens=sens_steps
            )

    # unlearning: epsilon_expression_new(T=N_learn, K=k, sigma_new=sigma2)
    sigma_hist = np.ones(N_learn, dtype=np.float64) * float(sigma1)
    for s in range(N_learn + 1, N_total):
        eps[s] = epsilon_expression_new(
            T=N_learn, K=s-N_learn,
            sigma_hist=sigma_hist,
            sigma_new=float(sigma2),
            eta=float(eta),
            m=float(m_eff), delta=float(delta),
            sens=sens_steps
        )
    return eps


# ============================================================
# 9) Main minibatch train/unlearn (sigma2 chosen inside)
# ============================================================

def train_langevin_minibatch(
    X, Y, weights, i,
    *,
    batch_size: int,
    T: int,
    K: int,
    lambd: float,
    sigma1: float,
    epsilon_max: float,
    delta: float,
    delta_s: float = None,
    sigma2: float = None,
    eta: float = None,
    theta0=None,
    task: str = "regression",     # "regression" -> rmse, "classification" -> accuracy
    display= True,
):
    device = X.device if torch.is_tensor(X) else (theta0.device if torch.is_tensor(theta0) else torch.device("cpu"))
    X = torch.as_tensor(X, device=device, dtype=torch.float32)
    Y = torch.as_tensor(Y, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
    if Y.dim() == 1:
        Y = Y.unsqueeze(1)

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

    batches = build_batches_fixed_order(n, batch_size)
    M = len(batches)                      # ceil(n/batch_size)
    t_i = find_t_i(batches, int(i))

    # ---- contraction to get c_max then m_eff so epsilon_expression_new uses c_max
    if eta is None:
        eta = max_contraction_over_batches(
            X, weights, batch_size, lambd, task=task, d_out=d
        )
    else:
        eta = float(eta)
    m_eff = lambd

    x_i_norm = float(torch.linalg.vector_norm(X[int(i)]).item())
    if task == "regression":
        # ---- analytic mu/v right BEFORE the batch containing i, once per big iter
        mu_hist, v_hist, t_i_check, M_check = projected_mu_vi_at_ti(
            X, Y, weights, int(i),
            batch_size=batch_size,
            eta=eta, lambd=lambd,
            sigma_learn=sigma1,
            T=T,
            theta0=theta0,
        )
        assert t_i_check == t_i and M_check == M
        sens_big = sensitivity_bounds(mu_hist, v_hist, x_i_norm, eta, delta_s)
    else:
        sens_big = np.zeros(int(T), dtype=np.float64)

    T_steps = int(T) * int(M)

    # ---- Build D\{i} once
    mask = torch.arange(n, device=device) != int(i)
    X_prime = X[mask]
    Y_prime = Y[mask]
    w_prime = weights[mask]

    # ---- metric helper
    def metric(theta, Xeval, Yeval):
        with torch.no_grad():
            if task == "classification":
                return float(classification_accuracy(theta, Xeval, Yeval))
            elif task == "regression":
                return float(rmse(theta, Xeval, Yeval))
            else:
                raise ValueError("task must be 'regression' or 'classification'")

    # ---- train + metric_curve at each small-step
    N_total = T_steps + K
    metric_curve = np.zeros(N_total, dtype=np.float64)

    theta = theta0.clone()

    # learning: evaluate on full D
    s = 0
    if display :
        print("Learning")
    for k in tqdm(range(int(T))) if display else range(int(T)):
        for t in range(1, M + 1):
            bidx = batches[t - 1]
            if task == "classification" and t == t_i:
                sens_big[k] = logistic_sensitivity_value(
                    theta, X[int(i)], Y[int(i)], weights[int(i)], eta, x_i_norm
                )
            theta, _ = langevin_step_weighted_batch(
                theta, X[bidx], Y[bidx], weights[bidx], lambd, sigma1, eta, task=task
            )
            metric_curve[s] = metric(theta, X, Y)
            s += 1
    theta_learned = theta.clone()

    # ---- sparse sens over small-steps
    sens_steps = build_sparse_sens_steps(sens_big, T, K, M, t_i)

    # ---- choose sigma2 on small-step timeline
    if sigma2 is None:
        sigma_hist = np.ones(T_steps, dtype=np.float64) * float(sigma1)
        if float(sigma1) != 0.0:
            eps_same = epsilon_expression_new(
                T=T_steps, K=K,
                sigma_hist=sigma_hist,
                sigma_new=float(sigma1),
                eta=float(eta),
                m=float(m_eff), delta=float(delta),
                sens=sens_steps
            )
        else:
            eps_same = float("inf")
        if eps_same <= float(epsilon_max):
            sigma2 = float(sigma1)
        else:
            sigma2 = search_sigma_fast(
                target_K=K,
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

    # ---- epsilon curve over all small-steps
    eps_curve = epsilon_curve_all_steps(
        T=T, K=K, M=M,
        sigma1=sigma1, sigma2=sigma2,
        eta=float(eta),
        m_eff=m_eff, delta=delta,
        sens_steps=sens_steps
    )

    # if display :
    #     print("Unlearning")
    # # unlearning: evaluate on D\{i}
    # for k in tqdm(range(int(K))) if display else range(int(K)):
    #     for t in range(1, M + 1):
    #         bidx = batches[t - 1]
    #         if t == t_i:
    #             bidx = bidx[bidx != int(i)]
    #         theta, _ = langevin_step_weighted_batch(theta, X[bidx], Y[bidx], weights[bidx], lambd, sigma2, eta)
    #         metric_curve[s] = metric(theta, X_prime, Y_prime)
    #         s += 1

    # ----------------------------
    # Phase unlearning
    # ----------------------------

    # nombre d'époques complètes + éventuellement une fraction
    full_epochs = K // M
    rem_steps = K % M

    for epoch in range(full_epochs):
        for t, bidx in enumerate(batches, start=1):
            if t == t_i:
                bidx = bidx[bidx != int(i)]
                if bidx.numel() == 0:
                    continue
            theta, _ = langevin_step_weighted_batch(
                theta, X[bidx], Y[bidx], weights[bidx], lambd, sigma2, eta, task=task
            )
            metric_curve[s] = metric(theta, X_prime, Y_prime)
            s += 1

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
            metric_curve[s] = metric(theta, X_prime, Y_prime)
            s += 1

    if display:
        print("Finish")

    theta_unlearned = theta.clone()

    return {
        "eta": eta,
        "theta_learned": theta_learned,
        "theta_unlearned": theta_unlearned,
       "sens_big": sens_big,
        "sens_steps": sens_steps,
        "epsilon_curve": eps_curve,
        "metric_curve": metric_curve,   # ✅ one value per small-step
        "sigma2": float(sigma2),
        "t_i": int(t_i),
        "M": int(M),
        "c": float(1 - m_eff * eta),
        "m_eff": float(m_eff),
    }


# ============================================================
# 10) Pipeline (wrapper) — requested
# ============================================================


def pipeline_batch(
    lam_omit, Xtr_t, Ytr_t, sigma_1_omit, index,
    T_opt, K_opt, delta, delta_s=None, device=None, epsilon_max=None,
    batch_size: int = None,
    sigma_2_omit=None,
    eta=None,
    display=True,
    task="regression",
):
    if (
        batch_size is None
        and epsilon_max is not None
        and device is not None
        and delta_s is not None
        and not isinstance(delta_s, (int, float, np.number))
    ):
        batch_size = epsilon_max
        epsilon_max = device
        device = delta_s
        delta_s = None
    elif (
        epsilon_max is None
        and device is not None
        and delta_s is not None
        and not isinstance(delta_s, (int, float, np.number))
    ):
        epsilon_max = device
        device = delta_s
        delta_s = None
    if device is None or epsilon_max is None or batch_size is None:
        raise ValueError("pipeline_batch requires device, epsilon_max, and batch_size.")
    Xtr_t = torch.as_tensor(Xtr_t, device=device, dtype=torch.float32)
    Ytr_t = torch.as_tensor(Ytr_t, device=device, dtype=torch.float32)
    if Ytr_t.dim() == 1:
        Ytr_t = Ytr_t.unsqueeze(1)

    n, p = Xtr_t.shape
    d = Ytr_t.shape[1]
    delta, delta_s = resolve_delta_allocation(delta, sigma_1_omit, delta_s)
    weights = torch.ones(n, device=device, dtype=torch.float32)
    theta0 = torch.zeros(p, d, device=device, dtype=torch.float32)

    out = train_langevin_minibatch(
        Xtr_t, Ytr_t, weights, int(index),
        batch_size=int(batch_size),
        T=int(T_opt),
        K=int(K_opt),
        lambd=float(lam_omit),
        sigma1=float(sigma_1_omit),
        epsilon_max=float(epsilon_max),
        delta=float(delta),
        delta_s=float(delta_s),
        sigma2=None if sigma_2_omit is None else float(sigma_2_omit),
        eta=None if eta is None else float(eta),
        theta0=theta0,
        task=task,
        display=display,
    )

    if display:
        print(f"[batch pipeline] n={n}, p={p}, d={d}, batch_size={batch_size}, M={out['M']} (ceil(n/b))")
        print(f"t_i={out['t_i']}")
        print(f"eta={out['eta']:.4e}, c={out['c']:.6f} => m_eff={out['m_eff']:.4e}")
        print(f"sigma1={float(sigma_1_omit)}, sigma2={out['sigma2']}")
        #print(f"epsilon_curve length={len(out['epsilon_curve'])} = (T+K)*M = {(T_opt+K_opt)*out['M']}")
        print(f"epsilon_curve length={len(out['epsilon_curve'])} = T*M + K = {(T_opt)*out['M'] + K_opt}")
        print(f"metric_curve length={len(out['metric_curve'])} (one per small-step)")
        print(f"sens_steps nnz={int(np.count_nonzero(out['sens_steps']))} (should be T={T_opt})")

    out.update({"n": int(n), "p": int(p), "d": int(d)})
    return out
