import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Half‑Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser. The algorithm alternates between a denoising
    step (via the EDM prior) and a data‑consistency sub‑problem solved by
    preconditioned conjugate gradient (PCG). The noise level is geometrically reduced
    from an initial high value down to the network's minimum sigma, driving the
    reconstruction from coarse to fine details.

    Parameters
    ----------
    (as described in the problem statement)

    Returns
    -------
    dict with key 'recon' containing the reconstructed image of shape (1,2,320,320).
    """
    # ------------------------------------------------------------------
    # 1. Extract arguments and prepare persistent objects
    # ------------------------------------------------------------------
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity maps: shape (1, C, 320, 320), complex
    maps = forward_op.maps
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)          # (1,1,320,320)

    # Sampling mask – convert to float to avoid dtype issues
    mask = forward_op.mask.float()                                 # (1,1,320,320)
    mean_mask = mask.mean().item()

    # Support mask: region where coil maps are non‑zero
    support = (maps_sq > 1e-4).float()                             # (1,1,320,320)
    support = support.expand(-1, 2, -1, -1)                        # (1,2,320,320)

    # Zero observation used to compute A^H A (via gradient)
    obs_zero = torch.zeros_like(observation)

    # ------------------------------------------------------------------
    # 2. Hyper‑parameters and noise schedule
    # ------------------------------------------------------------------
    n_outer = 10                          # number of HQS iterations
    sigma_max = 0.8                       # starting noise level (≤ net.sigma_max)
    sigma_min = net.sigma_min             # ~0.02

    # Geometric schedule from sigma_max down to sigma_min
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** (
        torch.linspace(0.0, 1.0, n_outer, device=device)
    )
    sigma_sched = torch.clamp(sigma_sched, min=sigma_min, max=sigma_max)

    # Regularisation strength β = 1/σ²
    beta_sched = 1.0 / (sigma_sched ** 2)

    # ------------------------------------------------------------------
    # 3. Helper: diagonal preconditioner (approximation of A^H A + βI)
    # ------------------------------------------------------------------
    def make_preconditioner(beta):
        # diag(A^H A) ≈ mean_mask · Σ_c |S_c|²
        diag = mean_mask * maps_sq + beta
        return 1.0 / (diag + 1e-8)        # (1,1,320,320)

    # ------------------------------------------------------------------
    # 4. Helper: sparse operator A^H A + βI
    # ------------------------------------------------------------------
    def A_operator(v, beta):
        # A^H A(v) = grad(||A(v)||^2)/2
        with torch.no_grad():
            grad = forward_op.gradient(v, obs_zero)   # 2 * A^H A(v)
            AhA_v = grad / 2.0
        return AhA_v + beta * v

    # ------------------------------------------------------------------
    # 5. Helper: Preconditioned Conjugate Gradient (PCG) solver
    # ------------------------------------------------------------------
    def pcg_solve(x_init, rhs, beta, max_iter=10, tol=1e-6):
        """
        Solve (A^H A + β I) x = rhs using PCG with diagonal preconditioner.
        """
        precond = make_preconditioner(beta)

        x = x_init.clone()
        with torch.no_grad():
            r = rhs - A_operator(x, beta)
            z = precond * r
            p = z.clone()
            rz = torch.sum(r * z).item()

            for _ in range(max_iter):
                Ap = A_operator(p, beta)
                alpha = rz / (torch.sum(p * Ap).item() + 1e-12)
                x = x + alpha * p
                r_new = r - alpha * Ap

                # Early stopping if residual is small
                if torch.norm(r_new).item() < tol:
                    break

                z_new = precond * r_new
                rz_new = torch.sum(r_new * z_new).item()
                beta_cg = rz_new / (rz + 1e-12)
                p = z_new + beta_cg * p
                r = r_new
                z = z_new
                rz = rz_new

        return x

    # ------------------------------------------------------------------
    # 6. Main HQS loop
    # ------------------------------------------------------------------
    x = mvue.clone()          # initial reconstruction

    for i in range(n_outer):
        sigma_val = sigma_sched[i].item()
        sigma_t   = sigma_sched[i:i+1]   # shape (1,) for denoiser
        beta_val  = beta_sched[i].item()

        # --- Denoising step (proximal step w.r.t. prior) ---
        with torch.no_grad():
            z = net(x, sigma_t)

        # --- Data‑consistency step (quadratic sub‑problem) ---
        rhs = mvue + beta_val * z
        x = pcg_solve(x, rhs, beta_val, max_iter=10, tol=1e-6)

    # ------------------------------------------------------------------
    # 7. Post‑processing: mask out regions outside coil support
    # ------------------------------------------------------------------
    recon = x * support

    return {'recon': recon}