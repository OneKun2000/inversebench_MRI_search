import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using a Plug‑and‑Play Half‑Quadratic
    Splitting (HQS) algorithm with a pretrained diffusion denoiser as the regulariser.
    The method alternates between a denoising step (diffusion model) and a data‑consistency
    step solved by preconditioned conjugate gradient (PCG).  A geometric noise‑level
    schedule drives the reconstruction from a coarse to a fine estimate.

    Parameters
    ----------
    observation : torch.Tensor
        Undersampled multi‑coil k‑space data y = A(x_true).  Shape and layout are
        compatible with `forward_op.forward`.
    forward_op : MultiCoilMRI
        Forward operator providing `forward`, `loss`, `gradient`, `mask`, `maps`,
        `fft`/`ifft`, and `device`.
    mvue : torch.Tensor
        Zero‑filled adjoint estimate A^H y, shape (1,2,320,320).
    net : callable
        Pretrained EDM denoiser `D(x_noisy, sigma)`, frozen and returning the
        minimum‑mean‑square estimate of the clean image.
    device : str (optional, default "cuda:0")
        CUDA device identifier.

    Returns
    -------
    dict
        Dictionary with key 'recon' containing the reconstruction tensor of shape
        (1,2,320,320) on the specified device.
    """
    # ------------------------------------------------------------------ #
    # 1. Extract arguments and set up persistent objects                  #
    # ------------------------------------------------------------------ #
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Zero observation used to compute A^H A(x) via the gradient
    obs_zero = torch.zeros_like(observation)

    # Coil sensitivity maps: shape (1, C, 320, 320), complex-valued
    maps = forward_op.maps
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1,1,320,320)

    # Sampling mask: binary, shape (1,1,320,320) (or compatible)
    mask = forward_op.mask
    mean_mask = mask.mean().item()  # average sampling rate

    # Support mask (region where coil maps are non‑zero) for post‑processing
    support = (maps_sq > 1e-4).float()          # (1,1,320,320)
    support = support.expand(-1, 2, -1, -1)    # (1,2,320,320)

    # ------------------------------------------------------------------ #
    # 2. Hyper‑parameters and noise schedule                              #
    # ------------------------------------------------------------------ #
    n_outer = 20               # number of HQS iterations
    sigma_max = 1.0            # starting noise level (≤ net.sigma_max)
    sigma_min = net.sigma_min  # ~0.02

    # Geometric schedule from sigma_max down to sigma_min
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** (
        torch.linspace(0, 1, n_outer, device=device)
    )
    sigma_sched = torch.clamp(sigma_sched, min=sigma_min, max=sigma_max)

    # Regularisation strength β = 1/σ² (see HQS derivation)
    # Pre‑compute for each sigma to avoid repeated square
    beta_sched = 1.0 / (sigma_sched ** 2)

    # ------------------------------------------------------------------ #
    # 3. Helper: diagonal preconditioner for PCG                         #
    # ------------------------------------------------------------------ #
    def make_preconditioner(beta):
        # Diagonal approximation of A^H A + β I:
        #   diag(A^H A) ≈ mean_mask · Σ_c |S_c|²
        diag = mean_mask * maps_sq + beta
        return 1.0 / (diag + 1e-8)   # (1,1,320,320)

    # ------------------------------------------------------------------ #
    # 4. Helper: PCG solver                                             #
    # ------------------------------------------------------------------ #
    def pcg_solve(x_init, b, beta, max_iter=15, tol=1e-6):
        """
        Solve (A^H A + β I) x = b using preconditioned conjugate gradient.
        A^H A is computed via forward_op.gradient(x, obs_zero) / 2.
        """
        # Operator A^H A + β I
        def A_func(v):
            with torch.no_grad():
                grad = forward_op.gradient(v, obs_zero)  # = 2 A^H A(v)
                return grad / 2.0 + beta * v

        # Preconditioner (diagonal)
        precond = make_preconditioner(beta)

        x = x_init.clone()
        with torch.no_grad():
            r = b - A_func(x)
            z = precond * r
            p = z.clone()
            rz = torch.sum(r * z).item()

            for _ in range(max_iter):
                Ap = A_func(p)
                alpha = rz / (torch.sum(p * Ap).item() + 1e-12)
                x = x + alpha * p
                r_new = r - alpha * Ap

                # Check convergence (L2 norm of residual)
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

    # ------------------------------------------------------------------ #
    # 5. Main HQS loop                                                  #
    # ------------------------------------------------------------------ #
    x = mvue.clone()   # initialise with adjoint estimate

    for i in range(n_outer):
        sigma_val = sigma_sched[i].item()
        sigma_t = sigma_sched[i:i+1]  # shape (1,) for the denoiser
        beta_val = beta_sched[i].item()

        # --- Denoising step (proximal w.r.t. prior) ---
        with torch.no_grad():
            z = net(x, sigma_t)   # D(x, σ)

        # --- Data‑consistency step (solve quadratic sub‑problem) ---
        b = mvue + beta_val * z
        x = pcg_solve(x, b, beta_val, max_iter=15, tol=1e-6)

    # ------------------------------------------------------------------ #
    # 6. Post‑processing: mask out regions outside coil support          #
    # ------------------------------------------------------------------ #
    recon = x * support

    return {'recon': recon}