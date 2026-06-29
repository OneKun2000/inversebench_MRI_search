import torch

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using Half-Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser. The data-consistency sub-problem is solved
    by Conjugate Gradient (CG). Noise level is decreased geometrically.

    Parameters
    ----------
    observation : torch.Tensor
        Undersampled multi-coil k-space, shape (1, C, H, W, complex? ) – used via forward_op.
    forward_op : MultiCoilMRI
        Forward operator with methods forward, gradient, loss, mask, maps.
    mvue : torch.Tensor
        Zero-filled adjoint estimate, shape (1, 2, 320, 320).
    net : callable
        Pretrained EDM denoiser, callable as net(x, sigma).
    device : torch.device or str
        Device for all tensors.

    Returns
    -------
    dict
        Dictionary with key 'recon' containing reconstructed image, shape (1,2,320,320).
    """
    # ----------------------------------------------------------------------
    # 1. Extract input arguments
    # ----------------------------------------------------------------------
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', torch.device('cuda:0'))

    # Coil sensitivity map magnitude (used only for support masking later)
    maps = forward_op.maps                          # complex, shape (1, C, 320, 320)
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)   # (1, 1, 320, 320)
    support = (maps_sq > 1e-4).float().expand(-1, 2, -1, -1)   # (1, 2, 320, 320)

    # Zero observation for computing A^H A(v) via gradient
    obs_zero = torch.zeros_like(observation)

    # ----------------------------------------------------------------------
    # 2. Hyper-parameters and noise schedule
    # ----------------------------------------------------------------------
    n_outer = 30                     # number of HQS iterations
    sigma_max = 0.5                  # initial noise level (<= net.sigma_max ~100)
    sigma_min = net.sigma_min        # ≈ 0.02
    # geometric schedule from sigma_max down to sigma_min
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** (
        torch.linspace(0.0, 1.0, n_outer, device=device)
    )
    sigma_sched = torch.clamp(sigma_sched, min=sigma_min, max=sigma_max)

    # ----------------------------------------------------------------------
    # 3. Helper: linear operator M(v) = A^H A(v) + beta * v
    # ----------------------------------------------------------------------
    def M_operator(v, beta):
        # forward_op.gradient(v, obs_zero) = 2 * A^H A(v)
        with torch.no_grad():
            grad = forward_op.gradient(v, obs_zero)
            AhA_v = grad / 2.0
        return AhA_v + beta * v

    # ----------------------------------------------------------------------
    # 4. Conjugate Gradient solver (plain, no preconditioner)
    # ----------------------------------------------------------------------
    def cg_solve(b, x0, beta, max_iter=10, tol=1e-5):
        """
        Solve (A^H A + beta I) x = b using CG, with x0 as initial guess.
        Returns x of same shape as b.
        """
        x = x0.clone()
        r = b - M_operator(x, beta)
        p = r.clone()
        rsold = torch.sum(r * r).item()
        for _ in range(max_iter):
            Ap = M_operator(p, beta)
            alpha = rsold / (torch.sum(p * Ap).item() + 1e-12)
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.sum(r * r).item()
            if rsnew < tol:
                break
            p = r + (rsnew / (rsold + 1e-12)) * p
            rsold = rsnew
        return x

    # ----------------------------------------------------------------------
    # 5. Main HQS loop
    # ----------------------------------------------------------------------
    x = mvue.clone()          # initial reconstruction

    for i in range(n_outer):
        sigma_val = sigma_sched[i].item()
        sigma_t   = sigma_sched[i:i+1]          # shape (1,) for denoiser
        beta_val  = 1.0 / (sigma_val ** 2)      # regularization strength

        # --- Denoising step (prior) ---
        with torch.no_grad():
            z = net(x, sigma_t)                 # denoiser output
            # Clamp to prevent extreme values propagating to CG
            z = torch.clamp(z, -100.0, 100.0)

        # --- Data-consistency step: solve (A^HA + beta I) x = A^H y + beta z ---
        b = mvue + beta_val * z
        x = cg_solve(b, x, beta_val, max_iter=10, tol=1e-5)
        # Clamp after update to avoid NaNs
        x = torch.clamp(x, -100.0, 100.0)

    # ----------------------------------------------------------------------
    # 6. Final support masking (outside coil sensitivity)
    # ----------------------------------------------------------------------
    recon = x * support

    return {'recon': recon}