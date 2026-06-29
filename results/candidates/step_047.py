import torch
from math import sqrt

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using Plug-and-Play ADMM with a
    pretrained diffusion denoiser.

    The algorithm alternates between solving a data-consistency subproblem (via
    conjugate gradient) and a denoising step that uses the EDM prior. The noise
    level is decreased geometrically, allowing the reconstruction to transition
    from coarse features to fine details. The ADMM auxiliary variable helps to
    enforce consistency between the two subproblems.

    Parameters
    ----------
    observation : torch.Tensor
        Undersampled multi-coil k-space measurements (used through forward_op).
    forward_op : MultiCoilMRI
        Forward encoding operator.
    mvue : torch.Tensor
        Zero-filled adjoint estimate A^H y, shape (1,2,320,320).
    net : callable
        Pretrained diffusion denoiser D(x, sigma), with sigma in [sigma_min, sigma_max].
    device : torch.device
        CUDA device.

    Returns
    -------
    dict
        Dictionary with key 'recon' containing the reconstructed image,
        shape (1,2,320,320), real/imaginary split.
    """
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Precompute coil sensitivity support mask
    maps = forward_op.maps                         # complex (1, C, 320, 320)
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)   # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float().expand(-1, 2, -1, -1)  # (1, 2, 320, 320)

    # Hyperparameters
    N_outer = 30                     # number of ADMM iterations
    sigma_max = 0.8                  # starting noise level
    sigma_min = net.sigma_min        # ≈ 0.02
    mu = 1.0                        # ADMM penalty parameter (fixed)
    cg_iter = 15                    # number of CG iterations per data subproblem
    cg_tol = 1e-6                   # relative tolerance for CG

    # Geometric noise schedule
    t = torch.linspace(0.0, 1.0, N_outer, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t

    # Auxiliary variables
    x = mvue.clone()
    v = x.clone()
    u = torch.zeros_like(x)

    # Precompute zero observation for gradient calls
    zero_obs = torch.zeros_like(observation)

    # Helper function to apply A^H A (without the 2 factor)
    def AHA(p):
        # gradient(p, zero_obs) = 2 * A^H A p, so we divide by 2
        return 0.5 * forward_op.gradient(p, zero_obs)

    # Conjugate gradient solver for (A^H A + mu*I) x = b
    def cg_solve(b, initial_guess, max_iters, tol):
        x_cg = initial_guess.clone().detach()
        r = b - (AHA(x_cg) + mu * x_cg)
        p = r.clone()
        rsold = (r * r).sum()
        for it in range(max_iters):
            Ap = AHA(p) + mu * p
            alpha = rsold / (p * Ap).sum()
            x_cg = x_cg + alpha * p
            r = r - alpha * Ap
            rsnew = (r * r).sum()
            if rsnew.sqrt() < tol * b.norm():
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew
        return x_cg

    with torch.no_grad():
        for i in range(N_outer):
            sigma_t = sigma_sched[i:i+1]   # shape (1,)

            # ---- Data-consistency subproblem (x update) ----
            # Solve (A^H A + mu I) x = A^H y + mu*(v - u)
            b = mvue + mu * (v - u)
            x = cg_solve(b, x, cg_iter, cg_tol)
            x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

            # ---- Prior (denoising) subproblem (v update) ----
            v = net(x + u, sigma_t)
            v = torch.nan_to_num(v, nan=0.0, posinf=1e6, neginf=-1e6)

            # ---- Dual update (u) ----
            u = u + (x - v)

    # ---- Final data-consistency refinement (no prior) ----
    # Solve (A^H A + beta I) x = A^H y with very small beta for strict consistency
    beta = 1e-3
    b_ref = mvue
    # Use the current x as warm start
    def AHA_beta(p):
        return AHA(p) + beta * p
    # Re-run CG with a few iterations
    x_ref = x.clone()
    r = b_ref - (AHA_beta(x_ref))
    p = r.clone()
    rsold = (r * r).sum()
    for _ in range(30):  # additional CG iterations
        Ap = AHA_beta(p)
        alpha = rsold / (p * Ap).sum()
        x_ref = x_ref + alpha * p
        r = r - alpha * Ap
        rsnew = (r * r).sum()
        if rsnew.sqrt() < 1e-7 * b_ref.norm():
            break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    x = x_ref

    # Enforce support (outside coil sensitivity region is unconstrained)
    recon = x * support

    return {"recon": recon}