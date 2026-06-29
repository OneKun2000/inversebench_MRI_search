import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Plug‑and‑Play ADMM (PnP‑ADMM)
    with a pretrained diffusion denoiser as the proximal operator.

    The algorithm alternates between:
      1. Data‑consistency: solve (A^H A + ρ I)x = A^H y + ρ(z - u) via CG.
      2. Denoising:      z = D(x + u, σ), where σ = √(λ/ρ).
      3. Dual update:    u = u + (x - z).

    A geometric schedule of σ (from 1.0 down to net.sigma_min) is used,
    and λ = σ² ρ so that the denoiser sees a progressively smaller noise level.
    This formulation differs from half‑quadratic splitting by the presence of the
    Lagrange multiplier u, which improves stability and convergence.
    """
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    obs         = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask (region where maps are non‑zero)
    maps    = forward_op.maps                          # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)
    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    rho = 0.1                      # ADMM penalty parameter (fixed)
    n_sigma = 15                   # number of noise levels
    inner_admm = 3                 # ADMM iterations per noise level
    cg_iters = 10                  # conjugate gradient iterations

    # Sigma schedule: geometric from 1.0 down to net.sigma_min
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)   # decreasing order

    # ------------------------------------------------------------------
    # Initialise
    # ------------------------------------------------------------------
    x = mvue.clone().to(device)
    z = mvue.clone().to(device)
    u = torch.zeros_like(x)

    # ------------------------------------------------------------------
    # CG solver for the x‑update:  (A^H A + ρ I) x = b
    #   where b = A^H y + ρ (z - u)   (A^H y = mvue)
    # ------------------------------------------------------------------
    def cg_solve(b, x0, rho):
        x = x0.clone()
        r = b - (forward_op.gradient(x, obs) + mvue + rho * x)
        p = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())
        for _ in range(cg_iters):
            Ap = forward_op.gradient(p, obs) + mvue + rho * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 0:
                break
            alpha = r_dot / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            new_r_dot = torch.dot(r.flatten(), r.flatten())
            if new_r_dot < 1e-6:
                break
            beta_cg = new_r_dot / r_dot
            p = r + beta_cg * p
            r_dot = new_r_dot
        return x

    # ------------------------------------------------------------------
    # Main PnP‑ADMM loop over decreasing noise levels
    # ------------------------------------------------------------------
    sigma_tensor = torch.as_tensor(1.0, device=device)
    for sigma in sigma_list:
        sigma_tensor.fill_(sigma)
        # λ = σ² ρ so that the denoising operating point matches the schedule
        # (the denoiser sees a noise level of σ)
        for _ in range(inner_admm):
            # 1. Data‑consistency (x‑update)
            rhs = mvue + rho * (z - u)
            x = cg_solve(rhs, x, rho)

            # 2. Prior (denoising / z‑update)
            v = x + u
            with torch.no_grad():
                z = net(v, sigma_tensor)
            z = z * support       # enforce coil sensitivity support

            # 3. Dual update
            u = u + (x - z)

    # ------------------------------------------------------------------
    # Final refinement: one more CG step with the last z and u
    # ------------------------------------------------------------------
    # (No additional denoising to avoid extra cost; the prior has been applied)
    x = cg_solve(mvue + rho * (z - u), x, rho)

    # Apply support mask one final time
    x = x * support

    return {'recon': x}