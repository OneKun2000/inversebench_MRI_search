import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using ADMM with a pretrained diffusion denoiser.
    ADMM provides a robust alternative to half-quadratic splitting by introducing a Lagrange
    multiplier, leading to improved convergence and reconstruction quality.
    """
    # Extract inputs
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support mask
    maps = forward_op.maps
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ------------------------------------------------------------------
    # Constants / hyperparameters
    # ------------------------------------------------------------------
    lam = 0.1                    # Regularization strength
    sigma_min = net.sigma_min     # typically 0.02
    sigma_max = 1.0              # upper noise level (aliasing level of mvue)
    n_sigma = 15                 # number of noise levels
    admm_iters = 5               # ADMM iterations per sigma level
    cg_iters = 10                # CG iterations per x update

    # Noise level schedule (geometric decreasing)
    sigma_list = torch.logspace(
        math.log10(sigma_min), math.log10(sigma_max), n_sigma, device=device
    ).flip(0)   # decreasing order

    # Initialize
    x = mvue.clone().to(device)   # reconstruction iterate
    z = x.clone()                 # auxiliary variable (denoised)
    u = torch.zeros_like(x)       # Lagrange multiplier

    # ------------------------------------------------------------------
    # Helper: CG solver for (A^HA + ρI) x = A^Hy + ρ(z - u)
    # ------------------------------------------------------------------
    def cg_solve(rhs, rho, x_init, max_iters=cg_iters):
        # rhs = mvue + rho*(z - u)
        x = x_init.clone()
        r = rhs - (forward_op.gradient(x, obs) + mvue + rho * x)
        p = r.clone()
        rdot = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iters):
            Ap = forward_op.gradient(p, obs) + mvue + rho * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 0:
                break
            alpha = rdot / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rdot_new = torch.dot(r.flatten(), r.flatten())
            if rdot_new < 1e-8:
                break
            beta_cg = rdot_new / rdot
            p = r + beta_cg * p
            rdot = rdot_new
        return x

    # ------------------------------------------------------------------
    # Main ADMM loop over noise levels
    # ------------------------------------------------------------------
    for sigma in sigma_list:
        rho = lam / (sigma * sigma)   # penalty parameter
        for _ in range(admm_iters):
            # ---- x update: data consistency subproblem ----
            rhs = mvue + rho * (z - u)
            x = cg_solve(rhs, rho, x)

            # ---- z update: denoising (diffusion prior) ----
            with torch.no_grad():
                z = net(x + u, sigma)
            z = z * support   # enforce coil support

            # ---- u update ----
            u = u + (x - z)

    # ------------------------------------------------------------------
    # Final refinement at smallest sigma (one more ADMM step)
    # ------------------------------------------------------------------
    sigma_final = sigma_list[-1].clone() if sigma_list.numel() > 0 else torch.tensor(sigma_min, device=device)
    rho_final = lam / (sigma_final * sigma_final)
    with torch.no_grad():
        z = net(x + u, sigma_final)
    z = z * support
    rhs = mvue + rho_final * (z - u)
    x = cg_solve(rhs, rho_final, x, max_iters=cg_iters)
    u = u + (x - z)

    # Final support mask
    x = x * support

    return {'recon': x}