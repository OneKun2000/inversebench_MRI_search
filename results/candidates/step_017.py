import torch
import numpy as np

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract inputs
    observation = kwargs['observation']          # (1,2,320,320)
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')
    # ------------------------------------------------------------------
    # Algorithmic parameters
    num_outer   = 10                             # number of σ steps
    sigma_start = 20.0
    sigma_end   = denoiser.sigma_min             # typically 0.02
    cg_iters    = 10                             # CG solver iterations per outer step
    # ------------------------------------------------------------------
    # σ schedule (log‑spaced, decreasing)
    sigmas = torch.logspace(np.log10(sigma_start),
                            np.log10(sigma_end),
                            steps=num_outer,
                            device=device)
    # ------------------------------------------------------------------
    # Initialise primal and dual variables
    z = mvue.clone().detach()                    # current primal estimate
    u = torch.zeros_like(z)                      # scaled Lagrange multiplier
    # ------------------------------------------------------------------
    # Pre‑compute A^H y (constant over iterations)
    with torch.no_grad():
        zero_img = torch.zeros_like(z)
        grad0    = forward_op.gradient(zero_img, observation)   # = -2 A^H y
        Ah_y     = -0.5 * grad0                                 # = A^H y
    # ------------------------------------------------------------------
    # Operator T(x) = (A^H A + μ I) x
    def T(x, mu):
        with torch.no_grad():
            grad = forward_op.gradient(x, torch.zeros_like(observation))
            return 0.5 * grad + mu * x
    # ------------------------------------------------------------------
    # Conjugate gradient solver
    def cg_solve(T_op, b, x0, mu, max_iter=cg_iters, tol=1e-5):
        x = x0.clone().detach()
        r = b - T_op(x, mu)
        p = r.clone()
        rsq = torch.sum(r ** 2)
        rsq_init = rsq
        for _ in range(max_iter):
            Ap = T_op(p, mu)
            alpha = rsq / torch.sum(p * Ap)
            x = x + alpha * p
            r = r - alpha * Ap
            rsq_new = torch.sum(r ** 2)
            if rsq_new < tol * rsq_init:
                break
            beta = rsq_new / rsq
            p = r + beta * p
            rsq = rsq_new
        return x
    # ------------------------------------------------------------------
    # Main ADMM loop with continuation on σ
    for sigma in sigmas:
        # ADMM penalty parameter
        mu = 1.0 / (sigma ** 2)
        # 1) Solve for x: (A^H A + μ I) x = A^H y + μ (z - u)
        b = Ah_y + mu * (z - u)
        x = cg_solve(T, b, x0=z, mu=mu)
        # 2) Update scaled Lagrange multiplier
        u = u + (x - z)
        # 3) Proximal step for the prior (denoiser)
        with torch.no_grad():
            z = denoiser(x + u, sigma)          # prox_{σ² R}(x+u)
    # ------------------------------------------------------------------
    # Return the final reconstruction (the last x is the most recent data‑consistent image)
    return {'recon': x}