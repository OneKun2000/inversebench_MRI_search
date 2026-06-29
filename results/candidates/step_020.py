import torch
import math

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract inputs
    observation = kwargs['observation']          # (1,2,320,320)
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')
    # ------------------------------------------------------------------
    # Parameters
    num_steps   = 15                             # number of σ steps
    sigma_start = 10.0
    sigma_end   = max(denoiser.sigma_min, 0.05)  # 0.05 > sigma_min (≈0.02)
    cg_iters    = 10                             # CG inner iterations per step
    cg_tol      = 1e-5                           # relative residual tolerance
    # ------------------------------------------------------------------
    # σ schedule (log‑spaced, decreasing)
    sigmas = torch.logspace(math.log10(sigma_start),
                            math.log10(sigma_end),
                            steps=num_steps,
                            device=device)
    # ------------------------------------------------------------------
    # Pre‑compute A^H y (constant)
    with torch.no_grad():
        zero_img = torch.zeros_like(mvue)
        grad0 = forward_op.gradient(zero_img, observation)   # = -2 A^H y
        Ah_y  = -0.5 * grad0                                 # = A^H y
    # ------------------------------------------------------------------
    # Operator T(x, mu) = (A^H A + mu I) x
    def T(x, mu):
        with torch.no_grad():
            grad = forward_op.gradient(x, torch.zeros_like(observation))
            return 0.5 * grad + mu * x
    # ------------------------------------------------------------------
    # Conjugate gradient solver for (A^H A + mu I) x = b
    def cg_solve(b, x0, mu, max_iter=cg_iters, tol=cg_tol):
        x = x0.clone()
        r = b - T(x, mu)
        p = r.clone()
        rsq = torch.sum(r ** 2)
        rsq_init = rsq
        for _ in range(max_iter):
            Ap = T(p, mu)
            # Avoid division by zero (add small epsilon)
            alpha = rsq / (torch.sum(p * Ap) + 1e-8)
            x = x + alpha * p
            r = r - alpha * Ap
            rsq_new = torch.sum(r ** 2)
            if rsq_new < tol * rsq_init:
                break
            beta = rsq_new / (rsq + 1e-8)
            p = r + beta * p
            rsq = rsq_new
        return x
    # ------------------------------------------------------------------
    # Main HQS loop
    # z holds the denoised image, initialised to mvue
    z = mvue.clone()
    x = mvue.clone()   # warm start for the first CG solve

    for sigma in sigmas:
        mu = 1.0 / (sigma ** 2)          # penalty parameter
        # Solve for x: (A^H A + mu I) x = A^H y + mu * z
        b = Ah_y + mu * z
        x = cg_solve(b, x0=x, mu=mu)     # warm‑start with previous x

        # Denoising step (with clipping to avoid extreme values)
        with torch.no_grad():
            # Clip input to range that is typical for the normalised data
            x_clip = torch.clamp(x, -5.0, 5.0)
            z = denoiser(x_clip, sigma)   # prox_{σ^2 R}(x)

    # ------------------------------------------------------------------
    # Return the final reconstruction (use the data‑consistent x)
    return {'recon': x}