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
    num_steps   = 50                             # number of sigma levels
    sigma_max   = 80.0                           # start sigma (< net.sigma_max ≈ 100)
    sigma_min   = max(denoiser.sigma_min, 0.02)  # ≈0.02
    cg_iters    = 30                             # CG inner iterations per step
    cg_tol      = 1e-5                           # relative residual tolerance
    # ------------------------------------------------------------------
    # Pre‑compute A^H y (data consistency source term)
    with torch.no_grad():
        zero_img = torch.zeros_like(mvue)
        grad0 = forward_op.gradient(zero_img, observation)   # = -2 A^H y
        Ah_y  = -0.5 * grad0                                 # = A^H y
    # ------------------------------------------------------------------
    # Operator T(x, mu) = (A^H A + mu I) x
    def T(x, mu):
        with torch.no_grad():
            # gradient(x, zeros) = 2 A^H A x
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
    # Sigma schedule (log‑spaced decreasing)
    sigmas = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        steps=num_steps,
        device=device
    )
    # ------------------------------------------------------------------
    # Initialise auxiliary variable z and image x with the zero‑filled adjoint
    z = mvue.clone()
    x = mvue.clone()   # warm start for first CG solve
    # ------------------------------------------------------------------
    # Main HQS loop
    for sigma in sigmas:
        sigma_tensor = torch.as_tensor(sigma, device=device)
        mu = 1.0 / (sigma ** 2)                  # penalty parameter

        # (1) Solve for x: (A^H A + mu I) x = A^H y + mu * z
        b = Ah_y + mu * z
        x = cg_solve(b, x0=x, mu=mu)             # warm‑started

        # (2) Denoising step: update auxiliary variable
        with torch.no_grad():
            # Clip moderately to keep values in the training range
            x_clip = torch.clamp(x, -10.0, 10.0)
            z = denoiser(x_clip, sigma_tensor)   # D(x, σ)

    # ------------------------------------------------------------------
    # Return the final data‑consistent image
    return {'recon': x}