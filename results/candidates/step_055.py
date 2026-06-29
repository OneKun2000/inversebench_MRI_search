import torch
import math

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract components
    observation = kwargs['observation']          # (1,2,320,320)
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')
    # ------------------------------------------------------------------
    # Parameters
    N_steps        = 50                          # number of sigma levels
    sigma_max      = 80.0                        # start noise level (< sigma_max of net)
    sigma_min      = max(denoiser.sigma_min, 0.02) # typical 0.02
    cg_iters       = 10                          # Conjugate Gradient iterations
    cg_tol         = 1e-5                        # relative residual tolerance
    clip_value     = 7.0                         # clamp input to denoiser
    # ------------------------------------------------------------------
    # Pre‑compute constant Aᴴy
    with torch.no_grad():
        zero_obs = torch.zeros_like(observation)         # all‑zero observation
        grad_at_zero = forward_op.gradient(torch.zeros_like(mvue), observation)
        Ah_y = -0.5 * grad_at_zero                       # = Aᴴ y
    # ------------------------------------------------------------------
    # Linear operator T(x, μ) = (AᴴA + μ I) x
    # We compute AᴴA x = 0.5 * ∇||A(x)||²  (since ||A(x)||² gradient is 2 AᴴAx)
    def T(x, mu):
        with torch.no_grad():
            grad_aa = forward_op.gradient(x, zero_obs)   # grad of ||A(x)||²
            return 0.5 * grad_aa + mu * x
    # ------------------------------------------------------------------
    # Conjugate Gradient solver for (AᴴA + μI) x = b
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
        steps=N_steps,
        device=device
    )
    # ------------------------------------------------------------------
    # Initialise the denoised image (z) and data‑consistent image (x)
    z = mvue.clone()
    x = mvue.clone()    # warm start for first CG solve
    # ------------------------------------------------------------------
    # Main HQS loop with diffusion prior
    for sigma in sigmas:
        mu = 1.0 / (sigma ** 2)
        # Data consistency step: solve (AᴴA + μI) x = Aᴴy + μ z
        b = Ah_y + mu * z
        x = cg_solve(b, x, mu)          # warm‑started

        # Denoising step (prior)
        with torch.no_grad():
            # Clip to avoid extreme values that may harm the denoiser
            x_clip = torch.clamp(x, -clip_value, clip_value)
            sigma_t = torch.as_tensor(sigma, device=device)
            z = denoiser(x_clip, sigma_t)   # E[x | x_clip + σ ε]
    # ------------------------------------------------------------------
    # Final reconstruction is the data‑consistent image x
    return {'recon': x}