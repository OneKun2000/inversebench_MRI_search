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
    # Algorithmic parameters
    num_steps    = 20                            # number of σ steps
    sigma_start  = 50.0                          # highest noise level
    sigma_end    = denoiser.sigma_min            # 0.02
    cg_iters     = 10                            # CG inner iterations per step
    cg_tol       = 1e-5
    gamma        = 0.5                           # μ = γ / σ
    refine_iters = 5                             # final data‑only CG steps
    # TV post‑processing
    tv_steps     = 10
    tv_stepsize  = 1e-3
    tv_weight    = 1e-3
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
    # Conjugate‑gradient solver for (A^H A + mu I) x = b
    def cg_solve(b, x0, mu, max_iter=cg_iters, tol=cg_tol):
        x = x0.clone()
        r = b - T(x, mu)
        p = r.clone()
        rsq = torch.sum(r ** 2)
        rsq_init = rsq
        for _ in range(max_iter):
            Ap = T(p, mu)
            # Avoid division by zero
            pAp = torch.sum(p * Ap)
            if pAp <= 0:
                break
            alpha = rsq / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rsq_new = torch.sum(r ** 2)
            if rsq_new < tol * rsq_init:
                break
            beta = rsq_new / (rsq + 1e-12)
            p = r + beta * p
            rsq = rsq_new
        return x
    # ------------------------------------------------------------------
    # HQS loop with warm start
    z = mvue.clone()          # denoised estimate
    x = mvue.clone()          # data‑consistent estimate

    for sigma in sigmas:
        mu = gamma / sigma    # penalty parameter

        # Solve data‑consistency sub‑problem
        b = Ah_y + mu * z
        x = cg_solve(b, x0=x, mu=mu)

        # Denoising step (safe clipping to avoid extreme values)
        with torch.no_grad():
            x_clip = torch.clamp(x, -10.0, 10.0)
            z = denoiser(x_clip, sigma)

    # ------------------------------------------------------------------
    # Final data‑only refinement (no prior)
    mu_refine = 0.0
    b_refine = Ah_y  # because mu=0
    for _ in range(refine_iters):
        x = cg_solve(b_refine, x0=x, mu=mu_refine, max_iter=5, tol=1e-6)

    # ------------------------------------------------------------------
    # Lightweight TV post‑processing (improves edges)
    def tv_gradient(img, weight):
        # img shape (1,2,320,320)
        # Compute gradient of isotropic TV: sum of sqrt((dx)^2+(dy)^2)
        dx = torch.diff(img, dim=2, prepend=img[:,:,:1,:])
        dy = torch.diff(img, dim=3, prepend=img[:,:,:,:1])
        norm = torch.sqrt(dx**2 + dy**2 + 1e-8)
        # Gradient of TV w.r.t. img
        ddx = torch.diff(norm / (norm+1e-8) * dx, dim=2, append=img[:,:,-1:,:]*0)
        ddy = torch.diff(norm / (norm+1e-8) * dy, dim=3, append=img[:,:,:,-1:]*0)
        return weight * (ddx + ddy)

    with torch.no_grad():
        for _ in range(tv_steps):
            grad_tv = tv_gradient(x, tv_weight)
            x = x - tv_stepsize * grad_tv

    # ------------------------------------------------------------------
    return {'recon': x}