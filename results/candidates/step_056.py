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
    N_STEPS     = 10          # number of noise levels (log‑spaced)
    ADMM_ITERS  = 8           # ADMM iterations per sigma level
    CG_ITERS    = 5           # conjugate gradient iterations per ADMM step
    CG_TOL      = 1e-5        # relative residual tolerance for CG
    SIGMA_MAX   = 50.0        # initial noise level (< net.sigma_max = 100)
    SIGMA_MIN   = max(denoiser.sigma_min, 0.02)   # typically 0.02
    CLIP_VALUE  = 10.0        # clamp denoiser input to avoid extreme values
    # ------------------------------------------------------------------
    # Pre‑compute Aᴴy and a zero‑observation for the linear operator
    with torch.no_grad():
        zero_img = torch.zeros_like(mvue)
        zero_obs = torch.zeros_like(observation)
        grad_at_zero = forward_op.gradient(zero_img, observation)   # = –2 Aᴴy
        Ah_y = -0.5 * grad_at_zero    # = Aᴴy
    # ------------------------------------------------------------------
    # Helper: linear operator T(x) = AᴴA x + ρ x
    # AᴴA x = 0.5 * ∇‖A(x)‖²  (since ∇‖A(x)‖² = 2 AᴴA x)
    def T(x, rho):
        with torch.no_grad():
            grad_aa = forward_op.gradient(x, zero_obs)   # gradient of ‖A(x)‖²
        return 0.5 * grad_aa + rho * x
    # ------------------------------------------------------------------
    # Conjugate gradient solver for (AᴴA + ρ I) x = b
    def cg_solve(b, x0, rho, max_iters=CG_ITERS, tol=CG_TOL):
        x = x0.clone()
        r = b - T(x, rho)
        p = r.clone()
        rsq = torch.sum(r ** 2)
        rsq_init = rsq
        for _ in range(max_iters):
            Ap = T(p, rho)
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
    # Annealed sigma schedule (log‑spaced, decreasing)
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=N_STEPS,
        device=device
    )
    # ------------------------------------------------------------------
    # ADMM initialisation
    x = mvue.clone()      # data‑consistent image (warm start for CG)
    z = mvue.clone()      # auxiliary variable (denoised)
    u = torch.zeros_like(x)  # dual variable
    # ------------------------------------------------------------------
    # Main loop: PnP‑ADMM with decreasing noise level
    for sigma in sigmas:
        sigma_tensor = torch.as_tensor(sigma, device=device)
        rho = 1.0 / (sigma ** 2)
        for _ in range(ADMM_ITERS):
            # ── Data consistency step ──
            rhs = Ah_y + rho * (z - u)
            x = cg_solve(rhs, x, rho)
            # ── Denoising step (prior) ──
            with torch.no_grad():
                inp = torch.clamp(x + u, -CLIP_VALUE, CLIP_VALUE)
                z = denoiser(inp, sigma_tensor)
            # ── Dual update ──
            u = u + (x - z)
    # ------------------------------------------------------------------
    # Return the final reconstruction (data‑consistent estimate)
    return {'recon': x}