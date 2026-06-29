import torch
import numpy as np

def solve(**kwargs):
    # ── Extract arguments ─────────────────────────────────────────────
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # ── Helper quantities ─────────────────────────────────────────────
    mask = forward_op.mask                      # binary sampling mask
    n_coils = forward_op.maps.shape[1]          # number of coils
    # number of measured k‑space samples (not used directly but kept for reference)
    # n_meas = mask.sum().item() * n_coils

    # ── Parameters ────────────────────────────────────────────────────
    outer_iters = 8                             # number of sigma levels
    inner_admm  = 2                             # ADMM iterations per level
    cg_iters    = 5                             # CG iterations in data subproblem
    sigma_start = 20.0                          # initial noise level (>= sigma_min)
    sigma_end   = net.sigma_min                 # 0.02
    lambda_reg  = 1.0                           # regularization weight (data vs prior)

    # log‑spaced sigma schedule (decreasing)
    sigmas = torch.logspace(
        np.log10(sigma_start),
        np.log10(sigma_end),
        steps=outer_iters,
        device=device
    )

    # ── Initialise variables ─────────────────────────────────────────
    x = mvue.clone().detach()                  # start from zero‑filled adjoint
    z = x.clone()
    u = torch.zeros_like(x)

    # zero observation needed for Hessian‑vector products
    zero_obs = torch.zeros_like(observation)

    # ── ADMM main loop ───────────────────────────────────────────────
    with torch.no_grad():
        for sigma in sigmas:
            # compute penalty parameter so that denoiser noise level ≈ sigma
            rho = lambda_reg / (sigma ** 2)
            rho = torch.clamp(rho, 1e-6, 1e6)   # avoid extreme values

            for _ in range(inner_admm):
                # --- data subproblem: solve (A^H A + rho I) x = A^H y + rho (z - u) ---
                # right‑hand side (b)
                b = mvue + rho * (z - u)

                # initial residual: r = b - (A^H A x + rho x)
                # forward_op.gradient(x, zero_obs) = 2 A^H A x
                grad_data = forward_op.gradient(x, zero_obs)
                Ax = grad_data / 2.0                    # A^H A x
                r = b - (Ax + rho * x)

                # Conjugate Gradient
                d = r.clone()
                rs_old = torch.sum(r * r)
                for _ in range(cg_iters):
                    # Hd = (A^H A + rho I) d
                    grad_d = forward_op.gradient(d, zero_obs)
                    Hd = grad_d / 2.0 + rho * d

                    alpha = rs_old / torch.sum(d * Hd)
                    x = x + alpha * d
                    r = r - alpha * Hd
                    rs_new = torch.sum(r * r)
                    if rs_new < 1e-12:
                        break
                    d = r + (rs_new / rs_old) * d
                    rs_old = rs_new

                # clamp to avoid extreme values
                x = torch.clamp(x, -5.0, 5.0)

                # --- denoising step (prior) ---
                z = net(x + u, sigma)
                z = torch.clamp(z, -5.0, 5.0)

                # --- dual update ---
                u = u + (x - z)

    # ── Return the data‑consistent variable ───────────────────────────
    return {'recon': x}