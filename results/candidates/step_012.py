import torch
import numpy as np

def solve(**kwargs):
    # ── extract arguments ──────────────────────────────────────────────
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    denoiser    = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # ── algorithmic parameters ─────────────────────────────────────────
    num_iters      = 25                       # outer (σ) steps
    sigma_start    = 20.0                     # highest noise level
    sigma_end      = denoiser.sigma_min       # 0.02
    step_data      = 0.05                     # gradient step size (fixed)
    refine_iters   = 10                       # final data‑only steps
    refine_step    = 0.01                     # small step for refinement
    clip_val       = 10.0                     # clipping bound

    # ── sigma schedule (log‑spaced, decreasing) ──────────────────────
    sigmas = torch.logspace(
        np.log10(sigma_start),
        np.log10(sigma_end),
        steps=num_iters,
        device=device
    )

    # ── initialisation ──────────────────────────────────────────────
    x = mvue.clone().detach()                # start from zero‑filled adjoint
    x = torch.clamp(x, -clip_val, clip_val)

    # ── main reconstruction loop ──────────────────────────────────
    with torch.no_grad():
        for sigma in sigmas:
            # 1. data‑consistency gradient
            grad = forward_op.gradient(x, observation)

            # 2. gradient step (fixed step size)
            x = x - step_data * grad

            # 3. clipping (keep within reasonable range)
            x = torch.clamp(x, -clip_val, clip_val)

            # 4. denoising (learned prior)
            x = denoiser(x, sigma)

            # clipping again after denoiser
            x = torch.clamp(x, -clip_val, clip_val)

        # ── final data‑only refinement ────────────────────────────
        for _ in range(refine_iters):
            grad = forward_op.gradient(x, observation)
            x = x - refine_step * grad
            x = torch.clamp(x, -clip_val, clip_val)

    return {'recon': x}