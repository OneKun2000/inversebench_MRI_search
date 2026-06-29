import torch
import numpy as np

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using an annealed gradient‑descent
    scheme with a pretrained diffusion denoiser (a simple yet effective
    combination of data consistency and a learned prior).

    The algorithm iterates:
        x = x - α(σ) · ∇_data(x) / ‖∇_data(x)‖   (normalised gradient step)
        x = D(x, σ)                                 (denoising step)
    where σ is decreased from a high to a low value.  This can be interpreted as
    a single‑step PnP‑PGD with an adaptive step size that respects the noise level.

    Parameters
    ----------
    observation : torch.Tensor   (1, C, ky, kx)  multi‑coil undersampled k‑space.
    forward_op  : MultiCoilMRI   pre‑configured forward operator.
    mvue        : torch.Tensor   (1, 2, 320, 320) zero‑filled adjoint image.
    net         : callable       pretrained EDM denoiser.
    device      : str            default "cuda:0".

    Returns
    -------
    dict : {'recon': torch.Tensor of shape (1,2,320,320) on device}
    """
    # ── extract arguments ──────────────────────────────────────────────
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    denoiser    = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # ── algorithmic parameters ─────────────────────────────────────────
    num_iters      = 30                  # number of outer (σ) steps
    sigma_start    = 10.0                # highest noise level
    sigma_end      = denoiser.sigma_min  # 0.02 (lowest allowed)
    step_scale     = 0.5                 # base step size at sigma_start
    refine_iters   = 15                  # final data‑only gradient steps
    refine_step    = 0.1                 # step size for refinement (relative)

    # ── schedule of noise levels (log‑spaced, decreasing) ─────────────
    sigmas = torch.logspace(
        np.log10(sigma_start),
        np.log10(sigma_end),
        steps=num_iters,
        device=device
    )

    # ── initialise from zero‑filled adjoint ───────────────────────────
    x = mvue.clone()

    # ── main reconstruction loop ──────────────────────────────────────
    with torch.no_grad():
        for sigma in sigmas:
            # 1. data‑consistency gradient, normalised
            grad_data = forward_op.gradient(x, observation)   # 2·Aᴴ(Ax–y)
            grad_norm = grad_data / (torch.norm(grad_data) + 1e-8)

            # 2. gradient step (step size proportional to current σ)
            step_size = step_scale * (sigma.item() / sigma_start)
            x = x - step_size * grad_norm

            # 3. denoising (the learned prior)
            x = denoiser(x, sigma)

        # ── final data‑only refinement ────────────────────────────────
        # (ensures strict data consistency without pushing away from prior)
        for _ in range(refine_iters):
            grad = forward_op.gradient(x, observation)
            # adaptive step (Lipschitz‑like normalisation)
            step = refine_step / (torch.norm(grad) + 1e-8)
            x = x - step * grad

    return {'recon': x}