import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using a plug-and-play alternating
    gradient descent and denoising (PnP-GD) scheme with a pretrained EDM denoiser.
    """
    # ------------------------------------------------------------------
    # Extract inputs
    observation = kwargs['observation']          # (1,2,320,320) on device
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')
    # ------------------------------------------------------------------
    # Hyperparameters
    N_STEPS     = 100                            # number of sigma levels
    SIGMA_MAX   = 80.0                           # start noise level
    SIGMA_MIN   = max(denoiser.sigma_min, 0.02)  # final noise level
    LR          = 0.3                            # step size for normalized gradient
    CLIP        = 10.0                           # value clipping
    FINAL_ITERS = 20                             # final data‑only gradient steps
    FINAL_LR    = 0.01                           # final step size
    # ------------------------------------------------------------------
    # Create log‑spaced decreasing sigma schedule
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=N_STEPS,
        device=device
    )
    # ------------------------------------------------------------------
    # Initialise with the zero‑filled adjoint (already on device)
    x = mvue.clone()
    # ------------------------------------------------------------------
    # Annealed plug‑and‑play alternating updates
    for sigma in sigmas:
        sigma_t = sigma.unsqueeze(0)  # shape (1,) for denoiser

        # 1) Data‑consistency gradient step (normalised for stability)
        g = forward_op.gradient(x, observation)          # shape (1,2,320,320)
        g_norm = torch.norm(g) + 1e-8
        x = x - LR * (g / g_norm)

        # 2) Denoising step (prior)
        with torch.no_grad():
            x = denoiser(x, sigma_t)

        # 3) Clip to keep values in reasonable range
        x = torch.clamp(x, -CLIP, CLIP)
    # ------------------------------------------------------------------
    # Final refinement with gradient descent on data term only
    for _ in range(FINAL_ITERS):
        g = forward_op.gradient(x, observation)
        x = x - FINAL_LR * g
        x = torch.clamp(x, -CLIP, CLIP)
    # ------------------------------------------------------------------
    return {'recon': x}