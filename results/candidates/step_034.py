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
    # Compute support mask from coil sensitivity maps (region where maps are non-zero)
    maps = forward_op.maps                      # (1, C, 320, 320) complex
    # sum of squared sensitivities over coils
    sens_sum_sq = torch.sum(torch.abs(maps) ** 2, dim=1, keepdim=True)  # (1,1,320,320)
    support_mask = (sens_sum_sq > 1e-6).float() # mask in [0,1] (1,1,320,320)
    # ------------------------------------------------------------------
    # Estimate initial data gradient norm to set relative weighting
    with torch.no_grad():
        g0 = forward_op.gradient(mvue, observation)   # (1,2,320,320)
        norm_g0 = torch.norm(g0) + 1e-8
    weight_data = 0.05 / norm_g0                      # scale data term to ~0.05 magnitude
    step_size   = 0.1                                 # step size for gradient descent
    alpha_prior = 1.0                                 # weight of prior gradient (x - D)
    # ------------------------------------------------------------------
    # Parameters
    n_steps_sigma = 25                     # number of sigma levels
    n_inner       = 4                      # gradient steps per sigma level
    sigma_max     = 80.0                   # start from high noise (strong prior)
    sigma_min     = max(denoiser.sigma_min, 0.02)  # typically 0.02

    # Log‑spaced sigma schedule (decreasing)
    sigmas = torch.logspace(math.log10(sigma_max),
                            math.log10(sigma_min),
                            steps=n_steps_sigma,
                            device=device)
    # ------------------------------------------------------------------
    # Initialise reconstruction with the zero‑filled adjoint
    x = mvue.clone().detach()
    # ------------------------------------------------------------------
    # Main iterative refinement (RED‑style with support mask)
    for sigma in sigmas:
        sigma_tensor = torch.as_tensor(sigma, device=device)
        for _ in range(n_inner):
            # Data consistency gradient
            g_data = forward_op.gradient(x, observation)

            with torch.no_grad():
                # Denoiser output (MMSE estimate)
                den = denoiser(x, sigma_tensor)
                # Prior gradient: x - D(x, σ)
                g_prior = x - den

            # Combine gradients
            g_total = weight_data * g_data + alpha_prior * g_prior

            # Gradient descent step
            x = x - step_size * g_total

            # Enforce coil sensitivity support (outside region = 0)
            x = x * support_mask

            # Mild clipping to avoid extreme value drift
            x = torch.clamp(x, -10.0, 10.0)

    # ------------------------------------------------------------------
    # Optional final data‑consistency refinement (few gradient steps)
    # Use a small step size to fine‑tune without losing prior quality
    with torch.no_grad():
        for _ in range(5):
            g_data = forward_op.gradient(x, observation)
            # simple gradient step with very small step and support constraint
            x = x - 0.001 * g_data
            x = x * support_mask
            x = torch.clamp(x, -10.0, 10.0)
    # ------------------------------------------------------------------
    return {'recon': x}