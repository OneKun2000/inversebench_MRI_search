import torch
import math

def solve(**kwargs):
    # Unpack inputs
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    denoiser    = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # ------------------------------------------------------------------
    # Hyperparameters (tuned for stable guidance + final TV refinement)
    N_STEPS      = 55               # diffusion steps
    SIGMA_MAX    = 50.0             # starting noise level
    SIGMA_MIN    = max(denoiser.sigma_min, 0.02)
    GAMMA        = 0.15             # guidance strength factor
    REFINE_ITERS = 15               # gradient descent steps after diffusion
    REFINE_LR    = 0.001            # learning rate for final refinement
    TV_WEIGHT    = 5e-5             # total variation regularization weight
    CLAMP_VAL    = 15.0             # value clamping
    # ------------------------------------------------------------------

    # Total number of measured k‑space points (for gradient normalisation)
    n_meas = forward_op.mask.sum().item() * forward_op.maps.shape[1]
    n_meas = max(n_meas, 1)   # safety

    # Log‑spaced sigma schedule from high to low
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=N_STEPS + 1,
        device=device
    )

    # Initialisation: mvue + high‑level noise
    x = mvue.clone() + torch.randn_like(mvue) * SIGMA_MAX

    # ==================================================================
    # Diffusion posterior sampling with normalised data‑consistency guidance
    # ==================================================================
    for t in range(N_STEPS):
        sigma_curr = sigmas[t]
        sigma_next = sigmas[t + 1]

        sigma_t = sigma_curr.unsqueeze(0)   # shape (1,) for denoiser

        with torch.no_grad():
            # 1) Denoise current estimate -> MMSE clean prediction
            x0_hat = denoiser(x, sigma_t)

            # 2) Data‑consistency gradient w.r.t. the denoised estimate
            g_data = forward_op.gradient(x0_hat, observation)

            # 3) Normalise the gradient to make guidance stable across scales
            #    g_data / n_meas gives an average per‑pixel gradient.
            #    Multiply back by sigma_diff^2 for dimensional correctness.
            sigma_diff_sq = sigma_curr ** 2 - sigma_next ** 2
            g_norm = g_data / n_meas

            # 4) DDIM‑style deterministic reverse step + guidance
            alpha = (sigma_next ** 2) / (sigma_curr ** 2)
            x = alpha * x + (1.0 - alpha) * x0_hat \
                - GAMMA * sigma_diff_sq * g_norm

            # Mild clipping to avoid extreme outliers
            x = torch.clamp(x, -CLAMP_VAL, CLAMP_VAL)

    # ==================================================================
    # Final refinement: data‑consistency + total variation (TV)
    # ==================================================================

    # Helper to compute the gradient of isotropic TV
    def tv_gradient(img, eps=1e-8):
        # img : (1,2,320,320)
        # compute spatial gradients
        gx = torch.gradient(img, dim=3)[0]  # horizontal
        gy = torch.gradient(img, dim=2)[0]  # vertical
        mag = torch.sqrt(gx ** 2 + gy ** 2 + eps)
        # normalised gradients
        nx = gx / mag
        ny = gy / mag
        # divergence
        div_x = torch.gradient(nx, dim=3)[0]
        div_y = torch.gradient(ny, dim=2)[0]
        # gradient of TV = -div ( ∇x / |∇x| )
        return -(div_x + div_y)

    for _ in range(REFINE_ITERS):
        grad_data = forward_op.gradient(x, observation)
        grad_tv   = tv_gradient(x)
        x = x - REFINE_LR * (grad_data + TV_WEIGHT * grad_tv)
        x = torch.clamp(x, -CLAMP_VAL, CLAMP_VAL)

    return {'recon': x}