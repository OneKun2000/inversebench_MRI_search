import torch
import math

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    observation = kwargs['observation']          # (1,2,320,320)
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')

    # ------------------------------------------------------------------
    # Hyperparameters
    # ------------------------------------------------------------------
    # Stage 1: Diffusion Posterior Sampling (DPS)
    N_DPS       = 60
    DPS_SIGMA_MAX = 80.0
    DPS_SIGMA_MIN = 0.1
    GUIDE_SCALE   = 1.0

    # Stage 2: Plug‑and‑Play Proximal Gradient (PnP‑PGD)
    N_PNP         = 30
    PNP_SIGMA_START = 0.5
    PNP_SIGMA_END   = max(denoiser.sigma_min, 0.02)
    PNP_INNER      = 3
    PNP_LR         = 0.001
    TV_WEIGHT      = 1e-4
    CLIP_VAL       = 20.0

    # ------------------------------------------------------------------
    # Helper: Total Variation gradient (magnitude‑based)
    # ------------------------------------------------------------------
    def tv_gradient(x):
        mag = torch.sqrt(x[:,0:1,:,:]**2 + x[:,1:2,:,:]**2 + 1e-8)
        dx = mag[:,:,1:,1:] - mag[:,:,:-1,1:]
        dy = mag[:,:,1:,1:] - mag[:,:,1:,:-1]
        dTV_dmag = torch.zeros_like(mag)
        dTV_dmag[:,:,1:,1:] = (dx / (torch.abs(dx) + 1e-8) +
                                dy / (torch.abs(dy) + 1e-8))
        d_real = dTV_dmag * (x[:,0:1,:,:] / (mag + 1e-8))
        d_imag = dTV_dmag * (x[:,1:2,:,:] / (mag + 1e-8))
        return torch.cat([d_real, d_imag], dim=1)

    # ------------------------------------------------------------------
    # Stage 1: Diffusion Posterior Sampling (DPS)
    # ------------------------------------------------------------------
    # Log‑spaced sigma schedule (decreasing)
    sigmas_dps = torch.logspace(
        math.log10(DPS_SIGMA_MAX),
        math.log10(DPS_SIGMA_MIN),
        steps=N_DPS + 1,
        device=device
    )

    # Initialisation: mvue + strong noise
    x = mvue.clone() + torch.randn_like(mvue) * DPS_SIGMA_MAX

    for t in range(N_DPS):
        sigma_curr = sigmas_dps[t]
        sigma_next = sigmas_dps[t + 1]
        dsigma2 = sigma_curr**2 - sigma_next**2
        dsigma  = sigma_curr - sigma_next

        with torch.no_grad():
            # Denoised estimate at current noise level
            x0_hat = denoiser(x, sigma_curr.unsqueeze(0))

        # Data‑consistency gradient at the denoised estimate
        grad = forward_op.gradient(x0_hat, observation)

        # DPS update for Variance‑Exploding SDE (EDM formulation)
        x = x - (dsigma2 / sigma_curr**2) * (x - x0_hat) \
              - GUIDE_SCALE * dsigma * sigma_curr * grad

        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ------------------------------------------------------------------
    # Stage 2: Plug‑and‑Play Proximal Gradient (PnP‑PGD)
    # ------------------------------------------------------------------
    sigmas_pnp = torch.logspace(
        math.log10(PNP_SIGMA_START),
        math.log10(PNP_SIGMA_END),
        steps=N_PNP,
        device=device
    )

    # Note: x already from Stage 1 – no need to re‑add noise.
    for i in range(N_PNP):
        sigma = sigmas_pnp[i]
        lr = PNP_LR * (sigma / PNP_SIGMA_START)   # step size decays with sigma

        # Inner gradient descent steps for data consistency + TV
        for _ in range(PNP_INNER):
            grad_data = forward_op.gradient(x, observation)
            grad_tv = TV_WEIGHT * tv_gradient(x)
            x = x - lr * grad_data - 0.1 * lr * grad_tv
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

        # Denoising step (proximal operator)
        with torch.no_grad():
            x = denoiser(x, sigma.unsqueeze(0))
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ------------------------------------------------------------------
    # Final output
    # ------------------------------------------------------------------
    return {'recon': x}