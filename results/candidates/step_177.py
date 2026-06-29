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
    NUM_STEPS    = 55                             # number of diffusion steps
    SIGMA_MAX    = 80.0                           # initial noise level
    SIGMA_MIN    = max(denoiser.sigma_min, 0.02)  # final noise level
    LAMBDA_START = 0.04                           # guidance weight at high sigma
    LAMBDA_END   = 0.005                          # guidance weight at low sigma
    REDRAW_STEPS = 2                              # extra data-consistency steps per diffusion step
    REDRAW_LR    = 0.001                          # step size for redrawing
    REFINE_STEPS = 10                             # final gradient descent steps
    REFINE_LR    = 0.0005                         # step size for refinement
    CLIP_VAL     = 20.0                           # value clipping bound
    # ------------------------------------------------------------------
    # Log‑spaced decreasing sigma schedule
    # ------------------------------------------------------------------
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=NUM_STEPS + 1,
        device=device
    )
    # ------------------------------------------------------------------
    # Initialisation: adjoint + high noise
    # ------------------------------------------------------------------
    x = mvue.clone() + torch.randn_like(mvue) * SIGMA_MAX
    # ------------------------------------------------------------------
    # Main diffusion posterior sampling with score‑based Langevin dynamics
    # ------------------------------------------------------------------
    for t in range(NUM_STEPS):
        sigma_t = sigmas[t]
        sigma_next = sigmas[t + 1]
        dsigma2 = sigma_t ** 2 - sigma_next ** 2
        # Linear decay of guidance weight
        lambda_t = LAMBDA_START + (LAMBDA_END - LAMBDA_START) * (t / (NUM_STEPS - 1))
        sigma_tensor = sigma_t.unsqueeze(0)   # shape (1,) for denoiser

        with torch.no_grad():
            # 1) Denoise to get clean estimate
            x0_hat = denoiser(x, sigma_tensor)
            # 2) Prior score via Tweedie's formula
            score_prior = (x0_hat - x) / (sigma_t ** 2)
            # 3) Likelihood gradient (w.r.t. x)
            data_grad = forward_op.gradient(x, observation)
            # 4) Langevin update
            x = x + dsigma2 * (score_prior + lambda_t * data_grad)
            # Add noise to preserve correct distribution (VE‑SDE reverse)
            if dsigma2 > 0:
                x = x + torch.sqrt(dsigma2) * torch.randn_like(x)
            # 5) Clamp to avoid extreme values
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)
        # 6) Extra data‑consistency gradient steps (redrawing)
        for _ in range(REDRAW_STEPS):
            with torch.no_grad():
                g = forward_op.gradient(x, observation)
                x = x - REDRAW_LR * g
                x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)
    # ------------------------------------------------------------------
    # Final refinement: pure data‑consistency gradient descent
    # ------------------------------------------------------------------
    for _ in range(REFINE_STEPS):
        g = forward_op.gradient(x, observation)
        x = x - REFINE_LR * g
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)
    # ------------------------------------------------------------------
    # Return reconstruction
    # ------------------------------------------------------------------
    return {'recon': x}