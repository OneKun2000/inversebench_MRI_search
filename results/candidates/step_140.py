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
    NUM_DPS_STEPS   = 45
    SIGMA_MAX_DPS   = 80.0
    SIGMA_MIN_DPS   = max(denoiser.sigma_min, 0.02)
    LAM_GUIDE       = 0.7                         # guidance scaling in DPS
    CLIP_VAL        = 20.0

    # PnP‑HQS refinement
    NUM_PNP_OUTER   = 12
    NUM_PNP_INNER   = 5
    PNP_SIGMA       = 0.3                         # noise level for denoiser
    PNP_MU          = 0.5                         # weight of proximal term
    PNP_LR          = 0.001

    # Final data‑consistency steps
    NUM_FINAL_DC    = 15
    FINAL_DC_LR     = 0.0015
    # ------------------------------------------------------------------

    # ==================================================================
    # Stage 0: Warm‑up – few gradient descent steps on data term only
    # ==================================================================
    x = mvue.clone()
    for _ in range(8):
        g = forward_op.gradient(x, observation)
        # adaptive step size based on gradient norm (avoid exploding)
        g_norm = g.norm()
        step = 0.01 / (g_norm + 1e-6)
        x = x - step * g
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ==================================================================
    # Stage 1: DPS – Diffusion Posterior Sampling
    # ==================================================================
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX_DPS),
        math.log10(SIGMA_MIN_DPS),
        steps=NUM_DPS_STEPS + 1,
        device=device
    )

    for t in range(NUM_DPS_STEPS):
        sigma_curr = sigmas[t]
        sigma_next = sigmas[t + 1]
        dsigma2 = sigma_curr**2 - sigma_next**2   # > 0
        sigma_tensor = sigma_curr.unsqueeze(0)

        with torch.no_grad():
            x0_hat = denoiser(x, sigma_tensor)

            # Data‑consistency gradient at the denoised estimate
            g_data = forward_op.gradient(x0_hat, observation)

            # Guidance: scaled gradient divided by sigma_curr^2
            guidance = LAM_GUIDE * g_data / sigma_curr**2

            # DDIM‑style reverse step with guidance
            alpha = sigma_next**2 / sigma_curr**2
            # score part
            score = (x - x0_hat) / sigma_curr**2
            x = x + dsigma2 * (score - guidance)

            # Clamp to avoid extreme values
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ==================================================================
    # Stage 2: PnP‑HQS refinement
    # ==================================================================
    # Initialise auxiliary variable
    sigma_pnp = torch.as_tensor(PNP_SIGMA, device=device)
    z = denoiser(x, sigma_pnp.unsqueeze(0)).detach().clone()

    for _ in range(NUM_PNP_OUTER):
        # Optimize x for data term + proximity to z
        x.requires_grad_(True)
        optimizer = torch.optim.Adam([x], lr=PNP_LR)
        for _ in range(NUM_PNP_INNER):
            optimizer.zero_grad()
            loss = forward_op.loss(x, observation).sum() + \
                   PNP_MU * torch.norm(x - z) ** 2
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                x.clamp_(-CLIP_VAL, CLIP_VAL)
        x.requires_grad_(False)

        # Update prior using denoiser
        with torch.no_grad():
            z = denoiser(x, sigma_pnp.unsqueeze(0))

    # ==================================================================
    # Stage 3: Fine‑tune with a few data‑only gradient steps
    # ==================================================================
    for _ in range(NUM_FINAL_DC):
        g = forward_op.gradient(x, observation)
        x = x - FINAL_DC_LR * g
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    return {'recon': x}