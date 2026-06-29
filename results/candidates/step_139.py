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
    # Coil sensitivity support mask (used for final masking)
    # ------------------------------------------------------------------
    maps = forward_op.maps                       # (1, C, 320, 320) complex
    maps_mag = torch.sqrt(torch.sum(maps.abs()**2, dim=1, keepdim=True))  # (1,1,320,320)
    support_mask = (maps_mag > 1e-6).float()     # binary mask

    # ------------------------------------------------------------------
    # Hyperparameters
    # ------------------------------------------------------------------
    NUM_STEPS    = 50
    SIGMA_MAX    = 60.0
    SIGMA_MIN    = max(denoiser.sigma_min, 0.02)
    GW_START     = 0.4
    GW_END       = 0.05
    CLIP_VAL     = 15.0
    CG_ITERS     = 15                           # final data-consistency CG iterations
    # ------------------------------------------------------------------

    # Log-spaced decreasing sigma schedule
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=NUM_STEPS + 1,
        device=device
    )

    # ------------------------------------------------------------------
    # Initialization: mvue + high noise
    # ------------------------------------------------------------------
    x = mvue.clone() + torch.randn_like(mvue) * SIGMA_MAX

    # ------------------------------------------------------------------
    # Stage 1: Diffusion Posterior Sampling with adaptive guidance
    # ------------------------------------------------------------------
    for t in range(NUM_STEPS):
        sigma_curr = sigmas[t]
        sigma_next = sigmas[t+1]

        # Linearly decreasing guidance weight
        gw = GW_START + (GW_END - GW_START) * (t / (NUM_STEPS - 1))

        sigma_tensor = sigma_curr.unsqueeze(0)   # shape (1,)

        with torch.no_grad():
            # 1) Denoise current estimate
            x0_hat = denoiser(x, sigma_tensor)

            # 2) Data-consistency gradient at denoised estimate
            g_data = forward_op.gradient(x0_hat, observation)

            # 3) DDIM-style reverse step with guided correction
            dsigma2 = sigma_curr**2 - sigma_next**2
            alpha = (sigma_next**2) / (sigma_curr**2)

            # Guidance: scale gradient by dsigma2 and guidance weight
            x = alpha * x + (1.0 - alpha) * x0_hat - gw * dsigma2 * g_data

            # Clamp to avoid extreme values
            x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ------------------------------------------------------------------
    # Stage 2: Conjugate Gradient refinement (pure data consistency)
    # ------------------------------------------------------------------
    # Solve: min_x 0.5 * ||A(x) - observation||^2
    # Using CG to get a data-consistent solution close to the prior output.
    # We need A^H A (the Hessian) and A^H observation.
    # Since forward_op.gradient gives A^H(A(x)-obs), we define r = -gradient(x, obs).
    r = -forward_op.gradient(x, observation)          # residual r = A^H obs - A^H A x
    p = r.clone()
    # Pre-calculate A^H obs (constant)
    AHy = forward_op.gradient(torch.zeros_like(x), observation) # gradient wrt zeros = A^H(0-obs) = -A^H obs
    # Actually AHy = -A^H obs, but we will use r = gradient(x,obs) negative.
    # Already r = -gradient(x,obs) = A^H obs - A^H A x.

    # We need a zero observation tensor for Hessian computation
    zero_obs = torch.zeros_like(observation)

    for _ in range(CG_ITERS):
        # Compute Hessian-vector product H(p) = A^H A p
        Ap = forward_op.gradient(p, zero_obs)

        # Conjugate gradient update
        dot_rr = (r.reshape(-1) @ r.reshape(-1))      # r dot r
        pAp = (p.reshape(-1) @ Ap.reshape(-1))        # p dot H(p)
        if pAp.abs() < 1e-12:
            break
        alpha = dot_rr / pAp
        x = x + alpha * p
        r_new = r - alpha * Ap
        # Check convergence
        dot_rr_new = (r_new.reshape(-1) @ r_new.reshape(-1))
        if dot_rr_new < 1e-12:
            break
        beta = dot_rr_new / dot_rr
        p = r_new + beta * p
        r = r_new

    # ------------------------------------------------------------------
    # Apply coil sensitivity support mask to reduce background artefacts
    # ------------------------------------------------------------------
    x = x * support_mask

    # Final clip
    x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    return {'recon': x}