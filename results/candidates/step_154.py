import torch
import math

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    denoiser    = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')
    # ------------------------------------------------------------------
    # Compute the diagonal operator A^H A
    # A^H A = sum_c |S_c|^2  (pointwise, diagonal in image domain)
    # ------------------------------------------------------------------
    maps = forward_op.maps                       # (1, C, 320, 320) complex
    maps_abs_sq = torch.abs(maps) ** 2           # (1, C, 320, 320)
    D = maps_abs_sq.sum(dim=1, keepdim=True)     # (1, 1, 320, 320)
    # Expand to match real/imag channels
    D_expanded = D.repeat(1, 2, 1, 1)            # (1, 2, 320, 320)
    # ------------------------------------------------------------------
    # Hyperparameters
    # ------------------------------------------------------------------
    NUM_ITERS = 50                # ADMM iterations
    SIGMA_MAX = 40.0              # initial denoiser noise level
    SIGMA_MIN = max(denoiser.sigma_min, 0.02)   # final noise level
    RHO = 1.0                    # ADMM penalty parameter
    CLIP_VAL = 20.0              # value clipping (prevent outliers)
    # ------------------------------------------------------------------
    # Pre-compute the noise schedule (log-spaced decreasing)
    # ------------------------------------------------------------------
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=NUM_ITERS,
        device=device
    )
    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    x = mvue.clone()               # current reconstruction
    z = mvue.clone()               # denoised auxiliary variable
    u = torch.zeros_like(z)        # Lagrange multiplier
    # ------------------------------------------------------------------
    # ADMM iterations with decreasing sigma
    # ------------------------------------------------------------------
    for i in range(NUM_ITERS):
        sigma_i = sigmas[i]

        # ---- Step 1: Data consistency update (exact solution) ----
        # x = (A^H y + rho*(z - u)) / (D + rho)
        rhs = mvue + RHO * (z - u)
        x = rhs / (D_expanded + RHO)
        # Clamp to avoid extreme values (safety)
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

        # ---- Step 2: Prior update (denoising) ----
        with torch.no_grad():
            sigma_tensor = sigma_i.unsqueeze(0)   # shape (1,)
            z = denoiser(x, sigma_tensor)
            z = torch.clamp(z, -CLIP_VAL, CLIP_VAL)

        # ---- Step 3: Lagrange multiplier update ----
        u = u + (x - z)

    # ------------------------------------------------------------------
    # Final data consistency projection (optional but beneficial)
    # ------------------------------------------------------------------
    x = (mvue + RHO * (z - u)) / (D_expanded + RHO)
    x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    return {'recon': x}