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
    # Parameters
    num_steps      = 50                          # number of sigma levels
    sigma_max      = 80.0                        # initial noise level (< denoiser.sigma_max)
    sigma_min      = max(denoiser.sigma_min, 0.02)   # typically 0.02
    step_size      = 0.01                        # gradient step size for data term
    clip_val       = 10.0                        # clamp reconstruction to avoid outliers
    # ------------------------------------------------------------------
    # Sigma schedule (log-spaced, decreasing)
    sigmas = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        steps=num_steps,
        device=device
    )
    # ------------------------------------------------------------------
    # Initialise reconstruction with the zero-filled adjoint
    x = mvue.clone().detach()
    # ------------------------------------------------------------------
    # Main loop: Plug-and-Play Proximal Gradient Descent (PnP-PGD)
    # For each noise level:
    #   1) Gradient descent on data fidelity
    #   2) Denoising with the pretrained prior
    for sigma in sigmas:
        sigma_tensor = torch.as_tensor(sigma, device=device)
        # ---- Data consistency step ----
        # gradient of ||A(x) - observation||^2  (sum, not mean)
        g_data = forward_op.gradient(x, observation)
        x = x - step_size * g_data
        # ---- Prior step (denoising) ----
        with torch.no_grad():
            x = denoiser(x, sigma_tensor)
        # ---- Clipping for stability ----
        x = torch.clamp(x, -clip_val, clip_val)
    # ------------------------------------------------------------------
    # Return final reconstruction
    return {'recon': x}