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
    num_steps        = 30                        # number of sigma steps
    steps_per_sigma  = 1                         # gradient steps per sigma (increase if time permits)
    sigma_max        = 80.0                      # start sigma (< net.sigma_max = 100)
    sigma_min        = max(denoiser.sigma_min, 0.02)  # typically 0.02
    lr               = 0.01                      # base learning rate
    weight_data      = 1.0                       # relative weight for data term gradient
    weight_prior     = 1.0                       # relative weight for prior term gradient
    # ------------------------------------------------------------------
    # Create sigma schedule (log‑spaced decreasing)
    sigmas = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        steps=num_steps,
        device=device
    )
    # ------------------------------------------------------------------
    # Initialise reconstruction with the zero‑filled adjoint
    x = mvue.clone().detach()
    # ------------------------------------------------------------------
    # Main loop – annealed gradient descent on RED objective
    for sigma in sigmas:
        sigma_tensor = torch.as_tensor(sigma, device=device)
        for _ in range(steps_per_sigma):
            with torch.no_grad():
                # 1) Data consistency gradient (full sum of squares)
                g_data = forward_op.gradient(x, observation)  # shape (1,2,320,320)

                # 2) Prior gradient from the denoiser (RED)
                den = denoiser(x, sigma_tensor)               # D(x, σ)
                g_prior = (x - den) / (sigma ** 2)

                # Normalise both gradients to unit norm for stability
                norm_data = torch.norm(g_data) + 1e-8
                norm_prior = torch.norm(g_prior) + 1e-8
                g_data_unit = g_data / norm_data
                g_prior_unit = g_prior / norm_prior

                # Combine with weights and apply step
                combined = weight_data * g_data_unit + weight_prior * g_prior_unit
                x = x - lr * combined

                # Mild clipping to avoid extreme values
                x = torch.clamp(x, -10.0, 10.0)
    # ------------------------------------------------------------------
    # Return the final reconstruction
    return {'recon': x}