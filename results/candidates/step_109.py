import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Regularization by Denoising (RED)
    with a pretrained diffusion denoiser.

    The method alternates between data‑consistency gradients and the gradient of an
    implicit regularizer defined by the denoiser.  A geometric noise‑level schedule
    (coarse‑to‑fine) is used, and a support mask (from the coil‑sensitivity maps) is
    applied after every update to enforce zero background.  A final data‑only gradient
    descent refines the solution.
    """
    # --- Unpack inputs ---
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # --- Move to device and freeze the prior ---
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # --- Precompute Lipschitz constant of data term and support mask ---
    maps = forward_op.maps                      # complex, shape (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_f = 2.0 * sens_sq_sum.amax().item()        # Lipschitz of gradient of data term
        # Binary support mask (where at least one coil has non‑zero sensitivity)
        support_raw = (sens_sq_sum > 1e-6).float()   # (1, 320, 320)
        support_mask = support_raw.unsqueeze(1).expand(-1, 2, -1, -1)  # (1,2,320,320)

    # --- Algorithm parameters ---
    gamma = 0.5                   # weight of the regularizer gradient
    L_total = L_f + 2.0 * gamma   # safe upper bound on Lipschitz of combined gradient
    step_size = 0.9 / L_total

    # --- Sigma schedule (logarithmic, coarse to fine) ---
    sigma_min = net.sigma_min
    sigma_max = min(20.0, net.sigma_max)   # start at 20 (strong denoising)
    num_levels = 15
    sigma_vals = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        num_levels,
        device=device
    )
    inner_iters = 4                # gradient‑plus‑denoiser steps per sigma level

    # --- Initialisation from the adjoint estimate (zero‑filled) ---
    x = mvue.clone()
    x = x * support_mask

    # --- Main reconstruction loop (no gradient computation for the prior) ---
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = sigma   # torch scalar
            # Momentum variable reset at each new sigma level
            momentum = torch.zeros_like(x)
            mu = 0.5          # heavy‑ball momentum coefficient

            for _ in range(inner_iters):
                # Data‑consistency gradient
                grad_data = forward_op.gradient(x, observation)

                # Denoiser call (MMSE estimate)
                denoised = net(x, sigma_t)

                # Gradient of the RED regularizer (approximate)
                grad_prior = gamma * (x - denoised)

                # Combined gradient and momentum update
                grad_total = grad_data + grad_prior
                momentum = mu * momentum + step_size * grad_total
                x = x - momentum

                # Enforce support (background must be zero)
                x = x * support_mask

        # --- Final refinement: gradient descent on data term only ---
        step_final = 0.5 / L_f
        for _ in range(15):
            grad_data = forward_op.gradient(x, observation)
            x = x - step_final * grad_data
            x = x * support_mask

    return {'recon': x}