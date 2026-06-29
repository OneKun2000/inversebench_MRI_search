import torch
import math

def solve(**kwargs):
    # --- Unpack inputs -------------------------------------------------
    observation = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    observation = observation.to(device)
    mvue        = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # --- Precompute the Lipschitz constant of the data gradient -------
    maps = forward_op.maps                     # (1, C, 320, 320) complex
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
    L_data = 2.0 * sens_sq_sum.amax().item()           # Lipschitz constant
    step_size = 0.5 / L_data                          # safe step for gradient descent

    # --- Annealed noise schedule (logarithmic) ------------------------
    sigma_start = 50.0
    sigma_end   = net.sigma_min                       # typically 0.02
    num_levels  = 12
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    inner_iters = 4          # gradient + denoising steps per noise level

    # --- Initialise with the adjoint estimate -------------------------
    x = mvue.clone()

    # --- Main reconstruction loop (no gradients needed) ---------------
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)
            for _ in range(inner_iters):
                # Gradient step on data consistency
                grad = forward_op.gradient(x, observation)
                x = x - step_size * grad
                # Denoising step (diffusion prior)
                x = net(x, sigma_t)

        # --- Final data‑consistency refinement -------------------------
        for _ in range(10):
            grad = forward_op.gradient(x, observation)
            x = x - step_size * grad

    return {'recon': x}