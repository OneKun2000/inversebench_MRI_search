import torch
import math

def solve(**kwargs):
    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Move to device and freeze network
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Lipschitz constant of data term ----
    maps = forward_op.maps  # complex, shape (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)  # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()

    # ---- Sigma schedule (logarithmic) ----
    sigma_start = 50.0
    sigma_end = max(net.sigma_min, 0.02)
    num_levels = 15
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    )

    # ---- RED‑based gradient descent parameters ----
    steps_per_level = 8
    momentum = 0.9
    lambda_prior = 1.0

    # ---- Initialisation ----
    x = mvue.clone()
    v = torch.zeros_like(x)   # momentum buffer

    # ---- Main gradient descent over sigma schedule ----
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)
            # Adaptive step size (accounts for prior strength)
            step = 1.0 / (L_data + lambda_prior / (sigma_t ** 2))

            for _ in range(steps_per_level):
                # Gradient of data consistency
                grad_data = forward_op.gradient(x, observation)

                # Denoising (prior)
                denoised = net(x, sigma_t)

                # Gradient of the RED prior: (x - D(x,sigma)) / sigma^2
                prior_grad = (x - denoised) / (sigma_t ** 2)

                # Total gradient
                total_grad = grad_data + lambda_prior * prior_grad

                # Heavy‑ball momentum update
                v = momentum * v - step * total_grad
                x = x + v

        # ---- Final data‑consistency refinement (no prior) ----
        step_final = 0.5 / L_data
        for _ in range(20):
            grad = forward_op.gradient(x, observation)
            x = x - step_final * grad

    return {'recon': x}