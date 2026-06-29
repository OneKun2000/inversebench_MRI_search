import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Regularization by Denoising (RED)
    with an annealed noise schedule and a pretrained diffusion denoiser.
    """
    # --- Unpack inputs ---
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # --- Move to device and freeze network ---
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # --- Compute Lipschitz constant of the data term ---
    maps = forward_op.maps                     # (1, C, 320, 320) complex
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()     # Lipschitz constant of ||A(x)-y||^2

    # --- Annealing schedule (logarithmic, high to low noise) ---
    sigma_start = 30.0
    sigma_end   = 0.05                                     # > net.sigma_min (≈0.02)
    num_levels  = 15                                       # adjustable for time budget
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()
    inner_iters = 4                                        # RED iterations per noise level

    # --- RED parameters ---
    # mu controls the strength of the denoising regulariser; it scales inversely with sigma.
    # The step size gamma is set to ensure convergence of the gradient descent with data term Lipschitz L_data.
    # We use a conservative step size: 0.95 / (L_data + mu)
    mu_scale = 0.8                                         # overall scaling factor

    # --- Initialise from the adjoint estimate ---
    x = mvue.clone()

    # --- Main RED annealing loop ---
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)
            mu_val = mu_scale / sigma                      # stronger regularization at high noise
            gamma = 0.95 / (L_data + mu_val)               # step size

            for _ in range(inner_iters):
                # Data consistency gradient
                grad_data = forward_op.gradient(x, observation)

                # Denoising (prior) direction: x - D(x, sigma)
                x_den = net(x, sigma_t)
                grad_prior = x - x_den

                # RED gradient step
                x = x - gamma * (grad_data + mu_val * grad_prior)

        # --- Final data‑consistency refinement (no prior) ---
        gamma_refine = 0.5 / L_data
        for _ in range(15):
            grad = forward_op.gradient(x, observation)
            x = x - gamma_refine * grad

    return {'recon': x}