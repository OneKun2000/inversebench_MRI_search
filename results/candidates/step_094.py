import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via Plug‑and‑Play FISTA (PnP‑FISTA)
    with a pretrained diffusion denoiser as the proximal operator.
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

    # --- Compute Lipschitz constant of data term ---
    #   f(x) = ||A(x)-y||^2  → gradient Lipschitz = 2 * max(|S_c|^2)
    maps = forward_op.maps                     # complex, shape (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L = 2.0 * sens_sq_sum.amax().item()
    alpha = 0.95 / L                            # ensure convergence

    # --- Sigma schedule (logarithmic, 15 levels) ---
    sigma_start = 15.0
    sigma_end   = max(net.sigma_min, 0.02)
    num_levels  = 15
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()
    inner_iters = 5                             # FISTA iterations per level

    # --- Initialise from the adjoint estimate ---
    x = mvue.clone()                            # current iterate
    # (FISTA auxiliary variables will be reset at each level)

    # --- Main PnP‑FISTA loop (no gradients on network) ---
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)

            # Reset FISTA momentum for this noise level
            z = x.clone()                       # auxiliary point
            t_prev = 1.0                        # momentum variable
            x_prev = x.clone()                  # previous iterate

            for _ in range(inner_iters):
                # Gradient at auxiliary point z
                grad = forward_op.gradient(z, observation)

                # Gradient descent step
                x_new = z - alpha * grad

                # Denoising proximal step
                x_new = net(x_new, sigma_t)

                # FISTA momentum update
                t_new = (1.0 + math.sqrt(1.0 + 4.0 * t_prev * t_prev)) / 2.0
                z = x_new + ((t_prev - 1.0) / t_new) * (x_new - x_prev)

                # Advance variables for next iteration
                x_prev = x_new
                t_prev = t_new

            # Accept the result of this sigma level
            x = x_new.clone()

        # --- Final data‑consistency refinement (no prior) ---
        alpha_refine = 0.5 / L
        for _ in range(20):
            grad = forward_op.gradient(x, observation)
            x = x - alpha_refine * grad

    return {'recon': x}