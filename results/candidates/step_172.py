import torch
import math

def solve(**kwargs):
    # --- Unpack inputs ---
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # --- Move to device, freeze network ---
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # --- Compute support mask from coil sensitivity maps ---
    with torch.no_grad():
        sens_mag_sq = (forward_op.maps.abs() ** 2).sum(dim=1)          # (1, 320, 320)
        support = (sens_mag_sq > 0).float().unsqueeze(1)              # (1, 1, 320, 320)
        # For the image (2 channels), expand to (1,2,320,320)
        support_img = support.expand(-1, 2, -1, -1)

    # --- Precompute quantities needed for CG ---
    # Right‑hand side for data‑consistency: A^H y  (the mvue)
    rhs_fixed = mvue.clone()
    # Zero observation vector (needed for the gradient-based AhA)
    zero_obs = torch.zeros_like(observation)

    def AhA(x):
        """Compute A^H A (x) using the gradient of the L2 norm."""
        return 0.5 * forward_op.gradient(x, zero_obs)

    # --- Initialise auxiliary variable z ---
    z = mvue.clone()           # will be overwritten at the first sigma level

    # --- Sigma schedule ---
    sigma_max = 80.0
    sigma_min = net.sigma_min
    num_levels = 20
    sigmas = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        num_levels,
        device=device
    ).tolist()

    # --- PnP‑HQS main loop ---
    with torch.no_grad():
        for sigma in sigmas:
            sigma_t = torch.as_tensor(sigma, device=device)
            mu = 1.0 / (sigma * sigma)          # penalty parameter

            # Solve data subproblem with CG: (A^H A + mu I) x = rhs
            # rhs = A^H y + mu * z
            rhs = rhs_fixed + mu * z

            # Initialise x from previous iteration (or from z at the first level)
            if not hasattr(solve, 'x_prev'):
                x = z.clone()
            else:
                x = solve.x_prev.clone()
            del solve.x_prev   # clean up

            # Conjugate gradient (15 iterations, strong enough)
            r = rhs - (AhA(x) + mu * x)
            d = r.clone()
            for _ in range(15):
                Ad = AhA(d) + mu * d
                r_dot = torch.dot(r.flatten(), r.flatten())
                d_Ad = torch.dot(d.flatten(), Ad.flatten())
                alpha = r_dot / (d_Ad + 1e-12)
                x_new = x + alpha * d
                r_new = r - alpha * Ad
                # β = r_new·r_new / r·r
                r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
                beta = r_new_dot / (r_dot + 1e-12)
                d = r_new + beta * d
                r = r_new
                x = x_new

            # Apply support mask to x
            x = x * support_img

            # Denoising step
            z_new = net(x, sigma_t)

            # Apply support mask to z
            z_new = z_new * support_img

            # Save for next level
            z = z_new
            solve.x_prev = x.clone()   # warm start for next CG

        # --- Final exact data consistency via CG (no regularisation) ---
        # Solve A^H A x = A^H y
        x_final = z.clone()            # start from last denoised result
        r = rhs_fixed - AhA(x_final)
        d = r.clone()
        for _ in range(40):
            Ad = AhA(d)
            r_dot = torch.dot(r.flatten(), r.flatten())
            d_Ad = torch.dot(d.flatten(), Ad.flatten())
            alpha = r_dot / (d_Ad + 1e-12)
            x_final = x_final + alpha * d
            r_new = r - alpha * Ad
            r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
            beta = r_new_dot / (r_dot + 1e-12)
            d = r_new + beta * d
            r = r_new

        # Apply support mask to final output
        x_final = x_final * support_img

    # Clean up temporary attribute
    if hasattr(solve, 'x_prev'):
        del solve.x_prev

    return {'recon': x_final}