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

    # --- Precomputation ------------------------------------------------
    maps        = forward_op.maps                         # (1, C, 320, 320) complex
    sens_sq_sum = (maps.abs() ** 2).sum(dim=1)            # (1, 320, 320)
    L_data      = 2.0 * sens_sq_sum.amax().item()         # Lipschitz of data gradient
    step_final  = 1.0 / L_data                            # step size for final refinement

    # Zero observation for computing A^H A (without data term)
    zero_obs = torch.zeros_like(observation)

    # --- Helper: conjugate gradient for (A^H A + ρ I) x = b ------------
    def cg_solve(AhA_plus_rho, b, x_init, rhs, max_iter=6):
        x = x_init.clone()
        r = rhs - AhA_plus_rho(x)
        d = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Ad = AhA_plus_rho(d)
            d_Ad = torch.dot(d.flatten(), Ad.flatten())
            alpha = r_dot / (d_Ad + 1e-12)
            x = x + alpha * d
            r_new = r - alpha * Ad
            r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
            beta = r_new_dot / (r_dot + 1e-12)
            d = r_new + beta * d
            r = r_new
            r_dot = r_new_dot
        return x

    # --- Initialisation ------------------------------------------------
    with torch.no_grad():
        # One strong denoising step to reduce aliasing
        x = net(mvue, torch.as_tensor(50.0, device=device))
    z = x.clone()
    u = torch.zeros_like(x)

    # --- Sigma schedule (logarithmic) ---------------------------------
    sigma_start = 50.0
    sigma_end   = max(net.sigma_min, 0.02)
    num_levels  = 12
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    inner_iters = 3      # ADMM iterations per σ level
    cg_iters    = 6      # CG iterations per data subproblem

    # --- Main ADMM loop -----------------------------------------------
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)
            rho = 1.0 / (2.0 * sigma * sigma)   # principled penalty

            # Define the linear operator for the data subproblem
            def AhA_plus_rho(img):
                return 0.5 * forward_op.gradient(img, zero_obs) + rho * img

            for _ in range(inner_iters):
                # Right-hand side: A^H y + ρ(z - u)
                rhs = mvue + rho * (z - u)

                # Solve data subproblem via CG
                x = cg_solve(AhA_plus_rho, rhs, x, rhs, max_iter=cg_iters)

                # Denoising (prior) subproblem
                z = net(x + u, sigma_t)

                # Dual update
                u = u + (x - z)

        # --- Final data‑consistency refinement ---------------------------
        for _ in range(15):
            grad = forward_op.gradient(x, observation)
            x = x - step_final * grad

    return {'recon': x}