import torch
import math

def solve(**kwargs):
    # Unpack inputs
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # Move to device and freeze network
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # Precompute operator-related quantities
    maps = forward_op.maps                          # complex (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1) # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()   # Lipschitz constant of gradient
    step_final = 0.25 / L_data                      # for final gradient descent

    # Zero observation needed for AhA computation
    zero_obs = torch.zeros_like(observation)

    # Helper: compute (A^H A + rho I) x
    def AhA_plus_rho(x, rho):
        # gradient of (1/2)||A x||^2 = A^H A x
        AhAx = 0.5 * forward_op.gradient(x, zero_obs)
        return AhAx + rho * x

    # Conjugate gradient solver for (A^H A + rho I) x = b
    def cg_solve(b, x0, rho, max_iter=15, tol=1e-6):
        x = x0.clone()
        r = b - AhA_plus_rho(x, rho)
        d = r.clone()
        rdot = torch.dot(r.flatten(), r.flatten())
        if rdot < tol:
            return x
        for _ in range(max_iter):
            Ad = AhA_plus_rho(d, rho)
            dAd = torch.dot(d.flatten(), Ad.flatten())
            alpha = rdot / (dAd + 1e-12)
            x = x + alpha * d
            r_new = r - alpha * Ad
            r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
            if r_new_dot < tol:
                break
            beta = r_new_dot / rdot
            d = r_new + beta * d
            r = r_new
            rdot = r_new_dot
        return x

    # Sigma schedule (logarithmic)
    sigma_min = net.sigma_min
    sigma_max = net.sigma_max
    num_levels = 20
    sigma_vals = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        num_levels,
        device=device
    ).tolist()

    # ADMM parameters
    inner_iters = 5
    cg_iters = 15

    # Initialize primal, auxiliary, dual variables
    x = mvue.clone()
    z = mvue.clone()
    u = torch.zeros_like(x)

    # Main ADMM loop (no gradients needed for network)
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)
            # Penalty parameter: larger weight on data at small sigma
            rho = 0.5 / sigma

            for _ in range(inner_iters):
                # Data subproblem: solve (A^H A + rho I) x_new = A^H y + rho (z - u)
                rhs = mvue + rho * (z - u)
                x = cg_solve(rhs, x, rho, max_iter=cg_iters)

                # Denoising (prior) subproblem
                temp = x + u
                z = net(temp, sigma_t)

                # Dual update
                u = u + (x - z)

        # Final data-consistency refinement (gradient descent)
        for _ in range(30):
            grad = forward_op.gradient(x, observation)
            x = x - step_final * grad

    return {'recon': x}