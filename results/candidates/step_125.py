import torch
import math

def solve(**kwargs):
    # ------------------------------------------------------------------
    # 1. Unpack inputs and move to device
    # ------------------------------------------------------------------
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ------------------------------------------------------------------
    # 2. Precompute Lipschitz constant of the data term
    # ------------------------------------------------------------------
    maps = forward_op.maps                     # complex, (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()     # Lipschitz of gradient

    # ------------------------------------------------------------------
    # 3. Sigma schedule and ADMM parameters
    # ------------------------------------------------------------------
    sigma_start = 30.0
    sigma_end   = max(net.sigma_min, 0.02)
    num_levels  = 20
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    inner_iters_high = 2    # for sigma > 1
    inner_iters_low  = 4    # for sigma <= 1

    cg_iters_high = 8
    cg_iters_low  = 15

    # ------------------------------------------------------------------
    # 4. Conjugate‑gradient solver for (A^H A + (ρ1+ρ2)I) x = rhs
    # ------------------------------------------------------------------
    def cg_solve(rhs, x_init, rho, max_iters, tol=1e-4):
        x = x_init.clone()
        # Compute AhA(x) = 0.5 * gradient of ||A(x)||^2 (zero observation)
        zero_obs = torch.zeros_like(observation)
        def AhA_func(img):
            return 0.5 * forward_op.gradient(img, zero_obs)

        r = rhs - (AhA_func(x) + rho * x)
        d = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())
        threshold = tol * torch.sqrt(r_dot + 1e-12)
        for it in range(max_iters):
            Ad = AhA_func(d) + rho * d
            d_Ad = torch.dot(d.flatten(), Ad.flatten())
            alpha = r_dot / (d_Ad + 1e-12)
            x = x + alpha * d
            r_new = r - alpha * Ad
            r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
            if torch.sqrt(r_new_dot + 1e-12) < threshold:
                break
            beta = r_new_dot / (r_dot + 1e-12)
            d = r_new + beta * d
            r = r_new
            r_dot = r_new_dot
        return x

    # ------------------------------------------------------------------
    # 5. ADMM with 3‑block? Here we keep the classic 2‑block PnP‑ADMM
    #    but with the denoiser as the only prior.
    #    The total‑variation regularisation is applied later.
    # ------------------------------------------------------------------
    x = mvue.clone()
    z = mvue.clone()
    u = torch.zeros_like(x)

    with torch.no_grad():
        for idx, sigma in enumerate(sigma_vals):
            sigma_t = torch.as_tensor(sigma, device=device)
            rho = 0.2 / sigma                     # adaptive penalty

            inner_iters = inner_iters_low if sigma < 1.0 else inner_iters_high
            cg_iters = cg_iters_low if sigma < 1.0 else cg_iters_high

            for _ in range(inner_iters):
                # Data subproblem : (A^H A + ρ I) x_new = A^H y + ρ (z - u)
                rhs = mvue + rho * (z - u)
                x_new = cg_solve(rhs, x, rho, cg_iters)

                # Denoising (prior) subproblem
                z_new = net(x_new + u, sigma_t)

                # Dual update
                u = u + (x_new - z_new)

                x = x_new
                z = z_new

        # ------------------------------------------------------------------
        # 6. Final data‑consistency refinement with Total Variation
        # ------------------------------------------------------------------
        step = 0.5 / L_data
        lam_tv = 0.001

        # Finite‑difference operators for TV gradient
        def tv_grad(img):
            # img : (1, 2, H, W)
            diff_x = img[:, :, 1:, :] - img[:, :, :-1, :]
            diff_y = img[:, :, :, 1:] - img[:, :, :, :-1]
            # gradient of TV = -div( sign of derivative ) with a small epsilon
            eps = 1e-8
            # vertical component
            gx = torch.sign(diff_x)
            gy = torch.sign(diff_y)
            # divergence (adjoint of gradient)
            div = torch.zeros_like(img)
            div[:, :, 1:, :] += gx
            div[:, :, :-1, :] -= gx
            div[:, :, :, 1:] += gy
            div[:, :, :, :-1] -= gy
            return -div

        for _ in range(12):
            grad_data = forward_op.gradient(x, observation)
            grad_tv = tv_grad(x)
            x = x - step * (grad_data + lam_tv * grad_tv)

    return {'recon': x}