import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using ADMM with
    residual balancing, total variation denoising, and a pretrained
    diffusion denoiser.
    """
    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---- Move to device and freeze network ----
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Lipschitz constant of data term ----
    maps = forward_op.maps                     # complex (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()
    step_final = 0.5 / L_data

    # ---- Sigma schedule (logarithmic, 15 levels) ----
    sigma_start = 50.0
    sigma_end   = max(net.sigma_min, 0.02)
    num_levels  = 15
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ---- ADMM parameters ----
    inner_iters = 4                     # ADMM iterations per sigma level
    cg_iters = 10                       # CG iterations per data subproblem
    rho0 = 1.0                          # initial penalty parameter
    mu = 10.0                           # residual balancing ratio
    factor = 2.0                        # factor for rho update
    lambda_tv = 0.01                    # strength of TV denoising
    tv_iters = 3                        # inner TV denoising steps
    tv_step = 0.2                       # gradient step for TV denoising

    # ---- Initialize ADMM variables ----
    x = mvue.clone()
    z = mvue.clone()
    u = torch.zeros_like(x)
    rho = rho0

    # ---- Helper: zero observation for A^H A ----
    zero_obs = torch.zeros_like(observation)

    # ---- TV denoising function (on 2‑channel image) ----
    def tv_denoise(img, lambda_tv, num_iters=tv_iters, step=tv_step):
        out = img.clone()
        for _ in range(num_iters):
            # Spatial gradients (circular differences for speed)
            dx = torch.roll(out, -1, dims=-1) - out  # (B,2,H,W)
            dy = torch.roll(out, -1, dims=-2) - out
            # Norm over channels and spatial dims
            norm = torch.sqrt(dx**2 + dy**2 + 1e-10)  # (B,2,H,W)
            # Flow field (dx/norm, dy/norm)
            dx_norm = dx / norm
            dy_norm = dy / norm
            # Divergence (negative of backward difference of flow)
            div = (dx_norm - torch.roll(dx_norm, 1, dims=-1)) + \
                  (dy_norm - torch.roll(dy_norm, 1, dims=-2))   # (B,2,H,W)
            # Gradient of TV: -div
            grad_tv = -div
            # Gradient of data fidelity: (out - img)
            grad = (out - img) + lambda_tv * grad_tv
            out = out - step * grad
        return out

    # ---- Conjugate gradient for data subproblem ----
    def cg_solve(rhs, x0, rho, cg_iters):
        # Solve (A^H A + rho I) x = rhs
        x = x0.clone()
        # Initial residual: r = rhs - (A^H A + rho I) x
        # Compute A^H A(x) = 0.5 * gradient of ||Ax||^2
        def AhA(v):
            return 0.5 * forward_op.gradient(v, zero_obs)
        r = rhs - (AhA(x) + rho * x)
        p = r.clone()
        for _ in range(cg_iters):
            Ap = AhA(p) + rho * p
            r_dot = torch.dot(r.flatten(), r.flatten())
            p_Ap = torch.dot(p.flatten(), Ap.flatten())
            alpha = r_dot / (p_Ap + 1e-12)
            x = x + alpha * p
            r_new = r - alpha * Ap
            r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
            beta = r_new_dot / (r_dot + 1e-12)
            p = r_new + beta * p
            r = r_new
        return x

    # ---- Main ADMM loop ----
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)
            # Reset z_prev for residual balancing
            z_prev = z.clone()

            for inner_idx in range(inner_iters):
                # ----- Data subproblem -----
                rhs = mvue + rho * (z - u)
                x = cg_solve(rhs, x, rho, cg_iters)

                # ----- Denoising subproblem -----
                temp = x + u
                z_new = net(temp, sigma_t)

                # ----- Additional TV denoising -----
                z_new = tv_denoise(z_new, lambda_tv, tv_iters, tv_step)

                # ----- Dual update -----
                u = u + (x - z_new)

                # ----- Residual balancing (after first iteration) -----
                if inner_idx > 0:
                    primal_res = x - z_new
                    dual_res = -rho * (z_new - z_prev)
                    p_norm = torch.norm(primal_res).item()
                    d_norm = torch.norm(dual_res).item()
                    if p_norm > mu * d_norm:
                        rho = rho * factor
                    elif d_norm > mu * p_norm:
                        rho = rho / factor

                # Prepare for next inner iteration
                z_prev = z_new
                z = z_new

    # ---- Final data‑consistency refinement (no prior) ----
    for _ in range(20):
        grad = forward_op.gradient(x, observation)
        x = x - step_final * grad

    return {'recon': x}