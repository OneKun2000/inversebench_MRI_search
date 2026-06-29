import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using FISTA‑accelerated
    plug‑and‑play half‑quadratic splitting (PnP‑HQS) with a pretrained
    diffusion denoiser.  The algorithm alternates between a denoising
    step (learned prior) and a data‑consistency step solved with
    conjugate gradient (CG).  Nesterov acceleration speeds up convergence.
    """
    # ---- Extract arguments ----
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---- Coil sensitivity support mask ----
    maps = forward_op.maps                      # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)  # (1, 1, 320, 320)

    # ---- Hyperparameters ----
    lam = 0.08                                  # regularization strength
    n_sigma = 15                                # number of noise levels
    inner_iters = 2                             # FISTA steps per sigma level
    cg_iters = 10                               # CG iterations per data‑consistency solve

    # ---- Sigma schedule: decreasing geometric from 1.0 to sigma_min ----
    sigma_min = max(net.sigma_min, 0.02)
    sigma_max = 1.0
    sigma_list = torch.logspace(
        math.log10(sigma_max), math.log10(sigma_min), n_sigma, device=device
    )

    # ---- Initialization ----
    x = mvue.clone().to(device)
    # One initial denoising to reduce strong aliasing
    with torch.no_grad():
        x = net(x, torch.as_tensor(sigma_max, device=device))
    x = x * support
    # Initial data‑consistency step
    beta_init = lam / (sigma_max ** 2)
    rhs_init = mvue + beta_init * x
    # Solve (A^H A + beta I) x = rhs_init with CG
    r = rhs_init - (forward_op.gradient(x, obs) + mvue + beta_init * x)
    p = r.clone()
    r_dot = torch.dot(r.flatten(), r.flatten())
    for _ in range(cg_iters):
        Ap = forward_op.gradient(p, obs) + mvue + beta_init * p
        alpha = r_dot / torch.dot(p.flatten(), Ap.flatten())
        x = x + alpha * p
        r = r - alpha * Ap
        new_r_dot = torch.dot(r.flatten(), r.flatten())
        if new_r_dot < 1e-8:
            break
        beta_cg = new_r_dot / r_dot
        p = r + beta_cg * p
        r_dot = new_r_dot
    x = x * support

    # ---- FISTA-accelerated PnP-HQS loop ----
    prev_x = x.clone()
    t = 1.0
    for sigma in sigma_list:
        beta = lam / (sigma * sigma)
        for _ in range(inner_iters):
            # Nesterov extrapolation
            momentum = (t - 1.0) / t
            y = x + momentum * (x - prev_x)

            # Denoising step (learned prior)
            with torch.no_grad():
                z = net(y, sigma)
            z = z * support

            # Data‑consistency step (CG)
            rhs = mvue + beta * z
            # Initial guess: z
            x_new = z.clone()
            r = rhs - (forward_op.gradient(x_new, obs) + mvue + beta * x_new)
            p = r.clone()
            r_dot = torch.dot(r.flatten(), r.flatten())
            for _ in range(cg_iters):
                Ap = forward_op.gradient(p, obs) + mvue + beta * p
                alpha = r_dot / torch.dot(p.flatten(), Ap.flatten())
                x_new = x_new + alpha * p
                r = r - alpha * Ap
                new_r_dot = torch.dot(r.flatten(), r.flatten())
                if new_r_dot < 1e-8:
                    break
                beta_cg = new_r_dot / r_dot
                p = r + beta_cg * p
                r_dot = new_r_dot
            x_new = x_new * support

            # Update FISTA momentum
            t_new = (1.0 + math.sqrt(1.0 + 4.0 * t * t)) / 2.0
            prev_x = x
            x = x_new
            t = t_new

    # ---- Final refinement with minimal sigma ----
    sigma_final = torch.as_tensor(sigma_min, device=device)
    beta_final = lam / (sigma_final ** 2)
    with torch.no_grad():
        z = net(x, sigma_final)
    z = z * support
    rhs_final = mvue + beta_final * z
    x_final = z.clone()
    r = rhs_final - (forward_op.gradient(x_final, obs) + mvue + beta_final * x_final)
    p = r.clone()
    r_dot = torch.dot(r.flatten(), r.flatten())
    for _ in range(15):  # more CG iterations for final refinement
        Ap = forward_op.gradient(p, obs) + mvue + beta_final * p
        alpha = r_dot / torch.dot(p.flatten(), Ap.flatten())
        x_final = x_final + alpha * p
        r = r - alpha * Ap
        new_r_dot = torch.dot(r.flatten(), r.flatten())
        if new_r_dot < 1e-8:
            break
        beta_cg = new_r_dot / r_dot
        p = r + beta_cg * p
        r_dot = new_r_dot
    x = x_final * support

    return {'recon': x}