import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Half‑Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser as the image prior.

    The noise level sigma is decreased logarithmically from 0.7 to sigma_min,
    and at each level two alternating steps of data‑consistency (CG) and
    denoising are performed.
    """
    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']               # A^H y, already on device
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---- Move to device and set network to eval mode ----
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Precompute zero observation for A^H A gradient ----
    zeros_obs = torch.zeros_like(observation)

    # ---- Algorithm parameters ----
    sigma_start = 0.7                     # initial noise level (moderate)
    sigma_end = max(net.sigma_min, 0.02) # final noise level
    num_levels = 20                       # number of sigma levels
    inner_iters = 2                       # HQS alternations per level
    cg_max_iter = 15                      # CG iterations per solve
    cg_tol_rel = 1e-5                     # relative CG tolerance

    # ---- Sigma schedule (logarithmic) ----
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    )

    # ---- Helper: conjugate gradient solver ----
    def cg_solve(rhs, x_init, beta):
        """
        Solve (A^H A + beta*I) x = rhs using CG.
        rhs, x_init: shapes (1,2,320,320)
        beta: scalar
        Returns x.
        """
        x = x_init.clone()
        # Residual: b - M x
        Ax = 0.5 * forward_op.gradient(x, zeros_obs) + beta * x
        r = rhs - Ax
        p = r.clone()
        r_dot = (r * r).sum()
        if r_dot < 1e-16:
            return x

        for _ in range(cg_max_iter):
            # M p
            Mp = 0.5 * forward_op.gradient(p, zeros_obs) + beta * p
            p_dot_Mp = (p * Mp).sum()
            if p_dot_Mp.abs() < 1e-16:
                break
            alpha = r_dot / p_dot_Mp
            x = x + alpha * p
            r_new = r - alpha * Mp
            r_new_dot = (r_new * r_new).sum()
            if r_new_dot < cg_tol_rel * r_dot:
                break
            beta_cg = r_new_dot / r_dot
            p = r_new + beta_cg * p
            r = r_new
            r_dot = r_new_dot
        return x

    # ---- Initialization ----
    x = mvue.clone()           # current image estimate
    z = mvue.clone()           # denoised auxiliary variable

    # ---- Main HQS loop ----
    for sigma in sigma_vals:
        sigma = sigma.item()
        beta = 1.0 / (sigma ** 2)   # regularization parameter

        for _ in range(inner_iters):
            # Data‑consistency step: solve (A^H A + beta I) x = A^H y + beta * z
            rhs = mvue + beta * z
            x = cg_solve(rhs, x, beta)

            # Prior step: denoise x
            with torch.no_grad():
                sigma_t = torch.as_tensor(sigma, device=device)
                z = net(x, sigma_t)

    # ---- Final data‑consistency refinement (no prior) ----
    # A few CG steps with beta=0 to match the measurements exactly.
    beta_final = 0.0
    rhs_final = mvue
    x = cg_solve(rhs_final, x, beta_final)   # using same CG settings

    return {'recon': x}