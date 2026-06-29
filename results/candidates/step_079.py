import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using Half-Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser as an image prior.

    The algorithm:
        - Start from the zero-filled adjoint estimate (mvue).
        - For each noise level sigma in a decreasing log-spaced schedule:
            * Add Gaussian noise with std sigma to the current estimate.
            * Apply the denoiser to obtain a clean prior estimate.
            * Solve a data-consistency subproblem (conjugate gradient)
              to combine the prior with the measurements.
        - Final data-consistency refinement (CG without prior).

    Parameters match the problem description and computational budget.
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

    # ---- Hyperparameters ----
    sigma_start = 20.0               # starting noise level
    sigma_end = max(net.sigma_min, 0.02)  # final noise level (>= sigma_min)
    num_levels = 12                  # number of sigma levels
    cg_max_iter = 15                 # CG iterations per subproblem
    cg_tol_rel = 1e-5                # relative CG tolerance
    final_cg_iter = 20               # extra CG iterations for final data consistency

    # ---- Logarithmic sigma schedule ----
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ---- Precompute zero observation for A^H A operator ----
    zeros_obs = torch.zeros_like(observation)

    # ---- Conjugate-gradient solver ----
    def cg_solve(rhs, x_init, beta):
        """
        Solve (A^H A + beta I) x = rhs using CG.
        - rhs, x_init: shape (1,2,320,320)
        - beta: scalar (can be 0)
        Returns x of same shape.
        """
        x = x_init.clone()
        # Compute initial residual: b - (A^H A + beta I) x
        Ax = 0.5 * forward_op.gradient(x, zeros_obs)   # A^H A x
        if beta != 0.0:
            Ax = Ax + beta * x
        r = rhs - Ax
        p = r.clone()
        r_dot = (r * r).sum()
        if r_dot < 1e-12:
            return x
        for _ in range(cg_max_iter):
            # M p = (A^H A + beta I) p
            Mp = 0.5 * forward_op.gradient(p, zeros_obs)
            if beta != 0.0:
                Mp = Mp + beta * p
            p_dot_Mp = (p * Mp).sum()
            if p_dot_Mp.abs() < 1e-12:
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

    # ---- Initialisation ----
    x = mvue.clone()          # current estimate of clean image

    # ---- Main HQS loop over noise levels ----
    for sigma in sigma_vals:
        # Add Gaussian noise to match the denoiser’s current noise level
        noise = torch.randn_like(x) * sigma
        x_noisy = x + noise

        # Denoising step: obtain a clean prior estimate
        sigma_t = torch.as_tensor(sigma, device=device)
        with torch.no_grad():
            x_clean = net(x_noisy, sigma_t)

        # Regularization weight
        beta = 1.0 / (sigma ** 2)

        # Data-consistency step: solve (A^H A + beta I) x = A^H y + beta * x_clean
        rhs = mvue + beta * x_clean
        x = cg_solve(rhs, x, beta)

    # ---- Final data-consistency without prior ----
    rhs_final = mvue
    # Temporarily increase CG iterations for better convergence
    old_cg_max = cg_max_iter
    cg_max_iter = final_cg_iter
    x = cg_solve(rhs_final, x, 0.0)
    cg_max_iter = old_cg_max  # restore (not needed further)

    return {'recon': x}