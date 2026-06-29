import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via Plug‑and‑Play ADMM
    with a pretrained diffusion denoiser as the proximal operator.
    The data‑consistency subproblem is solved by a robust conjugate gradient
    method, avoiding numerical instabilities.
    """
    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---- Move to device and set network to eval mode ----
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Hyperparameters ----
    sigma_start = 1.0                    # initial denoiser noise level
    sigma_end = max(net.sigma_min, 0.03) # final noise level (≥ sigma_min)
    num_levels = 10                      # number of sigma levels
    admm_inner = 2                       # ADMM iterations per level
    cg_iters = 10                        # CG iterations for x‑update
    final_gd_iters = 20                  # final gradient descent steps

    # ---- ADMM variables ----
    x = mvue.clone()
    v = mvue.clone()
    u = torch.zeros_like(x)

    # ---- Sigma schedule (logarithmic) ----
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ---- Helper: robust conjugate gradient ----
    def cg_solve(b, x_init, rho):
        """
        Solve (A^H A + rho*I) x = b via CG.
        A^H A is computed as 0.5 * gradient(x, zeros_obs).
        """
        zeros_obs = torch.zeros_like(observation)
        def AHA(v):
            return 0.5 * forward_op.gradient(v, zeros_obs)
        b = b.contiguous()
        x = x_init.contiguous()
        r = b - (AHA(x) + rho * x)
        p = r.clone()
        r_dot = torch.dot(r.ravel(), r.ravel())
        if r_dot < 1e-12:
            return x
        for _ in range(cg_iters):
            M_p = AHA(p) + rho * p
            p_dot_Mp = torch.dot(p.ravel(), M_p.ravel())
            if p_dot_Mp < 1e-12:
                break
            alpha = r_dot / p_dot_Mp
            x = x + alpha * p
            r_new = r - alpha * M_p
            r_new_dot = torch.dot(r_new.ravel(), r_new.ravel())
            if r_new_dot < 1e-12:
                break
            beta = r_new_dot / r_dot
            p = r_new + beta * p
            r = r_new
            r_dot = r_new_dot
        return x

    # ---- Main ADMM loop ----
    for sigma in sigma_vals:
        rho = 1.0 / (sigma ** 2)   # coupling strength
        for _ in range(admm_inner):
            # Right‑hand side: b = A^H y + rho * (v - u)
            b = -0.5 * forward_op.gradient(torch.zeros_like(x), observation) \
                + rho * (v - u)
            # Solve x‑subproblem via CG
            x = cg_solve(b, x, rho)

            # Proximal (denoising) step
            with torch.no_grad():
                sigma_t = torch.as_tensor(sigma, device=device)
                v = net(x + u, sigma_t)

            # Dual update
            u = u + (x - v)

    # ---- Final data‑consistency refinement ----
    with torch.no_grad():
        for _ in range(final_gd_iters):
            grad = forward_op.gradient(x, observation)
            # Adaptive step size based on gradient norm
            step = 1e-3 * (x.norm() / (grad.norm() + 1e-8))
            x = x - step * grad

    return {'recon': x}