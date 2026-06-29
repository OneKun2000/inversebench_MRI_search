import torch
import math

def solve(**kwargs):
    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---- Move to device and freeze the denoiser ----
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Algorithm parameters ----
    num_levels = 20                     # number of sigma levels
    admm_inner = 3                      # ADMM iterations per level
    cg_iters = 15                       # CG iterations for x‑update
    final_cg_iters = 25                 # final data‑consistency CG steps
    sigma_max = net.sigma_max           # ~100
    sigma_min = net.sigma_min           # ~0.02
    clamp_val = 1.0                     # keep values bounded

    # ---- Log‑spaced sigma schedule (high → low) ----
    sigma_vals = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        num_levels,
        device=device
    ).tolist()

    # ---- Initialise variables ----
    x = mvue.clone()                    # primal variable
    v = mvue.clone()                    # auxiliary variable (denoised)
    u = torch.zeros_like(x)             # scaled dual variable

    # ---- Conjugate‑gradient solver for (A^H A + rho I) x = b ----
    def cg_solve(b, x_init, rho, max_iter=cg_iters):
        zeros_obs = torch.zeros_like(observation)
        def AHA(v):
            # gradient returns 2 A^H A v → divide by 2
            return 0.5 * forward_op.gradient(v, zeros_obs)
        b = b.contiguous()
        x = x_init.contiguous()
        r = b - (AHA(x) + rho * x)
        p = r.clone()
        r_dot = torch.dot(r.ravel(), r.ravel())
        if r_dot < 1e-14:
            return x
        for _ in range(max_iter):
            Ap = AHA(p) + rho * p
            pAp = torch.dot(p.ravel(), Ap.ravel())
            if pAp < 1e-14:
                break
            alpha = r_dot / pAp
            x = x + alpha * p
            r_new = r - alpha * Ap
            r_new_dot = torch.dot(r_new.ravel(), r_new.ravel())
            if r_new_dot < 1e-14:
                break
            beta = r_new_dot / r_dot
            p = r_new + beta * p
            r = r_new
            r_dot = r_new_dot
        return x

    # ---- Main ADMM loop (from coarse to fine detail) ----
    for sigma in sigma_vals:
        rho = 1.0 / (sigma ** 2)               # coupling strength
        for _ in range(admm_inner):
            # Right‑hand side: b = A^H y + rho (v - u)
            Ah_y = -0.5 * forward_op.gradient(torch.zeros_like(x), observation)
            b = Ah_y + rho * (v - u)
            # x‑subproblem solved by CG
            x = cg_solve(b, x, rho)

            # Prior (denoising) step
            with torch.no_grad():
                sigma_t = torch.as_tensor(sigma, device=device)
                v = net(x + u, sigma_t)

            # Dual update
            u = u + (x - v)

            # Clip values to avoid divergence
            x.clamp_(-clamp_val, clamp_val)
            v.clamp_(-clamp_val, clamp_val)

    # ---- Final data‑consistency refinement (no regularization) ----
    def final_cg(b, x_init, max_iter=final_cg_iters):
        zeros_obs = torch.zeros_like(observation)
        def AHA(v):
            return 0.5 * forward_op.gradient(v, zeros_obs)
        b = b.contiguous()
        x = x_init.contiguous()
        r = b - AHA(x)
        p = r.clone()
        r_dot = torch.dot(r.ravel(), r.ravel())
        if r_dot < 1e-14:
            return x
        for _ in range(max_iter):
            Ap = AHA(p)
            pAp = torch.dot(p.ravel(), Ap.ravel())
            if pAp < 1e-14:
                break
            alpha = r_dot / pAp
            x = x + alpha * p
            r_new = r - alpha * Ap
            r_new_dot = torch.dot(r_new.ravel(), r_new.ravel())
            if r_new_dot < 1e-14:
                break
            beta = r_new_dot / r_dot
            p = r_new + beta * p
            r = r_new
            r_dot = r_new_dot
        return x

    Ah_y = -0.5 * forward_op.gradient(torch.zeros_like(x), observation)
    x = final_cg(Ah_y, x)
    x.clamp_(-clamp_val, clamp_val)

    return {'recon': x}