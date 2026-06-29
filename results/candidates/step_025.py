import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction via ADMM with a diffusion denoiser
    and a total‑variation post‑processor.

    The algorithm proceeds in three stages:
    1. Initialise with a high‑noise denoising of the zero‑filled adjoint to remove
       strong aliasing.
    2. Run a multi‑level ADMM loop with decreasing denoiser noise, where the
       x‑subproblem is solved by conjugate gradient and the v‑subproblem is the
       pretrained denoiser.
    3. Refine the result with a few gradient‑descent steps that combine data
       consistency and a small total‑variation regulariser.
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
    sigma_max = net.sigma_max               # approx 100
    sigma_min = net.sigma_min               # approx 0.02
    sigma_data = net.sigma_data             # 0.5
    num_levels = 20                         # number of sigma levels
    admm_inner = 3                          # ADMM iterations per level
    cg_iters = 12                           # CG iterations for x-update
    refine_iters = 15                       # final TV+data‑consistency steps
    tv_weight = 0.02                        # weight of TV regularisation

    # ---- Stage 1: initial denoising of the zero‑filled adjoint ----
    with torch.no_grad():
        sigma_init = torch.as_tensor(sigma_max * 0.95, device=device)
        x = net(mvue, sigma_init)

    # ---- ADMM variables ----
    v = x.clone()
    u = torch.zeros_like(x)

    # ---- sigma schedule (logarithmic) ----
    sigma_vals = torch.logspace(
        math.log10(sigma_max * 0.9),
        math.log10(sigma_min * 2.0),         # stop a bit above sigma_min for stability
        num_levels,
        device=device
    ).tolist()

    # ---- Helper: conjugate gradient for (AHA + rho*I) x = b ----
    def cg_solve(b, x_init, rho):
        zeros_obs = torch.zeros_like(observation)
        def AHA(v):
            return 0.5 * forward_op.gradient(v, zeros_obs)

        b = b.contiguous()
        x = x_init.contiguous()
        r = b - (AHA(x) + rho * x)
        p = r.clone()
        r_dot = torch.dot(r.ravel(), r.ravel())
        if r_dot < 1e-14:
            return x

        for _ in range(cg_iters):
            M_p = AHA(p) + rho * p
            p_dot_Mp = torch.dot(p.ravel(), M_p.ravel())
            if p_dot_Mp < 1e-14:
                break
            alpha = r_dot / p_dot_Mp
            x = x + alpha * p
            r_new = r - alpha * M_p
            r_new_dot = torch.dot(r_new.ravel(), r_new.ravel())
            if r_new_dot < 1e-14:
                break
            beta = r_new_dot / r_dot
            p = r_new + beta * p
            r = r_new
            r_dot = r_new_dot
        return x

    # ---- Precompute constant part of right‑hand side: A^H y ----
    with torch.no_grad():
        zeros = torch.zeros_like(x)
        Aty = -0.5 * forward_op.gradient(zeros, observation)

    # ---- Stage 2: multi‑level ADMM ----
    for sigma in sigma_vals:
        rho = 0.1 / (sigma ** 2)   # coupling strength (scaled down for stability)

        for _ in range(admm_inner):
            # Right‑hand side
            b = Aty + rho * (v - u)

            # x‑subproblem via CG
            x = cg_solve(b, x, rho)

            # v‑subproblem (denoiser)
            with torch.no_grad():
                sigma_t = torch.as_tensor(sigma, device=device)
                v = net(x + u, sigma_t)

            # Dual update
            u = u + (x - v)

    # ---- Stage 3: final refinement with data consistency and TV ----
    # Compute finite‑difference gradient for TV (L2‑TV gradient)
    def tv_gradient(img):
        # img shape (1,2,320,320)
        diff_x = torch.diff(img, dim=2)   # (1,2,319,320)
        diff_y = torch.diff(img, dim=3)   # (1,2,320,319)
        # pad back to (1,2,320,320)
        gx = torch.nn.functional.pad(diff_x, (0,0,0,1), mode='constant', value=0)
        gy = torch.nn.functional.pad(diff_y, (0,1,0,0), mode='constant', value=0)
        # L2 norm along channels (real/imag)
        norm = torch.sqrt(gx ** 2 + gy ** 2 + 1e-10)   # (1,2,320,320)
        grad = torch.cat([
            torch.diff(gx / norm, dim=2, prepend=torch.zeros_like(gx[:,:,:1,:])),
            torch.diff(gy / norm, dim=3, prepend=torch.zeros_like(gy[:,:,:,:1]))
        ], dim=1)   # shape? Actually we want gradient w.r.t. img, so we compute divergence.
        # Simpler: use the standard TV proximal via dual approach, but we approximate
        # by gradient of TV: div( grad(img) / |grad(img)| )
        # Here we compute divergence of the normalised gradient.
        # gx_norm = gx / norm, gy_norm = gy / norm
        gx_norm = gx / norm
        gy_norm = gy / norm
        div_x = torch.diff(gx_norm, dim=2, prepend=torch.zeros_like(gx_norm[:,:,:1,:]))
        div_y = torch.diff(gy_norm, dim=3, prepend=torch.zeros_like(gy_norm[:,:,:,:1]))
        tv_grad = div_x + div_y
        return tv_grad

    # Gradient descent on f(x) + tv_weight * TV(x)
    with torch.no_grad():
        step = 5e-3   # small step size for stability
        for _ in range(refine_iters):
            grad_data = forward_op.gradient(x, observation)   # gradient of data term
            grad_tv = tv_gradient(x)
            grad_total = grad_data + tv_weight * grad_tv
            # Adaptive step size based on gradient norm
            gnorm = grad_total.flatten().norm()
            if gnorm > 1e-8:
                step_adj = step * (x.flatten().norm() / (gnorm + 1e-8))
            else:
                step_adj = step
            x = x - step_adj * grad_total

    return {'recon': x}