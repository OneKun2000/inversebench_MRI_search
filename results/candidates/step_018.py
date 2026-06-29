import torch

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using Half-Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser as the proximal operator.
    The data-consistency subproblem is solved via conjugate gradient (CG)
    with safeguards against division by zero.
    """
    # ---- Unpack inputs ----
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

    # ---- Parameters ----
    num_outer = 20                 # number of HQS iterations
    num_cg = 12                    # CG inner iterations (per outer)
    sigma_min = net.sigma_min      # ~0.02
    sigma_max = net.sigma_max      # ~100
    sigma_data = net.sigma_data    # 0.5

    # Sigma schedule: logarithmic from 2.0 down to sigma_min
    sigma_start = 2.0
    sigma_sched = torch.logspace(
        start=torch.log10(torch.tensor(sigma_start, device=device)),
        end=torch.log10(torch.tensor(sigma_min, device=device)),
        steps=num_outer,
        device=device,
    )

    # ---- Initialise ----
    x = mvue.clone().detach()      # shape (1,2,320,320)

    # ---- Helper: robust CG ----
    def cg_solve(A, b, x_init, lam, max_iters=20, tol=1e-8):
        """
        Solve (A^H A + lam*I) x = b  using CG.
        A is accessed via forward_op.forward and forward_op.gradient.
        b = A^H y + lam * z (precomputed).
        x_init is initial guess.
        Returns x.
        """
        x = x_init.clone()
        # residual r = b - (A^H A + lam I) x
        Ax = 0.5 * forward_op.gradient(x, torch.zeros_like(observation))  # A^H A x
        r = b - (Ax + lam * x)
        p = r.clone()
        r_dot = (r * r).sum().item()
        if r_dot < tol:
            return x

        zeros_obs = torch.zeros_like(observation)
        eps_rel = 1e-12  # small epsilon to avoid division by zero

        for _ in range(max_iters):
            # Compute M p = (A^H A + lam I) p
            Ap = 0.5 * forward_op.gradient(p, zeros_obs)  # A^H A p
            Mp = Ap + lam * p
            p_dot_Mp = (p * Mp).sum().item()
            if p_dot_Mp <= eps_rel:
                # degenerate; break
                break
            alpha = r_dot / p_dot_Mp
            x = x + alpha * p
            r_new = r - alpha * Mp
            r_new_dot = (r_new * r_new).sum().item()
            if r_new_dot < tol:
                break
            beta = r_new_dot / (r_dot + eps_rel)
            p = r_new + beta * p
            r = r_new
            r_dot = r_new_dot
        return x

    # ---- Main HQS loop ----
    for outer_idx in range(num_outer):
        sigma = sigma_sched[outer_idx].item()

        # 1) Denoising step: z = D(x, sigma)
        with torch.no_grad():
            sigma_tensor = torch.as_tensor(sigma, device=device)
            z = net(x, sigma_tensor)   # (1,2,320,320)

        # 2) Data-consistency step: solve (A^H A + lam I) x = A^H y + lam z
        lam = (sigma_data / sigma) ** 2   # coupling parameter

        # Pre-compute b = A^H y + lam * z
        # A^H y = -0.5 * gradient(0, observation)   (since gradient(0,obs) = -2 A^H y)
        with torch.no_grad():
            AHy = -0.5 * forward_op.gradient(torch.zeros_like(z), observation)
            b = AHy + lam * z

        # CG solve
        x = cg_solve(forward_op, b, x_init=x, lam=lam, max_iters=num_cg, tol=1e-8)

        # Clamp to stable range (typical magnitude up to ~2.5)
        with torch.no_grad():
            x.clamp_(-2.5, 2.5)

    # ---- Final light data-consistency refinement (gradient descent) ----
    with torch.no_grad():
        grad = forward_op.gradient(x, observation)
        # Step size: small fraction of current image norm / gradient norm
        step = 1e-4 * (x.norm() / (grad.norm() + 1e-12))
        x = x - step * grad

    return {'recon': x}