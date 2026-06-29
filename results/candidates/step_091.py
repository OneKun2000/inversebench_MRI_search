import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Half‑Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser. The algorithm improves upon earlier attempts
    by:
      – Spending more outer iterations (80) with a geometrically spaced noise schedule
        that lingers longer at low noise levels.
      – Using a warm‑start data‑consistency step (conjugate gradient) before the
        main loop.
      – Adapting the number of CG iterations per outer step based on the noise level
        (more when the data term dominates, fewer when the prior dominates).
      – A final fine‑tuning gradient‑descent stage on data consistency.
    This yields a robust reconstruction that leverages the strong diffusion prior
    while maintaining accuracy.
    """
    # ----------------------------------------------------------------
    # 1. Extract arguments and pre‑compute auxiliary quantities
    # ----------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support mask – outside this region the image is not constrained
    maps = forward_op.maps                              # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                   # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1)         # (1, 2, 320, 320)

    # Zero observation used for computing the AᴴA term
    zero_obs = torch.zeros_like(observation)

    # ----------------------------------------------------------------
    # 2. Conjugate‑gradient solver for (AᴴA + ρI)x = b
    # ----------------------------------------------------------------
    def cg_solve(b, rho, x_init, n_iter=15):
        """
        Solve (AᴴA + ρI) x = b using conjugate gradient.
        AᴴA is computed via 0.5 * forward_op.gradient(x, zero_obs).
        """
        x = x_init.clone()
        # r = b - (AᴴA + ρI) x0
        Ax = 0.5 * forward_op.gradient(x, zero_obs)   # = AᴴA x
        r = b - (Ax + rho * x)
        p = r.clone()
        rsq = torch.sum(r * r)

        for _ in range(n_iter):
            Ap = 0.5 * forward_op.gradient(p, zero_obs) + rho * p
            alpha = rsq / torch.sum(p * Ap)
            x = x + alpha * p
            r = r - alpha * Ap
            rsq_new = torch.sum(r * r)
            if rsq_new < 1e-12:
                break
            beta = rsq_new / rsq
            p = r + beta * p
            rsq = rsq_new
        return x

    # ----------------------------------------------------------------
    # 3. Algorithm hyper‑parameters
    # ----------------------------------------------------------------
    n_outer = 80                        # number of outer HQS iterations
    sigma_max = 50.0                    # starting noise level (strong denoising)
    sigma_min = net.sigma_min           # ≈ 0.02

    # Geometric noise schedule – more steps at low sigma to refine details
    t = torch.linspace(0.0, 1.0, n_outer, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (n_outer,)

    # ----------------------------------------------------------------
    # 4. Stage 1: Warm‑start data consistency
    # ----------------------------------------------------------------
    x = mvue.clone()
    # Solve (AᴴA + 0.01 I) x = Aᴴy to get a clean initial estimate
    with torch.no_grad():
        x = cg_solve(mvue, rho=0.01, x_init=x, n_iter=30)
        x = torch.nan_to_num(x, nan=0.0)
        x = x * support_2ch

    # ----------------------------------------------------------------
    # 5. Stage 2: Main HQS loop with adaptive CG
    # ----------------------------------------------------------------
    with torch.no_grad():
        for i in range(n_outer):
            sigma = sigma_sched[i]          # scalar

            # ---- Denoising step (diffusion prior) ----
            z = net(x, sigma.unsqueeze(0))  # D(x, σ)
            z = torch.nan_to_num(z, nan=0.0, posinf=100.0, neginf=-100.0)
            z = z * support_2ch

            # ---- Data consistency step ----
            rho = 1.0 / (sigma ** 2)        # penalty parameter
            b = mvue + rho * z              # right‑hand side Aᴴy + ρz

            # Adaptive CG iterations: more when ρ is small (sigma large)
            if sigma > 2.0:
                cg_iters = 15
            else:
                cg_iters = 5
            x = cg_solve(b, rho, x_init=x, n_iter=cg_iters)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

    # ----------------------------------------------------------------
    # 6. Stage 3: Final data‑consistency refinement (gradient descent)
    # ----------------------------------------------------------------
    with torch.no_grad():
        step_size = 0.05
        for _ in range(20):
            grad = forward_op.gradient(x, observation)   # 2·Aᴴ(Ax – y)
            grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
            x = x - step_size * grad
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

    recon = x * support_2ch
    return {"recon": recon}