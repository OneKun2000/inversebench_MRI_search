import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Half‑Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser as the proximal operator.

    The algorithm alternates between:
      1. A denoising step that applies the diffusion prior at a geometrically decreasing
         noise level σ, providing strong coarse‑to‑fine regularization.
      2. A data‑consistency step that solves (AᴴA + ρI)x = Aᴴy + ρz via conjugate gradient,
         where ρ = 1/σ² balances the prior and the measurement model.

    This scheme is robust and automatically handles the scaling of the gradient. The
    noise schedule starts from a high σ (strong denoising) down to σ_min, allowing
    the reconstruction to capture global structure first and refine details later.
    """
    # ------------------------------------------------------------------
    # 1. Extract arguments and pre‑compute auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support mask – outside this region the image is not constrained
    maps = forward_op.maps                               # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True) # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                    # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)               # (1, 2, 320, 320)

    # Zero observation for computing AᴴA term (needed by the CG solver)
    zero_obs = torch.zeros_like(observation)

    # ------------------------------------------------------------------
    # 2. Helper: Conjugate Gradient solver for (AᴴA + ρI) x = b
    # ------------------------------------------------------------------
    def cg_solve(b, rho, x0, n_iter=15):
        """
        Solve (AᴴA + ρI)x = b using conjugate gradient.
        AᴴA is applied via 0.5 * forward_op.gradient(x, zero_obs).
        """
        x = x0.clone()
        # r = b - (AᴴA + ρI)x0
        r = b - (0.5 * forward_op.gradient(x, zero_obs) + rho * x)
        p = r.clone()
        rsq = torch.sum(r ** 2)

        for _ in range(n_iter):
            # Apply (AᴴA + ρI) to p
            Ap = 0.5 * forward_op.gradient(p, zero_obs) + rho * p
            alpha = rsq / torch.sum(p * Ap)
            x = x + alpha * p
            r = r - alpha * Ap
            rsq_new = torch.sum(r ** 2)
            if rsq_new < 1e-12:
                break
            beta = rsq_new / rsq
            p = r + beta * p
            rsq = rsq_new
        return x

    # ------------------------------------------------------------------
    # 3. Algorithm hyper‑parameters
    # ------------------------------------------------------------------
    n_outer = 40                     # number of HQS outer iterations
    cg_iters = 10                    # CG iterations per solve (sufficient with warm‑start)
    sigma_max = 50.0                 # starting noise level (strong denoising)
    sigma_min = net.sigma_min        # ≈ 0.02

    # Geometric noise schedule
    t = torch.linspace(0.0, 1.0, n_outer, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (n_outer,)

    # ------------------------------------------------------------------
    # 4. Main reconstruction loop
    # ------------------------------------------------------------------
    x = mvue.clone()                 # initialise with zero‑filled adjoint
    with torch.no_grad():
        for i in range(n_outer):
            sigma = sigma_sched[i]   # scalar

            # ---- Denoising (prior) step ----
            z = net(x, sigma.unsqueeze(0))   # D(x, σ)
            z = torch.nan_to_num(z, nan=0.0, posinf=100.0, neginf=-100.0)
            z = z * support

            # ---- Data‑consistency step ----
            rho = 1.0 / (sigma ** 2)         # penalty parameter
            rhs = mvue + rho * z             # Aᴴy + ρz
            x = cg_solve(rhs, rho, x0=x, n_iter=cg_iters)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support

    # ------------------------------------------------------------------
    # 5. Final data‑consistency refinement (without denoising)
    # ------------------------------------------------------------------
    with torch.no_grad():
        for _ in range(15):
            grad = forward_op.gradient(x, observation)   # 2·Aᴴ(Ax – y)
            grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
            x = x - 0.05 * grad
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support

    recon = x * support
    return {"recon": recon}