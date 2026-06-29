import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via Half‑Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser.

    Improvements over previous attempts:
    - Noise schedule starts at sigma = 1.0 (comparable to sigma_data = 0.5) so the
      denoiser operates in a range where it yields meaningful outputs.
    - Sufficiently many Conjugate Gradient (CG) iterations per outer loop for accurate
      data‑consistency solution.
    - Final gradient‑descent refinement on the data term to fine‑tune details.
    - Support masking to respect the coil‑sensitivity region.
    - All operations inside torch.no_grad() for efficiency.
    """
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # ------------------------------------------------------------------
    # Coil‑sensitivity support mask (only the region where maps are non‑zero
    # is constrained by the measurements).
    # ------------------------------------------------------------------
    maps = forward_op.maps                           # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)    # (1, 1, 320, 320)
    support = (maps_sq > 1e-4).float()                      # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)                 # (1, 2, 320, 320)

    # Zero observation needed for the CG operator (A^H A applied via gradient)
    zero_obs = torch.zeros_like(observation)

    # ------------------------------------------------------------------
    # Conjugate Gradient solver for the linear system
    #   (A^H A + ρ I) x = b
    # where b = A^H y + ρ z .
    # ------------------------------------------------------------------
    def cg_solve(b, rho, x_init, n_iter=15):
        """
        Solve (A^H A + rho*I) x = b with warm start x_init.
        Uses the fact that A^H A p = 0.5 * forward_op.gradient(p, zero_obs).
        """
        x = x_init.clone()
        # Compute residual: r = b - (A^H A + rho I) x
        # A^H A x = 0.5 * gradient(x, zero_obs)
        Ax = 0.5 * forward_op.gradient(x, zero_obs)
        r = b - (Ax + rho * x)
        p = r.clone()
        rsq = (r * r).sum()

        for _ in range(n_iter):
            Ap = 0.5 * forward_op.gradient(p, zero_obs) + rho * p
            alpha = rsq / (p * Ap).sum()
            x = x + alpha * p
            r = r - alpha * Ap
            rsq_new = (r * r).sum()
            if rsq_new < 1e-12:
                break
            beta = rsq_new / rsq
            p = r + beta * p
            rsq = rsq_new
        return x

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    sigma_data = net.sigma_data          # 0.5 (typical image std)
    sigma_max = 1.0                      # start with moderate noise
    sigma_min = net.sigma_min            # ≈ 0.02
    n_outer = 40                         # HQS iterations
    cg_iters = 15                        # CG steps per outer iteration
    final_grad_steps = 20                # gradient descent steps at the end
    final_step_size = 0.02               # small step for fine‑tuning

    # Geometric noise schedule
    t = torch.linspace(0.0, 1.0, n_outer, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (n_outer,)

    # ------------------------------------------------------------------
    # Main HQS loop
    # ------------------------------------------------------------------
    x = mvue.clone()
    with torch.no_grad():
        for i in range(n_outer):
            sigma = sigma_sched[i]
            rho = 1.0 / (sigma ** 2)     # penalty parameter

            # 1. Denoising step (prior)
            z = net(x, sigma.unsqueeze(0))          # D(x, σ)
            z = torch.nan_to_num(z, nan=0.0)
            z = z * support

            # 2. Data‑consistency step via CG
            b = mvue + rho * z                     # right‑hand side
            x = cg_solve(b, rho, x_init=x, n_iter=cg_iters)
            x = torch.nan_to_num(x, nan=0.0)
            x = x * support

        # 3. Final gradient descent on data fidelity only
        for _ in range(final_grad_steps):
            grad = forward_op.gradient(x, observation)   # 2·A^H(Ax – y)
            grad = torch.nan_to_num(grad, nan=0.0)
            x = x - final_step_size * grad
            x = torch.nan_to_num(x, nan=0.0)
            x = x * support

    recon = x * support
    return {"recon": recon}