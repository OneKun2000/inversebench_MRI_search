import torch
from typing import Dict, Any, Callable

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    """
    Accelerated multi-coil MRI reconstruction using an ADMM framework with
    a pretrained diffusion denoiser and conjugate‑gradient data‑consistency solver.

    The method alternates between:
      1. A quadratic data‑consistency subproblem solved with conjugate gradient (CG).
      2. A denoising step using the provided prior (net) with an annealed noise schedule.
      3. Dual variable update.

    After the main loop, a final CG solve with pure data consistency refines the result.
    """
    # -------------------------------------------------------------------------
    # Unpack inputs
    # -------------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # Pre‑compute constant quantities used throughout the algorithm
    # A^H y  (adjoint of measurement) is exactly the mvue provided.
    At_y = mvue.clone()
    zero_obs = torch.zeros_like(observation)

    # Helper: compute A^H A applied to a tensor via the forward_op.gradient
    # Note: forward_op.gradient(x, zero_obs) = 2 * A^H A x
    def AhA(x: torch.Tensor) -> torch.Tensor:
        return 0.5 * forward_op.gradient(x, zero_obs)

    # -------------------------------------------------------------------------
    # Conjugate gradient solver for positive definite linear system
    # Solves: (AhA + beta*I) x = b
    # -------------------------------------------------------------------------
    def cg_solve(A_func: Callable, b: torch.Tensor, x0: torch.Tensor,
                 max_iter: int = 15, tol: float = 1e-5) -> torch.Tensor:
        x = x0.clone()
        r = b - A_func(x)
        p = r.clone()
        rsold = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Ap = A_func(p)
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp.abs() < 1e-12:
                break
            alpha = rsold / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.dot(r.flatten(), r.flatten())
            if rsnew < tol:
                break
            beta = rsnew / rsold
            p = r + beta * p
            rsold = rsnew
        return x

    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------
    num_outer = 40               # ADMM outer iterations
    rho       = 0.3              # ADMM penalty parameter (fixed)
    cg_iters  = 12               # CG iterations per subproblem
    final_cg  = 20               # CG iterations for final refinement

    sigma_start = 20.0           # initial denoising level (strong smoothing)
    sigma_end   = net.sigma_min  # final denoising level (≈0.02)

    # Geometric noise schedule
    log_start = float(torch.log(torch.tensor(sigma_start)))
    log_end   = float(torch.log(torch.tensor(sigma_end)))
    sigma_sched = torch.exp(
        torch.linspace(log_start, log_end, num_outer, device=device)
    ).tolist()

    # -------------------------------------------------------------------------
    # ADMM loop
    # -------------------------------------------------------------------------
    x = mvue.clone()          # primal variable (reconstructed image)
    z = mvue.clone()          # auxiliary variable (denoised image)
    u = torch.zeros_like(x)   # scaled dual variable

    for i in range(num_outer):
        sigma_i = sigma_sched[i]
        sigma_t = torch.as_tensor(sigma_i, device=device).clamp(net.sigma_min, net.sigma_max)

        # ----- Data‑consistency subproblem (x update) -----
        # Solve (A^H A + rho I) x = A^H y + rho (z - u)
        rhs = At_y + rho * (z - u)
        def A_consistency(w: torch.Tensor) -> torch.Tensor:
            return AhA(w) + rho * w

        with torch.no_grad():
            x = cg_solve(A_consistency, rhs, x0=x, max_iter=cg_iters)
            # Clip to safe range to avoid numerical explosion
            x = x.clamp(-10.0, 10.0)

        # ----- Denoising step (z update) -----
        with torch.no_grad():
            z = net(x + u, sigma_t)
            z = z.clamp(-10.0, 10.0)

        # ----- Dual variable update with damping -----
        u = u + 0.8 * (x - z)
        u = u.clamp(-10.0, 10.0)

        # Safety: NaN/inf handling
        for t in (x, z, u):
            if torch.isnan(t).any() or torch.isinf(t).any():
                t.data = torch.nan_to_num(t.data, nan=0.0, posinf=10.0, neginf=-10.0)

    # -------------------------------------------------------------------------
    # Final pure data‑consistency refinement (no prior)
    # Solve (A^H A) x = A^H y using CG from the current estimate
    # -------------------------------------------------------------------------
    def A_pure(w: torch.Tensor) -> torch.Tensor:
        return AhA(w)

    with torch.no_grad():
        x = cg_solve(A_pure, At_y, x0=x, max_iter=final_cg)
        x = x.clamp(-10.0, 10.0)

    # -------------------------------------------------------------------------
    # Return result
    # -------------------------------------------------------------------------
    return {"recon": x}