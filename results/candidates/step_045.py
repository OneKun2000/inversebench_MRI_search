import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # -----------------------------------------------------------------
    # Extract inputs
    # -----------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -----------------------------------------------------------------
    # Hyperparameters
    # -----------------------------------------------------------------
    num_admm_iters = 12           # outer ADMM iterations
    rho            = 0.5          # penalty parameter
    sigma_high     = 8.0          # initial denoising level
    sigma_low      = net.sigma_min  # final denoising level
    cg_max_iter    = 10           # max CG iterations per subproblem
    cg_tol         = 1e-4         # relative residual tolerance
    refine_steps   = 10           # final gradient‑descent steps
    refine_lr      = 0.1          # step size for final refinement

    # -----------------------------------------------------------------
    # Precompute the diagonal of A^H A (sum of squared coil‑sensitivity magnitudes)
    # and the preconditioner: M = 1/(2*diag + rho)
    # -----------------------------------------------------------------
    # maps: (1, C, 320, 320) complex → real magnitude squared, sum over coils
    maps = forward_op.maps                    # complex tensor
    diag = torch.sum(torch.abs(maps) ** 2, dim=1, keepdim=True)  # (1,1,320,320)
    eps   = 1e-8
    M     = 1.0 / (2.0 * diag + rho + eps)    # preconditioner, same shape as diag

    # Dummy zero observation for the homogeneous operator
    zero_obs = torch.zeros_like(observation)

    # -----------------------------------------------------------------
    # Conjugate gradient solver (preconditioned) for (2 A^H A + ρ I) z = b
    # -----------------------------------------------------------------
    def cg_solve(b: torch.Tensor,
                 x0: torch.Tensor = None,
                 max_iter: int = cg_max_iter,
                 tol: float = cg_tol) -> torch.Tensor:
        # Operator: A(z) = gradient(z, zero_obs) + rho * z
        def A_op(z: torch.Tensor) -> torch.Tensor:
            return forward_op.gradient(z, zero_obs) + rho * z

        b = b.contiguous()
        x = torch.zeros_like(b) if x0 is None else x0.contiguous()
        r = b - A_op(x)
        # Preconditioned residual
        z = M * r                     # M broadcasts over channels
        p = z.clone()
        rz = torch.dot(r.flatten(), z.flatten())
        b_norm = torch.norm(b.flatten())
        if b_norm == 0.0:
            return x
        for it in range(max_iter):
            Ap = A_op(p)
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 0.0:          # safeguard; should not happen
                break
            alpha = rz / pAp
            x = x + alpha * p
            r_new = r - alpha * Ap
            if torch.norm(r_new.flatten()) / b_norm < tol:
                break
            z_new = M * r_new
            rz_new = torch.dot(r_new.flatten(), z_new.flatten())
            beta = rz_new / rz
            p = z_new + beta * p
            r = r_new
            rz = rz_new
        return x

    # -----------------------------------------------------------------
    # Noise schedule (geometric decay)
    # -----------------------------------------------------------------
    sigma_schedule = sigma_high * (sigma_low / sigma_high) ** (
        torch.linspace(0.0, 1.0, num_admm_iters, device=device)
    )

    # -----------------------------------------------------------------
    # ADMM loop
    # -----------------------------------------------------------------
    x = mvue.clone()               # primal variable
    u = torch.zeros_like(x)        # scaled dual variable

    for i in range(num_admm_iters):
        sigma_i = sigma_schedule[i].item()
        sigma_i_clamped = max(net.sigma_min, min(sigma_i, net.sigma_max))
        sigma_tensor = torch.as_tensor(sigma_i_clamped, device=device)

        # --- Data consistency subproblem: solve for z ---
        rhs = 2.0 * mvue + rho * (x + u)
        with torch.no_grad():
            z = cg_solve(rhs, x0=x + u)

        # --- Denoising (proximal operator of the prior) ---
        v = z - u
        with torch.no_grad():
            x_new = net(v, sigma_tensor)

        # --- Dual update ---
        u = u + (z - x_new)
        x = x_new

        # Safety clip to avoid extreme values
        x.clamp_(-10.0, 10.0)
        u.clamp_(-10.0, 10.0)

    # -----------------------------------------------------------------
    # Final gradient‑descent refinement on pure data consistency
    # -----------------------------------------------------------------
    for _ in range(refine_steps):
        grad = forward_op.gradient(x, observation)
        x = x - refine_lr * grad
        x.clamp_(-10.0, 10.0)

    # -----------------------------------------------------------------
    # Return result
    # -----------------------------------------------------------------
    return {"recon": x}