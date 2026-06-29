import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    """
    Accelerated multi‑coil MRI reconstruction using Plug‑and‑Play ADMM
    with a pretrained diffusion denoiser (EDM) as the image prior.
    Corrects the scaling of the forward operator and uses a geometric
    noise schedule to stabilise convergence.
    """
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", "cuda:0")

    # ------------------------------------------------------------------
    # Hyperparameters
    # ------------------------------------------------------------------
    num_admm_iters = 20            # number of ADMM outer loops
    rho = 1.0                     # penalty parameter
    cg_max_iter = 10              # CG inner iterations
    cg_tol = 1e-6                 # CG residual tolerance

    # Noise level schedule: geometric from sigma_max down to sigma_min
    sigma_high = float(net.sigma_max)   # ~100
    sigma_low = float(net.sigma_min)    # ~0.02
    sigmas = sigma_high * (sigma_low / sigma_high) ** (torch.linspace(0, 1, num_admm_iters))
    sigmas = sigmas.to(device)

    # Zero observation for the A^H A operator
    zero_obs = torch.zeros_like(observation)

    # ------------------------------------------------------------------
    # Helper: operator L(z) = A^H A(z) + rho * z
    # ------------------------------------------------------------------
    def L(z: torch.Tensor) -> torch.Tensor:
        # gradient(z, zero_obs) = 2 * A^H A(z)   --> A^H A(z) = 0.5 * gradient(z, zero_obs)
        return 0.5 * forward_op.gradient(z, zero_obs) + rho * z

    # ------------------------------------------------------------------
    # Conjugate Gradient solver for (A^H A + rho I) x = b
    # ------------------------------------------------------------------
    def cg_solve(A_func, b: torch.Tensor, x0: torch.Tensor = None,
                 max_iter: int = 20, tol: float = 1e-6) -> torch.Tensor:
        b = b.contiguous()
        if x0 is None:
            x = torch.zeros_like(b)
        else:
            x = x0.contiguous()
        r = b - A_func(x)
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        if rs_old <= tol:
            return x
        for _ in range(max_iter):
            Ap = A_func(p)
            alpha = rs_old / torch.dot(p.flatten(), Ap.flatten())
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = torch.dot(r.flatten(), r.flatten())
            if rs_new < tol:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new
        return x

    # ------------------------------------------------------------------
    # Initialise ADMM variables
    # ------------------------------------------------------------------
    x = mvue.clone()          # primal variable for data subproblem
    z = mvue.clone()          # denoised primal (prior prox)
    u = torch.zeros_like(x)   # scaled dual variable

    # ------------------------------------------------------------------
    # Main ADMM loop
    # ------------------------------------------------------------------
    for i in range(num_admm_iters):
        sigma = sigmas[i]

        # --- Data consistency subproblem ---
        # Solve (A^H A + rho I) x_new = A^H y + rho (z - u)
        rhs = mvue + rho * (z - u)
        with torch.no_grad():
            x_new = cg_solve(L, rhs, x0=x, max_iter=cg_max_iter, tol=cg_tol)

        # --- Prior prox via denoiser ---
        with torch.no_grad():
            z_new = net(x_new + u, sigma)

        # --- Dual update ---
        u = u + (x_new - z_new)

        # --- Update variables for next iteration ---
        x = x_new
        z = z_new

    # ------------------------------------------------------------------
    # Return the denoised reconstruction (z is the final estimate)
    # ------------------------------------------------------------------
    return {"recon": z}