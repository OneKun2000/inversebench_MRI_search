import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    """
    Accelerated multi-coil MRI reconstruction using corrected Plug-and-Play ADMM
    with a pretrained Gaussian denoiser (EDM diffusion model) as the image prior.

    The key improvement over the previous failed attempt is a factor‑2 correction in
    the data‑consistency subproblem: the right‑hand side must be 2 * A^H y + ρ*(x+u)
    because the gradient of the sum‑of‑squares data fit is 2 A^H (A(x)-y). The original
    code omitted this factor, leading to numeric divergence and NaN.

    The algorithm:
      1. Initialise primal variable x with the zero‑filled adjoint estimate (mvue)
         and scaled dual variable u with zeros.
      2. For each ADMM iteration:
         a. Solve the data‑consistency subproblem via conjugate gradient:
              (2 A^H A + ρ I) z = 2 A^H y + ρ (x + u)
         b. Denoising step (proximal mapping of the prior):
              v = z - u   →   x_new = net(v, σ_i)
         c. Dual update: u = u + (z - x_new)
      3. A final few gradient‑descent steps on pure data consistency to remove any
         residual aliasing.

    Parameters
    ----------
    kwargs : dict
        - observation : measured k‑space (torch.Tensor, shape (1,2,320,320))
        - forward_op  : MultiCoilMRI instance
        - mvue        : adjoint estimate (torch.Tensor, shape (1,2,320,320))
        - net         : callable denoiser (frozen)
        - device      : str (default "cuda:0")

    Returns
    -------
    dict with 'recon' containing the reconstructed image (1,2,320,320) on device.
    """
    # -----------------------------------------------------------------
    # Inputs
    # -----------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", "cuda:0")

    # -----------------------------------------------------------------
    # Hyperparameters
    # -----------------------------------------------------------------
    num_admm_iters = 25               # number of outer ADMM loops
    rho = 0.5                         # penalty parameter (must balance data vs prior)
    sigma_high = 20.0                 # initial denoising level
    sigma_low = net.sigma_min         # final denoising level
    cg_max_iter = 12                  # max CG iterations per subproblem
    cg_tol = 1e-5                     # CG stopping tolerance
    refine_steps = 8                  # final gradient‑descent steps
    refine_lr = 0.2                   # step size for final refinement

    # -----------------------------------------------------------------
    # Precomputed constants
    # -----------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)   # used for A^H A operator

    # Noise schedule: geometric decay from sigma_high to sigma_low
    sigma_schedule = sigma_high * (sigma_low / sigma_high) ** (
        torch.linspace(0.0, 1.0, num_admm_iters, device=device)
    )

    # -----------------------------------------------------------------
    # Conjugate gradient solver for (2 A^H A + ρ I) z = b
    # -----------------------------------------------------------------
    def cg_solve(b: torch.Tensor,
                 x0: torch.Tensor = None,
                 max_iter: int = cg_max_iter,
                 tol: float = cg_tol) -> torch.Tensor:
        # operator A(z) = gradient(z, zero_obs) + ρ * z
        def A_op(z: torch.Tensor) -> torch.Tensor:
            return forward_op.gradient(z, zero_obs) + rho * z

        # initialisation
        b = b.contiguous()
        x = torch.zeros_like(b) if x0 is None else x0.contiguous()
        r = b - A_op(x)
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        if rs_old <= tol:
            return x
        for _ in range(max_iter):
            Ap = A_op(p)
            alpha = rs_old / torch.dot(p.flatten(), Ap.flatten())
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = torch.dot(r.flatten(), r.flatten())
            if rs_new < tol:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new
        return x

    # -----------------------------------------------------------------
    # ADMM loop
    # -----------------------------------------------------------------
    x = mvue.clone()                 # primal variable
    u = torch.zeros_like(x)          # scaled dual variable

    for i in range(num_admm_iters):
        sigma_i = sigma_schedule[i].to(device)

        # --- data consistency subproblem (solve for z) ---
        rhs = 2.0 * mvue + rho * (x + u)          # correct scaled RHS
        with torch.no_grad():
            z = cg_solve(rhs, x0=x + u)

        # --- denoising / prior step ---
        v = z - u
        sigma_i_clamped = max(net.sigma_min, min(sigma_i.item(), net.sigma_max))
        with torch.no_grad():
            x_new = net(v, torch.as_tensor(sigma_i_clamped, device=device))

        # --- dual update ---
        u = u + (z - x_new)
        x = x_new

        # safety clipping to avoid extreme values
        x.clamp_(-8.0, 8.0)

    # -----------------------------------------------------------------
    # Final refinement: a few gradient‑descent steps on pure data consistency
    # -----------------------------------------------------------------
    for _ in range(refine_steps):
        grad = forward_op.gradient(x, observation)
        x = x - refine_lr * grad
        x.clamp_(-8.0, 8.0)

    # -----------------------------------------------------------------
    # Return result
    # -----------------------------------------------------------------
    return {"recon": x}