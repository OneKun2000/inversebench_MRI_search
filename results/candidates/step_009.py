import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    """
    Accelerated multi-coil MRI reconstruction using a plug-and-play ADMM
    with a pretrained Gaussian denoiser (EDM diffusion model) as the image prior.

    Parameters
    ----------
    kwargs : dict
        Must contain:
          - observation: torch.Tensor, shape (1,2,320,320)
          - forward_op: MultiCoilMRI instance
          - mvue: torch.Tensor, shape (1,2,320,320)
          - net: callable denoiser, invoked as net(x_noisy, sigma)
          - device: str, default "cuda:0"

    Returns
    -------
    dict with key 'recon' containing the reconstructed image tensor
    of shape (1,2,320,320).
    """
    # Extract inputs
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", "cuda:0")

    # Hyperparameters (tuned for performance / time trade-off)
    num_admm_iters = 30
    rho = 0.2               # data consistency weight
    sigma_high = 10.0       # initial noise level for denoiser
    sigma_low = net.sigma_min  # final noise level (~0.02)
    cg_steps = 12            # conjugate gradient iterations per ADMM step
    cg_tol = 1e-6

    # Precompute A^T y (adjoint estimate)
    At_y = mvue  # already provided

    # Create a zero observation for the A^T A operator
    zero_obs = torch.zeros_like(observation)

    # Linear operator for CG (A^T A + rho I)
    def A_t_A_plus_rho(z: torch.Tensor) -> torch.Tensor:
        # z: (1,2,320,320)
        return forward_op.gradient(z, zero_obs) + rho * z

    # Conjugate gradient solver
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

    # Initialize primal and dual variables
    x = mvue.clone()  # current reconstruction
    u = torch.zeros_like(x)  # scaled dual variable

    # Generate noise level schedule (geometric decay)
    sigma_schedule = sigma_high * (sigma_low / sigma_high) ** (torch.linspace(0, 1, num_admm_iters))

    # Main ADMM loop
    for i in range(num_admm_iters):
        sigma_i = sigma_schedule[i].to(device)

        # ----- Data consistency subproblem -----
        # Solve (A^T A + rho I) z = At_y + rho * (x + u)
        rhs = At_y + rho * (x + u)
        with torch.no_grad():
            z = cg_solve(A_t_A_plus_rho, rhs, x0=x + u, max_iter=cg_steps, tol=cg_tol)

        # ----- Denoising subproblem (proximal operator for prior) -----
        # v = z - u
        v = z - u
        with torch.no_grad():
            x_new = net(v, sigma_i)

        # ----- Dual update -----
        u = u + (z - x_new)

        # Update current estimate
        x = x_new

    # Return reconstruction
    return {"recon": x}