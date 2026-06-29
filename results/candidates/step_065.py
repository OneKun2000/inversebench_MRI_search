import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # ----------------------------------------------------------------------
    # Unpack inputs
    # ----------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]                     # A^H y
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # ----------------------------------------------------------------------
    # Coil support mask (region where coil sensitivity is non‑zero)
    # ----------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                          # (1, C, 320, 320)
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        support_mask = support.expand(-1, 2, -1, -1)         # (1, 2, 320, 320)

    # ----------------------------------------------------------------------
    # Helper: Pre‑compute zero observation for A^H A operator
    # ----------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)

    def AhA(x: torch.Tensor) -> torch.Tensor:
        """Compute A^H A x using the gradient of 0.5*||Ax||^2."""
        return forward_op.gradient(x, zero_obs)   # gradient of (1/2)*||Ax-0||^2 = A^H A x

    # ----------------------------------------------------------------------
    # Conjugate Gradient solver for (A^H A + beta I) x = b
    # ----------------------------------------------------------------------
    def conjugate_gradient(b: torch.Tensor, x0: torch.Tensor, beta: float,
                           max_iter: int = 12, tol: float = 1e-6) -> torch.Tensor:
        x = x0.clone().contiguous()
        r = b - (AhA(x) + beta * x)
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Ap = AhA(p) + beta * p
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp.abs() < 1e-12:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = torch.dot(r.flatten(), r.flatten())
            if rs_new.sqrt() < tol:
                break
            beta_cg = rs_new / rs_old
            p = r + beta_cg * p
            rs_old = rs_new
        return x

    # ----------------------------------------------------------------------
    # Parameters
    # ----------------------------------------------------------------------
    num_outer   = 30                # number of HQS iterations (sigma steps)
    sigma_start = 5.0               # initial denoising level
    sigma_end   = net.sigma_min     # final denoising level (~0.02)
    cg_iters    = 10                # CG iterations per outer step
    final_cg_iters = 12            # CG iterations for final refinement

    # Geometric schedule for sigma
    log_start = torch.log(torch.tensor(sigma_start, device=device))
    log_end   = torch.log(torch.tensor(sigma_end, device=device))
    sigma_sched = torch.linspace(log_start, log_end, num_outer, device=device).exp()

    # ----------------------------------------------------------------------
    # Initialisation: use the zero‑filled adjoint (mvue)
    # ----------------------------------------------------------------------
    x = mvue.clone() * support_mask

    # ----------------------------------------------------------------------
    # Main HQS loop
    # ----------------------------------------------------------------------
    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device)

        # Denoising step (proximal of prior)
        with torch.no_grad():
            v = net(x, sigma_t) * support_mask

        # Data-consistency step: solve (A^H A + beta I) x = A^H y + beta v
        beta_i = 1.0 / (sigma_i * sigma_i)   # weight for the denoised estimate
        rhs = mvue + beta_i * v
        x = conjugate_gradient(rhs, x0=x, beta=beta_i, max_iter=cg_iters)
        x = x * support_mask

    # ----------------------------------------------------------------------
    # Final data-consistency refinement (pure least squares, beta=0)
    # ----------------------------------------------------------------------
    rhs_pure = mvue
    x = conjugate_gradient(rhs_pure, x0=x, beta=0.0, max_iter=final_cg_iters)
    x = x * support_mask

    # ----------------------------------------------------------------------
    # Return the reconstruction
    # ----------------------------------------------------------------------
    return {"recon": x}