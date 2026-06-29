import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # ----------------------------------------------------------------------
    # Extract inputs and device
    # ----------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # ----------------------------------------------------------------------
    # Coil sensitivity support mask
    # ----------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        support_mask = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()  # (1,1,320,320)
        support_mask = support_mask.expand(-1, 2, -1, -1).contiguous()  # (1,2,320,320)

    # ----------------------------------------------------------------------
    # Preconditioner for CG: diagonal of A^H A
    # ----------------------------------------------------------------------
    with torch.no_grad():
        # s = sum_c |coil_maps|^2, shape (1,1,320,320)
        s = coil_maps.abs().square().sum(dim=1, keepdim=True)  # (1,1,320,320)
        mask_fraction = forward_op.mask.sum() / forward_op.mask.numel()
        diag = (s * mask_fraction).expand(-1, 2, -1, -1).contiguous()  # (1,2,320,320)
        diag = diag + 1e-8  # avoid division by zero

    # Preconditioner function: apply inverse of diag
    def precondition(v):
        return v / diag

    # ----------------------------------------------------------------------
    # Helper: Preconditioned Conjugate Gradient with support enforcement
    # ----------------------------------------------------------------------
    def pcg_solve(Afun, b, x0, mask, precond, max_iter=15, tol=1e-6):
        x = x0.clone().contiguous() * mask
        r = b - Afun(x)
        r = r * mask
        z = precond(r)
        p = z.clone()
        rz = torch.dot(r.flatten(), z.flatten())
        for it in range(max_iter):
            Ap = Afun(p)
            Ap = Ap * mask
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp.abs() < 1e-12:
                break
            alpha = rz / pAp
            x = x + alpha * p
            x = x * mask
            r = r - alpha * Ap
            r = r * mask
            if torch.norm(r) < tol:
                break
            z = precond(r)
            rz_new = torch.dot(r.flatten(), z.flatten())
            beta = rz_new / (rz + 1e-12)
            p = z + beta * p
            p = p * mask
            rz = rz_new
        return x

    # ----------------------------------------------------------------------
    # Normal operator: A^H A
    # ----------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)

    def normal_op(x):
        # gradient = 2 * A^H (A x - 0), so half gives A^H A x
        return 0.5 * forward_op.gradient(x, zero_obs)

    # ----------------------------------------------------------------------
    # Hyperparameters
    # ----------------------------------------------------------------------
    num_outer    = 50          # number of ADMM outer iterations
    cg_max_iter  = 15         # maximum CG iterations per outer step
    sigma_start  = 5.0        # initial denoising noise level
    sigma_end    = net.sigma_min  # ~0.02
    final_lr     = 0.005      # step size for final data-consistency refinement
    final_steps  = 20         # number of final gradient descent steps

    # ----------------------------------------------------------------------
    # Exponential noise schedule
    # ----------------------------------------------------------------------
    sigma_sched = sigma_start * (sigma_end / sigma_start) ** (
        torch.linspace(0.0, 1.0, num_outer, device=device)
    )

    # ----------------------------------------------------------------------
    # Initialisation (inside support)
    # ----------------------------------------------------------------------
    x = mvue.clone() * support_mask   # primal variable
    z = x.clone()                     # auxiliary denoised variable
    u = torch.zeros_like(x)           # scaled dual variable

    # ----------------------------------------------------------------------
    # Main ADMM / HQS loop with time-varying penalty rho = 1/sigma^2
    # ----------------------------------------------------------------------
    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device).clamp(net.sigma_min, net.sigma_max)
        rho = 1.0 / (sigma_i * sigma_i)   # penalty parameter

        # ---- Data-consistency subproblem: solve for x ----
        v = z - u                                       # shift
        rhs = mvue + rho * v                            # A^H y + rho * (z-u)

        def Afun(xx):
            return normal_op(xx) + rho * xx

        with torch.no_grad():
            x = pcg_solve(Afun, rhs, x0=x, mask=support_mask,
                          precond=precondition, max_iter=cg_max_iter)
            # warm start, but result already masked inside pcg

        # ---- Denoising (proximal of the learned prior) ----
        with torch.no_grad():
            z = net(x + u, sigma_t)                     # MMSE denoising
            z = z * support_mask

        # ---- Dual update ----
        u = u + (x - z)
        # Safety clipping to avoid divergence
        clip_val = mvue.abs().max().item() * 2.0 + 1e-6
        for t in (x, z, u):
            t.data = t.clamp(-clip_val, clip_val) * support_mask

    # ----------------------------------------------------------------------
    # Final data-consistency refinement (least squares only)
    # ----------------------------------------------------------------------
    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        x = x * support_mask
        x = x.clamp(-clip_val, clip_val)
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # ----------------------------------------------------------------------
    # Return reconstruction
    # ----------------------------------------------------------------------
    return {"recon": x}