import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # -------------------------------------------------------------------
    # Extract inputs
    # -------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -------------------------------------------------------------------
    # Coil support mask
    # -------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                         # (1, C, 320, 320)
        coil_sens_sq = coil_maps.abs().square().sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
        support = (coil_sens_sq > 1e-6).float()             # binary support, 1 channel
        mask = support.expand(-1, 2, -1, -1).contiguous()   # (1, 2, 320, 320)

    # apply mask to initial guess
    x = mvue.clone() * mask
    z = x.clone()                                           # auxiliary variable (denoised)

    # -------------------------------------------------------------------
    # Preconditioner for CG: diagonal of A^H A
    # -------------------------------------------------------------------
    mask_density = forward_op.mask.float().mean().item()    # average sampling density
    # spatial weighting: density * |S|^2 (coil magnitude sum)
    diag_spatial = coil_sens_sq * mask_density              # (1,1,320,320)
    # expand to both real/imaginary channels
    diag = diag_spatial.expand(-1, 2, -1, -1).contiguous() # (1,2,320,320)

    # -------------------------------------------------------------------
    # Helper: A^H A operator (zero observation)
    # -------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)
    def A_adj_A(x_in):
        return 0.5 * forward_op.gradient(x_in, zero_obs)

    # -------------------------------------------------------------------
    # Preconditioned Conjugate Gradient solver
    # -------------------------------------------------------------------
    def pcg_solve(Afun, b, x0, M_diag, max_iter=15, tol=1e-5):
        # M_diag: diagonal preconditioner (same shape as x)
        x = x0.clone().contiguous()
        r = b - Afun(x)
        # precondition
        z = r / M_diag
        p = z.clone()
        rz_old = torch.dot(r.flatten(), z.flatten())
        for it in range(max_iter):
            Ap = Afun(p)
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp.abs() < 1e-12:
                break
            alpha = rz_old / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            # clip to support
            x.data = x * mask
            r.data = r * mask
            # precondition
            z = r / M_diag
            rz_new = torch.dot(r.flatten(), z.flatten())
            if rz_new < 0:
                break
            if rz_new < tol:
                break
            beta = rz_new / rz_old
            p = z + beta * p
            rz_old = rz_new
        return x

    # -------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------
    outer_iter   = 60                # number of HQS outer iterations
    sigma_start  = 8.0               # initial denoising level
    sigma_end    = 0.05              # final denoising level (just above sigma_min)
    cg_iters     = 15                # PCG iterations per outer step
    final_cg_iters = 15              # PCG iterations for final refinement

    # -------------------------------------------------------------------
    # Noise schedule (logarithmic decay)
    # -------------------------------------------------------------------
    log_sigma = torch.linspace(
        torch.log(torch.tensor(sigma_start)),
        torch.log(torch.tensor(sigma_end)),
        outer_iter, device=device
    )
    sigma_sched = torch.exp(log_sigma)

    # -------------------------------------------------------------------
    # Main HQS loop
    # -------------------------------------------------------------------
    for i in range(outer_iter):
        sigma_i = sigma_sched[i].item()
        sigma_t = torch.as_tensor(sigma_i, device=device).clamp(net.sigma_min, net.sigma_max)
        beta_i  = 1.0 / (sigma_i ** 2)

        # Right-hand side: A^H y + beta * z
        rhs = mvue + beta_i * z

        # Solve (A^H A + beta I) x = rhs using PCG
        # Diagonal of (A^H A + beta I) = diag + beta
        M_diag = diag + beta_i
        with torch.no_grad():
            x = pcg_solve(
                lambda v: A_adj_A(v) + beta_i * v,
                rhs,
                x0=x,
                M_diag=M_diag,
                max_iter=cg_iters
            )
        x = x * mask

        # Denoising step (learned prior)
        with torch.no_grad():
            z = net(x, sigma_t)
        z = z * mask

    # -------------------------------------------------------------------
    # Final data‑consistency refinement (no prior)
    # -------------------------------------------------------------------
    rhs_final = mvue
    with torch.no_grad():
        x = pcg_solve(
            A_adj_A,
            rhs_final,
            x0=x,
            M_diag=diag,
            max_iter=final_cg_iters
        )
    x = x * mask

    # -------------------------------------------------------------------
    # Clipping to plausible range (based on mvue statistics)
    # -------------------------------------------------------------------
    with torch.no_grad():
        max_val = mvue.abs().max().item() * 1.5
        x = x.clamp(-max_val, max_val)

    return {"recon": x}