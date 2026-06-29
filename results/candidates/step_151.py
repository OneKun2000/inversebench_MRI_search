import torch
import math
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # -------------------------------------------------------------------------
    # Extract inputs
    # -------------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -------------------------------------------------------------------------
    # Coil support mask
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # Expand to (1, 2, 320, 320) – same mask for real and imaginary channels
        mask = support.expand(-1, 2, -1, -1).contiguous()

    # -------------------------------------------------------------------------
    # Estimate scale factor to match the denoiser's training data statistics
    # -------------------------------------------------------------------------
    with torch.no_grad():
        # standard deviation of mvue within the support
        masked_mvue = mvue * mask
        std_mvue = masked_mvue[masked_mvue != 0].std()   # approximate
        if torch.isnan(std_mvue) or std_mvue < 1e-8:
            std_mvue = torch.tensor(1.0, device=device)
        s = net.sigma_data / std_mvue                    # scale factor
        s = s.clamp(0.1, 10.0)                          # avoid extreme scaling

    # -------------------------------------------------------------------------
    # Precompute zero observation for A^H A calculation
    # -------------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)

    def A_adj_A(x):
        # forward_op.gradient returns 2 * A^H (A x) for zero observation
        return 0.5 * forward_op.gradient(x, zero_obs)

    # -------------------------------------------------------------------------
    # Hyperparameters
    # -------------------------------------------------------------------------
    num_outer  = 30          # HQS outer iterations
    cg_iters   = 12          # CG iterations per outer step
    sigma_start = 10.0       # starting denoising level (in normalized domain)
    sigma_end   = net.sigma_min + 0.01   # close to minimum, but slightly above
    final_lr   = 0.005       # step size for final gradient refinement
    final_steps = 20         # number of final gradient descent steps

    # -------------------------------------------------------------------------
    # Noise schedule (logarithmic)
    # -------------------------------------------------------------------------
    log_sigma = torch.linspace(math.log(sigma_start), math.log(sigma_end), num_outer, device=device)
    sigma_sched = torch.exp(log_sigma)

    # -------------------------------------------------------------------------
    # Initialise variables (inside support)
    # -------------------------------------------------------------------------
    x = mvue.clone() * mask          # primal variable
    z = x.clone()                    # auxiliary denoised variable

    # -------------------------------------------------------------------------
    # Conjugate Gradient solver for (A^H A + beta I) x = b
    # -------------------------------------------------------------------------
    def cg_solve(Afun, b, x0, mask, max_iter=15, tol=1e-6):
        x = x0.clone().contiguous()
        r = b - Afun(x)
        r = r * mask
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Ap = Afun(p)
            Ap = Ap * mask
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp.abs() < 1e-12:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            x = x * mask
            r = r - alpha * Ap
            r = r * mask
            rs_new = torch.dot(r.flatten(), r.flatten())
            if rs_new < tol:
                break
            beta = rs_new / rs_old
            p = r + beta * p
            p = p * mask
            rs_old = rs_new
        return x

    # -------------------------------------------------------------------------
    # Main HQS loop
    # -------------------------------------------------------------------------
    for i in range(num_outer):
        sigma_net = sigma_sched[i].item()
        sigma_net_t = torch.as_tensor(sigma_net, device=device)

        # Physical noise standard deviation corresponding to normalized sigma_net
        sigma_physical = sigma_net / s
        beta = (s * s) / (sigma_net * sigma_net)   # data-consistency penalty weight

        # --- Data‑consistency subproblem ---
        rhs = mvue + beta * z        # right-hand side

        def Afun(v):
            return A_adj_A(v) + beta * v

        with torch.no_grad():
            x = cg_solve(Afun, rhs, x0=x, mask=mask, max_iter=cg_iters, tol=1e-5)
            x = x * mask

        # --- Denoising step (proximal of learned prior) ---
        with torch.no_grad():
            # Scale image to match training data statistics
            x_scaled = s * x
            z_scaled = net(x_scaled, sigma_net_t)
            z = z_scaled / s
            z = z * mask

        # Safety clamp based on mvue statistics
        with torch.no_grad():
            max_val = mvue.abs().max().item() * 2.0
            clip_val = max(5.0, max_val)
        x = x.clamp(-clip_val, clip_val)
        z = z.clamp(-clip_val, clip_val)

    # -------------------------------------------------------------------------
    # Final data‑consistency refinement (no prior, simple gradient descent)
    # -------------------------------------------------------------------------
    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        x = x * mask
        x = x.clamp(-clip_val, clip_val)
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -------------------------------------------------------------------------
    # Final support enforcement
    # -------------------------------------------------------------------------
    recon = x * mask
    return {"recon": recon}