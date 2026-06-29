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
    # Coil sensitivity support mask
    # -------------------------------------------------------------------------
    with torch.no_grad():
        coil_maps = forward_op.maps                     # (1, C, 320, 320) complex
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        mask = support.expand(-1, 2, -1, -1).contiguous()   # (1,2,320,320)

    # -------------------------------------------------------------------------
    # Conjugate Gradient solver for (A^H A + beta*I) x = b
    # -------------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)

    def A_adj_A(x):
        # gradient of ||A(x)||^2 = 2 A^H A x  ->  A^H A x = 0.5 * gradient
        return 0.5 * forward_op.gradient(x, zero_obs)

    def cg_solve(b, x0, beta, max_iter=20, tol=1e-5):
        x = x0.clone()
        # mask both sides to keep solution inside support
        b = b * mask
        r = b - (A_adj_A(x) + beta * x)
        r = r * mask
        p = r.clone()
        rs_old = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Ap = A_adj_A(p) + beta * p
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
            if rs_new < tol * rs_old:
                break
            beta_cg = rs_new / rs_old
            p = r + beta_cg * p
            p = p * mask
            rs_old = rs_new
        return x

    # -------------------------------------------------------------------------
    # Main reconstruction: Half‑Quadratic Splitting with CG and TV refinement
    # -------------------------------------------------------------------------
    x = (mvue * mask).clone()
    clip_val = 2.0 * mvue.abs().max().item() + 0.5   # safe dynamic range

    # Noise schedule (exponential decay from sigma_start down to sigma_min)
    sigma_start = 2.0
    sigma_end = net.sigma_min
    num_steps = 25
    sigma_sched = sigma_start * (sigma_end / sigma_start) ** (
        torch.linspace(0.0, 1.0, num_steps, device=device)
    )

    for t in range(num_steps):
        sigma_t = sigma_sched[t].item()
        sigma_tensor = torch.as_tensor(sigma_t, device=device).clamp(
            net.sigma_min, net.sigma_max
        )
        beta = 1.0 / (sigma_t * sigma_t)   # regularization strength

        # Denoising step (proximal operation of the learned prior)
        with torch.no_grad():
            z = net(x, sigma_tensor)
            z = z * mask   # enforce support

        # Data consistency step: solve (A^H A + beta I) x = A^H y + beta z
        rhs = mvue + beta * z
        rhs = rhs * mask
        x = cg_solve(rhs, x, beta, max_iter=20, tol=1e-5)
        x = x * mask
        x = x.clamp(-clip_val, clip_val)

    # -------------------------------------------------------------------------
    # Final data‑consistency refinement (smooth descent, no prior)
    # -------------------------------------------------------------------------
    final_lr = 0.001
    final_steps = 20
    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        x = x * mask
        x = x.clamp(-clip_val, clip_val)
        # safety
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clip_val, neginf=-clip_val)

    # -------------------------------------------------------------------------
    # Optional TV denoising to sharpen edges
    # -------------------------------------------------------------------------
    def tv_loss(img):
        # anisotropic TV: sum of absolute differences in x and y directions
        diff_x = torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]).sum()
        diff_y = torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]).sum()
        return diff_x + diff_y

    tv_lambda = 1e-3   # light regularization
    tv_steps = 10
    tv_lr = 0.1
    for _ in range(tv_steps):
        loss_tv = tv_lambda * tv_loss(x)
        grad_tv = torch.autograd.grad(loss_tv, x, retain_graph=True)[0]
        x = x - tv_lr * grad_tv
        x = x * mask
        x = x.clamp(-clip_val, clip_val)

    # -------------------------------------------------------------------------
    # Final support enforcement
    # -------------------------------------------------------------------------
    recon = x * mask

    return {"recon": recon}