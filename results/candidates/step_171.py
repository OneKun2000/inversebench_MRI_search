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
        # magnitude sum across coils, threshold
        support = (coil_maps.abs().square().sum(dim=1, keepdim=True) > 1e-6).float()
        # expand to (1, 2, 320, 320) – same mask for real and imaginary channels
        mask = support.expand(-1, 2, -1, -1).contiguous()

    # -------------------------------------------------------------------------
    # Helper: Conjugate Gradient solver for (A^H A + beta*I) x = b
    # -------------------------------------------------------------------------
    zero_obs = torch.zeros_like(observation)            # used to compute A^H A

    def A_adj_A(x):
        # gradient of ||A(x)||^2 is 2 A^H A x, so we scale
        return 0.5 * forward_op.gradient(x, zero_obs)

    def cg_solve(b, x0, beta, max_iter=20, tol=1e-5):
        """Solve (A_adj_A + beta*I) x = b, with support mask."""
        x = x0.clone()
        # zero rhs outside support so solution stays inside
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
    # Adaptive sigma-based ADMM (equivalent to HQS with dual variable)
    # -------------------------------------------------------------------------
    x = mvue.clone() * mask          # primal variable
    z = x.clone()                    # auxiliary variable (denoised image)
    u = torch.zeros_like(x)          # scaled dual variable

    # Determine number of measurements for noise level estimation
    # The loss function returns sum of squared residuals over all coils and k-space
    # We need the total number of measurements: observation.numel() / 2? Actually observation
    # is (1, 2, C, 320, 320) maybe, but we can compute via forward_op.forward on placeholder.
    # Simpler: use the size of observation (all elements).
    num_measurements = observation.numel() / 2  # because real/imag channels? Actually observation
    # has 2 channels? observation from forward_op.forward(img) returns shape (1,2,C,320,320) ?
    # We'll just use the total number of elements; the division by 2 is to get complex values,
    # but for noise estimate the factor cancels. We'll compute directly using loss:
    # loss = forward_op.loss(x, observation) gives sum of squared residuals, scalar.
    # sigma_est = sqrt(loss / (2 * C * 320 * 320))? We'll just use sqrt(loss / num_measurements)
    # where num_measurements = observation.numel() // 2 (since each complex value is 2 reals).
    # But slightly inaccurate; fine.
    num_measurements = observation.numel() // 2

    max_outer = 80
    clipping_val = mvue.abs().max().item() * 2.0  # safe clipping range

    for outer in range(max_outer):
        # ----- data consistency residual to set sigma -----
        with torch.no_grad():
            loss = forward_op.loss(x, observation).item()  # sum of squared residuals
        # estimate current noise level
        sigma_est = math.sqrt(max(loss / num_measurements, 1e-10))
        # clip to valid range for the denoiser
        sigma = max(min(sigma_est, net.sigma_max), net.sigma_min)
        sigma_t = torch.as_tensor(sigma, device=device)
        beta = 1.0 / (sigma * sigma)

        # ----- denoising step (proximal operation of the prior) -----
        with torch.no_grad():
            z = net(x + u, sigma_t)
            z = z * mask

        # ----- data consistency step (quadratic subproblem) -----
        # rhs = A^H y + beta * (z - u)
        rhs = mvue + beta * (z - u)
        rhs = rhs * mask
        # initial guess: current x
        x_new = cg_solve(rhs, x, beta, max_iter=20, tol=1e-5)
        x = x_new * mask

        # ----- dual update -----
        u = u + (x - z)
        u = u * mask

        # ----- safety clipping -----
        x = x.clamp(-clipping_val, clipping_val)
        z = z.clamp(-clipping_val, clipping_val)
        u = u.clamp(-clipping_val, clipping_val)

        # break if sigma is very small and residual stable
        if sigma <= net.sigma_min * 1.1:
            break

    # -------------------------------------------------------------------------
    # Final data‑consistency refinement (least‑squares, no prior)
    # -------------------------------------------------------------------------
    final_lr = 0.005
    final_steps = 30
    for _ in range(final_steps):
        grad = forward_op.gradient(x, observation)
        x = x - final_lr * grad
        x = x * mask
        x = x.clamp(-clipping_val, clipping_val)
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=clipping_val, neginf=-clipping_val)

    # -------------------------------------------------------------------------
    # Final support enforcement
    # -------------------------------------------------------------------------
    recon = x * mask

    return {"recon": recon}