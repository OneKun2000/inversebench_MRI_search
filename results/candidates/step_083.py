import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using a hybrid plug‑and‑play algorithm
    that combines a pretrained diffusion denoiser with total‑variation (TV) regularization.

    The algorithm proceeds in three stages:
      1. An initial data‑consistency step (conjugate gradient) to obtain a reasonable starting point.
      2. A multi‑scale plug‑and‑play loop that interleaves:
           - diffusion denoising at a geometrically decreasing noise level σ,
           - TV denoising (Chambolle’s algorithm) to promote edge preservation,
           - a conjugate‑gradient data‑consistency update that solves (AᴴA + ρI)x = Aᴴy + ρz
             with ρ = 1/σ².
      3. A final fine‑tuning via gradient descent on the data‑fidelity term.

    The diffusion prior provides strong global structure, while TV enforces local sparsity,
    leading to a robust reconstruction that improves upon pure plug‑and‑play schemes.
    """
    # ------------------------------------------------------------------
    # 1. Extract inputs and precompute auxiliary maps
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil sensitivity support mask – only pixels where the maps are non‑zero are
    # constrained by the measurements.
    maps = forward_op.maps                                # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True) # (1, 1, 320, 320)
    support = (maps_sq > 1e-4).float()                    # binary support
    support_2ch = support.expand(-1, 2, -1, -1)           # (1, 2, 320, 320)

    # Zero observation used within the CG solver for the AᴴA term
    zero_obs = torch.zeros_like(observation)

    # ------------------------------------------------------------------
    # 2. Conjugate‑gradient solver for (AᴴA + ρI)x = b
    # ------------------------------------------------------------------
    def cg_solve(b, rho, x_init, n_iter=12):
        x = x_init.clone()
        # r = b - (AᴴA + ρI) x
        Ax = 0.5 * forward_op.gradient(x, zero_obs)   # = AᴴA x
        r = b - (Ax + rho * x)
        p = r.clone()
        rsq = (r * r).sum()
        for _ in range(n_iter):
            Ap = 0.5 * forward_op.gradient(p, zero_obs) + rho * p
            alpha = rsq / (p * Ap).sum()
            x = x + alpha * p
            r = r - alpha * Ap
            rsq_new = (r * r).sum()
            if rsq_new < 1e-12:
                break
            beta = rsq_new / rsq
            p = r + beta * p
            rsq = rsq_new
        return x

    # ------------------------------------------------------------------
    # 3. TV denoising via Chambolle’s algorithm (isotropic, per‑channel)
    # ------------------------------------------------------------------
    def tv_denoise(z, lam_tv=0.05, n_iter=20):
        """
        Solve  min_z  ||z - x||² + lam_tv * TV(z)  using the dual formulation.
        z: (1,2,H,W) tensor (real/imag channels). TV is applied independently
        to each channel with isotropic 2‑D TV.
        """
        x = z.clone()
        B, C, H, W = x.shape
        # dual variable shapes: (B, C, 2, H, W) for horizontal and vertical components
        p = torch.zeros(B, C, 2, H, W, device=x.device, dtype=x.dtype)
        tau = 0.25  # step size (stable for the dual update)
        for _ in range(n_iter):
            # gradient of the primal: (∇z)_h, (∇z)_v
            gx = x[:, :, :, 1:] - x[:, :, :, :-1]   # horizontal differences (B,C,H,W-1)
            gy = x[:, :, 1:, :] - x[:, :, :-1, :]   # vertical differences   (B,C,H-1,W)
            # pad to (B,C,2,H,W) for the dual update: (B,C,2,H,W) where channel 0 = hor, 1 = ver
            gx_pad = torch.nn.functional.pad(gx, (0, 1, 0, 0))  # pad right (no wrap)
            gy_pad = torch.nn.functional.pad(gy, (0, 0, 0, 1))  # pad bottom
            grad = torch.stack([gx_pad, gy_pad], dim=2)          # (B,C,2,H,W)
            # dual update: p_new = (p + tau * grad) / (1 + tau * |p + tau * grad|)
            p_plus = p + tau * grad
            norm = torch.sqrt((p_plus ** 2).sum(dim=2, keepdim=True).clamp(min=1e-12))
            p = p_plus / norm
            # primal update: x = z + lam_tv * div(p)
            # divergence: -(p_h - p_h_shifted) - (p_v - p_v_shifted)
            ph = p[:, :, 0, :, :]   # (B,C,H,W)
            pv = p[:, :, 1, :, :]   # (B,C,H,W)
            div = (ph[:, :, :-1, :] - ph[:, :, 1:, :]).sum(dim=2, keepdim=True).expand(-1, -1, H, W) + \
                  (pv[:, :, :, :-1] - pv[:, :, :, 1:]).sum(dim=3, keepdim=True).expand(-1, -1, -1, W)
            # FIX: we need proper divergence:
            # div_h = ph[:,:,:-1,:] - ph[:,:,1:,:]; pad top with zeros
            # div_v = pv[:,:,:,:-1] - pv[:,:,:,1:]; pad left with zeros
            div_h = torch.nn.functional.pad(ph[:, :, :-1, :] - ph[:, :, 1:, :], (0,0,1,0))
            div_v = torch.nn.functional.pad(pv[:, :, :, :-1] - pv[:, :, :, 1:], (1,0,0,0))
            div = div_h + div_v
            x = z + lam_tv * div
        return x

    # ------------------------------------------------------------------
    # 4. Algorithm parameters
    # ------------------------------------------------------------------
    n_init_cg = 15                    # CG steps for initial data‑only reconstruction
    n_outer = 25                      # number of PnP+TV iterations
    cg_iters = 10                     # CG iterations per outer step
    sigma_max = 20.0                  # starting noise level (moderate)
    sigma_min = 0.05                  # stop before the denoiser becomes identity
    tv_lambda = 0.03                  # strength of TV regularization
    tv_iter = 20                      # inner TV iterations per outer step
    final_grad_steps = 15             # final gradient‑descent refinements
    final_step_size = 0.005           # small step for fine‑tuning

    # Geometric schedule
    t = torch.linspace(0.0, 1.0, n_outer, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (n_outer,)

    # ------------------------------------------------------------------
    # 5. Stage 1: Initial data‑only reconstruction via CG
    # ------------------------------------------------------------------
    x = mvue.clone()
    # Solve AᴴA x = Aᴴy (rho=0) using CG
    rhs = mvue   # = Aᴴy
    x = cg_solve(rhs, rho=0.0, x_init=x, n_iter=n_init_cg)
    x = torch.nan_to_num(x, nan=0.0)
    x = x * support_2ch

    # ------------------------------------------------------------------
    # 6. Stage 2: Multi‑scale plug‑and‑play with TV regularization
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(n_outer):
            sigma = sigma_sched[i]

            # --- Denoising (diffusion prior) ---
            z = net(x, sigma.unsqueeze(0))          # D(x, σ)
            z = torch.nan_to_num(z, nan=0.0)
            z = z * support_2ch

            # --- TV denoising (edge‑preserving refinement) ---
            z_tv = tv_denoise(z, lam_tv=tv_lambda, n_iter=tv_iter)
            z_tv = torch.nan_to_num(z_tv, nan=0.0)
            z_tv = z_tv * support_2ch

            # --- Data consistency via CG ---
            rho = 1.0 / (sigma ** 2)
            b = mvue + rho * z_tv          # right‑hand side
            x = cg_solve(b, rho, x_init=x, n_iter=cg_iters)
            x = torch.nan_to_num(x, nan=0.0)
            x = x * support_2ch

    # ------------------------------------------------------------------
    # 7. Stage 3: Final data‑consistency refinement (gradient descent)
    # ------------------------------------------------------------------
    with torch.no_grad():
        for _ in range(final_grad_steps):
            grad = forward_op.gradient(x, observation)   # 2·Aᴴ(Ax – y)
            grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
            x = x - final_step_size * grad
            x = torch.nan_to_num(x, nan=0.0)
            x = x * support_2ch

    recon = x * support_2ch
    return {"recon": recon}