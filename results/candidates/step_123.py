import torch

def solve(**kwargs):
    # ------------------------------------------------------------------
    # 1. Extract arguments and pre‑compute auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support mask (regions where any coil has non‑zero sensitivity)
    maps = forward_op.maps                               # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True) # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                   # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1)         # (1, 2, 320, 320)

    # Pre‑compute the right‑hand side for the data‑consistency subproblem:
    # A^H y is exactly mvue (the zero‑filled adjoint estimate)
    rhs_const = mvue.clone()

    # Zero observation used to compute A^H A via gradient
    obs_zero = torch.zeros_like(observation)

    # ------------------------------------------------------------------
    # 2. Helper function: apply (A^H A) to an image
    # ------------------------------------------------------------------
    def A_adjoint_forward(img):
        """Compute A^H A img using the gradient method."""
        # gradient(img, obs) = 2 * A^H (A img - obs)
        # With obs = 0 we get 2 * A^H A img
        grad = forward_op.gradient(img, obs_zero)
        return 0.5 * grad

    # ------------------------------------------------------------------
    # 3. Conjugate Gradient solver for (A^H A + μ I) x = rhs
    # ------------------------------------------------------------------
    def cg_solve(x_init, rhs, mu, max_iter=15, tol=1e-6):
        x = x_init.clone()
        r = rhs - (A_adjoint_forward(x) + mu * x)
        r = r * support_2ch
        p = r.clone()
        rr = torch.sum(r * r)
        for _ in range(max_iter):
            Ap = A_adjoint_forward(p) + mu * p
            Ap = Ap * support_2ch
            pAp = torch.sum(p * Ap)
            if pAp <= 1e-12:
                break
            alpha = rr / pAp
            x = x + alpha * p
            r_new = r - alpha * Ap
            r_new = r_new * support_2ch
            rr_new = torch.sum(r_new * r_new)
            if rr_new < tol:
                break
            beta = rr_new / (rr + 1e-12)
            p = r_new + beta * p
            r = r_new
            rr = rr_new
        return x * support_2ch

    # ------------------------------------------------------------------
    # 4. PnP‑HQS parameters
    # ------------------------------------------------------------------
    num_outer = 20                    # number of outer iterations
    sigma_min = net.sigma_min         # ≈ 0.02
    sigma_max = 20.0                  # starting noise level (lower than 50)
    lambda_ = 0.5                     # controls μ = λ / σ^2
    cg_iters = 12                     # CG iterations per outer step
    final_gd_iters = 10               # gradient‑descent refinement steps
    final_gd_step = 0.1
    final_denoise_sigma = 0.05        # mild final denoising

    # Geometric schedule for σ
    t = torch.linspace(0.0, 1.0, num_outer, device=device)
    sigmas = sigma_max * (sigma_min / sigma_max) ** t   # shape (num_outer,)

    # ------------------------------------------------------------------
    # 5. Main reconstruction loop
    # ------------------------------------------------------------------
    x = mvue * support_2ch          # initial image
    z = x.clone()                   # previous denoised estimate

    with torch.no_grad():
        for i in range(num_outer):
            sigma_cur = sigmas[i]
            mu = lambda_ / (sigma_cur ** 2)

            # ---- Data‑consistency subproblem (CG) ----
            rhs = rhs_const + mu * z
            x = cg_solve(x, rhs, mu, max_iter=cg_iters)

            # ---- Denoising step ----
            z = net(x, sigma_cur.unsqueeze(0))
            z = torch.nan_to_num(z, nan=0.0, posinf=100.0, neginf=-100.0)
            z = z * support_2ch

        # ------------------------------------------------------------------
        # 6. Final refinement (gradient descent + mild denoising)
        # ------------------------------------------------------------------
        # Gradient descent on data consistency only
        for _ in range(final_gd_iters):
            grad = forward_op.gradient(x, observation)
            grad = torch.nan_to_num(grad, nan=0.0, posinf=1e4, neginf=-1e4)
            x = x - final_gd_step * grad
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

        # Final light denoising to remove any residual noise
        x = net(x, torch.as_tensor(final_denoise_sigma, device=device))
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    recon = x
    return {"recon": recon}