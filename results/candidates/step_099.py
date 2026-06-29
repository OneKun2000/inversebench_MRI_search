import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using a plug‑and‑play (PnP) scheme
    based on Half‑Quadratic Splitting (HQS) with a pretrained diffusion denoiser,
    following the DPIR (Deep Plug‑and‑Play Image Restoration) strategy.

    The algorithm iterates over a geometric schedule of noise levels σ (from large
    to small). For each σ, multiple inner HQS iterations are performed:
       1. Data‑consistency step: conjugate‑gradient solve of (AᴴA + ρI) x = Aᴴy + ρ z,
          with ρ = 1/σ².
       2. Denoising step: z = D(x, σ) using the pretrained diffusion model.

    This ensures that the variable splitting converges at each noise level, using
    the denoiser as a strong image prior. A final data‑consistency refinement
    (low‑ρ CG) polishes the reconstruction.

    The method is substantively different from the previous DPS (score‑based) and
    single‑pass HQS attempts: it leverages the proven DPIR recipe with multiple
    inner loops per noise level, leading to better prior‑data balance and higher
    PSNR.
    """
    # ------------------------------------------------------------------
    # 1. Extract input arguments and pre‑compute fixed quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]          # y
    forward_op = kwargs["forward_op"]            # A
    mvue = kwargs["mvue"]                       # Aᴴy
    net = kwargs["net"]                         # denoiser D(·, σ)
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support mask – outside this region the image is unconstrained
    maps = forward_op.maps                              # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                   # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1)         # (1, 2, 320, 320)

    # Zero observation used to compute AᴴA x = 0.5 * gradient(x, zero_obs)
    zero_obs = torch.zeros_like(observation)

    # ------------------------------------------------------------------
    # 2. Helper functions
    # ------------------------------------------------------------------
    def AHA(x):
        """Return AᴴA x."""
        return 0.5 * forward_op.gradient(x, zero_obs)

    def cg_solve(b, rho, x_init, n_iter=10):
        """
        Solve (AᴴA + ρI) x = b using conjugate gradient.
        rho is a scalar (float).
        """
        x = x_init.clone()
        r = b - (AHA(x) + rho * x)
        p = r.clone()
        rsq = torch.sum(r * r)
        for _ in range(n_iter):
            Ap = AHA(p) + rho * p
            alpha = rsq / torch.sum(p * Ap)
            x = x + alpha * p
            r = r - alpha * Ap
            rsq_new = torch.sum(r * r)
            if rsq_new < 1e-12:
                break
            beta = rsq_new / rsq
            p = r + beta * p
            rsq = rsq_new
        return x

    # ------------------------------------------------------------------
    # 3. Algorithm parameters (DPIR style)
    # ------------------------------------------------------------------
    n_sigma_levels = 8          # number of noise levels
    n_inner = 15                # HQS iterations per level
    n_cg = 10                   # CG iterations per inner step
    sigma_max = 50.0            # initial noise level
    sigma_min = net.sigma_min   # ≈ 0.02

    # Geometric schedule
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** (
        torch.linspace(0.0, 1.0, n_sigma_levels, device=device)
    )

    # ------------------------------------------------------------------
    # 4. Initialisation
    # ------------------------------------------------------------------
    # Warm start: solve (AᴴA + 0.01I) x = Aᴴy with a few CG steps
    with torch.no_grad():
        x = cg_solve(mvue, rho=0.01, x_init=mvue, n_iter=15)
        x = torch.nan_to_num(x, nan=0.0)
        x = x * support_2ch
        z = x.clone()          # auxiliary variable

    # ------------------------------------------------------------------
    # 5. Main HQS loop over noise levels (from large σ to small)
    # ------------------------------------------------------------------
    with torch.no_grad():
        for sigma in sigma_sched:
            rho = 1.0 / (sigma ** 2)          # penalty parameter

            for _ in range(n_inner):
                # --- Data consistency: solve (AᴴA + ρI) x = Aᴴy + ρ z ---
                b = mvue + rho * z
                x = cg_solve(b, rho, x_init=x, n_iter=n_cg)
                x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
                x = x * support_2ch

                # --- Denoising (prior) step ---
                z = net(x, sigma.unsqueeze(0))
                z = torch.nan_to_num(z, nan=0.0, posinf=100.0, neginf=-100.0)
                z = z * support_2ch

    # ------------------------------------------------------------------
    # 6. Final data‑consistency refinement with a weak regulariser
    # ------------------------------------------------------------------
    with torch.no_grad():
        rho_final = 0.001            # very small, effectively data‑dominated
        b_final = mvue + rho_final * z
        x = cg_solve(b_final, rho_final, x_init=x, n_iter=20)
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    recon = x * support_2ch
    return {"recon": recon}