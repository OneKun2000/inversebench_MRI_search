import torch
import math

def solve(**kwargs):
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    observation = kwargs['observation']          # (1,2,320,320)
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')

    # ------------------------------------------------------------------
    # Hyperparameters
    # ------------------------------------------------------------------
    OUTER_ITERS      = 45                        # number of HQS iterations
    SIGMA_MAX        = 80.0
    SIGMA_MIN        = max(denoiser.sigma_min, 0.02)
    CG_ITERS         = 10                        # conjugate gradient steps per outer loop
    LAMBDA_SCALE     = 0.3                       # scaling factor for 1/σ²
    FINAL_GRAD_STEPS = 15                        # final data‑consistency gradient steps
    FINAL_LR         = 0.0008
    CLIP_VAL         = 20.0

    # ------------------------------------------------------------------
    # Prepare constant A^H y (needed for CG right‑hand side)
    # ------------------------------------------------------------------
    zeros = torch.zeros_like(mvue)
    with torch.no_grad():
        Ah_y = -0.5 * forward_op.gradient(zeros, observation)   # shape (1,2,320,320)

    # ------------------------------------------------------------------
    # Sigma schedule (log‑spaced decreasing)
    # ------------------------------------------------------------------
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=OUTER_ITERS,
        device=device
    )

    # ------------------------------------------------------------------
    # CG solver for the data‑prior quadratic subproblem
    # ------------------------------------------------------------‐----
    def cg_solve(Hv_func, b, x0, max_iter=10, tol=1e-4):
        x = x0.clone()
        r = b - Hv_func(x)
        p = r.clone()
        rsold = torch.dot(r.flatten(), r.flatten())
        for _ in range(max_iter):
            Hp = Hv_func(p)
            alpha = rsold / torch.dot(p.flatten(), Hp.flatten())
            x = x + alpha * p
            r = r - alpha * Hp
            rsnew = torch.dot(r.flatten(), r.flatten())
            if rsnew < tol:
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew
        return x

    # ------------------------------------------------------------------
    # Main loop: Plug‑and‑Play Half‑Quadratic Splitting with CG
    # ------------------------------------------------------------------
    x = mvue.clone()       # initialisation

    for t in range(OUTER_ITERS):
        sigma = sigmas[t]
        lam = LAMBDA_SCALE / (sigma ** 2)   # prior/data trade‑off parameter

        # 1) Prior step: denoise at current noise level
        with torch.no_grad():
            z = denoiser(x, sigma.unsqueeze(0))

        # 2) Data subproblem: solve (A^H A + λ I) x = A^H y + λ z
        def Hv(v):
            # returns (A^H A + λ I) v
            return 0.5 * forward_op.gradient(v, torch.zeros_like(observation)) + lam * v

        rhs = Ah_y + lam * z
        x = cg_solve(Hv, rhs, x0=x, max_iter=CG_ITERS)

        # Hard clipping to avoid extreme values
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ------------------------------------------------------------------
    # Final refinement: light data‑consistency gradient descent
    # ------------------------------------------------------------------
    with torch.no_grad():
        x = denoiser(x, sigmas[-1].unsqueeze(0))   # clean up with final sigma

    for _ in range(FINAL_GRAD_STEPS):
        g = forward_op.gradient(x, observation)
        x = x - FINAL_LR * g
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    return {'recon': x}