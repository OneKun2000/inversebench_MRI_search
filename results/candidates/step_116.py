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
    N_STEPS         = 45                         # number of outer iterations
    SIGMA_MAX       = 80.0
    SIGMA_MIN       = max(denoiser.sigma_min, 0.02)
    CG_ITERS        = 6                          # CG steps per outer iteration
    REFINE_STEPS    = 10                         # final gradient steps
    REFINE_LR       = 0.001                      # final learning rate
    CLIP_VAL        = 20.0                       # value clipping
    # ------------------------------------------------------------------
    # Helper: Conjugate Gradient solver for (A^H A + rho I) x = b
    # ------------------------------------------------------------------
    def conjugate_gradient(A_adj_A_func, b, x0, rho, max_iters, tol=1e-5):
        # A_adj_A_func(v) returns A^H A v
        x = x0.clone()
        r = b - (A_adj_A_func(x) + rho * x)
        p = r.clone()
        rsold = torch.dot(r.flatten(), r.flatten())
        for i in range(max_iters):
            Ap = A_adj_A_func(p) + rho * p
            alpha = rsold / torch.dot(p.flatten(), Ap.flatten())
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.dot(r.flatten(), r.flatten())
            if rsnew.sqrt() < tol:
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew
        return x
    # ------------------------------------------------------------------
    # Precompute A^H y once
    # ------------------------------------------------------------------
    zeros = torch.zeros_like(mvue)
    # grad(0, obs) = 2 A^H (A*0 - y) = -2 A^H y
    grad_zero = forward_op.gradient(zeros, observation)
    # A^H y = -grad_zero / 2
    At_y = -0.5 * grad_zero
    # ------------------------------------------------------------------
    # Noise schedule (log‑spaced, decreasing)
    # ------------------------------------------------------------------
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=N_STEPS,
        device=device
    )
    # ------------------------------------------------------------------
    # Initialise with mvue
    # ------------------------------------------------------------------
    x = mvue.clone()
    # ------------------------------------------------------------------
    # Main PnP‑HQS loop with CG data‑consistency
    # ------------------------------------------------------------------
    for t in range(N_STEPS):
        sigma_curr = sigmas[t]
        rho = 1.0 / (sigma_curr ** 2)   # coupling parameter
        sigma_tensor = sigma_curr.unsqueeze(0)

        # 1. Denoise current iterate -> prior estimate z
        with torch.no_grad():
            z = denoiser(x, sigma_tensor)

        # 2. Build the right‑hand side b = A^H y + rho * z
        b = At_y + rho * z

        # 3. Define operator H(v) = A^H A v + rho v
        #    A^H A v = 0.5 * forward_op.gradient(v, zeros)
        def H_v(v):
            return 0.5 * forward_op.gradient(v, zeros) + rho * v

        # 4. Solve (A^H A + rho I) x = b using CG (warm‑start from current x)
        x = conjugate_gradient(
            lambda v: 0.5 * forward_op.gradient(v, zeros),
            b, x, rho, max_iters=CG_ITERS
        )

        # 5. Clamp to prevent extreme values
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ------------------------------------------------------------------
    # Final refinement: pure data‑consistency gradient descent
    # ------------------------------------------------------------------
    for _ in range(REFINE_STEPS):
        grad_data = forward_op.gradient(x, observation)
        x = x - REFINE_LR * grad_data
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ------------------------------------------------------------------
    # Return reconstruction
    # ------------------------------------------------------------------
    return {'recon': x}