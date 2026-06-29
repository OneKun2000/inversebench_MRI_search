import torch
import math

def solve(**kwargs):
    # --------------------------------------------------------------
    # Extract inputs
    # --------------------------------------------------------------
    observation = kwargs['observation']          # (1, ...) – the undersampled k-space
    forward_op  = kwargs['forward_op']           # MultiCoilMRI instance
    mvue        = kwargs['mvue']                 # (1, 2, 320, 320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')

    # --------------------------------------------------------------
    # Hyperparameters (tuned for 120 s budget)
    # --------------------------------------------------------------
    N_OUTER     = 20          # number of HQS outer iterations
    SIGMA_MAX   = 1.0         # starting noise level
    SIGMA_MIN   = max(denoiser.sigma_min, 0.02)
    CG_ITERS    = 12          # conjugate gradient iterations per outer step
    CG_TOL      = 1e-5        # relative residual tolerance
    # --------------------------------------------------------------

    # Pre‑compute A^H y once
    zero_img = torch.zeros_like(mvue)
    grad_at_zero = forward_op.gradient(zero_img, observation)  # = -2 * A^H y
    Aty = -0.5 * grad_at_zero

    # zero observation of same shape as the k‑space data (for matvec)
    zero_obs = torch.zeros_like(observation)

    # Noise schedule (log‑spaced, decreasing)
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX), math.log10(SIGMA_MIN), steps=N_OUTER, device=device
    )

    # Initialise with the zero‑filled adjoint
    x = mvue.clone()

    # --------------------------------------------------------------
    # Plug‑and‑Play Half‑Quadratic Splitting with CG inner solver
    # --------------------------------------------------------------
    for i in range(N_OUTER):
        sigma = sigmas[i]
        mu = 1.0 / (sigma ** 2)          # data‑prior trade‑off parameter

        # --- Prior step: denoise current image ---
        with torch.no_grad():
            z = denoiser(x, sigma.unsqueeze(0))

        # --- Data step: solve (A^H A + μ I) x = A^H y + μ z ---
        b = Aty + mu * z

        # Conjugate gradient solver
        def matvec(p):
            # returns (A^H A + μ I) p
            # gradient(p, 0_obs) = 2 * A^H A p   =>  A^H A p = 0.5 * gradient(p, 0_obs)
            with torch.no_grad():
                Ap = 0.5 * forward_op.gradient(p, zero_obs) + mu * p
            return Ap

        # Initial guess for CG is the current x
        x0 = x
        r = b - matvec(x0)
        p = r.clone()
        rsold = torch.sum(r ** 2)
        for j in range(CG_ITERS):
            Ap = matvec(p)
            alpha = rsold / torch.sum(p * Ap)
            x = x0 + alpha * p
            r = r - alpha * Ap
            rsnew = torch.sum(r ** 2)
            if torch.sqrt(rsnew) < CG_TOL * torch.sqrt(torch.sum(b ** 2)):
                break
            beta = rsnew / rsold
            p = r + beta * p
            x0 = x.clone()
            rsold = rsnew
        # x is updated after CG

    # --------------------------------------------------------------
    # Final output
    # --------------------------------------------------------------
    return {'recon': x}