import torch
import math

def solve(**kwargs):
    # ==================================================================
    # Inputs
    # ==================================================================
    observation = kwargs['observation']          # (1,2,320,320)
    forward_op  = kwargs['forward_op']           # MultiCoilMRI operator
    mvue        = kwargs['mvue']                 # A^H y, (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')

    # ==================================================================
    # Hyperparameters
    # ==================================================================
    SIGMA_MAX   = 80.0
    SIGMA_MIN   = max(denoiser.sigma_min, 0.02)
    N_STEPS     = 25            # outer iterations
    GAMMA       = 0.8           # mu = GAMMA / sigma²
    CG_ITERS    = 12            # inner CG iterations
    EPS_CG      = 1e-5          # relative tolerance
    REFINE_STEPS = 5            # final data‑consistency gradient steps
    REFINE_LR   = 0.0005        # small step size
    CLIP_VAL    = 20.0          # value clipping

    # ==================================================================
    # Helper: linear operator H = A^H A + mu I
    # ==================================================================
    zeros_obs = torch.zeros_like(observation)  # for gradient calls

    def A_lin(u, mu):
        # Returns (A^H A + mu I) u
        # forward_op.gradient(u, zeros) = 2 * A^H A u
        grad = forward_op.gradient(u, zeros_obs)
        return 0.5 * grad + mu * u

    # ==================================================================
    # Log‑spaced decreasing sigma schedule
    # ==================================================================
    sigmas = torch.logspace(
        math.log10(SIGMA_MAX),
        math.log10(SIGMA_MIN),
        steps=N_STEPS,
        device=device
    )

    # ==================================================================
    # Initialisation: zero‑filled adjoint
    # ==================================================================
    x = mvue.clone()

    # ==================================================================
    # Main loop: PnP‑ADMM with CG‑based data consistency
    # ==================================================================
    for i in range(N_STEPS):
        sigma = sigmas[i]
        mu = GAMMA / (sigma ** 2)

        # ----- Denoising (prior) step ----------------------------------
        with torch.no_grad():
            z = denoiser(x, sigma.unsqueeze(0))

        # ----- Data‑consistency step via CG ----------------------------
        b = mvue + mu * z                    # right‑hand side

        # Initialise with warm start (current x)
        u = x.clone()
        r = b - A_lin(u, mu)
        p = r.clone()
        r_norm_sq = torch.sum(r ** 2).item()
        b_norm_sq = torch.sum(b ** 2).item()
        tol = max(EPS_CG * math.sqrt(b_norm_sq), 1e-8)

        for _ in range(CG_ITERS):
            Ap = A_lin(p, mu)
            alpha = r_norm_sq / torch.sum(p * Ap).item()
            u = u + alpha * p
            r = r - alpha * Ap
            r_norm_sq_new = torch.sum(r ** 2).item()
            if math.sqrt(r_norm_sq_new) < tol:
                break
            beta = r_norm_sq_new / r_norm_sq
            p = r + beta * p
            r_norm_sq = r_norm_sq_new

        x = u.clone()

    # ==================================================================
    # Final refinement: lightweight gradient descent on data term
    # ==================================================================
    for _ in range(REFINE_STEPS):
        g = forward_op.gradient(x, observation)
        x = x - REFINE_LR * g
        x = torch.clamp(x, -CLIP_VAL, CLIP_VAL)

    # ==================================================================
    # Return the reconstruction
    # ==================================================================
    return {'recon': x}