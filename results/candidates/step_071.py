import torch
import math

def solve(**kwargs):
    # ---------- extract components ----------
    observation = kwargs['observation']          # (1,2,320,320)
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']                 # (1,2,320,320)
    denoiser    = kwargs['net']                  # EDM denoiser
    device      = kwargs.get('device', 'cuda:0')

    # ---------- parameters ----------
    N_sigma     = 30                     # number of noise levels (log‑spaced)
    K_inner     = 2                      # inner iterations per level
    sigma_max   = 80.0
    sigma_min   = max(denoiser.sigma_min, 0.02)
    eta         = 0.1                    # data‑guidance strength (fraction of prior norm)
    clamp_val   = 10.0

    # ---------- sigma schedule (descending) ----------
    sigmas = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        steps=N_sigma,
        device=device
    )   # shape (N_sigma,)

    # ---------- initialisation ----------
    x = mvue.clone().detach()

    # ---------- main annealing loop ----------
    for i in range(N_sigma - 1):
        sigma_curr = sigmas[i]
        sigma_next = sigmas[i+1]

        # ODE‑inspired step size for the prior part
        step_factor = (sigma_curr**2 - sigma_next**2) / (sigma_curr**2 + 1e-8)

        for _ in range(K_inner):
            # ---- prior update (score approximation) ----
            with torch.no_grad():
                D = denoiser(x, sigma_curr)                      # D(x, σ)
                g_prior = (x - D) / (sigma_curr**2 + 1e-8)       # ≈ ∇ log p(x)
                prior_update = step_factor * g_prior             # unconditional ODE step

            # ---- data consistency gradient ----
            g_data = forward_op.gradient(x, observation)         # ∇‖Ax−y‖²

            # ---- adaptive weighting that respects the prior step scale ----
            norm_prior = torch.norm(prior_update) + 1e-8
            norm_data  = torch.norm(g_data) + 1e-8
            weight_data = eta * (norm_prior / norm_data)         # balance the two forces

            # ---- combine and apply ----
            x = x - prior_update - weight_data * g_data

            # ---- mild clipping to avoid instabilities ----
            x = torch.clamp(x, -clamp_val, clamp_val)

    # ---------- final data‑consistency refinement (CG‑like) ----------
    # A few gradient steps on the data term alone to polish the result
    for _ in range(10):
        g = forward_op.gradient(x, observation)
        # step size estimated from the operator norm (typical value)
        x = x - 0.05 * g
        x = torch.clamp(x, -clamp_val, clamp_val)

    return {'recon': x}