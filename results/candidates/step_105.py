import torch

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using:
    1. Conjugate Gradient (CG) on the normal equations to obtain a
       data-consistent initial estimate (minimum-norm least squares).
    2. Plug-and-Play (PnP) iterations with the pretrained EDM denoiser as
       a proximal operator, using a decreasing noise schedule.
    3. Final gradient-descent refinement on the data consistency term.

    This approach combines a principled linear solver for data fidelity with
    the powerful diffusion prior, and is substantively different from the
    previous DPS‑based attempts.
    """
    # ------------------------------------------------------------------
    # 1. Extract arguments and pre‑compute auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support mask – outside this region the image is not constrained
    maps = forward_op.maps                               # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True) # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                   # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1)         # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. Conjugate Gradient on the normal equations A^H A x = A^H y
    #    (minimises ||A x - y||², yielding a data‑consistent initialisation)
    # ------------------------------------------------------------------
    def apply_AhA(x, obs_zero):
        """Return A^H A x by using forward_op.gradient with zero observation."""
        # gradient(x, zero_obs) = 2 * A^H (A x - 0) = 2 * A^H A x
        return 0.5 * forward_op.gradient(x, obs_zero)

    zero_obs = torch.zeros_like(observation)
    # Start from zero (minimum‑norm solution)
    x = torch.zeros_like(mvue)
    r = -0.5 * forward_op.gradient(x, observation)   # A^H y - A^H A x
    p = r.clone()
    rsold = (r * r).sum()

    cg_iters = 15
    for _ in range(cg_iters):
        Ap = apply_AhA(p, zero_obs)
        alpha = rsold / (p * Ap).sum()
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = (r * r).sum()
        if rsnew < 1e-12:
            break
        beta = rsnew / rsold
        p = r + beta * p
        rsold = rsnew
        # Enforce support (coil sensitivity region)
        x = x * support_2ch

    # ------------------------------------------------------------------
    # 3. Plug‑and‑Play with decreasing noise schedule
    # ------------------------------------------------------------------
    # Hyper‑parameters
    pnp_iters = 40
    tau = 0.05                     # step size for gradient descent on data term
    sigma_min = net.sigma_min      # ≈ 0.02
    sigma_start = 1.0              # starting noise level (relative to data scale)

    for i in range(pnp_iters):
        # Noise level for this iteration (geometric schedule)
        sigma_i = sigma_start * (sigma_min / sigma_start) ** (i / max(pnp_iters - 1, 1))
        sigma_t = torch.as_tensor(sigma_i, device=device)

        # Data consistency gradient step
        grad = forward_op.gradient(x, observation)   # 2 * A^H (A x - y)
        x = x - tau * grad
        x = x * support_2ch

        # Denoising step (proximal operator for the prior)
        x = net(x, sigma_t)
        x = x * support_2ch

    # ------------------------------------------------------------------
    # 4. Final data‑consistency refinement (gradient descent without prior)
    # ------------------------------------------------------------------
    refine_iters = 10
    refine_tau = 0.01
    for _ in range(refine_iters):
        grad = forward_op.gradient(x, observation)
        x = x - refine_tau * grad
        x = x * support_2ch

    return {"recon": x}