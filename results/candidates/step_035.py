import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via Half‑Quadratic Splitting (HQS)
    with a pretrained diffusion denoiser.

    The method alternates between a denoising step (using the prior) and a data‑consistency
    step (solved via conjugate gradient). The noise level sigma is decreased logarithmically
    from `sigma_start` to `sigma_min` over outer iterations. A final refinement
    (conjugate gradient on the pure data term) ensures low residual.

    Key improvements over previous attempts:
    - Robust CG with relative residual tolerance and warm‑starting.
    - Proper scaling of the data‑consistency gradient via `forward_op.gradient`.
    - A sigma schedule that starts high enough to remove aliasing and ends at the
      denoiser’s minimum noise level.
    - A final data‑consistency CG step to eliminate remaining artefacts.
    """
    # ------------------------------------------------------------------
    # 1. Unpack inputs
    # ------------------------------------------------------------------
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    observation = observation.to(device)
    mvue = mvue.to(device)
    net = net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ------------------------------------------------------------------
    # 2. Algorithm parameters
    # ------------------------------------------------------------------
    sigma_start = 5.0               # initial denoiser noise level (high to remove aliasing)
    sigma_end = net.sigma_min       # 0.02 (minimum allowed)
    num_outer = 25                  # number of sigma levels (logarithmic)
    cg_iters = 25                   # CG iterations per data‑consistency solve
    cg_tol = 1e-6                   # relative residual tolerance for CG

    # Sigma schedule (logarithmic)
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_outer,
        device=device
    ).tolist()

    # ------------------------------------------------------------------
    # 3. Precomputations
    # ------------------------------------------------------------------
    zeros_obs = torch.zeros_like(observation)    # for A^H A operations
    # A^H y (adjoint of observed data) = mvue
    Aty = mvue.clone()

    # Helper: compute (A^H A) v  (returns shape (1,2,320,320))
    def AHA(v):
        return 0.5 * forward_op.gradient(v, zeros_obs)

    # ------------------------------------------------------------------
    # 4. HQS iterations
    # ------------------------------------------------------------------
    x = mvue.clone()          # start from zero‑filled adjoint

    for sigma in sigma_vals:
        beta = 1.0 / (sigma ** 2)   # coupling parameter

        # ----- Denoising (prior) step -----
        with torch.no_grad():
            sigma_t = torch.as_tensor(sigma, device=device)
            z = net(x, sigma_t)      # D(x, sigma)

        # ----- Data‑consistency step: solve (A^H A + beta I) x = A^H y + beta z -----
        rhs = Aty + beta * z

        # Conjugate gradient solver (warm‑start from current x)
        r = rhs - (AHA(x) + beta * x)
        p = r.clone()
        r_dot = torch.dot(r.flatten(), r.flatten())
        r0_norm = math.sqrt(r_dot) + 1e-12

        for _ in range(cg_iters):
            # Matrix‑vector product (A^H A + beta I) p
            M_p = AHA(p) + beta * p
            p_dot_Mp = torch.dot(p.flatten(), M_p.flatten())
            if p_dot_Mp < 1e-12:
                break
            alpha = r_dot / p_dot_Mp
            x = x + alpha * p
            r_new = r - alpha * M_p
            r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
            if math.sqrt(r_new_dot) < cg_tol * r0_norm:
                break
            beta_cg = r_new_dot / r_dot
            p = r_new + beta_cg * p
            r = r_new
            r_dot = r_new_dot

        # Detach to avoid building computation graph
        x = x.detach()

    # ------------------------------------------------------------------
    # 5. Final data‑consistency refinement (data term only)
    # ------------------------------------------------------------------
    # Solve (A^H A) x = A^H y via a few CG steps (no prior)
    rhs = Aty
    r = rhs - AHA(x)
    p = r.clone()
    r_dot = torch.dot(r.flatten(), r.flatten())
    r0_norm = math.sqrt(r_dot) + 1e-12

    final_cg_iters = 10
    for _ in range(final_cg_iters):
        M_p = AHA(p)
        p_dot_Mp = torch.dot(p.flatten(), M_p.flatten())
        if p_dot_Mp < 1e-12:
            break
        alpha = r_dot / p_dot_Mp
        x = x + alpha * p
        r_new = r - alpha * M_p
        r_new_dot = torch.dot(r_new.flatten(), r_new.flatten())
        if math.sqrt(r_new_dot) < 1e-6 * r0_norm:
            break
        beta_cg = r_new_dot / r_dot
        p = r_new + beta_cg * p
        r = r_new
        r_dot = r_new_dot

    x = x.detach()

    return {'recon': x}