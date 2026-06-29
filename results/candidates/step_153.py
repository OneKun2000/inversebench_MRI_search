import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using a plug‑and‑play (PnP) 
    fast iterative soft‑thresholding algorithm (FISTA) with a pretrained 
    diffusion denoiser as a proximal operator, combined with a decreasing 
    noise‑level schedule and a final data‑consistency refinement via 
    conjugate gradient (CG).

    The method differs from previous HQS approaches by using a momentum‑
    accelerated proximal gradient scheme (FISTA) that alternates a 
    gradient descent step on the data‑consistency term and a denoising 
    step.  The noise level is annealed from a high value (≈1.0) down to 
    the denoiser's sigma_min, allowing the prior to gradually inject 
    structure while the data term is enforced throughout.  A final CG 
    step with a small regularisation weight ensures tight adherence to 
    the measured k‑space data.
    """
    # ------------------------------------------------------------------
    # 1. Extract inputs and pre‑compute support mask
    # ------------------------------------------------------------------
    obs         = kwargs['observation']
    forward_op  = kwargs['forward_op']
    mvue        = kwargs['mvue']
    net         = kwargs['net']
    device      = kwargs.get('device', 'cuda:0')

    # Coil sensitivity support (region where maps are non‑zero)
    maps    = forward_op.maps                      # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ------------------------------------------------------------------
    # 2. Parameters
    # ------------------------------------------------------------------
    sigma_max  = 1.0                               # initial aliasing level
    sigma_min  = net.sigma_min                     # ≈ 0.02
    n_steps    = 100                               # number of diffusion steps
    eta        = 0.03                              # gradient step size
    momentum   = 0.9                               # FISTA momentum
    beta_final = 0.001                             # small regulariser for final CG
    cg_iters   = 15

    # ------------------------------------------------------------------
    # 3. Noise schedule (geometric decreasing)
    # ------------------------------------------------------------------
    sigma_list = torch.logspace(
        math.log10(sigma_min),
        math.log10(sigma_max),
        n_steps,
        device=device
    ).flip(0)   # from sigma_max down to sigma_min

    # ------------------------------------------------------------------
    # 4. FISTA with diffusion denoiser
    # ------------------------------------------------------------------
    x      = mvue.clone()                          # initial estimate
    x_prev = x.clone()                             # previous iterate for momentum

    for sigma in sigma_list:
        # Momentum step
        y = x + momentum * (x - x_prev)

        # Gradient of data‑consistency term (A^H (A y - y_obs))
        grad = forward_op.gradient(y, obs)

        # Gradient descent step
        z = y - eta * grad

        # Denoising (prior) step
        with torch.no_grad():
            x_new = net(z, sigma)                  # D(z, sigma)

        # Enforce support (region outside coil sensitivities)
        x_new = x_new * support

        # Update
        x_prev = x
        x      = x_new

    # ------------------------------------------------------------------
    # 5. Final data‑consistency refinement via CG
    #    Solve: (A^H A + β I) x = A^H y   (β = beta_final)
    # ------------------------------------------------------------------
    beta = beta_final
    rhs  = mvue                                    # A^H y

    # CG solver
    r = rhs - (forward_op.gradient(x, obs) + beta * x + mvue)
    p = r.clone()
    rdot = torch.dot(r.flatten(), r.flatten())

    for _ in range(cg_iters):
        Ap = forward_op.gradient(p, obs) + beta * p + mvue
        pAp = torch.dot(p.flatten(), Ap.flatten())
        if pAp <= 0:
            break
        alpha = rdot / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rdot_new = torch.dot(r.flatten(), r.flatten())
        if rdot_new < 1e-8:
            break
        beta_cg = rdot_new / rdot
        p = r + beta_cg * p
        rdot = rdot_new

    # Enforce support one final time
    x = x * support

    return {'recon': x}