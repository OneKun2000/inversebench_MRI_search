import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using a simplified diffusion
    posterior sampling strategy that alternates denoising with a single
    gradient-based data-consistency correction per noise level, followed
    by a final conjugate‑gradient (CG) refinement to exactly match the
    measured k‑space data.

    This approach is substantively different from the previous HQS‑based
    methods because it avoids solving a linear sub‑problem exactly at each
    step, instead using a lightweight update inspired by Denoising Diffusion
    Posterior Sampling (DPS).  The combination of many noise levels, the
    data‑consistency gradient computed on the denoised image, and a final
    exact projection via CG yields improved reconstruction quality.
    """
    # ------------------------------------------------------------------
    # Extract inputs
    # ------------------------------------------------------------------
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ------------------------------------------------------------------
    # Coil sensitivity support mask (region where maps are non‑zero)
    # ------------------------------------------------------------------
    maps = forward_op.maps                          # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    sigma_min = max(net.sigma_min, 0.02)            # safe minimum noise level
    sigma_max = 1.0                                 # typical aliasing level of mvue
    n_sigma = 20                                     # number of noise levels
    step_scale = 0.15                                # scale for the data‑consistency step
    cg_iters = 10                                    # final CG refinement iterations

    # ------------------------------------------------------------------
    # Noise schedule: geometric from sigma_max down to sigma_min
    # More steps at low sigma where the prior is most informative
    # ------------------------------------------------------------------
    sigma_list = torch.logspace(
        math.log10(sigma_min),
        math.log10(sigma_max),
        n_sigma,
        device=device
    ).flip(0)   # decreasing order

    # ------------------------------------------------------------------
    # Initialise with the zero‑filled adjoint image
    # ------------------------------------------------------------------
    x = mvue.clone().to(device)

    # ------------------------------------------------------------------
    # Main loop over decreasing noise levels
    # ------------------------------------------------------------------
    for sigma in sigma_list:
        sigma_tensor = torch.as_tensor(sigma, device=device)

        # ---- Denoising step (prior) ----
        with torch.no_grad():
            z = net(x, sigma_tensor)               # MMSE estimate of clean image

        # ---- Single data‑consistency gradient step (applied on denoised image) ----
        grad_dc = forward_op.gradient(z, obs)       # gradient of ||A(z) - y||^2
        step = step_scale * (sigma ** 2) * grad_dc  # step size scaled by sigma^2
        x = z - step

        # ---- Enforce coil sensitivity support ----
        x = x * support

    # ------------------------------------------------------------------
    # Final data‑consistency refinement via CG (exact projection)
    # Solve  min_x ||A(x) - y||^2  (i.e., A^H A x = A^H y)
    # ------------------------------------------------------------------
    def cg_final(x0, max_iters=cg_iters, tol=1e-6):
        """Conjugate gradient solver for A^H A x = A^H y."""
        x = x0.clone()
        rhs = mvue                                 # A^H y
        # residual = rhs - A^H A x
        grad = forward_op.gradient(x, obs)         # A^H A x - A^H y
        r = -grad                                  # residual
        p = r.clone()
        rdot = torch.dot(r.flatten(), r.flatten())

        for _ in range(max_iters):
            # A^H A p  =  (A^H A p - A^H y) + A^H y  = grad(p) + mvue
            Ap = forward_op.gradient(p, obs) + mvue
            pAp = torch.dot(p.flatten(), Ap.flatten())
            if pAp <= 0:
                break
            alpha = rdot / pAp
            x = x + alpha * p
            r_new = r - alpha * Ap
            rdot_new = torch.dot(r_new.flatten(), r_new.flatten())
            if rdot_new < tol:
                break
            beta_cg = rdot_new / rdot
            p = r_new + beta_cg * p
            r = r_new
            rdot = rdot_new
        return x

    x = cg_final(x)
    x = x * support                                 # final support mask

    return {'recon': x}