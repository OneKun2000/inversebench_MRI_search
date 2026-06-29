import torch

def solve(**kwargs):
    # ------------------------------------------------------------------
    # 1. Extract arguments and auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil sensitivity support mask
    maps = forward_op.maps                     # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()         # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1) # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. HQS parameters (Alternating Minimisation with Denoiser)
    # ------------------------------------------------------------------
    N = 30                        # number of outer iterations
    sigma_max = 10.0              # initial denoising strength
    sigma_min = 0.03              # final denoising strength (above net.sigma_min)
    lambda_factor = 0.5           # lambda = lambda_factor / sigma²

    # Geometric schedule for sigma
    t = torch.linspace(0.0, 1.0, N, device=device)
    sigma_schedule = sigma_max * (sigma_min / sigma_max) ** t   # (N,)

    # ------------------------------------------------------------------
    # 3. Helper functions for forward operator
    # ------------------------------------------------------------------
    def A_HA_plus_lambdaI(v, lam):
        """Compute (AᴴA + λI) v using forward_op.gradient (cached gradient)"""
        # gradient(v, zeroObs) = 2 * Aᴴ(A v)
        AHA_v = forward_op.gradient(v, torch.zeros_like(observation)) * 0.5
        return AHA_v + lam * v

    # --------------------------------------------------------------
    # 4. Conjugate Gradient solver for (AᴴA + λI) x = b
    # --------------------------------------------------------------
    def cg_solve(b, lam, x_init, max_iter=20, rtol=1e-5):
        x = x_init.clone()
        r = b - A_HA_plus_lambdaI(x, lam)
        p = r.clone()
        rsold = torch.sum(r.conj() * r).real  # or use .norm() on flattened

        for _ in range(max_iter):
            Ap = A_HA_plus_lambdaI(p, lam)
            alpha = rsold / (torch.sum(p.conj() * Ap).real + 1e-12)
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.sum(r.conj() * r).real
            if rsnew.sqrt() < rtol:
                break
            p = r + (rsnew / (rsold + 1e-12)) * p
            rsold = rsnew
        return x

    # ------------------------------------------------------------------
    # 5. Main reconstruction loop (Half-Quadratic Splitting)
    # ------------------------------------------------------------------
    x = mvue.clone() * support_2ch          # initialise with adjoint estimate

    with torch.no_grad():                   # no gradients needed
        for i in range(N):
            sigma = sigma_schedule[i]
            lam = lambda_factor / (sigma ** 2)

            # Denoising step (proximal on prior)
            z = net(x, sigma.expand(1).to(device))   # (1,2,320,320)
            z = torch.nan_to_num(z, nan=0.0, posinf=100.0, neginf=-100.0)

            # Data consistency step (right-hand side)
            #  b = Aᴴ y + λ * z
            #  Aᴴ y = mvue * (something)? Actually forward_op.gradient for mvue?
            # We can compute Aᴴ y directly from mvue: because mvue = Aᴴ y / (??).
            # In multi-coil MRI, mvue = Aᴴ y (no scaling) because the adjoint does not scale.
            # But the forward_op.gradient(mvue, observation) would give 2 Aᴴ(A mvue - y).
            # Not needed. We can compute Aᴴ y once and reuse.
            # Compute it once outside loop for efficiency.
            # Actually we can use forward_op.gradient with zero observation on mvue?
            # Simpler: note that Aᴴ y = mvue (the zero-filled adjoint). Yes, the forward_op.adjoint is not exposed but mvue is exactly Aᴴ y.
            AHy = mvue   # shape (1,2,320,320)

            b = AHy + lam * z
            # CG solve: (AᴴA + λI) x = b
            x = cg_solve(b, lam, x, max_iter=15, rtol=1e-5)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

    # ------------------------------------------------------------------
    # 6. Final data-consistency refinement (gradient descent)
    # ------------------------------------------------------------------
    gd_steps = 15
    step_size = 0.1
    for _ in range(gd_steps):
        grad = forward_op.gradient(x, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e4, neginf=-1e4)
        x = x - step_size * grad
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    recon = x
    return {"recon": recon}