import torch

def solve(**kwargs):
    # ------------------------------------------------------------------
    # 1. Extract inputs and auxiliary quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil sensitivity support mask (binary)
    maps = forward_op.maps                     # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)   # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                     # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1)            # (1, 2, 320, 320)

    # Adjoint of the measurements (A^H y)
    AHy = mvue

    # ------------------------------------------------------------------
    # 2. Helper: compute A^H A x via the forward operator's gradient
    # ------------------------------------------------------------------
    def AHA(x):
        """
        Return (A^H A) x.
        forward_op.gradient(x, zero) = 2 * A^H (A x - 0) = 2 * A^H A x.
        """
        zero_obs = torch.zeros_like(observation)
        return 0.5 * forward_op.gradient(x, zero_obs)

    # ------------------------------------------------------------------
    # 3. Conjugate Gradient solver for (A^H A + lam I) x = b
    # ------------------------------------------------------------------
    def cg_solve(b, lam, x_init, max_iter=25, rtol=1e-5):
        x = x_init.clone()
        # initial residual
        r = b - (AHA(x) + lam * x)
        p = r.clone()
        rsold = torch.dot(p.flatten(), p.flatten())   # real dot product
        for _ in range(max_iter):
            Ap = AHA(p) + lam * p
            alpha = rsold / torch.dot(p.flatten(), Ap.flatten())
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.dot(r.flatten(), r.flatten())
            if rsnew.sqrt() < rtol:
                break
            beta = rsnew / rsold
            p = r + beta * p
            rsold = rsnew
        return x

    # ------------------------------------------------------------------
    # 4. Initialisation: SENSE with small Tikhonov regularisation
    # ------------------------------------------------------------------
    lam_init = 1e-3
    x = cg_solve(AHy, lam_init, mvue * support_2ch, max_iter=20, rtol=1e-4)
    x = x * support_2ch
    x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)

    # ------------------------------------------------------------------
    # 5. HQS main loop (with decreasing sigma)
    # ------------------------------------------------------------------
    N = 40                       # number of outer iterations
    sigma_max = 10.0             # initial denoising strength
    sigma_min = 0.04             # final strength (above net.sigma_min)
    lambda_factor = 0.5          # lambda = lambda_factor / sigma^2
    cg_iter = 15                 # inner CG iterations per outer step

    # Geometric schedule
    sigma_sched = torch.logspace(
        start=torch.log10(torch.tensor(sigma_max)),
        end=torch.log10(torch.tensor(sigma_min)),
        steps=N,
        device=device,
    )

    with torch.no_grad():   # no gradients needed for the prior or CG
        for i in range(N):
            sigma = sigma_sched[i]
            lam = lambda_factor / (sigma ** 2)

            # Denoising step (prior proximation)
            z = net(x, sigma.expand(1))          # (1, 2, 320, 320)
            z = torch.nan_to_num(z, nan=0.0, posinf=100.0, neginf=-100.0)
            z = z * support_2ch

            # Right‑hand side for data‑consistency subproblem
            b = AHy + lam * z

            # CG solve: (A^H A + lam I) x = b
            x = cg_solve(b, lam, x, max_iter=cg_iter, rtol=1e-5)
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

    # ------------------------------------------------------------------
    # 6. Final exact data‑consistency (near‑least‑squares)
    # ------------------------------------------------------------------
    lam_final = 1e-8
    x = cg_solve(AHy, lam_final, x, max_iter=30, rtol=1e-5)
    x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
    x = x * support_2ch

    return {"recon": x}