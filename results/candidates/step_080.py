import torch
from typing import Dict, Any

def solve(**kwargs) -> Dict[str, torch.Tensor]:
    # -----------------------------------------------------------------
    # 1. Unpack inputs
    # -----------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op  = kwargs["forward_op"]
    mvue        = kwargs["mvue"]
    net         = kwargs["net"]
    device      = kwargs.get("device", "cuda:0")

    # -----------------------------------------------------------------
    # 2. Helper: conjugate gradient solver (linear, no grad)
    # -----------------------------------------------------------------
    def cg_solver(A_func, b, x0, max_iter=15, tol=1e-6):
        x = x0.clone()
        r = b - A_func(x)
        p = r.clone()
        rsold = (r * r).sum()
        for _ in range(max_iter):
            Ap = A_func(p)
            pAp = (p * Ap).sum()
            if pAp.abs() < 1e-12:   # avoid numerical collapse
                break
            alpha = rsold / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = (r * r).sum()
            if rsnew < tol:
                break
            beta = rsnew / rsold
            p = r + beta * p
            rsold = rsnew
        return x

    # -----------------------------------------------------------------
    # 3. Prepare linear operators
    # -----------------------------------------------------------------
    # A^H A x = 0.5 * forward_op.gradient(x, zero_obs)   (since gradient = 2 A^H A x)
    zero_obs = torch.zeros_like(observation)
    def ATA(x):
        return 0.5 * forward_op.gradient(x, zero_obs)

    # A^H y = mvue
    Aty = mvue.clone()

    # -----------------------------------------------------------------
    # 4. Initialization: slightly regularized CG
    # -----------------------------------------------------------------
    lambda_init = 0.05
    def init_op(x):
        return ATA(x) + lambda_init * x
    with torch.no_grad():
        x = cg_solver(init_op, Aty, mvue, max_iter=15, tol=1e-6)

    # -----------------------------------------------------------------
    # 5. HQS loop parameters
    # -----------------------------------------------------------------
    num_outer = 30
    sigma_start = 3.0
    sigma_end = net.sigma_min + 0.01
    # geometric schedule
    log_start = torch.log(torch.tensor(sigma_start, device=device))
    log_end   = torch.log(torch.tensor(sigma_end, device=device))
    sigma_sched = torch.exp(torch.linspace(log_start, log_end, num_outer, device=device))

    # -----------------------------------------------------------------
    # 6. Main HQS iterations
    # -----------------------------------------------------------------
    for i in range(num_outer):
        sigma_i = sigma_sched[i].item()
        beta_i = 1.0 / (sigma_i * sigma_i)

        # ---- Denoising step ----
        sigma_t = torch.as_tensor(max(sigma_i, net.sigma_min), device=device)
        with torch.no_grad():
            v = net(x, sigma_t)   # output is on the same scale as mvue

        # ---- Data consistency step ----
        rhs = Aty + beta_i * v
        # define linear operator for the subproblem
        def dc_op(z):
            return ATA(z) + beta_i * z
        # number of CG iterations: more when beta is small (ill‑conditioned)
        cg_iters = 12 if i < num_outer//3 else (8 if i < 2*num_outer//3 else 5)
        with torch.no_grad():
            x = cg_solver(dc_op, rhs, x0=x, max_iter=cg_iters, tol=1e-5)

    # -----------------------------------------------------------------
    # 7. Final pure data‑consistency refinement (no prior)
    # -----------------------------------------------------------------
    with torch.no_grad():
        x = cg_solver(ATA, Aty, x0=x, max_iter=20, tol=1e-6)

    # -----------------------------------------------------------------
    # 8. Return result
    # -----------------------------------------------------------------
    return {"recon": x}