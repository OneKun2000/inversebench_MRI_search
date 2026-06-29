import torch

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using posterior score gradient descent
    with a pretrained diffusion denoiser.

    Instead of the half-quadratic splitting (HQS) used in previous attempts, we
    directly minimise the negative log-posterior by gradient descent, where the
    prior’s score is approximated via Tweedie’s formula: score ≈ (D(x,σ)−x)/σ².
    This yields the update
        x ← x − α · (∇_x||Ax−y||² + (D(x,σ)−x)/σ²).
    An RMSprop‑style adaptive step size ensures stability, and a geometric noise
    schedule gradually refines the reconstruction. A final short gradient descent
    on the data term alone fine‑tunes the result.
    """
    # ------------------------------------------------------------------
    # 1. Retrieve arguments
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # ------------------------------------------------------------------
    # 2. Coil‑sensitivity support mask
    # ------------------------------------------------------------------
    maps = forward_op.maps                              # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True) # (1, 1, 320, 320)
    support = (maps_sq > 1e-6).float()                  # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)             # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 3. Initialisation
    # ------------------------------------------------------------------
    x = mvue.clone() * support                          # start from zero‑filled adjoint

    # ------------------------------------------------------------------
    # 4. Parameters & noise schedule
    # ------------------------------------------------------------------
    n_iter = 25                          # number of score‑based updates
    sigma_start = 3.0                    # initial noise level
    sigma_end = net.sigma_min            # ≈ 0.02

    t = torch.linspace(0.0, 1.0, n_iter, device=device)
    sigma_sched = sigma_start * (sigma_end / sigma_start) ** t   # geometric decay

    # RMSprop state
    sq_avg = torch.zeros_like(x)
    rho = 0.9                            # decay rate for squared gradient average
    lr = 0.1                             # base learning rate
    eps = 1e-8                           # numerical stability

    # ------------------------------------------------------------------
    # 5. Main reconstruction loop (score‑based gradient descent)
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(n_iter):
            sigma = sigma_sched[i]

            # ---- Denoising (prior) ----
            z = net(x, sigma.unsqueeze(0))   # D(x, σ)
            z = torch.nan_to_num(z, nan=0.0, posinf=10.0, neginf=-10.0)

            # ---- Data consistency gradient ----
            grad_f = forward_op.gradient(x, observation)   # ∇||Ax−y||²

            # ---- Score approximation ----
            score = (z - x) / (sigma ** 2)     # (D(x,σ)−x)/σ²
            total_grad = grad_f + score
            total_grad = torch.nan_to_num(total_grad, nan=0.0, posinf=10.0, neginf=-10.0)

            # ---- RMSprop update ----
            sq_avg = rho * sq_avg + (1 - rho) * (total_grad ** 2)
            step = lr * total_grad / (torch.sqrt(sq_avg) + eps)

            x = x - step
            x = x * support                           # enforce support
            x = torch.clamp(x, -10.0, 10.0)          # prevent divergence

        # ------------------------------------------------------------------
        # 6. Final data‑only refinement (no prior)
        # ------------------------------------------------------------------
        for _ in range(15):
            grad_f = forward_op.gradient(x, observation)
            grad_f = torch.nan_to_num(grad_f, nan=0.0, posinf=10.0, neginf=-10.0)
            x = x - 0.01 * grad_f
            x = x * support
            x = torch.clamp(x, -10.0, 10.0)

    recon = x * support
    return {"recon": recon}