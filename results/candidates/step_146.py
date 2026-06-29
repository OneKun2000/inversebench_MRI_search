import torch

def solve(**kwargs):
    # --------------------------------------------------------------
    # 1. Extract inputs and auxiliary quantities
    # --------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # coil sensitivity support mask
    maps = forward_op.maps                        # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)   # (1,1,320,320)
    support = (maps_sq > 1e-8).float()                     # binary support
    support_2ch = support.expand(-1, 2, -1, -1)            # (1,2,320,320)

    # --------------------------------------------------------------
    # 2. Hyper‑parameters for RED (Regularization by Denoising)
    # --------------------------------------------------------------
    n_iter = 50                     # number of outer iterations
    sigma_max = 8.0                 # initial denoiser noise level
    sigma_min = 0.05                # final denoiser noise level
    lam_max = 0.4                   # initial regularization weight
    lam_min = 0.01                  # final regularization weight
    lr = 0.15                       # gradient descent step size

    # geometric schedules
    t = torch.linspace(0.0, 1.0, n_iter, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (n_iter,)
    lam_sched   = lam_max   * (lam_min   / lam_max) ** t     # (n_iter,)

    # --------------------------------------------------------------
    # 3. Initialisation (zero‑filled adjoint, masked)
    # --------------------------------------------------------------
    x = mvue.clone() * support_2ch

    # --------------------------------------------------------------
    # 4. RED iterative refinement
    # --------------------------------------------------------------
    with torch.no_grad():    # no gradients needed for the prior
        for i in range(n_iter):
            sigma = sigma_sched[i]
            lam   = lam_sched[i]

            # Denoised estimate (prior step)
            den = net(x, sigma.expand(1).to(device))
            den = torch.nan_to_num(den, nan=0.0, posinf=100.0, neginf=-100.0)

            # Data‑consistency gradient: ∇_x (1/2)||Ax - y||²  (forward_op.gradient returns the full gradient of the sum of squares)
            data_grad = forward_op.gradient(x, observation)
            data_grad = torch.nan_to_num(data_grad, nan=0.0, posinf=1e3, neginf=-1e3)

            # Regularization gradient (RED): λ * (x - D(x;σ))
            reg_grad = lam * (x - den)

            # Total gradient and update
            total_grad = data_grad + reg_grad
            x = x - lr * total_grad
            x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
            x = x * support_2ch

    # --------------------------------------------------------------
    # 5. Final data‑consistency refinement (pure gradient descent)
    # --------------------------------------------------------------
    n_refine = 15
    refine_lr = 0.05
    for _ in range(n_refine):
        grad = forward_op.gradient(x, observation)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
        x = x - refine_lr * grad
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support_2ch

    return {"recon": x}