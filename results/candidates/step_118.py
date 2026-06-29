import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using a plug‑and‑play
    proximal gradient descent (PnP‑ISTA) scheme.

    The algorithm alternates between a gradient step on the data‑consistency
    term and a denoising step using the pretrained EDM denoiser as a
    learned prior. The noise level of the denoiser is gradually reduced
    during the iterations, mimicking an annealing schedule. This balances
    the influence of the prior and the measurements, and has been shown
    to be robust for linear inverse problems.

    A short data‑consistency refinement follows the main loop.
    """
    # ------------------------------------------------------------------
    # 1. Extract arguments and pre‑compute support mask
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support mask – outside this region the image is
    # not constrained by the measurements.
    maps = forward_op.maps                              # (1, C, 320, 320)
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True) # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                   # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)             # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. Hyper‑parameters (tuned for the given budget and operator)
    # ------------------------------------------------------------------
    n_iter = 30                # number of PnP‑ISTA iterations
    step_size = 0.05           # gradient step size (empirically safe)
    sigma_start = 1.0          # initial denoiser noise level
    sigma_end = net.sigma_min  # final noise level (≈0.02)
    n_refine = 5               # final gradient‑descent refinement steps
    refine_step = 0.02         # step size during refinement

    # ------------------------------------------------------------------
    # 3. Initialise with zero‑filled adjoint (aliased image)
    # ------------------------------------------------------------------
    x = mvue * support

    # ------------------------------------------------------------------
    # 4. Main loop: gradient descent + denoising with decreasing σ
    # ------------------------------------------------------------------
    # Pre‑compute geometric sigma schedule
    sigma_sched = sigma_start * (sigma_end / sigma_start) ** (
        torch.linspace(0, 1, n_iter, device=device)
    )

    with torch.no_grad():
        for i in range(n_iter):
            sigma_i = sigma_sched[i]

            # --- Data‑consistency gradient step ---
            # gradient = 2*A^H(A x - y)
            grad = forward_op.gradient(x, observation)
            x = x - step_size * grad

            # --- Denoising (learned prior) ---
            x = net(x, sigma_i.unsqueeze(0))
            x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
            x = x * support

        # ------------------------------------------------------------------
        # 5. Final data‑consistency refinement (pure gradient descent)
        # ------------------------------------------------------------------
        for _ in range(n_refine):
            grad = forward_op.gradient(x, observation)
            x = x - refine_step * grad
            x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
            x = x * support

    recon = x
    return {"recon": recon}