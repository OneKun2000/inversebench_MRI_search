import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via Plug‑and‑Play proximal gradient
    with an adaptive step size and annealed diffusion denoiser.

    Parameters
    ----------
    observation : torch.Tensor
        Undersampled k‑space measurements (used only through forward_op).
    forward_op : MultiCoilMRI
        Forward encoding operator.
    mvue : torch.Tensor
        Zero‑filled adjoint estimate (1,2,320,320).
    net : callable
        EDM‑preconditioned denoiser D(x, σ).
    device : torch.device
        Device (default "cuda:0").

    Returns
    -------
    dict
        {'recon': reconstructed image, shape (1,2,320,320)}.
    """
    # ---------- Unpack arguments ----------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # ---------- Coil sensitivity support mask ----------
    maps = forward_op.maps                          # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-4).float()              # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)          # (1, 2, 320, 320)

    # ---------- Hyper‑parameters ----------
    sigma_data = 0.5          # training data std (from net.sigma_data)
    sigma_min  = net.sigma_min  # ≈ 0.02
    n_levels   = 30           # number of noise levels
    inner_iters = 2           # iterations per level (total 60 denoiser calls)
    refine_iters = 10         # pure data‑consistency steps at the end
    eta_refine = 0.005        # base step size for refinement (scaled adaptively)

    # Geometric schedule from sigma_data down to sigma_min
    t = torch.linspace(0.0, 1.0, n_levels, device=device)
    sigma_sched = sigma_data * (sigma_min / sigma_data) ** t   # (n_levels,)

    # ---------- Initialisation ----------
    x = mvue.clone()   # shape (1,2,320,320)
    x = x * support    # enforce support from the start

    # ---------- Helper: adaptive step size ----------
    def adaptive_step(grad, base=0.02):
        # Scale update so that ||η·grad|| is about base * mean(|x|)
        scale = base * (x.abs().mean() / (grad.abs().mean() + 1e-8))
        return scale

    # ---------- Main annealing loop ----------
    with torch.no_grad():
        for idx in range(n_levels):
            sigma = sigma_sched[idx:idx+1]   # shape (1,) tensor on device

            for _ in range(inner_iters):
                # ---- Data‑consistency gradient step ----
                grad = forward_op.gradient(x, observation)   # 2·Aᴴ(Ax-y)
                eta = adaptive_step(grad, base=0.02)
                x = x - eta * grad
                x = x * support
                x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)

                # ---- Denoising step (proximal mapping) ----
                x = net(x, sigma)
                x = x * support
                x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)

        # ---------- Refinement without denoising ----------
        for _ in range(refine_iters):
            grad = forward_op.gradient(x, observation)
            eta = eta_refine * (x.abs().mean() / (grad.abs().mean() + 1e-8))
            x = x - eta * grad
            x = x * support
            x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)

    recon = x * support
    return {"recon": recon}