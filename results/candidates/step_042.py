import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using a diffusion‑based iterative
    refinement with scheduled data‑consistency steps.

    The algorithm proceeds from high to low noise levels σ (geometric schedule),
    alternating between:
      1. Denoising with the pretrained EDM prior D(x, σ).
      2. A data‑consistency gradient update weighted by σ².
    This is inspired by diffusion posterior sampling (DPS) and plug‑and‑play
    methods, but simplified for stability and runtime.

    Parameters
    ----------
    observation : torch.Tensor
        Undersampled multi‑coil k‑space measurements.
    forward_op : MultiCoilMRI
        Forward encoding operator.
    mvue : torch.Tensor
        Zero‑filled adjoint estimate (Aᴴy), shape (1,2,320,320).
    net : callable
        Pretrained diffusion denoiser D(x, σ), with σ in [σ_min, σ_max].
    device : torch.device
        Device on which all tensors reside.

    Returns
    -------
    dict
        Dictionary with key 'recon' containing the reconstructed image,
        shape (1,2,320,320), real/imag split.
    """
    # ---------- Extract arguments ----------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # ---------- Precompute coil support mask ----------
    maps = forward_op.maps                        # (1, C, 320, 320), complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float().expand(-1, 2, -1, -1)  # (1,2,320,320)

    # ---------- Hyperparameters ----------
    N_outer = 30                     # number of σ steps
    sigma_max = 10.0                 # start noise level (≤ net.sigma_max)
    sigma_min = net.sigma_min        # ≈ 0.02
    gamma = 0.02                     # weight for data‑consistency step: η = γ·σ²
    refine_steps = 20                # final pure data‑consistency steps
    refine_lr = 0.001                # step size for final refinement

    # ---------- Geometric noise schedule ----------
    t = torch.linspace(0.0, 1.0, N_outer, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (N_outer,)

    # ---------- Main reconstruction loop ----------
    x = mvue.clone()
    with torch.no_grad():
        for i in range(N_outer):
            sigma_t = sigma_sched[i:i+1]   # shape (1,)
            # 1. Denoising step (prior)
            x_den = net(x, sigma_t)
            x_den = torch.nan_to_num(x_den, nan=0.0, posinf=10.0, neginf=-10.0)

            # 2. Data‑consistency gradient step, weighted by σ²
            grad = forward_op.gradient(x_den, observation)   # (1,2,320,320)
            grad = torch.clamp(grad, -1000.0, 1000.0)        # safety
            eta = gamma * sigma_t.item() ** 2
            x = x_den - eta * grad

            # 3. Enforce support (zero outside coil sensitivity region)
            x = x * support
            x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)

        # ---------- Final data‑consistency refinement (no denoising) ----------
        for _ in range(refine_steps):
            grad = forward_op.gradient(x, observation)
            grad = torch.clamp(grad, -1000.0, 1000.0)
            x = x - refine_lr * grad
            x = x * support
            x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)

    return {"recon": x}