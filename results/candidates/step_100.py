import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using improved Diffusion
    Posterior Sampling (DPS) with exact likelihood gradients through the
    denoiser.  The algorithm:

     1. Initialise at the zero‑filled adjoint image plus Gaussian noise
        at σ_max = 50.
     2. Run T=80 reverse steps from σ_max down to σ_min (geometric
        schedule).  At each step:
        – Compute the denoised estimate  x_0_hat = D(x, σ).
        – Compute the data‑consistency loss  ||A(x_0_hat) – y||².
        – Backpropagate through the denoiser to obtain the likelihood
          gradient  ∇_x log p(y | x).
        – Update  x ← x + dt·(score + ζ·∇_x log p(y|x)).
     3. After the diffusion chain, refine with 20 steps of gradient
        descent on the data‑consistency term.

    This yields a principled posterior sample that leverages the full
    power of the pretrained diffusion prior while maintaining data
    fidelity.
    """
    # -----------------------------------------------------------------
    # 1. Extract arguments and pre‑compute auxiliary quantities
    # -----------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support mask – outside this region the image
    # is not constrained by the measurements.
    maps = forward_op.maps                        # (1, C, 320, 320)
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1,1,320,320)
    support = (maps_sq > 1e-8).float()            # (1,1,320,320)
    support = support.expand(-1, 2, -1, -1)       # (1,2,320,320)

    # -----------------------------------------------------------------
    # 2. Noise schedule: T steps from σ_max down to σ_min
    # -----------------------------------------------------------------
    T = 80
    sigma_max = 50.0               # starting noise level (must be ≤ net.sigma_max)
    sigma_min = net.sigma_min      # ≈ 0.02
    step = torch.linspace(0.0, 1.0, T + 1, device=device)
    sigmas = sigma_max * (sigma_min / sigma_max) ** step   # shape (T+1,)

    # -----------------------------------------------------------------
    # 3. Likelihood weight (tuned)
    # -----------------------------------------------------------------
    zeta = 0.15

    # -----------------------------------------------------------------
    # 4. Initialise: mvue + noise at σ_max
    # -----------------------------------------------------------------
    x = mvue + torch.randn_like(mvue) * sigma_max
    x = x * support

    # -----------------------------------------------------------------
    # 5. Reverse diffusion with posterior guidance
    # -----------------------------------------------------------------
    for i in range(T):
        sigma_cur = sigmas[i]            # current σ (large → small)
        sigma_next = sigmas[i + 1]       # next σ (smaller)
        sigma_t = sigma_cur.unsqueeze(0)  # shape (1,)

        # Enable gradients for the current estimate
        x.requires_grad_(True)

        with torch.enable_grad():
            # Denoised estimate  (MMSE given noisy x)
            den = net(x, sigma_t)
            den = torch.nan_to_num(den, nan=0.0, posinf=100.0, neginf=-100.0)

            # Data‑consistency loss   L = ||A(den) - y||²
            A_den = forward_op.forward(den)             # shape like observation
            loss_data = (A_den - observation).abs().pow(2).sum()

            # Gradient of L w.r.t. x  (exact likelihood gradient)
            grad_data = torch.autograd.grad(loss_data, x, retain_graph=False)[0]

        # Detach from computation graph
        x = x.detach()
        den = den.detach()
        grad_data = grad_data.detach()

        # Clamp gradient to avoid divergence
        grad_data = torch.clamp(grad_data, -1e4, 1e4)

        # Score:  ∇_x log p(x) = (den - x) / σ_cur²
        score = (den - x) / (sigma_cur ** 2)

        # Update step (variance‑exploding reverse SDE discretisation)
        dt = sigma_cur ** 2 - sigma_next ** 2
        x = x + dt * (score + zeta * grad_data)

        # Safety clipping and support masking
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support

    # -----------------------------------------------------------------
    # 6. Final data‑consistency refinement (gradient descent)
    # -----------------------------------------------------------------
    step_size = 0.01
    for _ in range(20):
        grad = forward_op.gradient(x, observation)   # 2·Aᴴ(Ax - y)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=1e4, neginf=-1e4)
        x = x - step_size * grad
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = x * support

    recon = x * support
    return {"recon": recon}