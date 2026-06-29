import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Regularization by Denoising (RED)
    with a pretrained diffusion denoiser and an additional TV regularizer.

    The algorithm iteratively minimises:
        x^{k+1} = x^k - η * [ ∇_data(x^k) + λ_den (x^k - D(x^k, σ_k)) + λ_tv ∇TV(x^k) ]
    with momentum acceleration. The noise level σ_k and regularization weights are
    reduced geometrically from a large initial value to the minimal σ of the denoiser,
    providing strong coarse‑to‑fine prior guidance. An additional TV term enforces
    edge sparsity and helps to suppress aliasing artefacts. After the main loop a few
    data‑only gradient steps fine‑tune the reconstruction.

    Parameters (in kwargs):
        observation   – undersampled multi‑coil k‑space data
        forward_op    – MultiCoilMRI forward operator with gradient, loss, etc.
        mvue          – zero‑filled adjoint (A^H y) reconstruction
        net           – pretrained diffusion denoiser (EDM preconditioned)
        device        – CUDA device (default "cuda:0")

    Returns:
        dict with key 'recon': torch.Tensor shape (1,2,320,320) on device
    """
    # ------------------------------------------------------------------
    # Extract arguments
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # ------------------------------------------------------------------
    # Coil‑sensitivity support mask – only the region where maps are non‑zero
    # is constrained by the measurements.
    # ------------------------------------------------------------------
    maps = forward_op.maps                                # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)  # (1, 1, 320, 320)
    support = (maps_sq > 1e-4).float()                    # (1, 1, 320, 320)
    support = support.expand(-1, 2, -1, -1)               # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # Helper: compute TV gradient for the real/imaginary image x.
    # Uses autograd on the isotropic TV loss for each channel.
    # ------------------------------------------------------------------
    def compute_tv_grad(x):
        """Return gradient of isotropic TV (sum sqrt(|∇x|^2)) w.r.t. x.
        Shape: (1, 2, 320, 320)."""
        grad = torch.zeros_like(x)
        # Process each channel separately
        for c in range(2):
            u = x[0:1, c:c+1, :, :]   # keep dimensions (1,1,320,320)
            u.requires_grad_(True)
            # Forward differences
            dx = u[:, :, 1:, :] - u[:, :, :-1, :]   # (1,1,319,320)
            dy = u[:, :, :, 1:] - u[:, :, :, :-1]   # (1,1,320,319)
            # Pad to original size with zeros (missing differences count as zero)
            dx_pad = torch.nn.functional.pad(dx, (0, 0, 0, 1), mode='constant', value=0)
            dy_pad = torch.nn.functional.pad(dy, (0, 1, 0, 0), mode='constant', value=0)
            mag = torch.sqrt(dx_pad**2 + dy_pad**2 + 1e-8)
            tv_loss = mag.sum()
            grad_ch = torch.autograd.grad(tv_loss, u, create_graph=False)[0]
            grad[0:1, c:c+1, :, :] = grad_ch
        return grad * support

    # ------------------------------------------------------------------
    # Initialise variables
    # ------------------------------------------------------------------
    x = mvue.clone()
    velocity = torch.zeros_like(x)
    # Apply support mask to initial guess
    x = x * support

    # ------------------------------------------------------------------
    # Algorithm hyper‑parameters
    # ------------------------------------------------------------------
    n_iter = 200                     # total iterations (time budget ~ 100 s)
    sigma_data = net.sigma_data      # 0.5
    sigma_max = 50.0                 # strong denoising initially
    sigma_min = net.sigma_min        # ≈ 0.02

    # Normalised step size and momentum
    step_scale = 0.5                 # base step of the normalised gradient
    momentum = 0.9

    # Regularisation weights (scaled by 1/σ² as in a Gaussian prior)
    lambda_den_factor = 0.5          # weight for denoising residual
    lambda_tv_factor = 0.005         # weight for TV

    # Geometric noise schedule
    t = torch.linspace(0.0, 1.0, n_iter, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (n_iter,)

    # ------------------------------------------------------------------
    # Main RED loop with momentum and normalised gradient
    # ------------------------------------------------------------------
    with torch.no_grad():
        for i in range(n_iter):
            sigma = sigma_sched[i]   # current noise level (scalar)

            # ---- Denoising step (prior) ----
            denoised = net(x, sigma.unsqueeze(0))      # D(x, σ)
            denoised = torch.nan_to_num(denoised)
            denoised = denoised * support

            # ---- Data‑consistency gradient ----
            grad_data = forward_op.gradient(x, observation)   # 2·A^H (A x – y)
            grad_data = torch.nan_to_num(grad_data)

            # ---- TV gradient ----
            grad_tv = compute_tv_grad(x)

            # ---- Combine gradients ----
            lam_den = lambda_den_factor / (sigma ** 2)
            lam_tv  = lambda_tv_factor  / (sigma ** 2)
            grad_total = grad_data + lam_den * (x - denoised) + lam_tv * grad_tv

            # ---- Normalise the total gradient ----
            gn = torch.norm(grad_total)
            if gn > 1e-8:
                grad_total = grad_total / gn * step_scale

            # ---- Momentum update ----
            velocity = momentum * velocity - grad_total
            x = x + velocity
            x = torch.nan_to_num(x)
            x = x * support

    # ------------------------------------------------------------------
    # Final data‑only gradient descent for fine‑tuning
    # ------------------------------------------------------------------
    final_lr = 0.005
    with torch.no_grad():
        for _ in range(30):
            g = forward_op.gradient(x, observation)
            g = torch.nan_to_num(g)
            # Normalise to keep step size small
            gn = torch.norm(g)
            if gn > 1e-8:
                step = g / gn * final_lr
            else:
                step = g
            x = x - step
            x = torch.nan_to_num(x)
            x = x * support

    recon = x * support
    return {"recon": recon}