import torch

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Regularization by Denoising (RED)
    with a pretrained EDM denoiser.

    Algorithm:
    - Iteratively minimise the RED objective:
        L(x) = ||A(x) – y||^2 + λ · ½ xᵀ(x – D(x, σ))
    - We approximate the gradient of the regulariser by (x – D(x,σ)).
    - σ is annealed geometrically from σ_max down to σ_min, annealing the prior
      strength via λ = 1/σ².
    - At each σ level we perform a fixed number of gradient descent steps,
      combining data‑fidelity and prior gradients.
    - A final data‑consistency refinement (pure gradient descent on the data term)
      enforces exact fit to the measurements as much as the nullspace allows.
    - All operations are conducted within the support region defined by the coil
      sensitivity maps.
    """
    # ------------------------------------------------------------------
    # Extract inputs and pre‑compute support mask
    # ------------------------------------------------------------------
    observation = kwargs["observation"]               # (1, C, 320, 320) complex in k‑space?
    forward_op = kwargs["forward_op"]                # MultiCoilMRI operator
    mvue = kwargs["mvue"]                           # Aᴴy, shape (1,2,320,320)
    net = kwargs["net"]                             # EDM denoiser
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support – region where at least one coil map is non‑zero
    maps = forward_op.maps                          # (1, C, 320, 320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)   # (1,1,320,320)
    support = (maps_sq > 1e-4).float()              # (1,1,320,320) binary
    support = support.expand(-1, 2, -1, -1)         # (1,2,320,320)

    # ------------------------------------------------------------------
    # Hyper‑parameters
    # ------------------------------------------------------------------
    n_steps = 60                 # number of outer noise levels
    inner_iters = 5              # gradient steps per noise level
    sigma_max = 10.0            # initial noise level (strong prior)
    sigma_min = net.sigma_min   # ≈ 0.02
    step_size = 0.002           # constant step size for gradient descent
    lambda_factor = 1.0         # prior weight = lambda_factor / σ²
    final_dc_iters = 30         # final data‑consistency steps
    final_step_size = 0.01      # slightly larger step for final refinement

    # Geometric noise schedule
    t = torch.linspace(0.0, 1.0, n_steps, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (n_steps,)

    # ------------------------------------------------------------------
    # Main RED iterative reconstruction
    # ------------------------------------------------------------------
    x = mvue.clone()                       # initialise with zero‑filled adjoint
    with torch.no_grad():                 # denoiser and gradient evaluations do not need graphs
        for i in range(n_steps):
            sigma = sigma_sched[i]
            lam = lambda_factor / (sigma ** 2)   # weight of the prior

            # Inner gradient‑descent loop for this noise level
            for _ in range(inner_iters):
                # Data‑fidelity gradient: 2·Aᴴ(A x – y)
                g_data = forward_op.gradient(x, observation)   # (1,2,320,320)

                # Prior term (RED gradient approximation)
                z = net(x, sigma.unsqueeze(0))               # D(x, σ)
                g_prior = x - z                               # ≈ ∇_x [½ xᵀ(x–D(x,σ))]

                # Combined gradient and update
                x = x - step_size * (g_data + lam * g_prior)
                # Apply support mask and clamp outliers (safeguard)
                x = x * support
                x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)

        # ------------------------------------------------------------------
        # Final data‑consistency refinement (pure gradient descent)
        # ------------------------------------------------------------------
        for _ in range(final_dc_iters):
            g_data = forward_op.gradient(x, observation)
            x = x - final_step_size * g_data
            x = x * support
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)

    recon = x * support
    return {"recon": recon}