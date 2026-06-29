import torch
import math

def solve(**kwargs):
    """
    Accelerated multi-coil MRI reconstruction using a Plug-and-Play
    Half-Quadratic Splitting (PnP-HQS) algorithm with a conjugate
    gradient inner solver and a pretrained diffusion denoiser.

    The method:
    - Alternates between a data‑consistency step (solved via CG) and a
      denoising step using the pretrained EDM denoiser with a decreasing
      noise schedule.
    - The CG solver efficiently handles the linear least‑squares subproblem,
      which enforces strong data fidelity.
    - A final gradient‑descent refinement further improves data consistency.
    - All operations are performed within the coil‑sensitivity support.
    """
    # ------------------------------------------------------------------
    # 1. Extract inputs and support mask
    # ------------------------------------------------------------------
    observation = kwargs["observation"]
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil‑sensitivity support
    maps = forward_op.maps                                   # (1, C, 320, 320)
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)     # (1, 1, 320, 320)
    support = (maps_sq > 1e-8).float()                       # (1, 1, 320, 320)
    support_2ch = support.expand(-1, 2, -1, -1)              # (1, 2, 320, 320)

    # ------------------------------------------------------------------
    # 2. Hyperparameters
    # ------------------------------------------------------------------
    outer_iters = 12                # number of HQS iterations
    rho = 2.0                       # coupling strength
    cg_iters = 10                   # CG iterations per outer loop
    sigma_max = 1.0                 # initial denoising noise level
    sigma_min = net.sigma_min       # ≈ 0.02
    gd_steps = 30                   # gradient‑descent refinement steps
    gd_step_size = 0.2              # step size for refinement

    # Log‑spaced noise schedule (decreasing)
    sigmas = torch.logspace(
        math.log10(sigma_max),
        math.log10(sigma_min),
        outer_iters,
        device=device
    )

    # ------------------------------------------------------------------
    # 3. Pre‑compute A^H y (already available as mvue) and prepare placeholders
    # ------------------------------------------------------------------
    zeros = torch.zeros_like(observation)   # for computing A^H A via gradient

    # Operator for CG: (A^H A + rho I) v
    def A_b(v):
        # forward_op.gradient(v, zeros) = 2 A^H A v
        AhAv = 0.5 * forward_op.gradient(v, zeros)
        return AhAv + rho * v

    # ------------------------------------------------------------------
    # 4. Initialisation
    # ------------------------------------------------------------------
    x = mvue.clone() * support_2ch

    # ------------------------------------------------------------------
    # 5. Main PnP‑HQS loop
    # ------------------------------------------------------------------
    with torch.no_grad():
        for k in range(outer_iters):
            sigma = sigmas[k]

            # ---- Denoising step (proximal operator of the prior) ----
            z = net(x, torch.as_tensor(sigma, device=device))
            z = torch.nan_to_num(z, nan=0.0, posinf=1e3, neginf=-1e3)
            z = z * support_2ch

            # ---- Data‑consistency step: solve (A^H A + rho I) x = mvue + rho*z ----
            b = mvue + rho * z

            # Conjugate gradient solver
            x_cg = x.clone()
            r = b - A_b(x_cg)
            p = r.clone()
            rsold = torch.sum(r * r)
            for _ in range(cg_iters):
                Ap = A_b(p)
                alpha = rsold / torch.sum(p * Ap)
                x_cg = x_cg + alpha * p
                r = r - alpha * Ap
                rsnew = torch.sum(r * r)
                if rsnew < 1e-10:
                    break
                p = r + (rsnew / rsold) * p
                rsold = rsnew

            x = x_cg * support_2ch
            x = torch.nan_to_num(x, nan=0.0, posinf=1e3, neginf=-1e3)

        # ------------------------------------------------------------------
        # 6. Final data‑consistency refinement (gradient descent)
        # ------------------------------------------------------------------
        for _ in range(gd_steps):
            grad = forward_op.gradient(x, observation)
            grad = torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)
            x = x - gd_step_size * grad
            x = torch.nan_to_num(x, nan=0.0, posinf=1e3, neginf=-1e3)
            x = x * support_2ch

    return {"recon": x}