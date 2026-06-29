import torch
import numpy as np

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using a diffusion‑posterior‑sampling‑inspired
    algorithm.  Iterates over a decreasing noise schedule, updating the images by
    combining a denoiser‑based prior score and a data‑consistency gradient that is
    back‑propagated through the denoiser.  This provides a strong coupling between the
    learned prior and the measurement model, leading to improved reconstructions.
    """
    # ── Extract inputs ──────────────────────────────────────────────────────
    obs = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ── Coil sensitivity support mask ───────────────────────────────────────
    maps = forward_op.maps                     # (1, C, 320, 320)
    support = (maps.abs().sum(dim=1, keepdim=True) > 0).float().to(device)

    # ── Hyper‑parameters ───────────────────────────────────────────────────
    # Noise schedule (log‑spaced from 0.5 down to sigma_min)
    sigma_list = np.exp(np.linspace(np.log(0.5), np.log(0.02), 8)).tolist()
    inner_iters = 4                     # steps per sigma level
    step_size = 0.08                    # update step (tuned)
    lam_data = 0.8                      # weight of data‑consistency gradient

    # ── Initialisation ─────────────────────────────────────────────────────
    x = mvue.clone().to(device)

    # ── Main loop over decreasing noise levels ─────────────────────────────
    for sigma in sigma_list:
        sigma_t = torch.as_tensor(sigma, device=device)
        for _ in range(inner_iters):
            # Compute denoised estimate z = D(x, sigma) with gradient tracking
            x.requires_grad_(True)
            z = net(x, sigma_t)
            z = z * support               # enforce coil sensitivity support

            # Data‑consistency loss on the denoised image
            loss_data = forward_op.loss(z, obs).sum()

            # Gradient of the data loss w.r.t. the input x
            grad_data = torch.autograd.grad(loss_data, x)[0]

            # Prior score approximation (score ≈ (D - x) / sigma²)
            prior_score = (z - x) / (sigma * sigma)

            # Update: ascend log‑posterior = prior_score − lam_data * grad_data
            x = x + step_size * (prior_score - lam_data * grad_data)
            x = x.detach()
            x = x * support               # enforce support after update

    # ── Final data‑consistency refinement ──────────────────────────────────
    # A few gradient‑descent steps on the true data term (without denoiser)
    step_final = 0.01
    for _ in range(10):
        grad = forward_op.gradient(x, obs)
        x = x - step_final * grad
        x = x * support   # keep outside region zero

    return {'recon': x}