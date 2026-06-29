import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction via Regularization by Denoising (RED)
    with a pretrained diffusion denoiser.
    """
    # ---------- Unpack inputs ----------
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---------- Compute Lipschitz constant of data term ----------
    maps = forward_op.maps                         # complex, (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1) # (1, 320, 320)
        L_data = 2.0 * sens_sq_sum.amax().item()   # sup_{x} ||2 A^H A x|| / ||x||

    # ---------- Hyperparameters ----------
    lambda_reg = 0.1                               # weight for RED regulariser
    sigma_start = 30.0
    sigma_end = max(net.sigma_min, 0.02)
    num_levels = 12
    inner_iters = 8                                # RED iterations per sigma level
    final_iters = 10                               # pure data‑consistency steps

    # ---------- Sigma schedule (logarithmic) ----------
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ---------- Initialise from adjoint estimate ----------
    x = mvue.clone()

    # ---------- Main RED loop ----------
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)

            # Step size for this sigma level (accounts for prior term)
            tau = 1.0 / (L_data + lambda_reg)

            for _ in range(inner_iters):
                # Data consistency gradient (of ||A(x)-y||^2)
                grad_data = forward_op.gradient(x, observation)

                # Denoised estimate
                d = net(x, sigma_t)

                # RED gradient: ∇f + λ (x - D(x))
                total_grad = grad_data + lambda_reg * (x - d)

                # Update with fixed step size
                x = x - tau * total_grad

    # ---------- Final data‑consistency refinement (no prior) ----------
    tau_final = 0.5 / L_data
    for _ in range(final_iters):
        grad_data = forward_op.gradient(x, observation)
        x = x - tau_final * grad_data

    return {'recon': x}