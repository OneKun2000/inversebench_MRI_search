import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Plug‑and‑Play ISTA (PnP‑ISTA)
    with a pretrained diffusion denoiser as the proximal operator.
    The data‑consistency step is a gradient descent whose step size is set according
    to the Lipschitz constant of the forward operator.  A geometric schedule of
    denoiser noise levels is used, and a few final gradient steps refine the
    solution.
    """
    # ---- Unpack inputs ----
    observation = kwargs['observation']
    forward_op = kwargs['forward_op']
    mvue = kwargs['mvue']
    net = kwargs['net']
    device = kwargs.get('device', 'cuda:0')

    # ---- Move to device and freeze network ----
    observation = observation.to(device)
    mvue = mvue.to(device)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    # ---- Compute Lipschitz constant of the gradient of the data term ----
    # A^H A is a diagonal operator: (A^H A x)[i] = (∑_c |S_c[i]|^2) * x[i]
    # The gradient of ||A(x)-y||^2 is 2*A^H(A(x)-y)  → Lipschitz = 2 * max_i (∑_c |S_c[i]|^2)
    maps = forward_op.maps                          # shape (1, C, 320, 320), complex
    with torch.no_grad():
        sens_sq_sum = (maps.abs() ** 2).sum(dim=1)  # (1, 320, 320)
        max_sens_sq = sens_sq_sum.amax().item()      # scalar
    L_data = 2.0 * max_sens_sq
    step_data = 0.9 / L_data                         # ensure convergence

    # ---- Sigma schedule (logarithmic) ----
    sigma_start = 20.0                               # initial strong denoising
    sigma_end   = max(net.sigma_min, 0.02)           # final fine level
    num_levels  = 15
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # ---- Warm‑start: apply the denoiser at the highest sigma ----
    with torch.no_grad():
        sigma_0 = torch.as_tensor(sigma_start, device=device)
        x = net(mvue, sigma_0)

    # ---- Helper: gradient of data term ----
    def data_grad(img):
        return forward_op.gradient(img, observation)

    # ---- Main PnP‑ISTA loop with decreasing sigma ----
    # We use a simple ISTA scheme (no momentum) for stability.
    inner_iters = 6  # number of gradient‑denoiser pairs per sigma level

    for sigma in sigma_vals:
        sigma_t = torch.as_tensor(sigma, device=device)
        for _ in range(inner_iters):
            # Data‑consistency gradient step
            grad = data_grad(x)
            x_temp = x - step_data * grad

            # Denoising proximal step
            with torch.no_grad():
                x = net(x_temp, sigma_t)

    # ---- Final data‑consistency refinement (no prior) ----
    # A few more gradient steps without denoising to match the measurements closely.
    n_refine = 10
    for _ in range(n_refine):
        grad = data_grad(x)
        x = x - step_data * grad

    return {'recon': x}