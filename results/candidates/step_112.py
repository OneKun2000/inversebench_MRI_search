import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using Plug‑and‑Play ADMM (PnP‑ADMM)
    with a pretrained diffusion denoiser as the proximal operator and conjugate gradient
    (CG) for exact data‑consistency solves. The method alternates between a linear least‑
    squares subproblem (solved via CG) and a denoising step with the diffusion prior,
    while also updating a dual variable to enforce consistency. A logarithmic schedule
    of denoiser noise levels is used, and a final data‑consistency refinement is applied.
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

    # ---- Precomputed helper: A^H A x (without data term) ----
    zero_obs = torch.zeros_like(observation)

    def AhA(x):
        # Returns A^H A x .  The gradient of ||A(x)||^2 is 2 A^H A x, so divide by 2.
        return forward_op.gradient(x, zero_obs) / 2.0

    # ---- Coil sensitivity support mask (for final masking) ----
    sens_maps = forward_op.maps          # complex, (1, C, 320, 320)
    with torch.no_grad():
        sens_sq_sum = (sens_maps.abs() ** 2).sum(dim=1)   # (1, 320, 320)
        support = (sens_sq_sum > 0).float()

    # ---- ADMM parameters ----
    rho = 1.0                            # fixed penalty parameter
    sigma_start = 20.0                   # initial denoiser noise level
    sigma_end   = max(net.sigma_min, 0.02)
    num_levels  = 12                     # number of sigma levels
    inner_iters = 3                      # ADMM iterations per level

    # Sigma schedule (logarithmic, decreasing)
    sigma_vals = torch.logspace(
        math.log10(sigma_start),
        math.log10(sigma_end),
        num_levels,
        device=device
    ).tolist()

    # CG parameters
    cg_iter = 15                         # number of CG iterations for each x‑update
    cg_tol = 1e-6                        # tolerance (not strict, used early stop rarely)

    # ---- Initialisation ----
    x = mvue.clone()                     # primal variable
    z = mvue.clone()                     # auxiliary variable (denoised)
    u = torch.zeros_like(x)              # dual variable

    # ---- Helper: CG solver for the x‑subproblem ----
    # We need to solve (A^H A + rho/2 I) x = b  where b = A^H y + (rho/2)*(z - u)
    # Actually the subproblem is:
    #   argmin_x  ||Ax - y||^2 + (rho/2) ||x - (z-u)||^2
    #   → (A^H A + (rho/2)I) x = A^H y + (rho/2)(z-u)
    # So we set RHS = mvue + (rho/2)*(z - u).
    # And the linear operator L(x) = A^H A x + (rho/2) x.

    def cg_solve(rhs, x0, max_iter=cg_iter, tol=cg_tol):
        # Conjugate gradient for L(x) = rhs.
        # L(x) = AhA(x) + (rho/2)*x
        x = x0.clone()
        r = rhs - (AhA(x) + (rho/2) * x)
        p = r.clone()
        rsold = torch.dot(r.flatten(), r.flatten())
        if rsold < tol**2:
            return x
        for i in range(max_iter):
            Ap = AhA(p) + (rho/2) * p
            alpha = rsold / torch.dot(p.flatten(), Ap.flatten())
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.dot(r.flatten(), r.flatten())
            if rsnew < tol**2:
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew
        return x

    # ---- Main ADMM loop with decreasing sigma ----
    with torch.no_grad():
        for sigma in sigma_vals:
            sigma_t = torch.as_tensor(sigma, device=device)
            for _ in range(inner_iters):
                # 1) Update primal x (data‑consistency step via CG)
                rhs = mvue + (rho/2) * (z - u)
                x = cg_solve(rhs, x)

                # 2) Update auxiliary z (denoising proximal step)
                #    The denoiser implicitly acts as the proximal operator for the prior.
                z = net(x + u, sigma_t)

                # 3) Update dual variable u
                u = u + x - z

    # ---- Final data‑consistency refinement (no prior) ----
    # Solve pure least‑squares problem to match measurements closely.
    # This is equivalent to setting rho=0; we perform a few CG iterations.
    # Since A^H A may be singular, we use early stopping.
    rhs_final = mvue
    for _ in range(20):
        x = cg_solve(rhs_final, x, max_iter=10, tol=1e-8)

    # ---- Post‑processing: enforce coil support ----
    # Outside the support the problem is not constrained, set to zero.
    x = x * support.unsqueeze(1)  # support shape (1,1,320,320) after unsqueeze? Actually support is (1,320,320), need expand to (1,2,320,320)
    # Ensure correct shape: support is (1,1,320,320) after unsqueeze(1)
    x = x * support.unsqueeze(1)

    return {'recon': x}