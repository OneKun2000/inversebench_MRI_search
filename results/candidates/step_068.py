import torch
import math

def solve(**kwargs):
    """
    Accelerated multi‑coil MRI reconstruction using:
      - Pretrained diffusion denoiser (EDM)
      - POCS‑SENSE k‑space data consistency
      - TV regularisation as a complementary classical prior
    """
    # ------------------------------------------------------------------
    # 1. Extract arguments and prepare basic quantities
    # ------------------------------------------------------------------
    observation = kwargs["observation"]          # A(x_true), shape (1,2,C,320,320)
    forward_op = kwargs["forward_op"]
    mvue = kwargs["mvue"]                        # (1,2,320,320)
    net = kwargs["net"]
    device = kwargs.get("device", torch.device("cuda:0"))

    # Coil sensitivity maps (complex) and support mask
    maps = forward_op.maps                       # (1,C,320,320) complex
    maps_sq = (maps.abs() ** 2).sum(dim=1, keepdim=True)   # (1,1,320,320)
    support = (maps_sq > 1e-4).float()           # (1,1,320,320)
    support_exp = support.expand(-1, 2, -1, -1)  # (1,2,320,320)

    # Helper: convert real/imag (2-channel) tensor to complex
    def to_complex(x):
        # x: (B,2,H,W) -> complex (B,H,W)
        return torch.view_as_complex(x.permute(0,2,3,1).contiguous())  # (B,H,W) complex

    # Helper: convert complex tensor to real/imag (2-channel)
    def to_realimag(z):
        # z: (B,H,W) complex -> (B,2,H,W)
        out = torch.view_as_real(z)               # (B,H,W,2)
        return out.permute(0,3,1,2).contiguous()   # (B,2,H,W)

    # ------------------------------------------------------------------
    # 2. Define TV denoising (gradient descent on isotropic total variation)
    # ------------------------------------------------------------------
    def tv_denoise(x, steps=5, step_size=0.01):
        # x: (1,2,320,320) real/imag
        # Compute finite differences on both channels
        for _ in range(steps):
            diff_x = x[:, :, :, 1:] - x[:, :, :, :-1]   # (1,2,320,319)
            diff_y = x[:, :, 1:, :] - x[:, :, :-1, :]   # (1,2,319,320)
            # TV = sum of sqrt(diff_x^2 + diff_y^2), but we need gradient of TV
            norm = torch.sqrt(diff_x**2 + diff_y**2 + 1e-10)
            # Gradient w.r.t. x
            grad = torch.zeros_like(x)
            grad[:, :, :, :-1] = diff_x / norm
            grad[:, :, :, 1:] -= diff_x / norm
            grad[:, :, :-1, :] += diff_y / norm
            grad[:, :, 1:, :] -= diff_y / norm
            # Gradient descent step
            x = x - step_size * grad
        return x

    # ------------------------------------------------------------------
    # 3. POCS‑SENSE data consistency step
    # ------------------------------------------------------------------
    def pocs_sense(x):
        # x: (1,2,320,320) real/imag (current estimate after denoising & TV)
        # Apply forward operator to get coil k‑space (complex)
        # forward_op.forward returns (1,2,C,320,320) – convert to complex
        k = forward_op.forward(x)                   # (1,2,C,320,320)
        B, _, C, H, W = k.shape
        # Reshape to complex: (B, C, H, W)
        k_complex = torch.view_as_complex(k.permute(0,2,3,4,1).contiguous())  # (B,C,H,W)

        # Replace measured k‑space lines with observation
        # observation is (B,2,C,H,W), convert to complex
        obs_complex = torch.view_as_complex(observation.permute(0,2,3,4,1).contiguous())  # (B,C,H,W)
        mask = forward_op.mask                     # (1,1,H,W) binary
        mask = mask.squeeze(1).unsqueeze(1)        # (1,1,H,W) -> (1,1,H,W)
        k_new = obs_complex * mask + k_complex * (1 - mask)

        # Coil images via inverse FFT
        coil_imgs = forward_op.ifft(k_new)          # (B,C,H,W) complex

        # SENSE combination: combine coil images using coil sensitivity maps
        # maps: (1,C,H,W) complex, coil_imgs: (B,C,H,W) complex
        # combined = sum(conj(maps) * coil_imgs) / sum(|maps|^2)
        num = (maps.conj() * coil_imgs).sum(dim=1, keepdim=True)   # (B,1,H,W) complex
        den = maps_sq + 1e-10                                      # (1,1,H,W)
        combined = num / den                                        # (B,1,H,W) complex
        # Convert back to (B,2,H,W) real/imag and squeeze batch dim (B=1)
        x_new = to_realimag(combined.squeeze(1))    # (2,H,W) -> add batch dim
        x_new = x_new.unsqueeze(0)                  # (1,2,H,W)
        # Apply sensitivity support mask
        x_new = x_new * support_exp
        return x_new

    # ------------------------------------------------------------------
    # 4. Main reconstruction loop
    # ------------------------------------------------------------------
    # Hyper‑parameters
    n_outer = 50
    sigma_max = 0.8          # moderate starting noise level
    sigma_min = net.sigma_min  # ≈ 0.02
    tv_steps = 5
    tv_stepsize = 0.01

    # Geometric noise schedule
    t = torch.linspace(0.0, 1.0, n_outer, device=device)
    sigma_sched = sigma_max * (sigma_min / sigma_max) ** t   # (n_outer,)

    # Initialise with zero‑filled adjoint (masked)
    x = mvue.clone() * support_exp

    with torch.no_grad():
        for i in range(n_outer):
            sigma = sigma_sched[i]
            # ----- Denoising (diffusion prior) -----
            z = net(x, sigma.unsqueeze(0))          # D(x, σ)
            z = torch.nan_to_num(z, nan=0.0, posinf=1e2, neginf=-1e2)
            # ----- TV denoising (complementary classical prior) -----
            z = tv_denoise(z, steps=tv_steps, step_size=tv_stepsize)
            # ----- POCS‑SENSE data consistency -----
            x = pocs_sense(z)
            # Safety clamp
            x = torch.nan_to_num(x, nan=0.0, posinf=1e2, neginf=-1e2)

    # Final support masking
    recon = x * support_exp
    return {"recon": recon}