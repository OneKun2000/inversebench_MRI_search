"""
CO-Bench-style task glue for the InverseBench multi-coil MRI inverse problem.

This module is thin: it reuses InverseBench's own loader (MultiCoilMRILMDBData),
forward operator (MultiCoilMRI) and evaluator (eval.MRI) verbatim.  It exposes the
CO-Bench-shaped surface:  DESCRIPTION / solve (template) / load_data / eval_func /
get_dev.  The actual GPU execution + per-slice timeout live in harness.py.
"""
import os
import sys

# InverseBench's modules (loader, forward operator, eval.MRI) are imported lazily inside the
# functions below; the harness places the InverseBench repository on sys.path before they run.


# --------------------------------------------------------------------------- #
#  Problem description shown to the search agent (no solution leaked)
# --------------------------------------------------------------------------- #
DESCRIPTION = r"""
# Accelerated multi-coil MRI reconstruction as a linear inverse problem

The objective is to reconstruct a complex-valued MRI image from undersampled multi-coil
k-space measurements. This constitutes a linear inverse problem of the form y = A(x) + noise,
in which x denotes the unknown image and A the known forward (encoding) operator.

## Dimensions and representation
- The image x is complex-valued with spatial size 320 x 320. It is represented as a
  real-valued tensor of shape **(1, 2, 320, 320)**, in which channel 0 holds the real part
  and channel 1 the imaginary part. All images (the reconstruction, the adjoint estimate,
  and the network outputs) follow this (1, 2, 320, 320) real/imaginary convention.
- The acquisition is multi-coil, with `C` receiver coils (C is typically approximately 15).

## Inputs to `solve`
The function `solve(**kwargs)` receives the following keyword arguments:
- `observation`: the measured, undersampled k-space y, provided as a torch tensor already
  located on `device`. It equals `A(x_true)` for the true image and serves as the
  data-consistency reference; its raw layout should not be manipulated directly, and it
  should instead be accessed through `forward_op`.
- `forward_op`: the known forward operator A (an instance of InverseBench's
  `MultiCoilMRI`), preconfigured for the current slice. Its relevant members are:
    * `forward_op.forward(img)`: returns A(img) for `img` of shape (1, 2, 320, 320), with
      the same shape and layout as `observation`.
    * `forward_op.loss(img, observation)`: the data-consistency objective
      ||A(img) - observation||^2, of shape (batch,), differentiable with respect to `img`.
    * `forward_op.gradient(img, observation)`: the gradient of the above objective with
      respect to `img` (same shape as `img`). It performs automatic differentiation
      internally and may be invoked in any context, including within `torch.no_grad()`;
      `requires_grad` need not be set on `img`. The objective is a sum (not a mean) of
      squared residuals, so the gradient magnitude scales with the number of measurements,
      and step sizes should be chosen accordingly (typically small, e.g. 1e-1 to 1e-3) or
      the gradient normalized.
    * `forward_op.mask`: the binary k-space sampling mask.
    * `forward_op.maps`: the complex coil-sensitivity maps, of shape (1, C, 320, 320).
    * `forward_op.fft(z)` / `forward_op.ifft(z)`: orthonormal centered 2D FFT and inverse FFT.
    * `forward_op.device`: the CUDA device.
- `mvue`: the zero-filled adjoint estimate `A^H y`, of shape (1, 2, 320, 320) on `device`.
  It provides an inexpensive but aliased initial reconstruction.
- `net`: a **pretrained image prior** for knee MRI, formulated as a Gaussian denoiser (an
  EDM-preconditioned diffusion model). It is invoked as `net(x_noisy, sigma)`, where
  `x_noisy` has shape (B, 2, 320, 320) and `sigma` is the noise standard deviation supplied
  as a torch scalar or 1-D tensor (e.g. `torch.as_tensor(sigma, device=device)`). It returns
  `D(x_noisy, sigma)`, the minimum mean-square estimate E[x | x + sigma*eps]: at large sigma
  the output is a coarse, smooth estimate, and at small sigma it approaches the input. Its
  attributes include `net.sigma_min` (approximately 0.02), `net.sigma_max` (approximately
  100), `net.sigma_data` (0.5), `net.img_channels` (2), and `net.img_resolution` (320). It
  must be evaluated with a noise level satisfying `net.sigma_min <= sigma <= net.sigma_max`;
  sigma = 0 is invalid, since the preconditioning involves log(sigma). The network is frozen
  and requires no gradients; calls used solely for denoising may be wrapped in
  `torch.no_grad()`. The prior was trained under the same normalization as `mvue` and the
  ground truth, so its inputs are expected on the same scale as `mvue`.

## Required output
`solve` must return a dictionary `{'recon': recon}`, in which `recon` is a torch tensor of
shape **(1, 2, 320, 320)** (real/imaginary) on `device` representing the estimated image x.

## Evaluation
Reconstructions are assessed by the dynamic-range PSNR (in dB) between the magnitude of the
reconstruction and the magnitude of the ground-truth image, with higher values preferred;
SSIM is additionally reported. These metrics are computed within the coil-sensitivity support
(the region where the coil maps are non-zero), since the measurements do not constrain the
image outside it. The ground truth is never made available to `solve`.

## Computational considerations
The `device` is provided in `kwargs` (default "cuda:0"), and all tensors should reside on it.
A per-slice time budget on the order of tens of seconds applies; iterative schemes are
permissible provided that the number of network and operator evaluations remains within this
budget. The two principal ingredients are (i) data consistency with `forward_op` against
`observation`, and (ii) the learned image prior `net`; the manner of their combination is the
central design question.

## Scope for methodological exploration
The method should be grounded in the pretrained diffusion prior while extending beyond a
standard plug-and-play or posterior-sampling formulation. In addition to the prior,
complementary components may be incorporated where beneficial, for example classical
regularizers (total variation, sparsity, or low-rank constraints) or test-time untrained
priors such as the deep image prior or implicit neural representations. The exploration of
unconventional combinations is encouraged in preference to reliance on a single established
scheme, and the proposal of genuinely novel reconstruction algorithms, including previously
unexplored formulations, is particularly welcomed.
"""


# --------------------------------------------------------------------------- #
#  Trivial initial solve  (NO algorithm given, just the zero-filled adjoint)
# --------------------------------------------------------------------------- #
def solve(**kwargs):
    """Trivial baseline: return the zero-filled adjoint (MVUE) estimate unchanged."""
    import torch
    device = kwargs.get("device", "cuda:0")
    mvue = kwargs["mvue"]
    recon = mvue.to(device).float()
    return {"recon": recon}


# --------------------------------------------------------------------------- #
#  Data loading  (reuse InverseBench's LMDB loader)
# --------------------------------------------------------------------------- #
def load_data(path, image_size=(320, 320), id_list=None):
    """Return a list of per-slice instances loaded from an InverseBench knee LMDB.

    Each instance is the collated (batch-size-1) data dict produced by
    MultiCoilMRILMDBData -> DataLoader, with keys: target, mvue, maps, kspace, plus
    'id' (the slice id).  Tensors carry a leading batch dim of 1, exactly as main.py
    sees them.
    """
    import torch
    from torch.utils.data import DataLoader
    from training.dataset import MultiCoilMRILMDBData

    dataset = MultiCoilMRILMDBData(root=path, image_size=list(image_size),
                                   id_list=id_list, simulated_kspace=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    instances = []
    for i, data in enumerate(loader):
        data = {k: v for k, v in data.items()}
        data["id"] = int(dataset.id_list[i])
        instances.append(data)
    return instances


# --------------------------------------------------------------------------- #
#  Evaluation  (reuse eval.MRI verbatim)
# --------------------------------------------------------------------------- #
def _support_mask(forward_op):
    """Binary sensitivity support: the region where the coil maps are non-zero, from the
    coil root-sum-of-squares. The measurements do not constrain the image outside it, so
    scoring is restricted to this region."""
    import numpy as np
    import torch
    rss = torch.sqrt((forward_op.maps.abs() ** 2).sum(1))[0]   # (H, W)
    m = (rss > 0.5).cpu().numpy()
    try:
        from scipy import ndimage
        m = ndimage.binary_fill_holes(m)
        m = ndimage.binary_closing(m, structure=np.ones((5, 5)))
        m = ndimage.binary_dilation(m, iterations=2)
    except Exception:
        pass
    return torch.from_numpy(m).to(forward_op.device)


def eval_func(recon, target, observation, forward_op, device="cuda:0"):
    """Score one reconstruction with InverseBench's eval.MRI, within the sensitivity support.

    PSNR/SSIM are computed inside the coil-sensitivity support only (where the coil maps are
    non-zero), since the data do not constrain the background. Returns a dict with keys
    'psnr', 'ssim', and (when available) 'data misfit'. `recon` and `target` are (1, 2, H, W);
    `eval.MRI` converts to magnitude internally.
    """
    import torch
    from eval import MRI

    evaluator = MRI(forward_op=forward_op)
    recon = recon.to(device).float()
    target = target.to(device).float()
    supp = _support_mask(forward_op)[None, None].float()   # (1, 1, H, W)
    with torch.no_grad():
        metrics = evaluator(pred=recon * supp, target=target * supp, observation=observation)
    return metrics


def get_dev():
    """All 6 slices of the released knee_val_lmdb are the official dev subset."""
    return list(range(6))
