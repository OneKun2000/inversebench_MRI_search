"""
GPU evaluation harness for the InverseBench-MRI algorithm-search task.

Design (intentionally NOT CO-Bench's CPU-subprocess fan-out, which does not fit a
GPU + diffusion-prior setting):
  * The diffusion prior `net` and the forward operator are built ONCE and reused.
  * Slices are evaluated SEQUENTIALLY on a single GPU (GPU 1 via CUDA_VISIBLE_DEVICES=1,
    so device "cuda:0" == physical GPU 1).
  * Each candidate `solve(...)` call is guarded by a per-slice wall-clock timeout
    (SIGALRM in the main thread; diffusion loops are pure-Python between net calls, so
    the alarm interrupts cleanly).
  * Scoring reuses InverseBench's eval.MRI verbatim.

Public API:
    env = MRIEnv(lmdb_path, id_list=None, device="cuda:0", accel=4)
    result = env.evaluate(code_str, timeout=60)   # -> EvalResult(score, feedback, ...)
"""
import os
import sys
import signal
import pickle
import traceback
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
if TASK_DIR not in sys.path:
    sys.path.insert(0, TASK_DIR)

# Default prior location, used as the default for the entry scripts' --prior flag.
DEFAULT_PRIOR = "/media/ssd0/kun/.cache/inversebench/MRI-knee.pt"

from task import config as task_config            # noqa: E402


def ensure_inversebench():
    """InverseBench (the framework this builds on) must be importable. Activate its
    environment and run from the InverseBench repo root, or put it on PYTHONPATH; as a
    fallback the INVERSEBENCH_ROOT environment variable is also honored."""
    try:
        import inverse_problems  # noqa: F401
    except ImportError:
        root = os.environ.get("INVERSEBENCH_ROOT")
        if not root:
            raise SystemExit(
                "InverseBench is not importable. Activate its environment and run from the "
                "InverseBench repo root, or set PYTHONPATH to it (see README).")
        sys.path.insert(0, root)

# EDMPrecond architecture for the knee MVUE prior (from configs/pretrain/mri-knee-mvue.yaml)
_PRIOR_KWARGS = dict(
    model_type="DhariwalUNet", img_resolution=320, img_channels=2, label_dim=0,
    model_channels=128, channel_mult=[1, 1, 1, 2, 2], attn_resolutions=[16],
    num_blocks=1, dropout=0.0,
)


class _Timeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _Timeout()


def load_prior(device="cuda:0", prior_path=None):
    """Load the EDM diffusion prior (frozen) onto `device`."""
    ensure_inversebench()
    from models.precond import EDMPrecond
    prior_path = prior_path or DEFAULT_PRIOR
    net = EDMPrecond(**_PRIOR_KWARGS)
    try:                                            # the .pt holds a state_dict under 'ema'
        ckpt = torch.load(prior_path, map_location="cpu")
        state = ckpt["ema"] if "ema" in ckpt else ckpt.get("net", ckpt)
        net.load_state_dict(state)
    except Exception:                               # fall back to a pickled module
        with open(prior_path, "rb") as f:
            ckpt = pickle.load(f)
        net = ckpt["ema"]
    net = net.to(device).eval().requires_grad_(False)
    return net


def _mvue_tensor(forward_op, device):
    """Zero-filled adjoint A^H y as a (1, 2, H, W) real tensor."""
    mvue = forward_op.estimated_mvue                # numpy complex, shape (1, H, W)
    mvue = np.asarray(mvue)
    t = torch.from_numpy(np.stack([mvue.real, mvue.imag], axis=1))  # (1, 2, H, W)
    return t.to(device).float()


def exec_solve(code: str):
    """Compile a candidate's source string and return its `solve` callable."""
    ns = {}
    exec(code, ns)
    if "solve" not in ns or not callable(ns["solve"]):
        raise ValueError("candidate code does not define a callable `solve`")
    return ns["solve"]


@dataclass
class SliceResult:
    sid: int
    psnr: float
    ssim: float
    ok: bool
    err: str = ""


@dataclass
class EvalResult:
    score: float                      # mean PSNR over slices (failures count as 0)
    mean_ssim: float
    feedback: str
    slices: List[SliceResult] = field(default_factory=list)
    n_ok: int = 0
    error: str = ""                   # set if the code failed to compile at all


class MRIEnv:
    def __init__(self, lmdb_path, id_list=None, device="cuda:0", accel=4,
                 total_lines=320, image_size=(320, 320), mask_seed=0, net=None,
                 penalty=0.0, prior_path=None):
        self.device = device
        self.penalty = penalty
        ensure_inversebench()
        from inverse_problems.multi_coil_mri import MultiCoilMRI
        self.forward_op = MultiCoilMRI(
            total_lines=total_lines, acceleration_ratio=accel, pattern="random",
            orientation="vertical", mask_seed=mask_seed, device=device, sigma_noise=0.0,
        )
        # Make forward_op.gradient robust to being called inside torch.no_grad():
        # it performs autograd internally, so force-enable grad regardless of caller context.
        _orig_grad = self.forward_op.gradient

        def _safe_gradient(pred, observation, return_loss=False):
            with torch.enable_grad():
                return _orig_grad(pred, observation, return_loss=return_loss)
        self.forward_op.gradient = _safe_gradient

        self.net = net if net is not None else load_prior(device, prior_path)
        self.instances = task_config.load_data(lmdb_path, image_size=image_size,
                                                id_list=id_list)
        # Pre-move each slice's tensors to the device & cache per-slice operator state.
        self._prepared = []
        for data in self.instances:
            d = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in data.items()}
            self._prepared.append(d)

    def _prep_slice(self, data):
        """Set the operator's per-slice state and return (observation, target, mvue)."""
        observation = self.forward_op(data)         # sets maps / masked_kspace / estimated_mvue
        target = data["target"]
        mvue = _mvue_tensor(self.forward_op, self.device)
        return observation, target, mvue

    def evaluate(self, code: str, timeout: int = 60, verbose: bool = False) -> EvalResult:
        try:
            solve_func = exec_solve(code)
        except Exception as e:
            return EvalResult(score=self.penalty, mean_ssim=0.0, n_ok=0,
                              feedback=f"COMPILE ERROR: {e}", error=str(e))

        slices: List[SliceResult] = []
        for data in self._prepared:
            sid = data.get("id", -1)
            observation, target, mvue = self._prep_slice(data)
            old = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(int(timeout))
            try:
                out = solve_func(observation=observation, forward_op=self.forward_op,
                                 net=self.net, mvue=mvue, device=self.device)
                signal.alarm(0)
                recon = self._coerce_recon(out, mvue)
                metrics = task_config.eval_func(recon, target, observation,
                                                self.forward_op, device=self.device)
                psnr = float(metrics.get("psnr", self.penalty))
                ssim = float(metrics.get("ssim", 0.0))
                if not np.isfinite(psnr):
                    raise ValueError("non-finite PSNR")
                slices.append(SliceResult(sid, psnr, ssim, True))
            except _Timeout:
                slices.append(SliceResult(sid, self.penalty, 0.0, False,
                                          f"TIMEOUT (>{timeout}s)"))
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                slices.append(SliceResult(sid, self.penalty, 0.0, False, msg))
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old)
            if verbose:
                s = slices[-1]
                print(f"  slice {sid}: psnr={s.psnr:.3f} ssim={s.ssim:.4f} "
                      f"{'OK' if s.ok else s.err}", flush=True)

        psnrs = [s.psnr for s in slices]
        ssims = [s.ssim for s in slices if s.ok]
        score = float(np.mean(psnrs)) if psnrs else self.penalty
        mean_ssim = float(np.mean(ssims)) if ssims else 0.0
        n_ok = sum(s.ok for s in slices)
        return EvalResult(score=score, mean_ssim=mean_ssim, feedback=self._feedback(slices, score),
                          slices=slices, n_ok=n_ok)

    def _coerce_recon(self, out, mvue):
        if not isinstance(out, dict) or "recon" not in out:
            raise ValueError("solve must return a dict with key 'recon'")
        recon = out["recon"]
        if not torch.is_tensor(recon):
            recon = torch.as_tensor(recon)
        recon = recon.to(self.device).float()
        if recon.dim() == 3:                         # (2, H, W) -> (1, 2, H, W)
            recon = recon.unsqueeze(0)
        if recon.shape != mvue.shape:
            raise ValueError(f"recon shape {tuple(recon.shape)} != expected {tuple(mvue.shape)}")
        return recon

    @staticmethod
    def _feedback(slices, score):
        parts = [f"mean PSNR = {score:.3f} dB over {len(slices)} slices"]
        for s in slices:
            if s.ok:
                parts.append(f"slice {s.sid}: PSNR={s.psnr:.2f} dB, SSIM={s.ssim:.3f}")
            else:
                parts.append(f"slice {s.sid}: FAILED -> {s.err}")
        return " | ".join(parts)
