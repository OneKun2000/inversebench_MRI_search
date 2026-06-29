"""
Evaluate the best discovered solver on the 96-slice knee TEST set, head-to-head with
DAPS (which is scored separately by daps_baseline.py --split test).

Usage (GPU 1):
  CUDA_VISIBLE_DEVICES=1 python eval_best_test.py --code results/best_solution.py
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from harness import MRIEnv, exec_solve, _mvue_tensor, DEFAULT_PRIOR

DEFAULT_TEST_LMDB = "/media/ssd0/kun/agent_evolve/inversebench/MRI_knee/data/knee_test_lmdb"
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=None)
    ap.add_argument("--test-lmdb", dest="test_lmdb", default=DEFAULT_TEST_LMDB)
    ap.add_argument("--prior", default=DEFAULT_PRIOR)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--save_examples", type=int, default=6)
    args = ap.parse_args()

    OUT_DIR = args.out
    os.makedirs(OUT_DIR, exist_ok=True)
    code_path = args.code or os.path.join(OUT_DIR, "best_solution.py")
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    device = "cuda:0"
    code = open(code_path).read()

    print(f"[setup] building TEST env ({device}) ...", flush=True)
    env = MRIEnv(args.test_lmdb, id_list=None, device=device, accel=4, prior_path=args.prior)
    print(f"[setup] {len(env.instances)} test slices ready.", flush=True)

    t0 = time.time()
    res = env.evaluate(code, timeout=args.timeout, verbose=True)
    per_slice = [{"id": s.sid, "psnr": s.psnr, "ssim": s.ssim, "ok": s.ok} for s in res.slices]
    psnrs = np.array([s.psnr for s in res.slices])
    ssims = np.array([s.ssim for s in res.slices if s.ok])

    # Save a few example reconstructions (magnitude) for the figure.
    examples = {}
    solve_func = exec_solve(code)
    for data in env._prepared[:args.save_examples]:
        observation, target, mvue = env._prep_slice(data)
        try:
            out = solve_func(observation=observation, forward_op=env.forward_op,
                             net=env.net, mvue=mvue, device=device)
            recon = env._coerce_recon(out, mvue).cpu()
        except Exception:
            recon = mvue.cpu()
        def mag(t):
            t = t[0] if t.dim() == 4 else t
            return torch.sqrt(t[0] ** 2 + t[1] ** 2).numpy()
        sid = data["id"]
        examples[str(sid)] = {"recon": mag(recon), "target": mag(target.cpu())}

    summary = {
        "method": "discovered", "split": "test", "n": len(per_slice),
        "psnr_mean": float(psnrs.mean()), "psnr_std": float(psnrs.std()),
        "ssim_mean": float(ssims.mean()) if len(ssims) else 0.0,
        "ssim_std": float(ssims.std()) if len(ssims) else 0.0,
        "n_ok": int(res.n_ok), "per_slice": per_slice, "seconds": time.time() - t0,
        "code_path": code_path,
    }
    with open(os.path.join(OUT_DIR, "discovered_test.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.savez(os.path.join(OUT_DIR, "discovered_test_examples.npz"),
             **{k: v["recon"] for k, v in examples.items()},
             **{f"{k}__target": v["target"] for k, v in examples.items()})
    print(f"\n[discovered TEST] PSNR {summary['psnr_mean']:.3f}±{summary['psnr_std']:.3f}  "
          f"SSIM {summary['ssim_mean']:.4f}  n_ok={res.n_ok}/{len(per_slice)}  "
          f"({summary['seconds']/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
