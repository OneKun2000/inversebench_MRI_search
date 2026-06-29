"""
Official DAPS baseline on the knee MRI set, mirroring InverseBench main.py exactly
(same forward_op / prior / eval.MRI / DAPS config), but writing a clean per-slice JSON
and a few example reconstructions for the report.

Usage (GPU 1):
  CUDA_VISIBLE_DEVICES=1 python daps_baseline.py --split test
  CUDA_VISIBLE_DEVICES=1 python daps_baseline.py --split val
"""
import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # for `harness`
from harness import DEFAULT_PRIOR, ensure_inversebench
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def build(split, prior, data_lmdb=None):
    ensure_inversebench()
    import inverse_problems
    root = os.path.dirname(os.path.abspath(list(inverse_problems.__path__)[0]))
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from torch.utils.data import DataLoader
    import pickle
    from utils.helper import open_url

    problem = {"val": "multi-coil-mri-knee-val", "test": "multi-coil-mri-knee-test"}[split]
    overrides = [f"problem={problem}", "pretrain=mri-knee-mvue", "algorithm=daps",
                 "wandb=False", f"problem.prior={prior}"]
    if data_lmdb:
        overrides.append(f"problem.data.root={data_lmdb}")
    with initialize_config_dir(version_base="1.3",
                               config_dir=os.path.join(root, "configs")):
        config = compose(config_name="config", overrides=overrides)
    device = torch.device("cuda")
    forward_op = instantiate(config.problem.model, device=device)
    testset = instantiate(config.problem.data)
    testloader = DataLoader(testset, batch_size=1, shuffle=False)
    ckpt_path = config.problem.prior
    try:
        with open_url(ckpt_path, "rb") as f:
            ckpt = pickle.load(f)
            net = ckpt["ema"].to(device)
    except Exception:
        net = instantiate(config.pretrain.model)
        ckpt = torch.load(config.problem.prior, map_location=device)
        net.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["net"])
        net = net.to(device)
    del ckpt
    net.eval()
    algo = instantiate(config.algorithm.method, forward_op=forward_op, net=net)
    evaluator = instantiate(config.problem.evaluator, forward_op=forward_op)
    return config, forward_op, testset, testloader, net, algo, evaluator, device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--save_examples", type=int, default=6,
                    help="how many slices to dump recon/target magnitude .npy for figures")
    ap.add_argument("--prior", default=DEFAULT_PRIOR)
    ap.add_argument("--data-lmdb", dest="data_lmdb", default=None,
                    help="override the dataset path (defaults to InverseBench's config)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    OUT_DIR = args.out
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    cfg, forward_op, testset, testloader, net, algo, evaluator, device = build(
        args.split, args.prior, args.data_lmdb)

    per_slice = []
    examples = {}
    t0 = time.time()
    for i, data in enumerate(testloader):
        for k, v in data.items():
            if isinstance(v, torch.Tensor):
                data[k] = v.to(device)
        sid = int(testset.id_list[i])
        observation = forward_op(data)
        target = data["target"]
        recon = algo.inference(observation, num_samples=args.num_samples, verbose=False)
        recon_u = forward_op.unnormalize(recon).cpu()
        target_u = forward_op.unnormalize(target).cpu()
        m = evaluator(pred=recon_u, target=target_u, observation=observation)
        per_slice.append({"id": sid, "psnr": float(m["psnr"]), "ssim": float(m["ssim"])})
        if i < args.save_examples:
            def mag(t):
                t = t[0] if t.dim() == 4 else t
                return torch.sqrt(t[0] ** 2 + t[1] ** 2).numpy()
            examples[str(sid)] = {"recon": mag(recon_u), "target": mag(target_u)}
        dt = time.time() - t0
        print(f"[{args.split}] slice {i+1}/{len(testset)} id={sid} "
              f"psnr={m['psnr']:.3f} ssim={m['ssim']:.4f} "
              f"({dt/(i+1):.1f}s/slice)", flush=True)

    psnrs = np.array([p["psnr"] for p in per_slice])
    ssims = np.array([p["ssim"] for p in per_slice])
    summary = {
        "method": "DAPS", "split": args.split, "n": len(per_slice),
        "psnr_mean": float(psnrs.mean()), "psnr_std": float(psnrs.std()),
        "ssim_mean": float(ssims.mean()), "ssim_std": float(ssims.std()),
        "per_slice": per_slice, "seconds": time.time() - t0,
    }
    out = os.path.join(OUT_DIR, f"daps_{args.split}.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    np.savez(os.path.join(OUT_DIR, f"daps_{args.split}_examples.npz"),
             **{k: v["recon"] for k, v in examples.items()},
             **{f"{k}__target": v["target"] for k, v in examples.items()})
    print(f"\n[DAPS {args.split}] PSNR {summary['psnr_mean']:.3f}±{summary['psnr_std']:.3f}  "
          f"SSIM {summary['ssim_mean']:.4f}±{summary['ssim_std']:.4f}  "
          f"-> {out}  ({summary['seconds']/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
