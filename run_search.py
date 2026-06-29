"""
FunSearch driver for the InverseBench-MRI algorithm-search task.

Starts from a TRIVIAL state (no starter algorithm shown to the LLM); the agent must
discover a reconstruction algorithm from the problem description alone.  Search signal =
the 6 official knee dev slices, scored by eval.MRI (mean PSNR).

Usage (GPU 1):
  CUDA_VISIBLE_DEVICES=1 DEEPSEEK_API_KEY=... python run_search.py --steps 100
"""
import os, sys, json, time, argparse, traceback
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as np
import torch

from harness import MRIEnv, DEFAULT_PRIOR
from task import config as task_config
from agents import FunSearch, GreedyRefine, BestOfN

DEFAULT_VAL_LMDB = "/media/ssd0/kun/agent_evolve/inversebench/MRI_knee/data/knee_val_lmdb"
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--model", default="deepseek/deepseek-v4-flash")
    ap.add_argument("--agent", default="funsearch", choices=["funsearch", "greedy", "bestofn"])
    ap.add_argument("--num_islands", type=int, default=5)
    ap.add_argument("--val-lmdb", dest="val_lmdb", default=DEFAULT_VAL_LMDB)
    ap.add_argument("--prior", default=DEFAULT_PRIOR)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    OUT_DIR = args.out
    CAND_DIR = os.path.join(OUT_DIR, "candidates")
    VAL_LMDB = args.val_lmdb
    API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
    os.makedirs(CAND_DIR, exist_ok=True)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")

    device = "cuda:0"
    print(f"[setup] building dev env on {device} ...", flush=True)
    env = MRIEnv(VAL_LMDB, id_list=None, device=device, accel=4, prior_path=args.prior)
    print(f"[setup] {len(env.instances)} dev slices ready.", flush=True)

    # Reference baseline (logged only; NOT shown to the agent).
    trivial = "def solve(**kwargs):\n    return {'recon': kwargs['mvue']}\n"
    r_triv = env.evaluate(trivial, timeout=args.timeout)
    print(f"[baseline] trivial adjoint: {r_triv.score:.3f} dB  ssim={r_triv.mean_ssim:.4f}", flush=True)

    if args.agent == "funsearch":
        agent = FunSearch(task_config.DESCRIPTION, timeout=args.timeout, model=args.model,
                          api_key=API_KEY, num_islands=args.num_islands, functions_per_prompt=2)
    elif args.agent == "bestofn":
        agent = BestOfN(task_config.DESCRIPTION, timeout=args.timeout, model=args.model,
                        api_key=API_KEY)
    else:
        agent = GreedyRefine(task_config.DESCRIPTION, timeout=args.timeout, model=args.model,
                             api_key=API_KEY)

    log_path = os.path.join(OUT_DIR, "search_log.jsonl")
    best = {"score": r_triv.score, "code": trivial, "step": -1, "ssim": r_triv.mean_ssim}
    history = []
    t0 = time.time()
    with open(log_path, "w") as logf:
        rec0 = {"step": -1, "kind": "trivial_baseline", "score": r_triv.score,
                "mean_ssim": r_triv.mean_ssim, "n_ok": r_triv.n_ok, "best": best["score"],
                "elapsed": 0.0}
        logf.write(json.dumps(rec0) + "\n"); logf.flush()

        for step in range(args.steps):
            t_step = time.time()
            err = ""
            try:
                code = agent.step()                      # LLM call (FunSearch picks an island)
            except Exception as e:
                err = f"LLM step failed: {e}"
                code = ""
            if not code.strip():
                score, ssim, n_ok, fb = 0.0, 0.0, 0, (err or "no code parsed")
                try:
                    agent.feedback(0.0, fb)
                except Exception:
                    pass
            else:
                with open(os.path.join(CAND_DIR, f"step_{step:03d}.py"), "w") as cf:
                    cf.write(code)
                res = env.evaluate(code, timeout=args.timeout)
                score, ssim, n_ok, fb = res.score, res.mean_ssim, res.n_ok, res.feedback
                agent.feedback(score, fb)

            if score > best["score"]:
                best = {"score": score, "code": code, "step": step, "ssim": ssim}
                with open(os.path.join(OUT_DIR, "best_solution.py"), "w") as bf:
                    bf.write(code)

            rec = {"step": step, "kind": "candidate", "score": round(float(score), 4),
                   "mean_ssim": round(float(ssim), 4), "n_ok": int(n_ok),
                   "best": round(float(best["score"]), 4), "best_step": best["step"],
                   "step_seconds": round(time.time() - t_step, 1),
                   "elapsed": round(time.time() - t0, 1), "err": err,
                   "feedback": (fb[:300] if isinstance(fb, str) else "")}
            history.append(rec)
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            print(f"[step {step:3d}] score={score:6.3f} ssim={ssim:.4f} n_ok={n_ok} "
                  f"| best={best['score']:.3f}@{best['step']} | {rec['step_seconds']:.0f}s",
                  flush=True)

    # Finalize: the agent's best by its own bookkeeping (should match `best`).
    final_code = agent.finalize() or best["code"]
    with open(os.path.join(OUT_DIR, "best_solution.py"), "w") as bf:
        bf.write(best["code"])
    summary = {
        "steps": args.steps, "agent": args.agent, "model": args.model,
        "trivial_baseline": r_triv.score, "best_score": best["score"],
        "best_step": best["step"], "best_ssim": best["ssim"],
        "total_minutes": round((time.time() - t0) / 60, 1),
        "n_improving": sum(1 for h in history if h["score"] > r_triv.score),
    }
    with open(os.path.join(OUT_DIR, "search_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[search done] best={best['score']:.3f} dB @ step {best['step']} "
          f"(trivial {r_triv.score:.3f}) in {summary['total_minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
