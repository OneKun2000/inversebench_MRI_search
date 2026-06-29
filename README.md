# LLM-discovered MRI reconstruction algorithms

This repo uses a large language model to **automatically discover a reconstruction algorithm**
for accelerated multi-coil MRI, and benchmarks it against DAPS.

The setting is the knee MRI problem from [InverseBench](https://github.com/devzhk/InverseBench):
4x-undersampled multi-coil k-space (fastMRI knee, 320x320), reconstructed with the help of a
pretrained diffusion model used as an image prior. Instead of hand-designing the solver, the
LLM writes the body of a Python `solve()` function; each candidate is run on 6 development
slices and scored (PSNR/SSIM) by InverseBench's evaluator. An evolutionary search keeps the
best candidates and asks the LLM to improve on them. The best discovered solver is then
evaluated on 96 test slices and compared with DAPS.

This repo reuses InverseBench's data loader, forward operator, prior, evaluator, and DAPS
baseline, so InverseBench must be installed and importable (step 1 below).

## 1. Install InverseBench

This repo runs inside InverseBench's environment and imports its code, so set that up first
(see the InverseBench README for details):
```
git clone https://github.com/devzhk/InverseBench
cd InverseBench
uv sync                       # create the environment with all dependencies
source .venv/bin/activate
uv pip install litellm        # the one extra dependency this repo needs
export PYTHONPATH=$PWD         # make InverseBench importable from anywhere
```

## 2. Download the prior and datasets

```
python download.py --dir /your/data/path        # add --skip-test to skip the 2.3 GB test set
```
It downloads the prior and the dev/test sets, unzips them, and prints their paths. The data
is ready to use as-is; no preprocessing is needed. (Sources, if you prefer to fetch by hand,
are linked in `download.py`.)

## 3. Run

```bash
export DEEPSEEK_API_KEY=sk-...        # your LLM key
export CUDA_VISIBLE_DEVICES=0         # pick a GPU
DATA=/your/data/path                  # where step 2 put the prior and datasets

# Discover an algorithm (search on the 6 dev slices). ~200 LLM calls.
python run_search.py --steps 200 --prior $DATA/MRI-knee.pt --val-lmdb $DATA/knee_val_lmdb
#   -> results/best_solution.py

# DAPS baseline on the test set
python src/daps_baseline.py --split test --prior $DATA/MRI-knee.pt
#   -> results/daps_test.json

# Score the discovered solver on the test set
python src/eval_best_test.py --code results/best_solution.py \
    --prior $DATA/MRI-knee.pt --test-lmdb $DATA/knee_test_lmdb
#   -> results/discovered_test.json
```

Then compare the numbers in `results/daps_test.json` and `results/discovered_test.json`.

`--agent` can be `funsearch` (default, recommended), `greedy`, or `bestofn`; `--model` selects
the LLM (default `deepseek/deepseek-v4-flash`); `--out` changes where results are written.
