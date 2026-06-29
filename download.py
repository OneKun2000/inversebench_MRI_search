"""
Download the knee MRI prior and datasets used by this repo.

  python download.py --dir ./data            # prior + val + test (test is ~2.3 GB)
  python download.py --dir ./data --skip-test # prior + val only (small)

When it finishes it prints the environment variables to export. Sources:
  prior:  https://github.com/devzhk/InverseBench/releases/tag/diffusion-prior
  data :  https://data.caltech.edu/records/jfdr4-6ws87
The Caltech access token below is from the InverseBench data page and may eventually expire;
if a data download fails, get a fresh link from that page and replace TOKEN.
"""
import os
import sys
import argparse
import zipfile
import urllib.request

PRIOR_URL = "https://github.com/devzhk/InverseBench/releases/download/diffusion-prior/MRI-knee.pt"
TOKEN = ("eyJhbGciOiJIUzUxMiJ9.eyJpZCI6IjdiNDk4OGU3LWQ0NTgtNGYwNy04NDc4LWE5YWE3OWIzOTU0MS"
         "IsImRhdGEiOnt9LCJyYW5kb20iOiJlYTk1ZjU0YTdmZjcwZTQ1OTYzZTNiZTRkNTBhYmJmMiJ9."
         "NFEYlpOyrepCIFkR6EBrVaQcGGfVam5gileyMjbnrjBCZFemXLsGyGY-qlxlPf9tGE_L1qH3lCpUJz_RTeOfiQ")
DATA_URL = "https://data.caltech.edu/api/records/jfdr4-6ws87/files/{key}/content?token=" + TOKEN


def _progress(name):
    state = {"last": -1}
    def hook(blocks, bsize, total):
        if total > 0:
            pct = int(min(100, 100 * blocks * bsize / total))
            if pct >= state["last"] + 10:          # print every ~10%, one line each
                state["last"] = pct
                print(f"  {name}: {pct:3d}%  ({total/1e6:.0f} MB)", flush=True)
    return hook


def fetch(url, dest):
    if os.path.exists(dest):
        print(f"  exists, skip: {dest}")
        return
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp, reporthook=_progress(os.path.basename(dest)))
    os.replace(tmp, dest)
    print()


def fetch_zip(key, out_dir):
    """Download a .zip data file and extract it into out_dir."""
    zip_path = os.path.join(out_dir, key)
    target = os.path.join(out_dir, key[:-4])          # e.g. knee_val_lmdb
    if os.path.isdir(target):
        print(f"  exists, skip: {target}")
        return target
    fetch(DATA_URL.format(key=key), zip_path)
    print(f"  extracting {key} ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    os.remove(zip_path)
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="./data", help="where to put the prior and datasets")
    ap.add_argument("--skip-test", action="store_true", help="skip the 2.3 GB test set")
    args = ap.parse_args()

    out = os.path.abspath(args.dir)
    os.makedirs(out, exist_ok=True)

    print("Prior:")
    prior = os.path.join(out, "MRI-knee.pt")
    fetch(PRIOR_URL, prior)

    print("Datasets:")
    val = fetch_zip("knee_val_lmdb.zip", out)
    test = None if args.skip_test else fetch_zip("knee_test_lmdb.zip", out)

    print("\nDone. Pass these to the scripts as flags (see the README):")
    print(f"  --prior {prior}")
    print(f"  --val-lmdb {val}")
    if test:
        print(f"  --test-lmdb {test}")


if __name__ == "__main__":
    main()
