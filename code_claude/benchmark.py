"""benchmark.py - run every model under every noise condition (and several seeds), then
write a summary table (mean +- std over seeds) like the comparison in the paper.

Example:
    python benchmark.py --data data/radar_60ghz.pkl --seeds 0 1 2 --epochs 40
    python benchmark.py --data synthetic.pkl --models lstm mmt --noises none white --noise-factor 1
Any extra flag after `--` is forwarded to train.py, e.g.  -- --layout ri_concat --split random
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

import code_claude.train as train
from code_claude.data import NOISE_KINDS
from code_claude.models import MODEL_NAMES


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    p.add_argument("--noises", nargs="+", default=list(NOISE_KINDS), choices=NOISE_KINDS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--noise-factor", type=float, default=10.0)
    p.add_argument("--noise-on", default="all", choices=["all", "test"])
    p.add_argument("--out-dir", default="runs")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="forwarded to train.py")
    a = p.parse_args()
    extra = [e for e in a.extra if e != "--"]

    rows = defaultdict(list)
    for model in a.models:
        for noise in a.noises:
            for seed in a.seeds:
                argv = ["--data", a.data, "--model", model, "--noise", noise, "--seed", str(seed),
                        "--epochs", str(a.epochs), "--noise-factor", str(a.noise_factor),
                        "--noise-on", a.noise_on, "--out-dir", a.out_dir, "--quiet", "--no-plots"] + extra
                r = train.main(argv)
                m = r["test"]
                print(f"{model:12s} {noise:10s} seed={seed} acc={m['accuracy']:.4f} "
                      f"f1={m['macro_f1']:.4f} auc={m['auc_macro']}")
                rows[(model, noise)].append((m["accuracy"], m["macro_f1"], m["auc_macro"] or float("nan")))

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "benchmark_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "noise", "n_seeds", "acc_mean", "acc_std", "f1_mean", "f1_std",
                    "auc_mean", "auc_std"])
        for (model, noise), v in rows.items():
            v = np.array(v)
            w.writerow([model, noise, len(v), *np.ravel([[v[:, i].mean(), v[:, i].std()] for i in range(3)])])
    print(f"\nSummary written to {out / 'benchmark_summary.csv'}")
    print(f"{'model':12s} {'noise':10s} {'accuracy':>16s} {'macro-F1':>16s}")
    for (model, noise), v in rows.items():
        v = np.array(v)
        print(f"{model:12s} {noise:10s} {v[:,0].mean():8.4f}±{v[:,0].std():.4f} {v[:,1].mean():8.4f}±{v[:,1].std():.4f}")


if __name__ == "__main__":
    main()
