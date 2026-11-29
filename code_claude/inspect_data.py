"""inspect_data.py - print the structure of a .pkl file WITHOUT assuming anything.

Run this FIRST on the real IEEE DataPort file (DOI 10.21227/c8r5-6h79). The dataset page
says the detailed description is "to be updated", so verify shapes/dtypes/keys yourself.

    python inspect_data.py --data path/to/file.pkl
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np


def stats(a: np.ndarray) -> str:
    if a.size == 0 or a.dtype == object:
        return ""
    sub = a[: min(len(a), 200)]
    v = np.abs(sub) if np.iscomplexobj(sub) else sub
    if not np.issubdtype(v.dtype, np.number):
        return ""
    return f" | min={v.min():.4g} max={v.max():.4g} mean={v.mean():.4g} nan={int(np.isnan(v).sum())}"


def describe(obj, name="root", depth=0, max_depth=4, max_items=12):
    pad = "  " * depth
    if isinstance(obj, np.ndarray):
        print(f"{pad}{name}: ndarray shape={obj.shape} dtype={obj.dtype}{stats(obj)}")
    elif isinstance(obj, dict):
        print(f"{pad}{name}: dict with {len(obj)} keys {list(obj)[:max_items]}")
        if depth < max_depth:
            for k in list(obj)[:max_items]:
                describe(obj[k], f"[{k!r}]", depth + 1, max_depth, max_items)
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{name}: {type(obj).__name__} len={len(obj)}")
        if obj and depth < max_depth:
            describe(obj[0], "[0]", depth + 1, max_depth, max_items)
            if len(obj) > 1:
                describe(obj[1], "[1]", depth + 1, max_depth, max_items)
    elif hasattr(obj, "shape") and hasattr(obj, "dtypes"):  # pandas DataFrame
        print(f"{pad}{name}: DataFrame shape={obj.shape}\n{pad}  columns={list(obj.columns)[:max_items]}")
    else:
        print(f"{pad}{name}: {type(obj).__name__} = {repr(obj)[:80]}")


def hints(obj):
    arrays = []

    def walk(o):
        if isinstance(o, np.ndarray):
            arrays.append(o)
        elif isinstance(o, dict):
            [walk(v) for v in o.values()]
        elif isinstance(o, (list, tuple)):
            [walk(v) for v in o[:3]]

    walk(obj)
    print("\n--- hints ---")
    if not arrays:
        print("No numpy arrays found. Convert your object to numpy first (see tutorial).")
        return
    big = max(arrays, key=lambda a: a.size)
    print(f"Largest array: shape={big.shape}, dtype={big.dtype}")
    if np.iscomplexobj(big):
        print("Complex dtype -> use  --layout complex")
    else:
        print("Real dtype. If the last axis stacks [real | imag] use --layout ri_concat; if it "
              "alternates re,im,re,im use --layout ri_interleaved; if the values are already "
              "real-valued features use --layout real.")
    print("Expected model input is (N samples, T time steps, F features). If your time axis is not "
          "axis 1, pass --time-axis K.")
    if isinstance(obj, dict) and all(isinstance(v, np.ndarray) for v in obj.values()):
        print("Dict of arrays: if keys look like class names the loader will treat each key as a class.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    with open(args.data, "rb") as f:
        o = pickle.load(f)
    describe(o)
    hints(o)
