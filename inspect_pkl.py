import pickle
import numpy as np
from pathlib import Path

data_dir = Path("Data\Data")
sample_files = [
    "bird_0_50pct.pkl",
    "bird_90_5pct.pkl",
    "mavik_0_rotation.pkl",
    "mavik_hover_3ft.pkl",
    "mavik_hover_3ft_3khz.pkl",
    "p3p_0_rotation.pkl",
    "pole_0.pkl",
]

for fname in sample_files:
    fpath = data_dir / fname
    if not fpath.exists():
        continue
    with open(fpath, "rb") as f:
        obj = pickle.load(f)
    print(f"\n=== {fname} ===")
    print("Type:", type(obj))
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, np.ndarray):
                print(f"  key='{k}': shape={v.shape}, dtype={v.dtype}, nan={np.isnan(v).any()}")
            else:
                print(f"  key='{k}': {type(v)} -> {v}")
    elif isinstance(obj, np.ndarray):
        print(f"  shape={obj.shape}, dtype={obj.dtype}, nan={np.isnan(obj).any()}")