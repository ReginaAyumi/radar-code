"""data.py - loading, noise injection, feature building and splitting.

Replication skeleton for: Larrat & Sales, "Classification of Flying Drones Using
Millimeter-Wave Radar: Comparative Analysis of Algorithms Under Noisy
Conditions", Sensors 2025, 25(3), 721. https://doi.org/10.3390/s25030721

Pipeline (see README / tutorial for the reasoning behind each step):

    pickle -> (X, y) -> samples (N, T, F) -> split -> [noise] -> features -> scaler -> DataLoader

All design decisions that are NOT fully specified in the paper are marked with
"ASSUMPTION" so that you can find and change them quickly.
"""
from __future__ import annotations

import functools
import pickle
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import kurtosis, skew
from torch.utils.data import DataLoader, TensorDataset

X_KEYS = ("X", "x", "data", "signals", "radar", "features")
Y_KEYS = ("y", "Y", "labels", "label", "targets", "classes")
LAYOUTS = ("complex", "ri_concat", "ri_interleaved", "real")


# --------------------------------------------------------------------------- #
# 1. Loading
# --------------------------------------------------------------------------- #
def load_pickle(path: str):
    """Load a .pkl file. SECURITY: only unpickle files from sources you trust."""
    with open(path, "rb") as f:
        return pickle.load(f)


def _to_int_labels(y) -> Tuple[np.ndarray, List[str]]:
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] > 1:  # one-hot -> index
        y = y.argmax(1)
    y = y.reshape(-1)
    classes, y_int = np.unique(y, return_inverse=True)
    return y_int.astype(np.int64), [str(c) for c in classes]


def parse_dataset(obj, x_key=None, y_key=None, group_key=None):
    """Turn whatever is inside the pickle into (X, y, class_names, groups).

    Supported layouts (run inspect_data.py first to see which one you have):
      A) (X, y) tuple/list
      B) dict with signal + label arrays, e.g. {"X": ..., "y": ...}
      C) dict {class_name: array_of_samples}   <- one entry per class
    """
    groups = None
    if isinstance(obj, (tuple, list)) and len(obj) == 2:
        X = np.asarray(obj[0])
        y, classes = _to_int_labels(obj[1])
    elif isinstance(obj, dict):
        xk = x_key or next((k for k in obj if k in X_KEYS), None)
        yk = y_key or next((k for k in obj if k in Y_KEYS), None)
        if xk is not None and yk is not None and xk in obj and yk in obj:
            X = np.asarray(obj[xk])
            y, classes = _to_int_labels(obj[yk])
            if group_key:
                groups = np.asarray(obj[group_key]).reshape(-1)
        else:
            arrays = {}
            for k, v in obj.items():
                try:
                    a = np.asarray(v)
                except Exception:  # noqa: BLE001
                    continue
                if a.ndim >= 2 and a.dtype != object:
                    arrays[k] = a
            if len(arrays) < 2:
                raise ValueError(
                    "Could not infer the dataset layout. Run `python inspect_data.py "
                    "--data FILE.pkl` and pass --x-key/--y-key explicitly."
                )
            shapes = {a.shape[1:] for a in arrays.values()}
            if len(shapes) != 1:
                raise ValueError(f"Class arrays have different trailing shapes: {shapes}")
            classes = [str(k) for k in arrays]
            X = np.concatenate(list(arrays.values()), axis=0)
            y = np.concatenate([np.full(len(a), i) for i, a in enumerate(arrays.values())])
            y = y.astype(np.int64)
    else:
        raise ValueError(
            f"Unsupported pickle content: {type(obj)}. "
            "(pandas DataFrames: convert to numpy first, see tutorial.)"
        )
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} samples but y has {len(y)} labels")
    return X, y, classes, groups


def to_samples(X: np.ndarray, time_axis: int = 1, layout: str = "complex") -> np.ndarray:
    """Return an array shaped (N, T, F): N samples, T time steps, F features per step.

    layout:
      complex         X already has a complex dtype
      ri_concat       real array, last axis = [real part | imaginary part]
      ri_interleaved  real array, last axis = re, im, re, im, ...
      real            real features used as-is (no amplitude/phase recomputation)
    Extra trailing axes are flattened into F.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    X = np.moveaxis(np.asarray(X), time_axis, 1)
    n, t = X.shape[:2]
    X = X.reshape(n, t, -1)
    if layout == "complex":
        if not np.iscomplexobj(X):
            raise ValueError("--layout complex needs a complex dtype; try ri_concat/ri_interleaved/real")
        return X.astype(np.complex64)
    if layout in ("ri_concat", "ri_interleaved"):
        if np.iscomplexobj(X):
            raise ValueError("data is already complex; use --layout complex")
        f = X.shape[-1]
        if f % 2:
            raise ValueError(f"last axis has odd length {f}; cannot split into real/imag")
        if layout == "ri_concat":
            re, im = X[..., : f // 2], X[..., f // 2:]
        else:
            re, im = X[..., 0::2], X[..., 1::2]
        return (re.astype(np.float32) + 1j * im.astype(np.float32)).astype(np.complex64)
    return X.astype(np.float32)


# --------------------------------------------------------------------------- #
# 2. Noise models (paper Section 3.2 / 4.2)
# --------------------------------------------------------------------------- #
NOISE_KINDS = ("none", "white", "pareto", "impulsive", "multipath")


@dataclass
class NoiseConfig:
    """Defaults = the values REPORTED in the paper (very aggressive!)."""

    kind: str = "none"
    factor: float = 10.0        # white / pareto / impulsive scale (x signal std)
    alpha: float = 1.5          # Pareto tail index
    impulse_ratio: float = 1.0  # fraction of samples hit by impulses (paper: 1 = all)
    n_paths: int = 10           # multipath: number of reflections
    max_delay: int = 10         # multipath: max delay in samples
    max_intensity: float = 10.0  # multipath: max reflection amplitude


def _gauss(rng, shape):
    return rng.standard_normal(shape, dtype=np.float32)


def _additive(x, sampler, scale):
    """x + scale * noise, where the noise is scaled by the per-sample std of x.

    ASSUMPTION: the paper says the factor "multiplies the standard deviation of the
    real and imaginary parts"; we use the std over each sample's (T, F) block.
    """
    if np.iscomplexobj(x):
        sr = x.real.std(axis=(1, 2), keepdims=True)
        si = x.imag.std(axis=(1, 2), keepdims=True)
        n = (sampler(x.shape) * sr).astype(np.float32) + 1j * (sampler(x.shape) * si).astype(np.float32)
        return (x + scale * n).astype(x.dtype)
    s = x.std(axis=(1, 2), keepdims=True)
    return (x + scale * sampler(x.shape) * s).astype(x.dtype)


def _noise_chunk(x, cfg: NoiseConfig, rng):
    if cfg.kind == "white":
        return _additive(x, lambda sh: _gauss(rng, sh), cfg.factor)

    if cfg.kind == "pareto":
        def sampler(sh):  # ASSUMPTION: symmetric heavy-tailed noise = random sign * Pareto
            mag = rng.pareto(cfg.alpha, sh).astype(np.float32)
            sign = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), sh)
            return mag * sign
        return _additive(x, sampler, cfg.factor)

    if cfg.kind == "impulsive":
        def sampler(sh):  # ASSUMPTION: Gaussian-amplitude impulses on a random mask
            mask = rng.random(sh, dtype=np.float32) < cfg.impulse_ratio
            return _gauss(rng, sh) * mask
        return _additive(x, sampler, cfg.factor)

    if cfg.kind == "multipath":
        out = x.copy()
        n = len(x)
        for _ in range(cfg.n_paths):
            delays = rng.integers(1, cfg.max_delay + 1, size=n)
            amps = rng.uniform(0.0, cfg.max_intensity, size=n).astype(np.float32)
            for i in range(n):  # delayed + scaled copy of the signal (circular shift in time)
                out[i] += amps[i] * np.roll(x[i], int(delays[i]), axis=0)
        return out

    raise ValueError(f"unknown noise kind {cfg.kind!r}")


def apply_noise(x: np.ndarray, cfg: NoiseConfig, seed: int = 0, chunk: int = 64) -> np.ndarray:
    """Add noise to (N, T, F) samples. Chunked to keep RAM low; deterministic given seed."""
    if cfg.kind == "none":
        return x
    rng = np.random.default_rng(seed)
    out = np.empty_like(x)
    for s in range(0, len(x), chunk):
        out[s: s + chunk] = _noise_chunk(x[s: s + chunk], cfg, rng)
    return out


# --------------------------------------------------------------------------- #
# 3. Features
# --------------------------------------------------------------------------- #
def build_features(x: np.ndarray, kind: str) -> np.ndarray:
    """(N, T, F) -> (N, T, C) float32.

    kind='ap'  : [amplitude | phase]                      C = 2F  (LSTM/GRU/Conv1D/Transformer)
    kind='mmt' : [amplitude | phase | skewness | kurtosis] C = 4F  (Multimodal Transformer)

    ASSUMPTION: skewness/kurtosis are computed over the time axis of the AMPLITUDE and
    repeated along T so that all four blocks can be fused on the last dimension, which is
    how the paper describes the fused input tensor.
    """
    if np.iscomplexobj(x):
        amp = np.abs(x).astype(np.float32)
        ph = np.angle(x).astype(np.float32)
        parts, ref = [amp, ph], amp
    else:
        ref = x.astype(np.float32)
        parts = [ref]
    if kind == "mmt":
        with np.errstate(all="ignore"):
            sk = np.nan_to_num(skew(ref, axis=1)).astype(np.float32)
            ku = np.nan_to_num(kurtosis(ref, axis=1)).astype(np.float32)
        parts += [np.broadcast_to(sk[:, None, :], ref.shape), np.broadcast_to(ku[:, None, :], ref.shape)]
    return np.concatenate(parts, axis=-1)


# --------------------------------------------------------------------------- #
# 4. Splitting
# --------------------------------------------------------------------------- #
def make_splits(y, ratios=(0.7, 0.15, 0.15), mode="block", seed=0, groups=None) -> Dict[str, np.ndarray]:
    """Stratified train/val/test split.

    mode='block'  : contiguous blocks in file order (per class). Neighbouring samples are
                    usually correlated (same recording), so this is far less leaky.
    mode='random' : shuffled. Optimistic if samples come from the same recordings.
    groups        : optional array (same length as y); whole groups stay in one split.
    """
    if mode not in ("block", "random"):
        raise ValueError("mode must be 'block' or 'random'")
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    if groups is None:
        groups = np.arange(len(y))
    out = {"train": [], "val": [], "test": []}
    cuts = np.cumsum(ratios)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        g = np.asarray(groups)[idx]
        counts = Counter(g.tolist())
        order = list(dict.fromkeys(g.tolist()))  # groups in order of appearance
        if mode == "random":
            rng.shuffle(order)
        total, seen = len(idx), 0
        assign = {}
        for u in order:
            frac = seen / total
            name = "train" if frac < cuts[0] else "val" if frac < cuts[1] else "test"
            assign[u] = name
            seen += counts[u]
        for i, gi in zip(idx, g.tolist()):
            out[assign[gi]].append(i)
    return {k: np.array(sorted(v), dtype=np.int64) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# 5. End-to-end preparation
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=2)
def _load_cached(path, x_key, y_key, group_key):
    return parse_dataset(load_pickle(path), x_key, y_key, group_key)


def _fit_scaler(train_feats: np.ndarray, kind: str):
    if kind == "zscore":
        mu = train_feats.mean(axis=(0, 1), keepdims=True)
        sd = train_feats.std(axis=(0, 1), keepdims=True) + 1e-8
        return mu, sd
    # robust: median / IQR on a subsample (much less sensitive to heavy-tailed noise)
    sub = train_feats[:: max(1, len(train_feats) // 200)]
    flat = sub.reshape(-1, sub.shape[-1])
    q1, med, q3 = np.percentile(flat, [25, 50, 75], axis=0)
    return med[None, None, :], (q3 - q1)[None, None, :] + 1e-8


def prepare_data(
    path: str,
    feature_kind: str,
    noise: NoiseConfig,
    noise_on: str = "all",
    layout: str = "complex",
    time_axis: int = 1,
    x_key: Optional[str] = None,
    y_key: Optional[str] = None,
    group_key: Optional[str] = None,
    split: str = "block",
    ratios=(0.7, 0.15, 0.15),
    scaler: str = "zscore",
    seed: int = 0,
    batch_size: int = 64,
    limit_per_class: Optional[int] = None,
):
    """Build DataLoaders. noise_on='all' -> train/val/test all noisy (what the paper does);
    noise_on='test' -> train clean, test noisy (a robustness / domain-shift test)."""
    X, y, classes, groups = _load_cached(path, x_key, y_key, group_key)
    if limit_per_class:
        keep = np.concatenate([np.where(y == c)[0][:limit_per_class] for c in np.unique(y)])
        keep.sort()
        X, y = X[keep], y[keep]
        groups = None if groups is None else groups[keep]
    X = to_samples(X, time_axis, layout)
    splits = make_splits(y, ratios, split, seed, groups)

    feats = {}
    for k, name in enumerate(("train", "val", "test"), start=1):
        xs = X[splits[name]]
        if noise.kind != "none" and (noise_on == "all" or name == "test"):
            xs = apply_noise(xs, noise, seed=seed * 10 + k)
        feats[name] = build_features(xs, feature_kind)

    mu, sd = _fit_scaler(feats["train"], scaler)  # fitted on TRAIN only (no leakage)
    loaders = {}
    for name, f in feats.items():
        xt = torch.from_numpy(((f - mu) / sd).astype(np.float32))
        yt = torch.from_numpy(y[splits[name]])
        loaders[name] = DataLoader(TensorDataset(xt, yt), batch_size=batch_size, shuffle=(name == "train"))
    n, t, c = feats["train"].shape
    return {
        "loaders": loaders,
        "in_dim": c,
        "seq_len": t,
        "classes": classes,
        "split_sizes": {k: int(len(v)) for k, v in splits.items()},
        "train_labels": y[splits["train"]],
    }
