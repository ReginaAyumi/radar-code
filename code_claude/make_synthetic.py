"""make_synthetic.py - generate a FAKE 3-class radar-like dataset to smoke-test the pipeline.

!!! This is NOT real radar data and NOT a substitute for the IEEE DataPort dataset. It only lets you
verify that the code runs end to end before you download the real file. Do not report results on it.

Each sample = complex slow-time signal (T steps) over F "range bins":
  body return (constant Doppler) + blade/wing return with sinusoidal phase modulation
  (micro-Doppler). The two interfere, so the micro-Doppler shows up in BOTH amplitude and phase,
  as in real radar. Plus a complex noise floor.
  bird  : slow, shallow modulation          (wing flapping)
  mavic : medium-rate, deeper modulation    (rotor)
  p3p   : faster modulation + 2nd harmonic  (different rotor)
Parameter ranges overlap a bit so the task is not trivial.

    python make_synthetic.py --out synthetic.pkl --n-per-class 300
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np


def make_class(rng, n, T, F, fm_rng, beta_rng, harmonic):
    t = np.arange(T)[None, :, None]
    fb = rng.uniform(0.005, 0.06, (n, 1, 1))
    fm = rng.uniform(*fm_rng, (n, 1, 1))
    beta = rng.uniform(*beta_rng, (n, 1, 1))
    phi = rng.uniform(0, 2 * np.pi, (n, 1, 1))
    body = np.exp(1j * 2 * np.pi * fb * t)
    mod = beta * np.sin(2 * np.pi * fm * t + phi)
    if harmonic:
        mod = mod + 0.5 * beta * np.sin(4 * np.pi * fm * t + 2 * phi)
    gain = rng.uniform(0.5, 0.9, (n, 1, 1))
    blade = gain * np.exp(1j * (2 * np.pi * fb * t + mod))
    sig_t = body + blade  # (n, T, 1)
    centre = rng.uniform(3, F - 3, (n, 1, 1))
    prof = np.exp(-0.5 * ((np.arange(F)[None, None, :] - centre) / 2.0) ** 2)  # (n,1,F)
    amp = rng.uniform(0.5, 1.5, (n, 1, 1)) * prof
    sig = amp * sig_t * np.exp(1j * rng.uniform(0, 2 * np.pi, (n, 1, F)))
    floor = 0.15 * (rng.standard_normal((n, T, F)) + 1j * rng.standard_normal((n, T, F)))
    return (sig + floor).astype(np.complex64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic.pkl")
    ap.add_argument("--n-per-class", type=int, default=300)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--F", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layout", choices=["classdict", "xy"], default="classdict",
                    help="classdict={name: array}; xy={'X': array, 'y': labels}")
    ap.add_argument("--storage", choices=["complex", "ri_concat"], default="complex",
                    help="ri_concat stores real arrays [real | imag] on the last axis")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    spec = {
        "bionic_bird": dict(fm_rng=(0.01, 0.04), beta_rng=(0.3, 1.5), harmonic=False),
        "mavic": dict(fm_rng=(0.03, 0.09), beta_rng=(1.0, 3.0), harmonic=False),
        "phantom3pro": dict(fm_rng=(0.07, 0.14), beta_rng=(1.0, 3.5), harmonic=True),
    }
    data = {k: make_class(rng, a.n_per_class, a.T, a.F, **v) for k, v in spec.items()}
    if a.storage == "ri_concat":
        data = {k: np.concatenate([v.real, v.imag], axis=-1).astype(np.float32) for k, v in data.items()}
    if a.layout == "xy":
        names = list(data)
        data = {"X": np.concatenate([data[k] for k in names]),
                "y": np.concatenate([[k] * a.n_per_class for k in names])}
    with open(a.out, "wb") as f:
        pickle.dump(data, f)
    shapes = {k: v.shape for k, v in data.items()}
    print(f"wrote {a.out}  layout={a.layout} storage={a.storage}  shapes={shapes}")


if __name__ == "__main__":
    main()
