import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
from pathlib import Path

# ================= CONFIGURATION =================
DATA_DIR = Path("Data/Data")
OUT_FILE = Path("radar_dataset.npz")

ANGLES = ["0", "22.5", "45", "67.5", "90", "112.5", "135", "157.5", "180"]
CLASS_NAMES = ["Bionic Bird", "DJI Mavic", "DJI P3P"]  # Labels: 0, 1, 2

WIN_LEN = 128          # Slow-time window length per sample
STRIDE_TRAIN = 8       # Sliding stride for the training block
STRIDE_EVAL = 4        # Sliding stride for validation and test blocks

# Chronological split boundaries per file (out of 1000 slow-time steps)
# Includes a 20-step guard gap between splits to prevent temporal data leakage
TRAIN_SLICE = (0, 640)    # 65 windows/file -> 1,755 train samples
VAL_SLICE   = (660, 820)  #  9 windows/file ->   243 val samples
TEST_SLICE  = (840, 1000) #  9 windows/file ->   243 test samples
# =================================================


def extract_target_slow_time(arr: np.ndarray, range_lo: int = 55, range_hi: int = 85):
    """
    Locate the (axis-1, range-bin) index with the highest post-MTI moving energy
    within the target range zone, and return its 1D slow-time complex sequence.
    """
    sub = arr[:, :, range_lo:range_hi]                         # (1000, 128, 30)
    sub_mti = sub - np.mean(sub, axis=0, keepdims=True)        # Remove static clutter (pole)
    energy_map = np.mean(np.abs(sub_mti), axis=0)              # (128, 30)
    p1, p2_rel = np.unravel_index(np.argmax(energy_map), energy_map.shape)
    p2 = range_lo + int(p2_rel)
    # Return raw complex sequence at (p1, p2); local MTI is applied per window
    return arr[:, int(p1), p2].astype(np.complex64), (int(p1), p2), float(energy_map[p1, p2_rel])


def make_windows(sig_1d: np.ndarray, start: int, end: int, win_len: int, stride: int):
    """Slice a slow-time segment into fixed-length windows with local MTI (DC removal)."""
    seg = sig_1d[start:end]
    windows = []
    for i in range(0, len(seg) - win_len + 1, stride):
        w = seg[i : i + win_len]
        # Local per-window MTI to suppress static clutter without cross-window leakage
        w_mti = w - np.mean(w)
        windows.append(w_mti)
    return np.asarray(windows, dtype=np.complex64)


def add_awgn_preview(sig: np.ndarray, snr_db: float, rng: np.random.Generator):
    """Add complex white Gaussian noise calibrated to the target SNR (dB)."""
    p_sig = np.mean(np.abs(sig) ** 2)
    p_noise = p_sig / (10 ** (snr_db / 10.0))
    noise = np.sqrt(p_noise / 2.0) * (
        rng.standard_normal(sig.shape) + 1j * rng.standard_normal(sig.shape)
    )
    return (sig + noise).astype(np.complex64)


def main():
    X_train, y_train, meta_train = [], [], []
    X_val, y_val, meta_val = [], [], []
    X_test, y_test, meta_test = [], [], []

    print(f"{'Filename':28s} | {'Class':11s} | {'Peak (ax1, ax2)':15s} | {'MTI Energy':10s}")
    print("-" * 74)

    for ang in ANGLES:
        file_specs = [
            (0, "bird_90_5pct.pkl" if ang == "90" else f"bird_{ang}_50pct.pkl"),
            (1, f"mavik_{ang}_rotation.pkl"),
            (2, f"p3p_{ang}_rotation.pkl"),
        ]
        for label, fname in file_specs:
            fpath = DATA_DIR / fname
            with open(fpath, "rb") as f:
                arr = pickle.load(f)

            sig_1d, (p1, p2), mti_e = extract_target_slow_time(arr)
            print(f"{fname:28s} | {CLASS_NAMES[label]:11s} | ({p1:3d}, {p2:3d})       | {mti_e:9.1f}")

            w_tr = make_windows(sig_1d, *TRAIN_SLICE, WIN_LEN, STRIDE_TRAIN)
            w_va = make_windows(sig_1d, *VAL_SLICE,   WIN_LEN, STRIDE_EVAL)
            w_te = make_windows(sig_1d, *TEST_SLICE,  WIN_LEN, STRIDE_EVAL)

            X_train.append(w_tr)
            y_train.append(np.full(len(w_tr), label, dtype=np.int64))
            meta_train.extend([(fname, ang)] * len(w_tr))

            X_val.append(w_va)
            y_val.append(np.full(len(w_va), label, dtype=np.int64))
            meta_val.extend([(fname, ang)] * len(w_va))

            X_test.append(w_te)
            y_test.append(np.full(len(w_te), label, dtype=np.int64))
            meta_test.extend([(fname, ang)] * len(w_te))

    X_train = np.concatenate(X_train, axis=0)
    y_train = np.concatenate(y_train, axis=0)
    X_val   = np.concatenate(X_val, axis=0)
    y_val   = np.concatenate(y_val, axis=0)
    X_test  = np.concatenate(X_test, axis=0)
    y_test  = np.concatenate(y_test, axis=0)

    np.savez_compressed(
        OUT_FILE,
        X_train=X_train, y_train=y_train, meta_train=np.array(meta_train),
        X_val=X_val,     y_val=y_val,     meta_val=np.array(meta_val),
        X_test=X_test,   y_test=y_test,   meta_test=np.array(meta_test),
        class_names=np.array(CLASS_NAMES),
    )

    print(f"\n=== Dataset Saved: {OUT_FILE} ===")
    print(f"Train: {X_train.shape}, class counts: {np.bincount(y_train)}")
    print(f"Val  : {X_val.shape},   class counts: {np.bincount(y_val)}")
    print(f"Test : {X_test.shape},  class counts: {np.bincount(y_test)}")

    # === Visual Sanity Check: 1D Amplitude vs. 2D Spectrogram (Clean & AWGN 0 dB) ===
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    for cls in range(3):
        idx = int(np.where(y_test == cls)[0][0])  # First 0-deg test sample per class
        sig_clean = X_test[idx]
        sig_0db = add_awgn_preview(sig_clean, 0.0, rng)

        # Row 1: 1D Amplitude (Clean vs. 0 dB)
        axes[0, cls].plot(np.abs(sig_clean), label="Clean", linewidth=1.5)
        axes[0, cls].plot(np.abs(sig_0db), label="AWGN 0 dB", alpha=0.7)
        axes[0, cls].set_title(f"{CLASS_NAMES[cls]} — 1D Amplitude (L={WIN_LEN})")
        axes[0, cls].set_xlabel("Slow-Time Step")
        axes[0, cls].set_ylabel("Amplitude")
        axes[0, cls].legend(fontsize=8)

        # Rows 2 & 3: 2D Micro-Doppler Spectrogram (Clean vs. 0 dB)
        for row, (tag, sig) in [(1, ("Clean", sig_clean)), (2, ("AWGN 0 dB", sig_0db))]:
            _, _, Z = stft(
                sig, nperseg=32, noverlap=28, nfft=64,
                return_onesided=False, boundary=None
            )
            spec_db = 20 * np.log10(np.abs(np.fft.fftshift(Z, axes=0)) + 1e-8)
            im = axes[row, cls].imshow(
                spec_db, aspect="auto", origin="lower", cmap="jet",
                vmin=np.percentile(spec_db, 5), vmax=np.percentile(spec_db, 99.5)
            )
            axes[row, cls].set_title(f"{CLASS_NAMES[cls]} — 2D STFT ({tag})")
            axes[row, cls].set_ylabel("Doppler Bin (64)")
            if row == 2:
                axes[row, cls].set_xlabel("Time Window (25)")
            plt.colorbar(im, ax=axes[row, cls], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig("sanity_check_1d_2d.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()