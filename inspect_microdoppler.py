import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
from pathlib import Path

DATA_DIR = Path("Data/Data")

targets = [
    ("Pole (Kosong)", "pole_0.pkl"),
    ("Bionic Bird (0°)", "bird_0_50pct.pkl"),
    ("DJI Mavic (0°)", "mavik_0_rotation.pkl"),
    ("DJI P3P (0°)", "p3p_0_rotation.pkl"),
]

fig, axes = plt.subplots(3, 4, figsize=(18, 11))

for col, (title, fname) in enumerate(targets):
    arr = pickle.load(open(DATA_DIR / fname, "rb"))  # (1000, 128, 168) -> axis=2 SUDAH Range Bins

    # 1. Cari range bin target khusus di area tiang/target (bin 60..80) agar tidak terkecoh dinding
    prof = np.mean(np.abs(arr[:64]), axis=(0, 1))
    peak_bin = 60 + int(np.argmax(prof[60:80]))

    # Ambil irisan di range bin target: shape (1000, 128)
    slice_tx = arr[:, :, peak_bin]

    # Cek hipotesis zero-padding pada axis=1 (128) lewat IFFT
    t_check = np.fft.ifft(slice_tx[0])
    e_first = np.mean(np.abs(t_check[:64]))
    e_second = np.mean(np.abs(t_check[64:]))
    print(f"{title:18s} | peak_range_bin={peak_bin} | IFFT(ax1) half1={e_first:.1f}, half2={e_second:.1f}")

    # BARIS 1: Langsung plot (128 x 200 frame) TANPA FFT apapun
    img1 = 20 * np.log10(np.abs(slice_tx[:200].T) + 1e-8)
    im1 = axes[0, col].imshow(img1, aspect="auto", origin="lower", cmap="jet",
                              vmin=np.percentile(img1, 10), vmax=np.percentile(img1, 99.5))
    axes[0, col].set_title(f"{title} (Bin {peak_bin})\nRow 1: Direct |data|")
    axes[0, col].set_ylabel("Axis-1 (128)")
    plt.colorbar(im1, ax=axes[0, col], fraction=0.046, pad=0.04)

    # BARIS 2: Kurangi clutter statis (mean sepanjang axis=0 / 1000 frame)
    slice_mti = slice_tx - np.mean(slice_tx, axis=0, keepdims=True)
    img2 = 20 * np.log10(np.abs(slice_mti[:200].T) + 1e-8)
    im2 = axes[1, col].imshow(img2, aspect="auto", origin="lower", cmap="jet",
                              vmin=np.percentile(img2, 10), vmax=np.percentile(img2, 99.5))
    axes[1, col].set_title("Row 2: Direct |data| + MTI (axis=0)")
    axes[1, col].set_ylabel("Axis-1 (128)")
    plt.colorbar(im2, ax=axes[1, col], fraction=0.046, pad=0.04)

    # BARIS 3: STFT sepanjang axis=0 (1000 frame) TANPA fft(axis=2)
    best_ax1 = int(np.argmax(np.mean(np.abs(slice_mti), axis=0)))
    sig_1d = slice_mti[:, best_ax1]
    _, _, Z = stft(sig_1d, nperseg=64, noverlap=48, return_onesided=False)
    img3 = 20 * np.log10(np.abs(np.fft.fftshift(Z, axes=0)) + 1e-8)
    im3 = axes[2, col].imshow(img3, aspect="auto", origin="lower", cmap="jet",
                              vmin=np.percentile(img3, 10), vmax=np.percentile(img3, 99.5))
    axes[2, col].set_title(f"Row 3: STFT on axis=0 (ax1={best_ax1})")
    axes[2, col].set_xlabel("Time Window")
    axes[2, col].set_ylabel("Doppler Bin")
    plt.colorbar(im3, ax=axes[2, col], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig("verify_microdoppler.png", dpi=150)
plt.show()