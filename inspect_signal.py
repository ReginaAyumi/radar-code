import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
from pathlib import Path

DATA_DIR = Path("Data/Data")

# 1. Cek kelengkapan & konsistensi shape 27 file simetris
angles = ["0", "22.5", "45", "67.5", "90", "112.5", "135", "157.5", "180"]
core_files = []
for ang in angles:
    bird_name = "bird_90_5pct.pkl" if ang == "90" else f"bird_{ang}_50pct.pkl"
    core_files.extend([bird_name, f"mavik_{ang}_rotation.pkl", f"p3p_{ang}_rotation.pkl"])

print("=== Cek 27 File Inti ===")
bad_files = []
for fname in core_files:
    fpath = DATA_DIR / fname
    if not fpath.exists():
        bad_files.append((fname, "MISSING"))
        continue
    arr = pickle.load(open(fpath, "rb"))
    if arr.shape != (1000, 128, 168):
        bad_files.append((fname, arr.shape))
print(f"Valid: {len(core_files) - len(bad_files)}/{len(core_files)} | Bermasalah: {bad_files}")

# 2. Deteksi apakah axis-2 (168) raw ADC atau sudah Range-FFT
sample = pickle.load(open(DATA_DIR / "mavik_0_rotation.pkl", "rb"))
frame0 = sample[0]  # (128, 168)

# Buang pantulan statis (tiang/dinding) sepanjang slow-time (axis=0 di frame0)
frame0_mti = frame0 - np.mean(frame0, axis=0, keepdims=True)

mag_raw = np.mean(np.abs(frame0_mti), axis=0)
mag_fft = np.mean(np.abs(np.fft.fft(frame0_mti, axis=1)), axis=0)

pmr_raw = mag_raw.max() / (mag_raw.mean() + 1e-8)
pmr_fft = mag_fft.max() / (mag_fft.mean() + 1e-8)
print(f"\n=== Cek Domain Axis-2 (168) ===")
print(f"Peak-to-Mean Ratio TANPA FFT : {pmr_raw:.2f}")
print(f"Peak-to-Mean Ratio DENGAN FFT: {pmr_fft:.2f}")
needs_range_fft = pmr_fft > pmr_raw
print("Kesimpulan:", "Axis-2 adalah Raw Fast-Time (PERLU Range FFT)" if needs_range_fft else "Axis-2 SUDAH berupa Range Bins")

# 3. Visualisasi Range Profile & 2D Micro-Doppler Spectrogram (Bird vs Mavic vs P3P)
targets = [
    ("Bionic Bird (0°)", "bird_0_50pct.pkl"),
    ("DJI Mavic (0°)", "mavik_0_rotation.pkl"),
    ("DJI P3P (0°)", "p3p_0_rotation.pkl"),
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for col, (title, fname) in enumerate(targets):
    data = pickle.load(open(DATA_DIR / fname, "rb"))[:16]  # ambil 16 frame awal untuk contoh
    # Terapkan Range FFT jika memang dibutuhkan
    if needs_range_fft:
        data_range = np.fft.fft(data, axis=2)
    else:
        data_range = data

    # Hilangkan clutter statis (MTI / DC removal pada slow-time)
    data_mti = data_range - np.mean(data_range, axis=1, keepdims=True)

    # Cari range bin paling kuat (lokasi target yang bergerak)
    range_profile = np.mean(np.abs(data_mti), axis=(0, 1))
    peak_bin = np.argmax(range_profile)

    # Plot baris 1: Range Profile
    axes[0, col].plot(range_profile)
    axes[0, col].axvline(peak_bin, color="r", linestyle="--", label=f"Peak bin={peak_bin}")
    axes[0, col].set_title(f"{title} — Range Profile")
    axes[0, col].set_xlabel("Range Bin (0..167)")
    axes[0, col].set_ylabel("Magnitude (MTI)")
    axes[0, col].legend()

    # Ekstrak deret slow-time di sekitar peak_bin (±1 bin agar sinyal micro-Doppler utuh)
    lo, hi = max(0, peak_bin - 1), min(168, peak_bin + 2)
    slow_time_1d = np.sum(data_mti[:, :, lo:hi], axis=2).reshape(-1)  # panjang = 16 * 128 = 2048

    # Hitung 2D Micro-Doppler Spectrogram dengan STFT (two-sided karena complex!)
    f, t, Zxx = stft(slow_time_1d, nperseg=64, noverlap=48, return_onesided=False)
    spec_db = 20 * np.log10(np.abs(np.fft.fftshift(Zxx, axes=0)) + 1e-8)

    # Plot baris 2: 2D Micro-Doppler Spectrogram
    im = axes[1, col].imshow(
        spec_db, aspect="auto", origin="lower", cmap="jet",
        vmin=np.percentile(spec_db, 10), vmax=np.percentile(spec_db, 99.5)
    )
    axes[1, col].set_title(f"{title} — 2D Micro-Doppler (STFT)")
    axes[1, col].set_xlabel("Time Window")
    axes[1, col].set_ylabel("Doppler Frequency Bin")
    plt.colorbar(im, ax=axes[1, col], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig("diagnostic_radar_check.png", dpi=150)
plt.show()