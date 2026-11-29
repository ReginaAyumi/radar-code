import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path("Data/Data")

# 1. Cek ulang 27 file inti (pastikan output teksnya juga dicopy)
angles = ["0", "22.5", "45", "67.5", "90", "112.5", "135", "157.5", "180"]
core_files = []
for ang in angles:
    bird_name = "bird_90_5pct.pkl" if ang == "90" else f"bird_{ang}_50pct.pkl"
    core_files.extend([bird_name, f"mavik_{ang}_rotation.pkl", f"p3p_{ang}_rotation.pkl"])

bad_files = []
for fname in core_files:
    fpath = DATA_DIR / fname
    if not fpath.exists():
        bad_files.append((fname, "MISSING"))
    else:
        arr = pickle.load(open(fpath, "rb"))
        if arr.shape != (1000, 128, 168):
            bad_files.append((fname, arr.shape))
print(f"27 File Inti -> Valid: {len(core_files)-len(bad_files)}/27 | Bermasalah: {bad_files}")

# 2. Load sampel utama + pole_0
mavic = pickle.load(open(DATA_DIR / "mavik_0_rotation.pkl", "rb"))  # (1000, 128, 168)
bird  = pickle.load(open(DATA_DIR / "bird_0_50pct.pkl", "rb"))
p3p   = pickle.load(open(DATA_DIR / "p3p_0_rotation.pkl", "rb"))
pole  = pickle.load(open(DATA_DIR / "pole_0.pkl", "rb"))

# Cek sifat dasar kompleks & simetri spektrum di ketiga sumbu
print("\n=== Statistik Dasar Mavic ===")
print("Real std:", np.std(mavic.real), "| Imag std:", np.std(mavic.imag))

for ax, name in [(0, "axis=0 (1000)"), (1, "axis=1 (128)"), (2, "axis=2 (168)")]:
    sub = mavic[:64] if ax != 0 else mavic[:, :8, 65:75]
    sp = np.abs(np.fft.fftshift(np.fft.fft(sub, axis=ax), axes=ax))
    mid = sp.shape[ax] // 2
    neg_e = np.mean(np.take(sp, range(0, mid), axis=ax))
    pos_e = np.mean(np.take(sp, range(mid, sp.shape[ax]), axis=ax))
    # Cek Peak-to-Mean Ratio raw vs FFT
    mag_raw = np.mean(np.abs(sub), axis=tuple(i for i in range(3) if i != ax))
    mag_fft = np.mean(sp, axis=tuple(i for i in range(3) if i != ax))
    print(f"{name}: PMR_raw={mag_raw.max()/mag_raw.mean():.2f}, PMR_fft={mag_fft.max()/mag_fft.mean():.2f} | NegFreq/PosFreq={neg_e/(pos_e+1e-8):.2f}")

# 3. Visualisasi: Baris 1 (4 tampilan 1 frame Mavic) & Baris 2 (Range profile + pole_0 vs target)
f0 = mavic[0]  # (128, 168)
f0_zm = f0 - np.mean(f0, axis=0, keepdims=True)  # buang DC di axis=0 (128)

views = [
    ("1. Raw |frame0| (No FFT)", 20*np.log10(np.abs(f0) + 1e-8)),
    ("2. FFT di axis=0 (128)",   20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(f0_zm, axis=0), axes=0)) + 1e-8)),
    ("3. FFT di axis=1 (168)",   20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(f0_zm, axis=1), axes=1)) + 1e-8)),
    ("4. 2D FFT (Range-Doppler)",20*np.log10(np.abs(np.fft.fftshift(np.fft.fft2(f0_zm))) + 1e-8)),
]

fig, axes = plt.subplots(2, 4, figsize=(18, 8))

for idx, (title, img) in enumerate(views):
    im = axes[0, idx].imshow(img, aspect="auto", origin="lower", cmap="jet",
                             vmin=np.percentile(img, 10), vmax=np.percentile(img, 99.5))
    axes[0, idx].set_title(title)
    axes[0, idx].set_xlabel("Axis-2 (168)")
    axes[0, idx].set_ylabel("Axis-1 (128)")
    plt.colorbar(im, ax=axes[0, idx], fraction=0.046, pad=0.04)

# Baris 2: Bandingkan profil axis=2 (168) dengan dan tanpa FFT untuk pole vs target
for col, (label, use_fft) in enumerate([("Axis-2 TANPA FFT", False), ("Axis-2 DENGAN FFT", True)]):
    for name, arr in [("Pole (kosong)", pole[:32]), ("Bird", bird[:32]), ("Mavic", mavic[:32]), ("P3P", p3p[:32])]:
        x = np.fft.fft(arr, axis=2) if use_fft else arr
        x_mti = x - np.mean(x, axis=1, keepdims=True)
        prof = np.mean(np.abs(x_mti), axis=(0, 1))
        axes[1, col].plot(prof, label=name)
    axes[1, col].set_title(label)
    axes[1, col].set_xlabel("Index (0..167)")
    axes[1, col].legend()

# Baris 2 kolom 3 & 4: STFT di axis=0 (1000 frames) pada bin puncak Mavic (bin 69) vs Bird (bin 69)
# Mengambil 1 sampel/rata-rata per frame sepanjang 1000 frame untuk melihat apakah axis=0 adalah slow-time
for col, (name, arr) in [(2, ("Bird — FFT di axis=0 (1000)", bird)), (3, ("Mavic — FFT di axis=0 (1000)", mavic))]:
    # Cek apakah FFT sepanjang axis=0 (1000) menunjukkan pola Doppler
    x = np.fft.fft(arr, axis=2)
    x_bin = x[:, 0, 69]  # ambil chirp-0, bin 69, sepanjang 1000 frame
    x_bin = x_bin - np.mean(x_bin)
    from scipy.signal import stft
    _, _, Z = stft(x_bin, nperseg=64, noverlap=48, return_onesided=False)
    Z_db = 20*np.log10(np.abs(np.fft.fftshift(Z, axes=0)) + 1e-8)
    im = axes[1, col].imshow(Z_db, aspect="auto", origin="lower", cmap="jet",
                             vmin=np.percentile(Z_db, 10), vmax=np.percentile(Z_db, 99.5))
    axes[1, col].set_title(name)
    axes[1, col].set_xlabel("Time Window (across 1000 frames)")
    axes[1, col].set_ylabel("Doppler Bin")
    plt.colorbar(im, ax=axes[1, col], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig("diagnostic_axis_check.png", dpi=150)
plt.show()