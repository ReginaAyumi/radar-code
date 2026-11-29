import math
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import stft
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. SNR-CALIBRATED COMPLEX RADAR NOISE SIMULATOR (4 NOISE TYPES)
# =============================================================================
def add_radar_noise(
    sig: np.ndarray,
    noise_type: str,
    snr_db: float | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Inject calibrated complex interference into a 1D slow-time radar signal at target SNR/SIR (dB).
    Supported noise_type: 'clean', 'awgn', 'impulsive', 'pareto', 'multipath'.
    """
    if noise_type == "clean" or snr_db is None:
        return sig.astype(np.complex64, copy=True)

    p_sig = float(np.mean(np.abs(sig) ** 2)) + 1e-12
    p_noise_target = p_sig / (10.0 ** (snr_db / 10.0))

    if noise_type == "awgn":
        raw = rng.standard_normal(sig.shape) + 1j * rng.standard_normal(sig.shape)

    elif noise_type == "impulsive":
        # Sparse sudden spikes (~10% of samples) plus light Gaussian floor
        mask = rng.random(sig.shape) < 0.10
        if not np.any(mask):
            mask[rng.integers(0, len(sig))] = True
        spikes = mask * (rng.standard_normal(sig.shape) + 1j * rng.standard_normal(sig.shape)) * 5.0
        bg = (rng.standard_normal(sig.shape) + 1j * rng.standard_normal(sig.shape)) * 0.1
        raw = spikes + bg

    elif noise_type == "pareto":
        # Heavy-tailed Pareto amplitude (alpha = 1.5) with uniform random phase
        mag = rng.pareto(a=1.5, size=sig.shape)
        phase = rng.uniform(-np.pi, np.pi, size=sig.shape)
        raw = mag * np.exp(1j * phase)

    elif noise_type == "multipath":
        # Multipath interference: sum_{k=1}^K alpha_k * s(t - tau_k)
        # 10 delayed reflections (1..10 steps) with random attenuation and phase shift
        num_paths = 10
        max_delay = 10
        raw = np.zeros_like(sig, dtype=np.complex128)
        delays = rng.integers(1, max_delay + 1, size=num_paths)
        gains = rng.uniform(0.2, 1.0, size=num_paths) * np.exp(
            1j * rng.uniform(-np.pi, np.pi, size=num_paths)
        )
        for d, g in zip(delays, gains):
            delayed = np.zeros_like(sig, dtype=np.complex128)
            delayed[d:] = sig[:-d]
            raw += g * delayed

    else:
        raise ValueError(f"Unsupported noise_type: {noise_type}")

    p_raw = float(np.mean(np.abs(raw) ** 2)) + 1e-12
    noise = raw * np.sqrt(p_noise_target / p_raw)
    return (sig + noise).astype(np.complex64)


def measure_empirical_snr_db(sig_clean: np.ndarray, sig_noisy: np.ndarray) -> float:
    """Verify actual realized SNR/SIR (dB) between clean and corrupted complex signals."""
    diff = sig_noisy.astype(np.complex128) - sig_clean.astype(np.complex128)
    p_sig = float(np.mean(np.abs(sig_clean.astype(np.complex128)) ** 2)) + 1e-12
    p_err = float(np.mean(np.abs(diff) ** 2)) + 1e-12
    return float(10.0 * np.log10(p_sig / p_err))


# =============================================================================
# 2. FEATURE EXTRACTORS: 1D TIME-SERIES vs. 2D MICRO-DOPPLER SPECTROGRAM
# =============================================================================
def extract_1d_features(sig: np.ndarray, stat_win: int = 16) -> np.ndarray:
    """
    Convert a complex slow-time sequence (L,) into a 4-channel 1D feature tensor (4, L):
      Ch 0: Normalized Amplitude
      Ch 1: Instantaneous Phase (scaled to [-1, 1])
      Ch 2: Local Sliding Skewness (arcsinh-compressed for outlier stability)
      Ch 3: Local Sliding Excess Kurtosis (arcsinh-compressed)
    """
    rms = np.sqrt(np.mean(np.abs(sig) ** 2)) + 1e-8
    x = sig / rms

    amp = np.abs(x).astype(np.float32)
    phase = (np.angle(x) / np.pi).astype(np.float32)

    pad_l = stat_win // 2
    pad_r = stat_win - 1 - pad_l
    amp_pad = np.pad(amp, (pad_l, pad_r), mode="reflect")
    windows = sliding_window_view(amp_pad, window_shape=stat_win)

    mu = np.mean(windows, axis=1, keepdims=True)
    diff = windows - mu
    std = np.std(windows, axis=1, keepdims=True) + 1e-6
    z = diff / std

    skew = np.arcsinh(np.mean(z ** 3, axis=1)).astype(np.float32)
    kurt = np.arcsinh(np.mean(z ** 4, axis=1) - 3.0).astype(np.float32)

    return np.stack([amp, phase, skew, kurt], axis=0)  # (4, 128)


def extract_2d_spectrogram(sig: np.ndarray, return_raw_db: bool = False) -> np.ndarray:
    """
    Convert a complex slow-time sequence (L=128,) into a 2D Micro-Doppler Spectrogram
    of shape (1, 64, 25) via two-sided complex STFT in dB scale.
    """
    rms = np.sqrt(np.mean(np.abs(sig) ** 2)) + 1e-8
    x = sig / rms

    _, _, Z = stft(
        x,
        nperseg=32,
        noverlap=28,
        nfft=64,
        return_onesided=False,
        boundary=None,
    )
    spec_db = 20.0 * np.log10(np.abs(np.fft.fftshift(Z, axes=0)) + 1e-6)

    if return_raw_db:
        return spec_db.astype(np.float32)

    spec_norm = (spec_db - np.mean(spec_db)) / (np.std(spec_db) + 1e-6)
    return spec_norm[np.newaxis, :, :].astype(np.float32)  # (1, 64, 25)


# =============================================================================
# 3. MODEL 1 (1D): MULTI-SCALE TCN-TRANSFORMER (~141.3K PARAMS)
# =============================================================================
class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :-self.chomp_size].contiguous() if self.chomp_size > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float = 0.2):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.downsample(x))


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]


class MultiScaleTCNTransformer1D(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 3,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        c1, c2 = 21, 21
        c3 = d_model - c1 - c2  # 22 -> total 64 channels

        self.branch_short = nn.Sequential(
            TemporalBlock(in_channels, c1, kernel_size=2, dilation=1, dropout=dropout),
            TemporalBlock(c1, c1, kernel_size=2, dilation=2, dropout=dropout),
        )
        self.branch_mid = nn.Sequential(
            TemporalBlock(in_channels, c2, kernel_size=3, dilation=1, dropout=dropout),
            TemporalBlock(c2, c2, kernel_size=3, dilation=2, dropout=dropout),
        )
        self.branch_long = nn.Sequential(
            TemporalBlock(in_channels, c3, kernel_size=5, dilation=1, dropout=dropout),
            TemporalBlock(c3, c3, kernel_size=5, dilation=2, dropout=dropout),
        )

        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, 128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([self.branch_short(x), self.branch_mid(x), self.branch_long(x)], dim=1)
        feat = feat.transpose(1, 2)
        feat = self.transformer(self.pos_enc(feat))

        weights = torch.softmax(self.attn_pool(feat), dim=1)
        attn_feat = torch.sum(feat * weights, dim=1)
        mean_feat = torch.mean(feat, dim=1)
        std_feat = torch.std(feat, dim=1, unbiased=False)

        pooled = torch.cat([attn_feat, mean_feat, std_feat], dim=1)
        return self.head(pooled)


# =============================================================================
# 4. MODEL 2 (2D PARAMETER-MATCHED): LITE DEPTHWISE-SEPARABLE CNN (~134.4K PARAMS)
# =============================================================================
class DepthwiseSeparableConv2d(nn.Module):
    """MobileNet-style depthwise separable convolution block."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SpectrogramLiteCNN2D(nn.Module):
    """
    Parameter-matched lightweight 2D CNN (134,403 params vs. 141,331 for 1D TCN-Transformer)
    to isolate whether 2D superiority comes from STFT physics rather than model capacity.
    """
    def __init__(self, in_channels: int = 1, num_classes: int = 3, dropout: float = 0.25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv2d(32, 64, stride=2),
            DepthwiseSeparableConv2d(64, 128, stride=2),
            DepthwiseSeparableConv2d(128, 128, stride=1),
            DepthwiseSeparableConv2d(128, 256, stride=2),
            DepthwiseSeparableConv2d(256, 256, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


# =============================================================================
# 5. MODEL 3 (2D FULL): SPECTROGRAM RESNET-18 (~2.80M PARAMS)
# =============================================================================
class BasicBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class SpectrogramResNet18(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 3, base_width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_width, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(base_width, base_width, blocks=2, stride=1)
        self.layer2 = self._make_layer(base_width, base_width * 2, blocks=2, stride=2)
        self.layer3 = self._make_layer(base_width * 2, base_width * 4, blocks=2, stride=2)
        self.layer4 = self._make_layer(base_width * 4, base_width * 8, blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(base_width * 8, num_classes),
        )

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock2D(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock2D(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 6. STANDALONE DIAGNOSTIC VERIFICATION (Run: python 2_radar_utils.py)
# =============================================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    dataset_path = Path("radar_dataset.npz")

    print("=" * 78)
    print("STEP 2 VERIFICATION: NOISE CALIBRATION, FEATURES, AND MODEL ARCHITECTURES")
    print("=" * 78)

    if dataset_path.exists():
        data = np.load(dataset_path, allow_pickle=True)
        # Pick a clean DJI Mavic 0-deg test window for visual inspection
        y_test = data["y_test"]
        sample_idx = int(np.where(y_test == 1)[0][0])
        sig_clean = data["X_test"][sample_idx]
        sample_label = f"{data['class_names'][1]} (Test #{sample_idx})"
    else:
        rng_tmp = np.random.default_rng(0)
        sig_clean = (rng_tmp.standard_normal(128) + 1j * rng_tmp.standard_normal(128)).astype(np.complex64) * 5e4
        sample_label = "Synthetic Complex Signal"

    print(f"\n[Check 1] Empirical SNR Calibration Check on {sample_label}:")
    print(f"{'Noise Type':12s} | {'Target SNR':>10s} | {'Measured SNR':>12s} | {'1D Shape & Range':>22s} | {'2D Shape & NaN':>16s}")
    print("-" * 82)

    rng = np.random.default_rng(42)
    vis_signals = {"Clean": sig_clean}

    for ntype in ["awgn", "impulsive", "pareto", "multipath"]:
        for snr in [10.0, 0.0, -5.0]:
            sig_n = add_radar_noise(sig_clean, ntype, snr, rng)
            meas_snr = measure_empirical_snr_db(sig_clean, sig_n)
            f1 = extract_1d_features(sig_n)
            f2 = extract_2d_spectrogram(sig_n)
            assert abs(meas_snr - snr) < 0.05, f"SNR calibration error for {ntype}: {meas_snr} vs {snr}"
            assert not np.isnan(f1).any() and not np.isinf(f1).any()
            assert not np.isnan(f2).any() and not np.isinf(f2).any()
            if snr == 0.0:
                vis_signals[f"{ntype.upper()} (0 dB)"] = sig_n
                print(
                    f"{ntype:12s} | {snr:+8.1f} dB | {meas_snr:+10.2f} dB | "
                    f"{str(f1.shape)} [{f1.min():+.2f},{f1.max():+.2f}] | {str(f2.shape)} NaN=False"
                )
            else:
                print(f"{ntype:12s} | {snr:+8.1f} dB | {meas_snr:+10.2f} dB | {'OK':>22s} | {'OK':>16s}")

    print("\n[Check 2] Model Parameter Count & Forward Pass Check:")
    m_1d = MultiScaleTCNTransformer1D(in_channels=4, num_classes=3)
    m_2d_lite = SpectrogramLiteCNN2D(in_channels=1, num_classes=3)
    m_2d_res = SpectrogramResNet18(in_channels=1, num_classes=3, base_width=32)

    o1 = m_1d(torch.randn(2, 4, 128))
    o2 = m_2d_lite(torch.randn(2, 1, 64, 25))
    o3 = m_2d_res(torch.randn(2, 1, 64, 25))
    print(f"  1D Multi-Scale TCN-Transformer : {count_parameters(m_1d):9,d} params | out={tuple(o1.shape)}")
    print(f"  2D Lite-CNN (Parameter-Matched): {count_parameters(m_2d_lite):9,d} params | out={tuple(o2.shape)}")
    print(f"  2D Spectrogram ResNet-18       : {count_parameters(m_2d_res):9,d} params | out={tuple(o3.shape)}")

    # Visual verification plot: Clean vs. 4 Noises at 0 dB (Row 1: 1D Amp, Row 2: 1D Phase, Row 3: 2D STFT)
    fig, axes = plt.subplots(3, 5, figsize=(20, 9.5))
    for col, (title, sig) in enumerate(vis_signals.items()):
        f1 = extract_1d_features(sig)
        spec_db = extract_2d_spectrogram(sig, return_raw_db=True)

        axes[0, col].plot(f1[0], color="#1565C0", linewidth=1.2)
        axes[0, col].set_title(f"{title}\n1D Normalized Amplitude", fontsize=9.5, fontweight="bold")
        axes[0, col].grid(True, linestyle=":", alpha=0.6)
        if col == 0:
            axes[0, col].set_ylabel("Amplitude")

        axes[1, col].plot(f1[1], color="#2E7D32", linewidth=1.0)
        axes[1, col].set_title("1D Instantaneous Phase", fontsize=9)
        axes[1, col].grid(True, linestyle=":", alpha=0.6)
        if col == 0:
            axes[1, col].set_ylabel("Phase / pi")

        im = axes[2, col].imshow(
            spec_db, aspect="auto", origin="lower", cmap="jet",
            vmin=np.percentile(spec_db, 5), vmax=np.percentile(spec_db, 99.5)
        )
        axes[2, col].set_title("2D Complex STFT (dB)", fontsize=9)
        axes[2, col].set_xlabel("Time Window (25)")
        if col == 0:
            axes[2, col].set_ylabel("Doppler Bin (64)")
        plt.colorbar(im, ax=axes[2, col], fraction=0.046, pad=0.04)

    plt.suptitle(f"Noise & Feature Verification Across All 4 Channels — {sample_label}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_fig = results_dir / "verify_step2_noises_and_features.png"
    plt.savefig(out_fig, dpi=150)
    plt.close(fig)
    print(f"\n[Check 3] Saved visual noise verification plot -> {out_fig}")
    print("All Step 2 verifications PASSED.")