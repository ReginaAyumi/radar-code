import math
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import stft
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. SNR-CALIBRATED COMPLEX RADAR NOISE SIMULATOR
# =============================================================================
def add_radar_noise(
    sig: np.ndarray,
    noise_type: str,
    snr_db: float | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Inject calibrated complex noise into a 1D slow-time radar signal at target SNR (dB).
    Supported noise_type: 'clean', 'awgn', 'impulsive', 'pareto'.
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

    else:
        raise ValueError(f"Unsupported noise_type: {noise_type}")

    p_raw = float(np.mean(np.abs(raw) ** 2)) + 1e-12
    noise = raw * np.sqrt(p_noise_target / p_raw)
    return (sig + noise).astype(np.complex64)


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

    # Vectorized sliding-window skewness and kurtosis
    pad_l = stat_win // 2
    pad_r = stat_win - 1 - pad_l
    amp_pad = np.pad(amp, (pad_l, pad_r), mode="reflect")
    windows = sliding_window_view(amp_pad, window_shape=stat_win)  # (L, stat_win)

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
# 3. 1D MODEL: MULTI-SCALE TCN-TRANSFORMER
# =============================================================================
class Chomp1d(nn.Module):
    """Trim trailing causal padding to preserve sequence length."""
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
    """
    1D Hybrid Architecture:
      - Front-end: 3 parallel dilated TCN branches (k=2, 3, 5) for multi-scale local dynamics
      - Back-end: 2-layer Transformer Encoder (4 heads) for global temporal dependencies
      - Pooling: Attention + Mean + Std pooling -> MLP Classifier
    """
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
        # x: (B, 4, 128)
        feat = torch.cat([self.branch_short(x), self.branch_mid(x), self.branch_long(x)], dim=1)
        feat = feat.transpose(1, 2)  # (B, 128, 64)
        feat = self.transformer(self.pos_enc(feat))

        weights = torch.softmax(self.attn_pool(feat), dim=1)
        attn_feat = torch.sum(feat * weights, dim=1)
        mean_feat = torch.mean(feat, dim=1)
        std_feat = torch.std(feat, dim=1, unbiased=False)

        pooled = torch.cat([attn_feat, mean_feat, std_feat], dim=1)  # (B, 192)
        return self.head(pooled)


# =============================================================================
# 4. 2D MODEL: SPECTROGRAM RESNET-18 (SELF-CONTAINED)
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
    """
    ResNet-18 architecture tailored for 1-channel 2D Micro-Doppler Spectrograms (1, 64, 25).
    Uses base_width=32 (~2.8M params) to prevent overfitting on compact radar datasets while
    preserving full ResNet-18 depth (8 residual blocks).
    """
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