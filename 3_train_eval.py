import json
import time
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score, confusion_matrix

from importlib import import_module
utils = import_module("2_radar_utils")


# =============================================================================
# CONFIGURATION
# =============================================================================
DATASET_PATH = Path("radar_dataset.npz")
CKPT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")

SEED = 42
EPOCHS = 40
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 10

# Mild AWGN augmentation during training (50% clean, 50% AWGN 5-20 dB).
# Impulsive and Pareto noise remain strictly UNSEEN during training.
TRAIN_AWGN_AUG = True
AUG_SNR_RANGE = (5.0, 20.0)

NOISE_TYPES = ["awgn", "impulsive", "pareto"]
SNR_LEVELS = [20.0, 10.0, 5.0, 0.0, -5.0, -10.0]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# PYTORCH DATASET (ON-THE-FLY FEATURE EXTRACTION + OPTIONAL AWGN AUGMENTATION)
# =============================================================================
class RadarDataset(Dataset):
    def __init__(self, X_complex: np.ndarray, y: np.ndarray, mode: str, augment: bool = False, seed: int = 42):
        assert mode in ("1d", "2d")
        self.X = X_complex
        self.y = y
        self.mode = mode
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        sig = self.X[idx]
        if self.augment and self.rng.random() < 0.5:
            snr = float(self.rng.uniform(*AUG_SNR_RANGE))
            sig = utils.add_radar_noise(sig, "awgn", snr, self.rng)

        feat = utils.extract_1d_features(sig) if self.mode == "1d" else utils.extract_2d_spectrogram(sig)
        return torch.from_numpy(feat), torch.tensor(self.y[idx], dtype=torch.long)


# =============================================================================
# TRAINING & EVALUATION UTILITIES
# =============================================================================
def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, device: torch.device, save_path: Path, name: str):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    wait = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    print(f"\n{'=' * 65}")
    print(f"Training {name} | Trainable Params: {utils.count_parameters(model):,} | Device: {device}")
    print(f"{'=' * 65}")

    t_start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(yb)
        tr_loss /= len(train_loader.dataset)
        scheduler.step()

        # Validation
        model.eval()
        va_loss = 0.0
        preds, targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss += loss.item() * len(yb)
                preds.append(logits.argmax(dim=1).cpu().numpy())
                targets.append(yb.cpu().numpy())
        va_loss /= len(val_loader.dataset)
        va_acc = accuracy_score(np.concatenate(targets), np.concatenate(preds))

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        if epoch == 1 or epoch % 5 == 0 or va_loss < best_val_loss:
            marker = "*" if va_loss < best_val_loss else " "
            print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | Val Acc: {va_acc * 100:6.2f}% {marker}")

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_val_acc = va_acc
            wait = 0
            torch.save(model.state_dict(), save_path)
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"Early stopping triggered at epoch {epoch} (Best Val Acc: {best_val_acc * 100:.2f}%).")
                break

    elapsed = time.perf_counter() - t_start
    print(f"Finished {name} in {elapsed:.1f}s | Best Val Acc: {best_val_acc * 100:.2f}% | Saved -> {save_path}")
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    return model, history


@torch.no_grad()
def evaluate_on_waveforms(model: nn.Module, X_noisy: np.ndarray, y_true: np.ndarray, mode: str, device: torch.device):
    """Evaluate a trained model on a pre-generated set of complex waveforms."""
    model.eval()
    extractor = utils.extract_1d_features if mode == "1d" else utils.extract_2d_spectrogram
    feats = np.stack([extractor(sig) for sig in X_noisy], axis=0)

    probs_list = []
    for i in range(0, len(feats), BATCH_SIZE):
        xb = torch.from_numpy(feats[i : i + BATCH_SIZE]).to(device)
        logits = model(xb)
        probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())

    probs = np.concatenate(probs_list, axis=0)
    preds = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_true, preds))
    f1 = float(f1_score(y_true, preds, average="macro"))
    recall = float(recall_score(y_true, preds, average="macro"))
    auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    cm = confusion_matrix(y_true, preds)
    return {"acc": acc, "auc": auc, "f1": f1, "recall": recall, "cm": cm.tolist()}


def benchmark_latency(model: nn.Module, X_sample: np.ndarray, mode: str, device: torch.device, n_runs: int = 200):
    """Measure average single-sample preprocessing latency and model inference latency (ms)."""
    extractor = utils.extract_1d_features if mode == "1d" else utils.extract_2d_spectrogram
    model.eval()

    # Warm-up
    for i in range(10):
        f = extractor(X_sample[i % len(X_sample)])
        xb = torch.from_numpy(f).unsqueeze(0).to(device)
        with torch.no_grad():
            _ = model(xb)

    # 1. Preprocessing latency (CPU)
    t0 = time.perf_counter()
    cached_tensors = []
    for i in range(n_runs):
        f = extractor(X_sample[i % len(X_sample)])
        cached_tensors.append(torch.from_numpy(f).unsqueeze(0).to(device))
    prep_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    # 2. Model inference latency
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.no_grad():
        for xb in cached_tensors:
            _ = model(xb)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t1) * 1000.0 / n_runs

    return {
        "params": utils.count_parameters(model),
        "preprocess_ms": round(prep_ms, 4),
        "inference_ms": round(infer_ms, 4),
        "total_ms": round(prep_ms + infer_ms, 4),
    }


# =============================================================================
# PLOTTING HELPERS (PUBLICATION-READY)
# =============================================================================
def plot_snr_curves(results: dict, out_path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    snrs = SNR_LEVELS[::-1]  # -10 dB to +20 dB left-to-right

    for col, ntype in enumerate(NOISE_TYPES):
        acc_1d = [results[ntype][str(s)]["1d"]["acc"] * 100 for s in snrs]
        acc_2d = [results[ntype][str(s)]["2d"]["acc"] * 100 for s in snrs]
        auc_1d = [results[ntype][str(s)]["1d"]["auc"] for s in snrs]
        auc_2d = [results[ntype][str(s)]["2d"]["auc"] for s in snrs]

        # Row 0: Accuracy vs SNR
        axes[0, col].plot(snrs, acc_1d, "o-", linewidth=2, label="1D TCN-Transformer")
        axes[0, col].plot(snrs, acc_2d, "s--", linewidth=2, label="2D ResNet-18 (STFT)")
        axes[0, col].set_title(f"{ntype.upper()} Noise — Accuracy vs. SNR")
        axes[0, col].set_ylabel("Accuracy (%)")
        axes[0, col].set_ylim(25, 103)
        axes[0, col].grid(True, linestyle=":", alpha=0.7)
        axes[0, col].legend()

        # Row 1: Macro AUC-ROC vs SNR
        axes[1, col].plot(snrs, auc_1d, "o-", linewidth=2, label="1D TCN-Transformer")
        axes[1, col].plot(snrs, auc_2d, "s--", linewidth=2, label="2D ResNet-18 (STFT)")
        axes[1, col].set_title(f"{ntype.upper()} Noise — Macro AUC-ROC vs. SNR")
        axes[1, col].set_xlabel("SNR (dB)")
        axes[1, col].set_ylabel("Macro AUC-ROC")
        axes[1, col].set_ylim(0.45, 1.03)
        axes[1, col].grid(True, linestyle=":", alpha=0.7)
        axes[1, col].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrices(results: dict, class_names: list[str], out_path: Path):
    configs = [
        ("AWGN (0 dB) — 1D Model", results["awgn"]["0.0"]["1d"]["cm"]),
        ("AWGN (0 dB) — 2D Model", results["awgn"]["0.0"]["2d"]["cm"]),
        ("Pareto (0 dB) — 1D Model", results["pareto"]["0.0"]["1d"]["cm"]),
        ("Pareto (0 dB) — 2D Model", results["pareto"]["0.0"]["2d"]["cm"]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.3))
    for ax, (title, cm_list) in zip(axes, configs):
        cm = np.array(cm_list)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum(axis=1).max())
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=20, ha="right", fontsize=8.5)
        ax.set_yticklabels(class_names, fontsize=8.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


# =============================================================================
# MAIN BENCHMARK PIPELINE
# =============================================================================
def main():
    set_seed(SEED)
    CKPT_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 1D vs. 2D Radar Benchmark on device: {device}")

    data = np.load(DATASET_PATH, allow_pickle=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    class_names = [str(c) for c in data["class_names"]]

    # DataLoaders
    tr_1d = DataLoader(RadarDataset(X_train, y_train, "1d", augment=TRAIN_AWGN_AUG, seed=SEED), batch_size=BATCH_SIZE, shuffle=True)
    va_1d = DataLoader(RadarDataset(X_val, y_val, "1d", augment=False), batch_size=BATCH_SIZE, shuffle=False)

    tr_2d = DataLoader(RadarDataset(X_train, y_train, "2d", augment=TRAIN_AWGN_AUG, seed=SEED), batch_size=BATCH_SIZE, shuffle=True)
    va_2d = DataLoader(RadarDataset(X_val, y_val, "2d", augment=False), batch_size=BATCH_SIZE, shuffle=False)

    # 1. Train 1D Multi-Scale TCN-Transformer
    model_1d = utils.MultiScaleTCNTransformer1D(in_channels=4, num_classes=len(class_names)).to(device)
    model_1d, _ = train_model(model_1d, tr_1d, va_1d, device, CKPT_DIR / "model_1d.pth", "1D Multi-Scale TCN-Transformer")

    # 2. Train 2D Spectrogram ResNet-18
    model_2d = utils.SpectrogramResNet18(in_channels=1, num_classes=len(class_names), base_width=32).to(device)
    model_2d, _ = train_model(model_2d, tr_2d, va_2d, device, CKPT_DIR / "model_2d.pth", "2D Spectrogram ResNet-18")

    # 3. Apple-to-Apple Evaluation on Identical Clean & Noisy Test Waveforms
    results = {"clean": {}, "awgn": {}, "impulsive": {}, "pareto": {}}

    print("\n" + "=" * 80)
    print("COMPARATIVE EVALUATION ON HELD-OUT TEST SET (243 SAMPLES)")
    print("=" * 80)
    print(f"{'Condition':20s} | {'1D Acc':>8s} {'1D AUC':>8s} {'1D F1':>7s} | {'2D Acc':>8s} {'2D AUC':>8s} {'2D F1':>7s}")
    print("-" * 80)

    # Clean evaluation
    r1_clean = evaluate_on_waveforms(model_1d, X_test, y_test, "1d", device)
    r2_clean = evaluate_on_waveforms(model_2d, X_test, y_test, "2d", device)
    results["clean"] = {"1d": r1_clean, "2d": r2_clean}
    print(
        f"{'Clean':20s} | {r1_clean['acc']*100:7.2f}% {r1_clean['auc']:8.4f} {r1_clean['f1']:7.4f} | "
        f"{r2_clean['acc']*100:7.2f}% {r2_clean['auc']:8.4f} {r2_clean['f1']:7.4f}"
    )

    # Noisy evaluation across SNR levels (identical noisy waveforms fed to both 1D & 2D)
    for n_idx, ntype in enumerate(NOISE_TYPES):
        print("-" * 80)
        for s_idx, snr in enumerate(SNR_LEVELS):
            rng_eval = np.random.default_rng(1000 + n_idx * 100 + s_idx)
            X_noisy = np.stack([utils.add_radar_noise(sig, ntype, snr, rng_eval) for sig in X_test], axis=0)

            r1 = evaluate_on_waveforms(model_1d, X_noisy, y_test, "1d", device)
            r2 = evaluate_on_waveforms(model_2d, X_noisy, y_test, "2d", device)
            results[ntype][str(snr)] = {"1d": r1, "2d": r2}

            tag = f"{ntype.upper()} ({snr:+.0f} dB)"
            print(
                f"{tag:20s} | {r1['acc']*100:7.2f}% {r1['auc']:8.4f} {r1['f1']:7.4f} | "
                f"{r2['acc']*100:7.2f}% {r2['auc']:8.4f} {r2['f1']:7.4f}"
            )

    # 4. Computational Efficiency Benchmark
    lat_1d = benchmark_latency(model_1d, X_test, "1d", device)
    lat_2d = benchmark_latency(model_2d, X_test, "2d", device)
    results["efficiency"] = {"1d": lat_1d, "2d": lat_2d}

    print("\n" + "=" * 80)
    print("COMPUTATIONAL EFFICIENCY BENCHMARK (SINGLE SAMPLE, END-TO-END)")
    print("=" * 80)
    print(f"{'Model':28s} | {'Params':>10s} | {'Preproc (ms)':>12s} | {'Infer (ms)':>10s} | {'Total (ms)':>10s}")
    print("-" * 80)
    print(
        f"{'1D Multi-Scale TCN-Transf.':28s} | {lat_1d['params']:10,d} | "
        f"{lat_1d['preprocess_ms']:12.4f} | {lat_1d['inference_ms']:10.4f} | {lat_1d['total_ms']:10.4f}"
    )
    print(
        f"{'2D Spectrogram ResNet-18':28s} | {lat_2d['params']:10,d} | "
        f"{lat_2d['preprocess_ms']:12.4f} | {lat_2d['inference_ms']:10.4f} | {lat_2d['total_ms']:10.4f}"
    )

    # 5. Save Plots & JSON Summary
    plot_snr_curves(results, RESULTS_DIR / "snr_robustness_curves.png")
    plot_confusion_matrices(results, class_names, RESULTS_DIR / "confusion_matrices_0db.png")
    with open(RESULTS_DIR / "benchmark_summary.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved all plots and metrics to: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()