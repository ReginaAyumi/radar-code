import json
import time
import random
from pathlib import Path
from importlib import import_module

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score, confusion_matrix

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
# Impulsive, Pareto, and Multipath interference remain strictly UNSEEN during training.
TRAIN_AWGN_AUG = True
AUG_SNR_RANGE = (5.0, 20.0)

NOISE_TYPES = ["awgn", "impulsive", "pareto", "multipath"]
SNR_LEVELS = [20.0, 10.0, 5.0, 0.0, -5.0, -10.0]

# Experiment B: Held-out unseen azimuth angles
UNSEEN_ANGLES = ["45", "135"]

MODEL_SPECS = [
    ("1d", "1D Multi-Scale TCN-Transformer", "1d", lambda n: utils.MultiScaleTCNTransformer1D(4, n)),
    ("2d_lite", "2D Lite-CNN (Param-Matched)", "2d", lambda n: utils.SpectrogramLiteCNN2D(1, n)),
    ("2d_resnet", "2D Spectrogram ResNet-18", "2d", lambda n: utils.SpectrogramResNet18(1, n, base_width=32)),
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# PYTORCH DATASET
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
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    save_path: Path,
    name: str,
):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    wait = 0

    print(f"\n{'=' * 72}")
    print(f"Training {name} | Params: {utils.count_parameters(model):,} | Device: {device}")
    print(f"{'=' * 72}")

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
                print(f"Early stopping at epoch {epoch} (Best Val Acc: {best_val_acc * 100:.2f}%).")
                break

    elapsed = time.perf_counter() - t_start
    print(f"Finished {name} in {elapsed:.1f}s | Best Val Acc: {best_val_acc * 100:.2f}% | Saved -> {save_path}")
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    return model


@torch.no_grad()
def evaluate_on_waveforms(model: nn.Module, X_wave: np.ndarray, y_true: np.ndarray, mode: str, device: torch.device):
    model.eval()
    extractor = utils.extract_1d_features if mode == "1d" else utils.extract_2d_spectrogram
    feats = np.stack([extractor(sig) for sig in X_wave], axis=0)

    probs_list = []
    for i in range(0, len(feats), BATCH_SIZE):
        xb = torch.from_numpy(feats[i : i + BATCH_SIZE]).to(device)
        probs_list.append(torch.softmax(model(xb), dim=1).cpu().numpy())

    probs = np.concatenate(probs_list, axis=0)
    preds = np.argmax(probs, axis=1)

    return {
        "acc": float(accuracy_score(y_true, preds)),
        "auc": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
        "f1": float(f1_score(y_true, preds, average="macro")),
        "recall": float(recall_score(y_true, preds, average="macro")),
        "cm": confusion_matrix(y_true, preds).tolist(),
    }


def generate_and_verify_noisy_set(X_clean: np.ndarray, noise_type: str, snr_db: float, seed: int):
    """Generate noisy test set and verify average empirical SNR matches target SNR."""
    rng = np.random.default_rng(seed)
    X_noisy = np.stack([utils.add_radar_noise(sig, noise_type, snr_db, rng) for sig in X_clean], axis=0)
    emp_snrs = [utils.measure_empirical_snr_db(c, n) for c, n in zip(X_clean[:20], X_noisy[:20])]
    mean_snr = float(np.mean(emp_snrs))
    assert abs(mean_snr - snr_db) < 0.1, f"SNR verification failed for {noise_type} @ {snr_db} dB: got {mean_snr:.2f} dB"
    return X_noisy, mean_snr


def benchmark_latency(model: nn.Module, X_sample: np.ndarray, mode: str, device: torch.device, n_runs: int = 200):
    extractor = utils.extract_1d_features if mode == "1d" else utils.extract_2d_spectrogram
    model.eval()

    for i in range(10):
        f = extractor(X_sample[i % len(X_sample)])
        xb = torch.from_numpy(f).unsqueeze(0).to(device)
        with torch.no_grad():
            _ = model(xb)

    t0 = time.perf_counter()
    cached = []
    for i in range(n_runs):
        f = extractor(X_sample[i % len(X_sample)])
        cached.append(torch.from_numpy(f).unsqueeze(0).to(device))
    prep_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.no_grad():
        for xb in cached:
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
# PLOTTING HELPERS
# =============================================================================
def plot_snr_curves_4noises(exp_a: dict, out_path: Path):
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.2), sharex=True)
    snrs = SNR_LEVELS[::-1]
    styles = [
        ("1d", "1D TCN-Transf. (141K)", "o-", "#1E5AA8"),
        ("2d_lite", "2D Lite-CNN (134K)", "^-.", "#2F855A"),
        ("2d_resnet", "2D ResNet-18 (2.80M)", "s--", "#D95F02"),
    ]
    titles = ["AWGN (Seen 5–20 dB)", "Impulsive (Unseen)", "Pareto (Unseen)", "Multipath (Unseen)"]

    for col, (ntype, title) in enumerate(zip(NOISE_TYPES, titles)):
        for key, label, fmt, color in styles:
            accs = [exp_a[ntype][str(s)][key]["acc"] * 100 for s in snrs]
            aucs = [exp_a[ntype][str(s)][key]["auc"] for s in snrs]
            axes[0, col].plot(snrs, accs, fmt, color=color, linewidth=1.9, markersize=5, label=label)
            axes[1, col].plot(snrs, aucs, fmt, color=color, linewidth=1.9, markersize=5, label=label)

        axes[0, col].axvline(0, color="#999999", linestyle=":", linewidth=0.9)
        axes[0, col].set_title(title, fontsize=10, fontweight="bold")
        axes[0, col].set_ylim(28, 104)
        axes[0, col].grid(True, linestyle=":", alpha=0.6)
        if col == 0:
            axes[0, col].set_ylabel("Accuracy (%)")
        if col == 3:
            axes[0, col].legend(loc="lower right", fontsize=8)

        axes[1, col].axvline(0, color="#999999", linestyle=":", linewidth=0.9)
        axes[1, col].set_xlabel("SNR / SIR (dB)")
        axes[1, col].set_ylim(0.48, 1.03)
        axes[1, col].set_xticks(snrs)
        axes[1, col].grid(True, linestyle=":", alpha=0.6)
        if col == 0:
            axes[1, col].set_ylabel("Macro AUC-ROC")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_unseen_angle_bars(exp_b: dict, out_path: Path):
    conditions = ["clean", "awgn_0db", "impulsive_0db", "pareto_0db", "multipath_0db"]
    labels = ["Clean", "AWGN\n(0 dB)", "Impulsive\n(0 dB)", "Pareto\n(0 dB)", "Multipath\n(0 dB)"]

    x = np.arange(len(conditions))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    specs = [
        ("1d", "1D TCN-Transf. (141K)", "#1E5AA8"),
        ("2d_lite", "2D Lite-CNN (134K)", "#2F855A"),
        ("2d_resnet", "2D ResNet-18 (2.80M)", "#D95F02"),
    ]
    for i, (key, name, color) in enumerate(specs):
        vals = [exp_b[c][key]["acc"] * 100 for c in conditions]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=color)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Unseen-Angle Test Accuracy (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Experiment B: Unseen-Angle Generalization (Held-Out 45° & 135°, N = 390)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrices_0db(exp_a: dict, class_names: list[str], out_path: Path):
    # 2 rows (AWGN 0 dB, Multipath 0 dB) x 3 cols (1D, 2D Lite, 2D ResNet)
    rows_cfg = [("awgn", "AWGN 0 dB"), ("multipath", "Multipath 0 dB")]
    cols_cfg = [("1d", "1D TCN-Transf."), ("2d_lite", "2D Lite-CNN"), ("2d_resnet", "2D ResNet-18")]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0))
    for r, (nt, nt_lbl) in enumerate(rows_cfg):
        for c, (mkey, mlbl) in enumerate(cols_cfg):
            cm = np.array(exp_a[nt]["0.0"][mkey]["cm"])
            ax = axes[r, c]
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum(axis=1).max())
            ax.set_title(f"{nt_lbl} — {mlbl}", fontsize=10, fontweight="bold")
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
# MAIN EXECUTION
# =============================================================================
def main():
    set_seed(SEED)
    CKPT_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Expanded 3-Model, 4-Noise & Unseen-Angle Benchmark on device: {device}")

    data = np.load(DATASET_PATH, allow_pickle=True)
    X_train, y_train, meta_train = data["X_train"], data["y_train"], data["meta_train"]
    X_val, y_val, meta_val = data["X_val"], data["y_val"], data["meta_val"]
    X_test, y_test, meta_test = data["X_test"], data["y_test"], data["meta_test"]
    class_names = [str(c) for c in data["class_names"]]

    # -------------------------------------------------------------------------
    # VERIFICATION CHECK A: CHRONOLOGICAL SPLIT INTEGRITY
    # -------------------------------------------------------------------------
    print("\n[Verification A] Experiment A (Chronological Split across all 9 angles):")
    print(f"  Train: {X_train.shape}, class counts={np.bincount(y_train).tolist()}")
    print(f"  Val  : {X_val.shape},   class counts={np.bincount(y_val).tolist()}")
    print(f"  Test : {X_test.shape},  class counts={np.bincount(y_test).tolist()}")

    # Train all 3 models for Experiment A
    models_a = {}
    for key, label, mode, builder in MODEL_SPECS:
        set_seed(SEED)
        tr_loader = DataLoader(RadarDataset(X_train, y_train, mode, augment=TRAIN_AWGN_AUG, seed=SEED), batch_size=BATCH_SIZE, shuffle=True)
        va_loader = DataLoader(RadarDataset(X_val, y_val, mode, augment=False), batch_size=BATCH_SIZE, shuffle=False)
        model = builder(len(class_names)).to(device)
        ckpt_path = CKPT_DIR / f"model_{key}.pth"
        models_a[key] = train_model(model, tr_loader, va_loader, device, ckpt_path, f"[Exp A] {label}")

    # Evaluate Experiment A across Clean + 4 Noise Types x 6 SNRs
    exp_a = {"clean": {}, "awgn": {}, "impulsive": {}, "pareto": {}, "multipath": {}}
    print("\n" + "=" * 98)
    print("EXPERIMENT A: HELD-OUT CHRONOLOGICAL TEST SET (243 SAMPLES, 4 NOISES, 3 MODELS)")
    print("=" * 98)
    print(f"{'Condition':22s} | {'Meas SNR':>8s} | {'1D TCN-Tr':>11s} | {'2D Lite-CNN':>11s} | {'2D ResNet18':>11s}")
    print("-" * 98)

    for key, _, mode, _ in MODEL_SPECS:
        exp_a["clean"][key] = evaluate_on_waveforms(models_a[key], X_test, y_test, mode, device)
    print(
        f"{'Clean':22s} | {'   --   ':>8s} | "
        f"{exp_a['clean']['1d']['acc']*100:10.2f}% | "
        f"{exp_a['clean']['2d_lite']['acc']*100:10.2f}% | "
        f"{exp_a['clean']['2d_resnet']['acc']*100:10.2f}%"
    )

    for n_idx, ntype in enumerate(NOISE_TYPES):
        print("-" * 98)
        for s_idx, snr in enumerate(SNR_LEVELS):
            X_noisy, mean_snr = generate_and_verify_noisy_set(X_test, ntype, snr, seed=2000 + n_idx * 100 + s_idx)
            exp_a[ntype][str(snr)] = {}
            for key, _, mode, _ in MODEL_SPECS:
                exp_a[ntype][str(snr)][key] = evaluate_on_waveforms(models_a[key], X_noisy, y_test, mode, device)

            tag = f"{ntype.upper()} ({snr:+.0f} dB)"
            print(
                f"{tag:22s} | {mean_snr:+6.2f}dB | "
                f"{exp_a[ntype][str(snr)]['1d']['acc']*100:10.2f}% | "
                f"{exp_a[ntype][str(snr)]['2d_lite']['acc']*100:10.2f}% | "
                f"{exp_a[ntype][str(snr)]['2d_resnet']['acc']*100:10.2f}%"
            )

    # Efficiency benchmark for all 3 models
    eff = {}
    print("\n" + "=" * 88)
    print("COMPUTATIONAL EFFICIENCY BENCHMARK (SINGLE SAMPLE, END-TO-END, 200 RUNS)")
    print("=" * 88)
    print(f"{'Model':32s} | {'Params':>10s} | {'Preproc(ms)':>11s} | {'Infer(ms)':>10s} | {'Total(ms)':>10s}")
    print("-" * 88)
    for key, label, mode, _ in MODEL_SPECS:
        eff[key] = benchmark_latency(models_a[key], X_test, mode, device)
        print(
            f"{label:32s} | {eff[key]['params']:10,d} | "
            f"{eff[key]['preprocess_ms']:11.4f} | {eff[key]['inference_ms']:10.4f} | {eff[key]['total_ms']:10.4f}"
        )

    # -------------------------------------------------------------------------
    # EXPERIMENT B: UNSEEN-ANGLE GENERALIZATION (TRAIN 7 ANGLES -> TEST 45° & 135°)
    # -------------------------------------------------------------------------
    tr_ang = meta_train[:, 1].astype(str)
    va_ang = meta_val[:, 1].astype(str)

    seen_tr_mask = ~np.isin(tr_ang, UNSEEN_ANGLES)
    seen_va_mask = ~np.isin(va_ang, UNSEEN_ANGLES)
    unseen_te_mask = np.isin(tr_ang, UNSEEN_ANGLES)  # 2 unseen angles x 3 classes x 65 = 390 samples

    X_tr_b, y_tr_b = X_train[seen_tr_mask], y_train[seen_tr_mask]
    X_va_b, y_va_b = X_val[seen_va_mask], y_val[seen_va_mask]
    X_te_b, y_te_b = X_train[unseen_te_mask], y_train[unseen_te_mask]

    train_angles_set = sorted(set(tr_ang[seen_tr_mask]), key=float)
    test_angles_set = sorted(set(tr_ang[unseen_te_mask]), key=float)
    assert set(train_angles_set).isdisjoint(set(test_angles_set)), "ANGLE LEAKAGE DETECTED!"

    print("\n" + "=" * 88)
    print("[Verification B] Experiment B (Unseen-Angle Split — ZERO Angle Overlap Verified)")
    print(f"  Seen Train/Val Angles ({len(train_angles_set)}): {train_angles_set}")
    print(f"  Unseen Test Angles    ({len(test_angles_set)}): {test_angles_set}")
    print(f"  Train: {X_tr_b.shape} {np.bincount(y_tr_b).tolist()} | Val: {X_va_b.shape} {np.bincount(y_va_b).tolist()} | Unseen Test: {X_te_b.shape} {np.bincount(y_te_b).tolist()}")
    print("=" * 88)

    models_b = {}
    for key, label, mode, builder in MODEL_SPECS:
        set_seed(SEED)
        tr_loader = DataLoader(RadarDataset(X_tr_b, y_tr_b, mode, augment=TRAIN_AWGN_AUG, seed=SEED), batch_size=BATCH_SIZE, shuffle=True)
        va_loader = DataLoader(RadarDataset(X_va_b, y_va_b, mode, augment=False), batch_size=BATCH_SIZE, shuffle=False)
        model = builder(len(class_names)).to(device)
        ckpt_path = CKPT_DIR / f"model_{key}_unseen_angle.pth"
        models_b[key] = train_model(model, tr_loader, va_loader, device, ckpt_path, f"[Exp B Unseen] {label}")

    exp_b = {}
    print("\n" + "=" * 98)
    print(f"EXPERIMENT B: UNSEEN-ANGLE TEST SET ({UNSEEN_ANGLES} deg, N={len(y_te_b)})")
    print("=" * 98)
    print(f"{'Condition':22s} | {'Meas SNR':>8s} | {'1D TCN-Tr':>11s} | {'2D Lite-CNN':>11s} | {'2D ResNet18':>11s}")
    print("-" * 98)

    exp_b["clean"] = {}
    for key, _, mode, _ in MODEL_SPECS:
        exp_b["clean"][key] = evaluate_on_waveforms(models_b[key], X_te_b, y_te_b, mode, device)
    print(
        f"{'Clean (Unseen)':22s} | {'   --   ':>8s} | "
        f"{exp_b['clean']['1d']['acc']*100:10.2f}% | "
        f"{exp_b['clean']['2d_lite']['acc']*100:10.2f}% | "
        f"{exp_b['clean']['2d_resnet']['acc']*100:10.2f}%"
    )

    for n_idx, ntype in enumerate(NOISE_TYPES):
        X_noisy_b, mean_snr = generate_and_verify_noisy_set(X_te_b, ntype, 0.0, seed=5000 + n_idx * 100)
        ckey = f"{ntype}_0db"
        exp_b[ckey] = {}
        for key, _, mode, _ in MODEL_SPECS:
            exp_b[ckey][key] = evaluate_on_waveforms(models_b[key], X_noisy_b, y_te_b, mode, device)
        tag = f"{ntype.upper()} (0 dB)"
        print(
            f"{tag:22s} | {mean_snr:+6.2f}dB | "
            f"{exp_b[ckey]['1d']['acc']*100:10.2f}% | "
            f"{exp_b[ckey]['2d_lite']['acc']*100:10.2f}% | "
            f"{exp_b[ckey]['2d_resnet']['acc']*100:10.2f}%"
        )

    # Save all plots and combined JSON
    plot_snr_curves_4noises(exp_a, RESULTS_DIR / "snr_robustness_curves_4noises.png")
    plot_confusion_matrices_0db(exp_a, class_names, RESULTS_DIR / "confusion_matrices_0db_3models.png")
    plot_unseen_angle_bars(exp_b, RESULTS_DIR / "unseen_angle_comparison.png")

    full_summary = {
        "exp_a_chronological": exp_a,
        "efficiency": eff,
        "exp_b_unseen_angles": {
            "train_angles": train_angles_set,
            "unseen_test_angles": test_angles_set,
            "results": exp_b,
        },
    }
    out_json = RESULTS_DIR / "benchmark_summary_v2.json"
    with open(out_json, "w") as f:
        json.dump(full_summary, f, indent=2)

    print(f"\nSaved all v2 plots and JSON summary -> {out_json.resolve()}")


if __name__ == "__main__":
    main()