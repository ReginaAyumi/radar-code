import json
import time
from importlib import import_module
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

utils = import_module("2_radar_utils")

# =============================================================================
# PAGE CONFIGURATION & PATHS
# =============================================================================
st.set_page_config(
    page_title="60 GHz Radar Drone/Bird Classification Simulator",
    page_icon="📡",
    layout="wide",
)

DATASET_PATH = Path("radar_dataset.npz")
CKPT_1D_PATH = Path("checkpoints/model_1d.pth")
CKPT_2D_PATH = Path("checkpoints/model_2d.pth")
SUMMARY_JSON = Path("results/benchmark_summary.json")
SNR_PLOT_PATH = Path("results/snr_robustness_curves.png")
CM_PLOT_PATH = Path("results/confusion_matrices_0db.png")

NOISE_OPTIONS = {
    "Clean (No Noise)": "clean",
    "AWGN (White Gaussian)": "awgn",
    "Impulsive Noise (Unseen)": "impulsive",
    "Pareto Noise (Unseen Heavy-Tailed)": "pareto",
}


# =============================================================================
# CACHED LOADERS (DATASET & MODELS)
# =============================================================================
@st.cache_data
def load_test_dataset(path: Path):
    data = np.load(path, allow_pickle=True)
    return {
        "X_test": data["X_test"],
        "y_test": data["y_test"],
        "meta_test": data["meta_test"],
        "class_names": [str(c) for c in data["class_names"]],
    }


@st.cache_resource
def load_models(ckpt_1d: Path, ckpt_2d: Path, num_classes: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_1d = utils.MultiScaleTCNTransformer1D(in_channels=4, num_classes=num_classes).to(device)
    model_2d = utils.SpectrogramResNet18(in_channels=1, num_classes=num_classes, base_width=32).to(device)

    model_1d.load_state_dict(torch.load(ckpt_1d, map_location=device, weights_only=True))
    model_2d.load_state_dict(torch.load(ckpt_2d, map_location=device, weights_only=True))
    model_1d.eval()
    model_2d.eval()

    # Warm-up passes to stabilize single-sample latency measurements
    with torch.no_grad():
        _ = model_1d(torch.zeros(1, 4, 128, device=device))
        _ = model_2d(torch.zeros(1, 1, 64, 25, device=device))

    return model_1d, model_2d, device


# =============================================================================
# SINGLE-SAMPLE INFERENCE WITH END-TO-END LATENCY BREAKDOWN
# =============================================================================
@torch.no_grad()
def run_inference(model: torch.nn.Module, sig_complex: np.ndarray, mode: str, device: torch.device):
    extractor = utils.extract_1d_features if mode == "1d" else utils.extract_2d_spectrogram

    t0 = time.perf_counter()
    feat = extractor(sig_complex)
    xb = torch.from_numpy(feat).unsqueeze(0).to(device)
    preproc_ms = (time.perf_counter() - t0) * 1000.0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    logits = model(xb)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t1) * 1000.0

    pred_idx = int(np.argmax(probs))
    return {
        "feat": feat,
        "probs": probs,
        "pred_idx": pred_idx,
        "confidence": float(probs[pred_idx]),
        "preproc_ms": preproc_ms,
        "infer_ms": infer_ms,
        "total_ms": preproc_ms + infer_ms,
    }


# =============================================================================
# PLOTTING HELPERS
# =============================================================================
def plot_probability_bars(probs: np.ndarray, class_names: list[str], true_idx: int, pred_idx: int):
    fig, ax = plt.subplots(figsize=(5.0, 2.2))
    y_pos = np.arange(len(class_names))
    colors = []
    for i in range(len(class_names)):
        if i == pred_idx and i == true_idx:
            colors.append("#2E7D32")  # Correct prediction (green)
        elif i == pred_idx and i != true_idx:
            colors.append("#C62828")  # Wrong prediction (red)
        elif i == true_idx:
            colors.append("#1565C0")  # Ground truth (blue)
        else:
            colors.append("#B0BEC5")  # Neutral (gray)

    bars = ax.barh(y_pos, probs * 100.0, color=colors, height=0.55)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Class Probability (%)", fontsize=8.5)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, p in zip(bars, probs * 100.0):
        ax.text(p + 1.8, bar.get_y() + bar.get_height() / 2, f"{p:.1f}%", va="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    return fig


def plot_1d_comparison(sig_clean: np.ndarray, sig_noisy: np.ndarray, feat_1d: np.ndarray, show_all_channels: bool):
    if not show_all_channels:
        fig, axes = plt.subplots(2, 1, figsize=(6.2, 4.4), sharex=True)
        rms_c = np.sqrt(np.mean(np.abs(sig_clean) ** 2)) + 1e-8
        rms_n = np.sqrt(np.mean(np.abs(sig_noisy) ** 2)) + 1e-8

        axes[0].plot(np.abs(sig_clean) / rms_c, label="Clean", linewidth=1.6, color="#1565C0")
        axes[0].plot(np.abs(sig_noisy) / rms_n, label="Noisy Input", linewidth=1.2, alpha=0.8, color="#EF6C00")
        axes[0].set_title("1D Normalized Amplitude (Slow-Time)", fontsize=10)
        axes[0].set_ylabel("Amplitude")
        axes[0].grid(True, linestyle=":", alpha=0.6)
        axes[0].legend(fontsize=8.5, loc="upper right")

        axes[1].plot(np.angle(sig_clean) / np.pi, label="Clean", linewidth=1.3, color="#1565C0")
        axes[1].plot(np.angle(sig_noisy) / np.pi, label="Noisy Input", linewidth=1.1, alpha=0.75, color="#EF6C00")
        axes[1].set_title("1D Instantaneous Phase (Normalized to [-1, 1])", fontsize=10)
        axes[1].set_xlabel("Slow-Time Step (L = 128)")
        axes[1].set_ylabel("Phase / pi")
        axes[1].grid(True, linestyle=":", alpha=0.6)
    else:
        ch_titles = [
            "Ch 0: Normalized Amplitude",
            "Ch 1: Instantaneous Phase ([-1, 1])",
            "Ch 2: Local Sliding Skewness (arcsinh)",
            "Ch 3: Local Sliding Excess Kurtosis (arcsinh)",
        ]
        ch_colors = ["#1565C0", "#2E7D32", "#6A1B9A", "#D84315"]
        fig, axes = plt.subplots(4, 1, figsize=(6.2, 5.6), sharex=True)
        for i in range(4):
            axes[i].plot(feat_1d[i], color=ch_colors[i], linewidth=1.3)
            axes[i].set_title(ch_titles[i], fontsize=9.5)
            axes[i].grid(True, linestyle=":", alpha=0.6)
        axes[-1].set_xlabel("Slow-Time Step (L = 128)")

    plt.tight_layout()
    return fig


def plot_2d_comparison(sig_clean: np.ndarray, sig_noisy: np.ndarray, noise_label: str):
    spec_clean = utils.extract_2d_spectrogram(sig_clean, return_raw_db=True)
    spec_noisy = utils.extract_2d_spectrogram(sig_noisy, return_raw_db=True)

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 4.4), sharey=True)
    panels = [
        ("Clean Reference Spectrogram", spec_clean),
        (f"Noisy Input ({noise_label})", spec_noisy),
    ]
    for ax, (title, spec) in zip(axes, panels):
        vmin = float(np.percentile(spec, 5))
        vmax = float(np.percentile(spec, 99.5))
        im = ax.imshow(spec, aspect="auto", origin="lower", cmap="jet", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Time Window (25)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Power (dB)")

    axes[0].set_ylabel("Doppler Frequency Bin (64)")
    plt.tight_layout()
    return fig


# =============================================================================
# MAIN APPLICATION
# =============================================================================
def main():
    st.title("📡 60 GHz mmWave Radar Target Classification Simulator")
    st.caption(
        "Interactive System Implementation Demo — 1D Multi-Scale TCN-Transformer vs. "
        "2D Micro-Doppler Spectrogram ResNet-18 under Noisy Conditions"
    )

    # Verify required artifacts exist
    missing = [p for p in [DATASET_PATH, CKPT_1D_PATH, CKPT_2D_PATH] if not p.exists()]
    if missing:
        st.error(
            "Missing required files: "
            + ", ".join(f"`{p}`" for p in missing)
            + ". Please run `1_prepare_data.py` and `3_train_eval.py` first."
        )
        st.stop()

    dataset = load_test_dataset(DATASET_PATH)
    X_test = dataset["X_test"]
    y_test = dataset["y_test"]
    meta_test = dataset["meta_test"]
    class_names = dataset["class_names"]

    model_1d, model_2d, device = load_models(CKPT_1D_PATH, CKPT_2D_PATH, len(class_names))

    # -------------------------------------------------------------------------
    # SIDEBAR CONTROLS
    # -------------------------------------------------------------------------
    st.sidebar.header("1. Target Signal Selection")
    selected_class = st.sidebar.selectbox("Ground-Truth Target Class", class_names, index=2)
    cls_idx = class_names.index(selected_class)

    # Filter test indices by selected class & azimuth angle
    cls_mask = y_test == cls_idx
    avail_angles = sorted(set(str(a) for a in meta_test[cls_mask, 1]), key=float)
    selected_angle = st.sidebar.selectbox(
        "Azimuth Angle (degrees)", avail_angles, format_func=lambda a: f"{a}°"
    )

    matching_indices = np.where((y_test == cls_idx) & (meta_test[:, 1].astype(str) == selected_angle))[0]
    win_choice = st.sidebar.slider(
        "Held-Out Test Window Index",
        min_value=0,
        max_value=len(matching_indices) - 1,
        value=0,
    )
    sample_idx = int(matching_indices[win_choice])
    source_fname = str(meta_test[sample_idx, 0])

    st.sidebar.divider()
    st.sidebar.header("2. Noise Channel Simulation")
    noise_display = st.sidebar.selectbox("Noise Type", list(NOISE_OPTIONS.keys()), index=1)
    noise_type = NOISE_OPTIONS[noise_display]

    if noise_type == "clean":
        snr_db = None
        st.sidebar.info("Clean test waveform selected (no artificial noise injected).")
    else:
        snr_db = float(st.sidebar.slider("Signal-to-Noise Ratio (SNR, dB)", -10, 20, 0, step=1))

    if "noise_seed" not in st.session_state:
        st.session_state["noise_seed"] = 42

    col_s1, col_s2 = st.sidebar.columns([1.2, 1.0])
    with col_s1:
        seed_val = st.number_input("Noise Seed", min_value=0, max_value=99999, value=st.session_state["noise_seed"], step=1)
        st.session_state["noise_seed"] = int(seed_val)
    with col_s2:
        st.write("")
        st.write("")
        if st.button("🎲 Resample", use_container_width=True):
            st.session_state["noise_seed"] = int(np.random.randint(0, 99999))
            st.rerun()

    st.sidebar.divider()
    st.sidebar.header("3. System Specifications")
    st.sidebar.markdown(
        f"- **Inference Device:** `{device}`\n"
        f"- **1D Model Params:** `{utils.count_parameters(model_1d):,}`\n"
        f"- **2D Model Params:** `{utils.count_parameters(model_2d):,}`\n"
        f"- **Source File:** `{source_fname}`"
    )

    # -------------------------------------------------------------------------
    # GENERATE IDENTICAL NOISY WAVEFORM & RUN BOTH MODELS
    # -------------------------------------------------------------------------
    sig_clean = X_test[sample_idx]
    rng = np.random.default_rng(st.session_state["noise_seed"])
    sig_noisy = utils.add_radar_noise(sig_clean, noise_type, snr_db, rng)

    res_1d = run_inference(model_1d, sig_noisy, "1d", device)
    res_2d = run_inference(model_2d, sig_noisy, "2d", device)

    noise_tag = "Clean" if noise_type == "clean" else f"{noise_type.upper()} @ {snr_db:+.0f} dB"

    # -------------------------------------------------------------------------
    # MAIN TABS
    # -------------------------------------------------------------------------
    tab_live, tab_bench = st.tabs(["🎯 Live Interactive Simulator", "📊 Full Benchmark Dashboard"])

    with tab_live:
        # Context summary strip
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ground-Truth Target", selected_class)
        m2.metric("Azimuth Angle", f"{selected_angle}°")
        m3.metric("Active Noise Channel", noise_tag)
        m4.metric("Slow-Time Window", f"L = {len(sig_clean)} (Test #{sample_idx})")

        st.divider()

        # Side-by-side prediction cards
        col_1d, col_2d = st.columns(2, gap="large")

        with col_1d:
            st.subheader("1D Representation — Multi-Scale TCN-Transformer")
            pred_name_1d = class_names[res_1d["pred_idx"]]
            is_correct_1d = res_1d["pred_idx"] == cls_idx

            if is_correct_1d:
                st.success(f"✅ **Predicted: {pred_name_1d}** (Confidence: {res_1d['confidence'] * 100:.2f}%)")
            else:
                st.error(
                    f"❌ **Predicted: {pred_name_1d}** (Confidence: {res_1d['confidence'] * 100:.2f}%) "
                    f"— True: {selected_class}"
                )

            c1, c2, c3 = st.columns(3)
            c1.metric("Preproc (1D Stats)", f"{res_1d['preproc_ms']:.2f} ms")
            c2.metric("Model Inference", f"{res_1d['infer_ms']:.2f} ms")
            c3.metric("Total Latency", f"{res_1d['total_ms']:.2f} ms")

            fig_p1 = plot_probability_bars(res_1d["probs"], class_names, cls_idx, res_1d["pred_idx"])
            st.pyplot(fig_p1, use_container_width=True)
            plt.close(fig_p1)

        with col_2d:
            st.subheader("2D Representation — Spectrogram ResNet-18")
            pred_name_2d = class_names[res_2d["pred_idx"]]
            is_correct_2d = res_2d["pred_idx"] == cls_idx

            if is_correct_2d:
                st.success(f"✅ **Predicted: {pred_name_2d}** (Confidence: {res_2d['confidence'] * 100:.2f}%)")
            else:
                st.error(
                    f"❌ **Predicted: {pred_name_2d}** (Confidence: {res_2d['confidence'] * 100:.2f}%) "
                    f"— True: {selected_class}"
                )

            c1, c2, c3 = st.columns(3)
            c1.metric("Preproc (STFT)", f"{res_2d['preproc_ms']:.2f} ms")
            c2.metric("Model Inference", f"{res_2d['infer_ms']:.2f} ms")
            c3.metric("Total Latency", f"{res_2d['total_ms']:.2f} ms")

            fig_p2 = plot_probability_bars(res_2d["probs"], class_names, cls_idx, res_2d["pred_idx"])
            st.pyplot(fig_p2, use_container_width=True)
            plt.close(fig_p2)

        st.divider()

        # Side-by-side signal visualizations
        st.subheader("Signal & Feature Representation Comparison")
        vis_col1, vis_col2 = st.columns(2, gap="large")

        with vis_col1:
            show_4ch = st.checkbox("Show all 4 extracted 1D input channels (Amp, Phase, Skew, Kurt)", value=False)
            fig_1d = plot_1d_comparison(sig_clean, sig_noisy, res_1d["feat"], show_4ch)
            st.pyplot(fig_1d, use_container_width=True)
            plt.close(fig_1d)

        with vis_col2:
            st.caption("Two-sided complex STFT (nperseg=32, noverlap=28, nfft=64) in dB scale")
            fig_2d = plot_2d_comparison(sig_clean, sig_noisy, noise_tag)
            st.pyplot(fig_2d, use_container_width=True)
            plt.close(fig_2d)

    with tab_bench:
        st.subheader("Held-Out Test Set Benchmark Summary (243 Samples)")

        if SUMMARY_JSON.exists():
            with open(SUMMARY_JSON, "r") as f:
                summary = json.load(f)

            # Efficiency table
            eff = summary["efficiency"]
            eff_df = pd.DataFrame([
                {
                    "Model": "1D Multi-Scale TCN-Transformer",
                    "Parameters": f"{eff['1d']['params']:,}",
                    "Preprocess (ms)": eff["1d"]["preprocess_ms"],
                    "Inference (ms)": eff["1d"]["inference_ms"],
                    "Total Latency (ms)": eff["1d"]["total_ms"],
                },
                {
                    "Model": "2D Spectrogram ResNet-18",
                    "Parameters": f"{eff['2d']['params']:,}",
                    "Preprocess (ms)": eff["2d"]["preprocess_ms"],
                    "Inference (ms)": eff["2d"]["inference_ms"],
                    "Total Latency (ms)": eff["2d"]["total_ms"],
                },
            ])
            st.markdown("#### Computational Efficiency Comparison (Single Sample)")
            st.dataframe(eff_df, use_container_width=True, hide_index=True)

            # Accuracy & AUC summary table across conditions
            rows = [{
                "Noise Condition": "Clean",
                "1D Acc (%)": round(summary["clean"]["1d"]["acc"] * 100, 2),
                "2D Acc (%)": round(summary["clean"]["2d"]["acc"] * 100, 2),
                "1D Macro AUC": round(summary["clean"]["1d"]["auc"], 4),
                "2D Macro AUC": round(summary["clean"]["2d"]["auc"], 4),
            }]
            for ntype in ["awgn", "impulsive", "pareto"]:
                for snr_key in ["20.0", "10.0", "5.0", "0.0", "-5.0", "-10.0"]:
                    if snr_key in summary[ntype]:
                        d1 = summary[ntype][snr_key]["1d"]
                        d2 = summary[ntype][snr_key]["2d"]
                        rows.append({
                            "Noise Condition": f"{ntype.upper()} ({float(snr_key):+.0f} dB)",
                            "1D Acc (%)": round(d1["acc"] * 100, 2),
                            "2D Acc (%)": round(d2["acc"] * 100, 2),
                            "1D Macro AUC": round(d1["auc"], 4),
                            "2D Macro AUC": round(d2["auc"], 4),
                        })
            st.markdown("#### Quantitative Robustness Across SNR Levels")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.warning("`results/benchmark_summary.json` not found. Run `3_train_eval.py` to populate this dashboard.")

        if SNR_PLOT_PATH.exists():
            st.markdown("#### Accuracy & Macro AUC-ROC vs. SNR Curves")
            st.image(str(SNR_PLOT_PATH), use_container_width=True)

        if CM_PLOT_PATH.exists():
            st.markdown("#### Confusion Matrices at 0 dB SNR (AWGN & Pareto)")
            st.image(str(CM_PLOT_PATH), use_container_width=True)


if __name__ == "__main__":
    main()