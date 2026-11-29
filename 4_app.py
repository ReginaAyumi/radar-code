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
# PAGE CONFIGURATION & ARTIFACT PATHS
# =============================================================================
st.set_page_config(
    page_title="60 GHz Radar Drone/Bird Classification Simulator (v2)",
    page_icon="📡",
    layout="wide",
)

DATASET_PATH = Path("radar_dataset.npz")
CKPT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")

SUMMARY_V2_JSON = RESULTS_DIR / "benchmark_summary_v2.json"
PLOT_SNR_4NOISES = RESULTS_DIR / "snr_robustness_curves_4noises.png"
PLOT_CM_3MODELS = RESULTS_DIR / "confusion_matrices_0db_3models.png"
PLOT_UNSEEN_BARS = RESULTS_DIR / "unseen_angle_comparison.png"
PLOT_NOISE_VERIFY = RESULTS_DIR / "verify_step2_noises_and_features.png"

UNSEEN_ANGLES = ["45", "135"]

NOISE_OPTIONS = {
    "Clean (No Noise)": "clean",
    "AWGN (White Gaussian)": "awgn",
    "Impulsive Noise (Unseen)": "impulsive",
    "Pareto Noise (Unseen Heavy-Tailed)": "pareto",
    "Multipath Interference (Unseen)": "multipath",
}

MODEL_META = [
    ("1d", "1D Multi-Scale TCN-Transformer", "1d", "1D Stats"),
    ("2d_lite", "2D Lite-CNN (Param-Matched)", "2d", "2D STFT"),
    ("2d_resnet", "2D Spectrogram ResNet-18", "2d", "2D STFT"),
]


# =============================================================================
# CACHED LOADERS
# =============================================================================
@st.cache_data
def load_dataset(path: Path):
    data = np.load(path, allow_pickle=True)
    X_train, y_train, meta_train = data["X_train"], data["y_train"], data["meta_train"]
    X_test, y_test, meta_test = data["X_test"], data["y_test"], data["meta_test"]
    class_names = [str(c) for c in data["class_names"]]

    # Experiment B unseen-angle pool (45 deg & 135 deg from X_train, matching 3_train_eval.py)
    unseen_mask = np.isin(meta_train[:, 1].astype(str), UNSEEN_ANGLES)
    return {
        "exp_a": {"X": X_test, "y": y_test, "meta": meta_test},
        "exp_b": {
            "X": X_train[unseen_mask],
            "y": y_train[unseen_mask],
            "meta": meta_train[unseen_mask],
        },
        "class_names": class_names,
    }


@st.cache_resource
def load_models(exp_key: str, num_classes: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    suffix = "" if exp_key == "exp_a" else "_unseen_angle"

    models = {
        "1d": utils.MultiScaleTCNTransformer1D(in_channels=4, num_classes=num_classes).to(device),
        "2d_lite": utils.SpectrogramLiteCNN2D(in_channels=1, num_classes=num_classes).to(device),
        "2d_resnet": utils.SpectrogramResNet18(in_channels=1, num_classes=num_classes, base_width=32).to(device),
    }

    for key, model in models.items():
        ckpt_path = CKPT_DIR / f"model_{key}{suffix}.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.eval()

    # Warm-up passes to stabilize latency measurements
    with torch.no_grad():
        _ = models["1d"](torch.zeros(1, 4, 128, device=device))
        _ = models["2d_lite"](torch.zeros(1, 1, 64, 25, device=device))
        _ = models["2d_resnet"](torch.zeros(1, 1, 64, 25, device=device))

    return models, device


# =============================================================================
# SINGLE-SAMPLE INFERENCE WITH LATENCY BREAKDOWN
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
    fig, ax = plt.subplots(figsize=(4.2, 2.0))
    y_pos = np.arange(len(class_names))
    colors = []
    for i in range(len(class_names)):
        if i == pred_idx and i == true_idx:
            colors.append("#2E7D32")  # Correct (green)
        elif i == pred_idx and i != true_idx:
            colors.append("#C62828")  # Incorrect (red)
        elif i == true_idx:
            colors.append("#1565C0")  # Ground truth (blue)
        else:
            colors.append("#B0BEC5")  # Neutral (gray)

    bars = ax.barh(y_pos, probs * 100.0, color=colors, height=0.55)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(class_names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xlabel("Probability (%)", fontsize=8)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, p in zip(bars, probs * 100.0):
        ax.text(p + 2.0, bar.get_y() + bar.get_height() / 2, f"{p:.1f}%", va="center", fontsize=8, fontweight="bold")

    plt.tight_layout()
    return fig


def plot_1d_comparison(sig_clean: np.ndarray, sig_noisy: np.ndarray, feat_1d: np.ndarray, show_all_channels: bool):
    if not show_all_channels:
        fig, axes = plt.subplots(2, 1, figsize=(6.2, 4.3), sharex=True)
        rms_c = np.sqrt(np.mean(np.abs(sig_clean) ** 2)) + 1e-8
        rms_n = np.sqrt(np.mean(np.abs(sig_noisy) ** 2)) + 1e-8

        axes[0].plot(np.abs(sig_clean) / rms_c, label="Clean", linewidth=1.6, color="#1565C0")
        axes[0].plot(np.abs(sig_noisy) / rms_n, label="Noisy Input", linewidth=1.2, alpha=0.8, color="#EF6C00")
        axes[0].set_title("1D Normalized Amplitude (Slow-Time)", fontsize=9.8)
        axes[0].set_ylabel("Amplitude")
        axes[0].grid(True, linestyle=":", alpha=0.6)
        axes[0].legend(fontsize=8.2, loc="upper right")

        axes[1].plot(np.angle(sig_clean) / np.pi, label="Clean", linewidth=1.3, color="#1565C0")
        axes[1].plot(np.angle(sig_noisy) / np.pi, label="Noisy Input", linewidth=1.1, alpha=0.75, color="#EF6C00")
        axes[1].set_title("1D Instantaneous Phase (Normalized to [-1, 1])", fontsize=9.8)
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
        fig, axes = plt.subplots(4, 1, figsize=(6.2, 5.5), sharex=True)
        for i in range(4):
            axes[i].plot(feat_1d[i], color=ch_colors[i], linewidth=1.3)
            axes[i].set_title(ch_titles[i], fontsize=9.2)
            axes[i].grid(True, linestyle=":", alpha=0.6)
        axes[-1].set_xlabel("Slow-Time Step (L = 128)")

    plt.tight_layout()
    return fig


def plot_2d_comparison(sig_clean: np.ndarray, sig_noisy: np.ndarray, noise_label: str):
    spec_clean = utils.extract_2d_spectrogram(sig_clean, return_raw_db=True)
    spec_noisy = utils.extract_2d_spectrogram(sig_noisy, return_raw_db=True)

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 4.3), sharey=True)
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
        "Comparative Deep Learning System — 1D Multi-Scale TCN-Transformer vs. "
        "2D Lite-CNN (Parameter-Matched) vs. 2D Spectrogram ResNet-18"
    )

    if not DATASET_PATH.exists():
        st.error(f"Missing `{DATASET_PATH}`. Please run `1_prepare_data.py` first.")
        st.stop()

    dataset = load_dataset(DATASET_PATH)
    class_names = dataset["class_names"]

    # -------------------------------------------------------------------------
    # SIDEBAR CONTROLS
    # -------------------------------------------------------------------------
    st.sidebar.header("1. Experiment Protocol")
    exp_label = st.sidebar.radio(
        "Evaluation Split",
        [
            "Experiment A: Chronological (9 Seen Angles)",
            "Experiment B: Unseen Angles (45° & 135°)",
        ],
        index=0,
    )
    exp_key = "exp_a" if exp_label.startswith("Experiment A") else "exp_b"

    try:
        models, device = load_models(exp_key, len(class_names))
    except FileNotFoundError as e:
        st.error(f"{e}. Please run `3_train_eval.py` first.")
        st.stop()

    pool = dataset[exp_key]
    X_pool, y_pool, meta_pool = pool["X"], pool["y"], pool["meta"]

    st.sidebar.divider()
    st.sidebar.header("2. Target Signal Selection")
    selected_class = st.sidebar.selectbox("Ground-Truth Target Class", class_names, index=2)
    cls_idx = class_names.index(selected_class)

    cls_mask = y_pool == cls_idx
    avail_angles = sorted(set(str(a) for a in meta_pool[cls_mask, 1]), key=float)
    selected_angle = st.sidebar.selectbox(
        "Azimuth Angle (degrees)", avail_angles, format_func=lambda a: f"{a}°"
    )

    matching_indices = np.where((y_pool == cls_idx) & (meta_pool[:, 1].astype(str) == selected_angle))[0]
    win_choice = st.sidebar.slider(
        "Held-Out Window Index",
        min_value=0,
        max_value=len(matching_indices) - 1,
        value=0,
    )
    sample_idx = int(matching_indices[win_choice])
    source_fname = str(meta_pool[sample_idx, 0])

    st.sidebar.divider()
    st.sidebar.header("3. Noise Channel Simulation")
    noise_display = st.sidebar.selectbox("Noise / Interference Type", list(NOISE_OPTIONS.keys()), index=1)
    noise_type = NOISE_OPTIONS[noise_display]

    if noise_type == "clean":
        snr_db = None
        st.sidebar.info("Clean radar waveform selected (no artificial interference).")
    else:
        snr_db = float(st.sidebar.slider("Target SNR / SIR (dB)", -10, 20, 0, step=1))

    if "noise_seed" not in st.session_state:
        st.session_state["noise_seed"] = 42

    c_seed, c_btn = st.sidebar.columns([1.2, 1.0])
    with c_seed:
        seed_val = st.number_input("Noise Seed", min_value=0, max_value=99999, value=st.session_state["noise_seed"], step=1)
        st.session_state["noise_seed"] = int(seed_val)
    with c_btn:
        st.write("")
        st.write("")
        if st.button("🎲 Resample", use_container_width=True):
            st.session_state["noise_seed"] = int(np.random.randint(0, 99999))
            st.rerun()

    st.sidebar.divider()
    st.sidebar.header("4. System Specifications")
    st.sidebar.markdown(
        f"- **Device:** `{device}`\n"
        f"- **1D TCN-Transf.:** `{utils.count_parameters(models['1d']):,}` params\n"
        f"- **2D Lite-CNN:** `{utils.count_parameters(models['2d_lite']):,}` params\n"
        f"- **2D ResNet-18:** `{utils.count_parameters(models['2d_resnet']):,}` params\n"
        f"- **Source File:** `{source_fname}`"
    )

    # -------------------------------------------------------------------------
    # INJECT IDENTICAL COMPLEX NOISE & RUN ALL 3 MODELS
    # -------------------------------------------------------------------------
    sig_clean = X_pool[sample_idx]
    rng = np.random.default_rng(st.session_state["noise_seed"])
    sig_noisy = utils.add_radar_noise(sig_clean, noise_type, snr_db, rng)

    meas_snr_str = "Clean (∞ dB)" if noise_type == "clean" else f"{utils.measure_empirical_snr_db(sig_clean, sig_noisy):+.2f} dB"
    noise_tag = "Clean" if noise_type == "clean" else f"{noise_type.upper()} @ {snr_db:+.0f} dB"

    results_live = {
        key: run_inference(models[key], sig_noisy, mode, device)
        for key, _, mode, _ in MODEL_META
    }

    # -------------------------------------------------------------------------
    # MAIN TABS
    # -------------------------------------------------------------------------
    tab_live, tab_bench = st.tabs(["🎯 Live Interactive Simulator (3 Models)", "📊 Full Benchmark Dashboard (v2)"])

    with tab_live:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Ground-Truth Class", selected_class)
        m2.metric("Azimuth Angle", f"{selected_angle}°")
        m3.metric("Active Protocol", "Exp A (Seen)" if exp_key == "exp_a" else "Exp B (Unseen)")
        m4.metric("Noise Channel", noise_tag)
        m5.metric("Verified SNR / SIR", meas_snr_str)

        st.divider()

        # 3-column side-by-side prediction cards
        cols = st.columns(3, gap="medium")
        for col, (key, title, _, prep_lbl) in zip(cols, MODEL_META):
            res = results_live[key]
            pred_name = class_names[res["pred_idx"]]
            is_correct = res["pred_idx"] == cls_idx

            with col:
                st.subheader(title)
                if is_correct:
                    st.success(f"✅ **{pred_name}** ({res['confidence'] * 100:.2f}%)")
                else:
                    st.error(f"❌ **{pred_name}** ({res['confidence'] * 100:.2f}%) — True: {selected_class}")

                mc1, mc2, mc3 = st.columns(3)
                mc1.metric(prep_lbl, f"{res['preproc_ms']:.2f} ms")
                mc2.metric("Infer", f"{res['infer_ms']:.2f} ms")
                mc3.metric("Total", f"{res['total_ms']:.2f} ms")

                fig_p = plot_probability_bars(res["probs"], class_names, cls_idx, res["pred_idx"])
                st.pyplot(fig_p, use_container_width=True)
                plt.close(fig_p)

        st.divider()

        # Signal & Spectrogram Visualizations
        st.subheader("Signal & Time-Frequency Representation Comparison")
        vcol1, vcol2 = st.columns(2, gap="large")
        with vcol1:
            show_4ch = st.checkbox("Show all 4 extracted 1D input channels (Amp, Phase, Skew, Kurt)", value=False)
            fig_1d = plot_1d_comparison(sig_clean, sig_noisy, results_live["1d"]["feat"], show_4ch)
            st.pyplot(fig_1d, use_container_width=True)
            plt.close(fig_1d)

        with vcol2:
            st.caption("Two-sided complex STFT (nperseg=32, noverlap=28, nfft=64) in dB scale")
            fig_2d = plot_2d_comparison(sig_clean, sig_noisy, noise_tag)
            st.pyplot(fig_2d, use_container_width=True)
            plt.close(fig_2d)

    with tab_bench:
        st.subheader("Full Benchmark Results — 3 Models, 4 Noise Channels & Unseen Angles")

        if SUMMARY_V2_JSON.exists():
            with open(SUMMARY_V2_JSON, "r") as f:
                summary = json.load(f)

            # 1. Efficiency Table
            eff = summary["efficiency"]
            eff_df = pd.DataFrame([
                {
                    "Model": title,
                    "Parameters": f"{eff[key]['params']:,}",
                    "Preproc (ms)": eff[key]["preprocess_ms"],
                    "Inference (ms)": eff[key]["inference_ms"],
                    "Total Latency (ms)": eff[key]["total_ms"],
                    "Throughput (FPS)": round(1000.0 / eff[key]["total_ms"], 1),
                }
                for key, title, _, _ in MODEL_META
            ])
            st.markdown("#### 1. Computational Efficiency (Single Sample, 200 Runs)")
            st.dataframe(eff_df, use_container_width=True, hide_index=True)

            # 2. Experiment A Table
            exp_a = summary["exp_a_chronological"]
            rows_a = [{
                "Condition": "Clean",
                "1D TCN-Tr Acc (%)": round(exp_a["clean"]["1d"]["acc"] * 100, 2),
                "2D Lite-CNN Acc (%)": round(exp_a["clean"]["2d_lite"]["acc"] * 100, 2),
                "2D ResNet-18 Acc (%)": round(exp_a["clean"]["2d_resnet"]["acc"] * 100, 2),
            }]
            for ntype in ["awgn", "impulsive", "pareto", "multipath"]:
                for snr_s in ["20.0", "10.0", "5.0", "0.0", "-5.0", "-10.0"]:
                    if snr_s in exp_a[ntype]:
                        d = exp_a[ntype][snr_s]
                        rows_a.append({
                            "Condition": f"{ntype.upper()} ({float(snr_s):+.0f} dB)",
                            "1D TCN-Tr Acc (%)": round(d["1d"]["acc"] * 100, 2),
                            "2D Lite-CNN Acc (%)": round(d["2d_lite"]["acc"] * 100, 2),
                            "2D ResNet-18 Acc (%)": round(d["2d_resnet"]["acc"] * 100, 2),
                        })
            st.markdown("#### 2. Experiment A: Chronological Held-Out Test Set (243 Samples)")
            st.dataframe(pd.DataFrame(rows_a), use_container_width=True, hide_index=True)

            # 3. Experiment B Table
            exp_b = summary["exp_b_unseen_angles"]["results"]
            rows_b = []
            for ckey, clbl in [
                ("clean", "Clean (Unseen 45° & 135°)"),
                ("awgn_0db", "AWGN (0 dB)"),
                ("impulsive_0db", "Impulsive (0 dB)"),
                ("pareto_0db", "Pareto (0 dB)"),
                ("multipath_0db", "Multipath (0 dB)"),
            ]:
                d = exp_b[ckey]
                rows_b.append({
                    "Condition": clbl,
                    "1D TCN-Tr Acc (%)": round(d["1d"]["acc"] * 100, 2),
                    "2D Lite-CNN Acc (%)": round(d["2d_lite"]["acc"] * 100, 2),
                    "2D ResNet-18 Acc (%)": round(d["2d_resnet"]["acc"] * 100, 2),
                })
            st.markdown("#### 3. Experiment B: Unseen-Angle Generalization (45° & 135°, N = 390)")
            st.dataframe(pd.DataFrame(rows_b), use_container_width=True, hide_index=True)
        else:
            st.warning(f"`{SUMMARY_V2_JSON}` not found. Run `3_train_eval.py` to populate this dashboard.")

        # Saved Figures
        for heading, path in [
            ("Accuracy & Macro AUC-ROC vs. SNR (4 Noise Channels, 3 Models)", PLOT_SNR_4NOISES),
            ("Experiment B: Unseen-Angle Generalization Comparison", PLOT_UNSEEN_BARS),
            ("Confusion Matrices at 0 dB (AWGN & Multipath)", PLOT_CM_3MODELS),
            ("Step 2 Verification: All 4 Noise Channels on 1D & 2D Representations", PLOT_NOISE_VERIFY),
        ]:
            if path.exists():
                st.markdown(f"#### {heading}")
                st.image(str(path), use_container_width=True)


if __name__ == "__main__":
    main()