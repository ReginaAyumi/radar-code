# 60 GHz Radar Drone and Bird Classification

This project implements an end-to-end deep-learning system for classifying three radar targets from 60 GHz mmWave radar data:

- Bionic Bird
- DJI Mavic
- DJI P3P

The repository compares two input representations:

1. A 1D slow-time signal represented by amplitude, phase, skewness, and kurtosis features.
2. A 2D micro-Doppler spectrogram produced by a complex short-time Fourier transform (STFT).

The accompanying models are compared for clean accuracy, robustness to four noise/interference types, unseen-azimuth generalization, parameter count, and inference latency. A Streamlit application provides interactive inference and visual feature inspection.

## Table of Contents

- [Project Objectives](#project-objectives)
- [Repository Structure](#repository-structure)
- [Scientific Pipeline](#scientific-pipeline)
- [Raw Dataset and Target Extraction](#raw-dataset-and-target-extraction)
- [Chronological Dataset Split](#chronological-dataset-split)
- [Noise and Interference Simulation](#noise-and-interference-simulation)
- [1D Feature Representation](#1d-feature-representation)
- [2D Micro-Doppler Representation](#2d-micro-doppler-representation)
- [Model Architectures](#model-architectures)
- [Training and Evaluation](#training-and-evaluation)
- [Experiments](#experiments)
- [Interactive Streamlit Application](#interactive-streamlit-application)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Output Artifacts](#output-artifacts)
- [Data Shapes and File Formats](#data-shapes-and-file-formats)
- [Reproducibility](#reproducibility)
- [Implementation Notes](#implementation-notes)

## Project Objectives

The project answers several practical radar classification questions:

- Does a 1D temporal model retain enough information to distinguish moving targets?
- Does a micro-Doppler STFT improve classification by exposing time-frequency structure?
- How sensitive are both representations to noise and unseen interference?
- What benefit does a much larger 2D model provide compared with a parameter-matched lightweight CNN?
- Can models generalize to azimuth angles not used during training?
- How much preprocessing and inference latency is required for each representation?

The benchmark is designed so the 2D Lite-CNN and the 1D TCN-Transformer have comparable parameter counts. This makes a direct comparison less dependent on model capacity.

## Repository Structure

| File or directory | Purpose |
|---|---|
| [`1_prepare_data.py`](1_prepare_data.py) | Reads raw radar `.pkl` files, extracts one slow-time sequence per recording, creates windows, and writes `radar_dataset.npz`. |
| [`2_radar_utils.py`](2_radar_utils.py) | Defines noise generation, feature extraction, model architectures, parameter counting, and standalone verification. |
| [`3_train_eval.py`](3_train_eval.py) | Trains and benchmarks the three models for chronological and unseen-angle experiments. |
| [`4_app.py`](4_app.py) | Runs the interactive Streamlit simulator and benchmark dashboard. |
| [`radar_dataset.npz`](radar_dataset.npz) | Generated train, validation, and test arrays plus metadata. |
| [`checkpoints/`](checkpoints/) | Saved PyTorch model state dictionaries. |
| [`results/`](results/) | Benchmark JSON summaries and generated plots. |
| [`Data/`](Data/) | Source `.pkl` recordings. This directory is excluded from version control. |
| [`requirements.txt`](requirements.txt) | Python package environment used by the project. |
| [`inspect_signal.py`](inspect_signal.py) | Utility for visualizing a raw slow-time signal. |
| [`inspect_fft.py`](inspect_fft.py) | Utility for inspecting FFT-related radar views. |
| [`inspect_microdoppler.py`](inspect_microdoppler.py) | Utility for visualizing micro-Doppler spectrograms. |
| [`inspect_pkl.py`](inspect_pkl.py) | Utility for inspecting raw `.pkl` contents. |

## Scientific Pipeline

The full pipeline has five stages:

```text
Raw 60 GHz radar cubes (.pkl)
          |
          v
Range-bin and azimuth-bin target localization
          |
          v
Slow-time complex sequence extraction
          |
          v
Moving-target indication (MTI) and 128-step windowing
          |
          v
1D feature extraction OR 2D STFT spectrogram extraction
          |
          v
TCN-Transformer / Lite-CNN / ResNet-18 classification
```

At evaluation time, identical noisy waveforms are passed to each model. The system records clean and noisy accuracy, macro F1, macro recall, macro AUC-ROC, confusion matrices, preprocessing time, inference time, and total latency.

## Raw Dataset and Target Extraction

Each raw pickle file is treated as a three-dimensional radar array with a shape consistent with approximately:

```text
(1000 slow-time steps, 128 azimuth/range-related bins, 30 range bins)
```

The preparation script:

1. Selects range bins 55 through 84.
2. Removes static clutter using the mean across the slow-time axis.
3. Computes a moving-energy map with the absolute MTI-subtracted values.
4. Finds the strongest `(azimuth bin, range bin)` location.
5. Extracts the complex slow-time sequence at that location.
6. Applies local MTI to each 128-step window.

The local MTI operation is:

```python
window_mti = window - np.mean(window)
```

This suppresses DC/static components inside each window while avoiding cross-window information leakage.

The three class labels are:

| Label | Class |
|---:|---|
| 0 | Bionic Bird |
| 1 | DJI Mavic |
| 2 | DJI P3P |

Available source angles are 0°, 22.5°, 45°, 67.5°, 90°, 112.5°, 135°, 157.5°, and 180°.

## Chronological Dataset Split

Each 1000-step source sequence is divided chronologically:

| Split | Slow-time interval | Window stride | 128-step windows per file |
|---|---:|---:|---:|
| Training | 0–639 | 8 | 65 |
| Validation | 660–819 | 4 | 9 |
| Test | 840–999 | 4 | 9 |

A 20-step guard gap separates each split. This prevents adjacent windows from appearing on both sides of a split boundary and helps reduce temporal leakage.

The generated dataset contains:

| Array | Shape |
|---|---:|
| `X_train`, `y_train` | `(1755, 128)`, `(1755,)` |
| `X_val`, `y_val` | `(243, 128)`, `(243,)` |
| `X_test`, `y_test` | `(243, 128)`, `(243,)` |
| `meta_train`, `meta_val`, `meta_test` | `(N, 2)` |
| `class_names` | `(3,)` |

Each metadata row contains `(source_filename, azimuth_angle)`.

## Noise and Interference Simulation

Every artificial noise type is calibrated relative to the clean radar signal. The desired target power ratio is:

\[
P_{\text{noise}} = \frac{P_{\text{signal}}}{10^{\mathrm{SNR}_{dB}/10}}
\]

The empirical SNR is then measured as:

\[
\mathrm{SNR}_{dB}=10\log_{10}\frac{P_{\text{clean}}}{P_{\text{noisy-clean}}}
\]

### Supported conditions

| Type | Description |
|---|---|
| `clean` | No artificial noise is added. |
| `awgn` | Independent complex Gaussian noise in the real and imaginary channels. It is seen mildly during training through augmentation. |
| `impulsive` | Approximately 10% of samples receive large complex spikes, plus a weak Gaussian floor. |
| `pareto` | Heavy-tailed Pareto amplitudes with random phase and alpha 1.5. |
| `multipath` | A sum of 10 delayed, attenuated, and phase-shifted copies of the waveform. |

The benchmark evaluates AWGN, impulsive, Pareto, and multipath interference at:

```text
+20 dB, +10 dB, +5 dB, 0 dB, -5 dB, -10 dB
```

Mild AWGN augmentation is applied to 50% of training samples between 5 dB and 20 dB. The impulsive, Pareto, and multipath interference types are not used for training.

## 1D Feature Representation

`extract_1d_features()` normalizes the complex input by its RMS magnitude and produces a `(4, 128)` tensor:

| Channel | Calculation | Purpose |
|---|---|---|
| 0 | Normalized magnitude | Captures slow-time amplitude energy |
| 1 | `angle(x) / pi` | Captures instantaneous phase in `[-1, 1]` |
| 2 | Arcsinh-compressed local skewness | Captures local asymmetry |
| 3 | Arcsinh-compressed local excess kurtosis | Captures local peak and tail behavior |

Local skewness and kurtosis use a 16-step sliding window with reflection padding. Standardization by local standard deviation makes the moments scale-aware.

The use of `arcsinh()` limits extreme moment values and stabilizes the network input under strong interference.

## 2D Micro-Doppler Representation

`extract_2d_spectrogram()` applies a two-sided complex STFT to the RMS-normalized signal:

| STFT setting | Value |
|---|---:|
| Segment length (`nperseg`) | 32 |
| Overlap (`noverlap`) | 28 |
| FFT length (`nfft`) | 64 |
| Frequency bins after FFT shift | 64 |
| Time windows | 25 |

The output is initially represented in dB:

\[
20\log_{10}(|\mathrm{STFT}(x)| + 10^{-6})
\]

For model input, it is globally standardized using its mean and standard deviation:

```text
(spectrogram_dB - mean) / (standard_deviation + 1e-6)
```

The normalized 2D shape is `(1, 64, 25)`.

## Model Architectures

### 1D: Multi-Scale TCN-Transformer

The 1D model has approximately **141K parameters** and combines temporal convolution and transformer layers.

Architecture summary:

- Three parallel temporal branches
- Short branch: kernel 2, dilation 1 and 2
- Medium branch: kernel 3, dilation 1 and 2
- Long branch: kernel 5, dilation 1 and 2
- Branch channels: 21, 21, and 22
- Concatenated model dimension: 64
- Sinusoidal positional encoding
- Two-layer Transformer encoder
- Four attention heads
- Attention pooling plus mean pooling plus standard-deviation pooling
- Three-class classification head

Residual temporal blocks use 1D convolution, batch normalization, GELU activation, dropout, and a residual `1x1` convolution when channel dimensions change.

The model receives `(batch, 4, 128)`.

### 2D Lite: Parameter-Matched Depthwise-Separable CNN

The Lite-CNN has approximately **134K parameters**, close to the 1D model's 141K parameter count.

It uses:

- MobileNet-style depthwise-separable convolution blocks
- Depthwise 3×3 spatial filtering
- Pointwise 1×1 channel mixing
- Batch normalization
- ReLU activation
- Strided blocks for downsampling
- Adaptive average pooling
- A linear classifier

The model receives `(batch, 1, 64, 25)`.

### 2D Full: Spectrogram ResNet-18

The full 2D model is a custom compact ResNet-18 with approximately **2.80M parameters**.

Its structure is:

- 3×3 convolution stem with 32 base channels
- Four residual stages
- 2, 2, 2, and 2 residual blocks
- Channel widths of 32, 64, 128, and 256
- Adaptive average pooling
- Dropout and a linear classifier

Each basic residual block contains two 3×3 convolutions with batch normalization and an identity or 1×1 projection shortcut.

## Training and Evaluation

### Training configuration

| Setting | Value |
|---|---:|
| Seed | 42 |
| Epochs | 40 |
| Batch size | 32 |
| Optimizer | AdamW |
| Learning rate | `1e-3` |
| Weight decay | `1e-4` |
| Loss | Cross entropy |
| Scheduler | Cosine annealing |
| Gradient clipping | Global norm 1.0 |
| Early-stopping patience | 10 validation-loss epochs |
| Checkpoint metric | Lowest validation loss |

The scheduler uses the full 40 epochs and early stopping can terminate training sooner.

### Evaluation metrics

For each condition, the system records:

- Accuracy
- Macro F1
- Macro recall
- Macro one-vs-rest AUC-ROC
- Confusion matrix
- Parameter count
- Feature preprocessing time
- Model inference time
- Total single-sample latency

The latency benchmark performs 10 warm-up passes, then 200 cached single-sample runs on the selected CPU or CUDA device.

## Experiments

### Experiment A: Chronological test set

All source angles are represented in the chronological train, validation, and test sets. The test set contains 243 samples.

The benchmark compares:

- Clean performance
- Six AWGN levels
- Six impulsive-noise levels
- Six Pareto-noise levels
- Six multipath-noise levels
- Three model architectures

The saved benchmark summary reports clean test accuracy of:

| Model | Clean accuracy |
|---|---:|
| 1D TCN-Transformer | 97.94% |
| 2D Lite-CNN | 100.00% |
| 2D ResNet-18 | 100.00% |

These values are generated benchmark results and may vary if the training process or source environment changes.

### Experiment B: Unseen-angle generalization

The second experiment removes two azimuth angles from training and validation:

- Held out: 45° and 135°
- Seen angles: the remaining seven angles

The training split uses 1,365 samples after angle filtering, and the unseen test set contains 390 samples.

The training and test angle sets are checked for disjointness before training. The models are retrained and evaluated on clean and 0 dB noisy unseen-angle waveforms.

Separate unseen-angle checkpoints are saved with `_unseen_angle` in their names.

## Interactive Streamlit Application

Run the app with:

```bash
streamlit run 4_app.py
```

The application includes:

- Target class selection
- Azimuth-angle selection
- Held-out test-window selection
- Noise type selection
- SNR/SIR slider
- Reproducible noise seed
- 1D and 2D prediction cards
- Ground-truth and predicted labels
- Class probability bars
- 1D amplitude and phase plots
- Optional four-channel 1D feature display
- Clean versus noisy micro-Doppler spectrogram comparison
- Preprocessing, inference, and total latency metrics
- Benchmark plots and quantitative summaries

The application loads the standard 1D and ResNet-18 checkpoints:

- `checkpoints/model_1d.pth`
- `checkpoints/model_2d.pth`

It requires `radar_dataset.npz` and at least those two checkpoints.

## Installation

The project is developed for Windows, but its Python code can be used on other platforms if equivalent dependencies are available.

Create a virtual environment:

```bash
python -m venv radar-env
```

Activate it on Windows:

```bash
radar-env\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The environment depends primarily on:

- NumPy
- SciPy
- PyTorch
- Matplotlib
- scikit-learn
- Streamlit
- pandas

## How to Run

Run all stages from the repository root.

### 1. Prepare the dataset

```bash
python 1_prepare_data.py
```

This creates:

- `radar_dataset.npz`
- `sanity_check_1d_2d.png`

### 2. Verify noise and model definitions

```bash
python 2_radar_utils.py
```

This performs:

- SNR calibration checks for each noise type
- NaN/Inf checks for 1D and 2D features
- Forward-pass checks for all model architectures
- Parameter-count reporting
- A visual verification plot saved in `results/`

### 3. Train and benchmark

```bash
python 3_train_eval.py
```

This trains both Experiments A and B and saves:

- Standard and unseen-angle checkpoints in `checkpoints/`
- Benchmark plots in `results/`
- `results/benchmark_summary_v2.json`

Use a machine with a CUDA-enabled GPU for faster training. CPU execution is supported and automatically selected when CUDA is unavailable.

### 4. Start the simulator

```bash
streamlit run 4_app.py
```

Open the local URL printed by Streamlit in a browser.

## Output Artifacts

### Checkpoints

| File | Purpose |
|---|---|
| `model_1d.pth` | Experiment-A 1D TCN-Transformer |
| `model_2d_lite.pth` | Experiment-A 2D parameter-matched Lite-CNN |
| `model_2d_resnet.pth` | Experiment-A 2D ResNet-18 |
| `model_1d_unseen_angle.pth` | Experiment-B 1D model |
| `model_2d_lite_unseen_angle.pth` | Experiment-B Lite-CNN |
| `model_2d_resnet_unseen_angle.pth` | Experiment-B ResNet-18 |

The Streamlit application currently uses `model_1d.pth` and `model_2d.pth`, while the repository also contains `model_2d_resnet.pth`. Verify that the latter names match the intended checkpoint before changing or replacing the app configuration.

### Benchmark results

The training script generates:

- `benchmark_summary_v2.json`
- `snr_robustness_curves_4noises.png`
- `confusion_matrices_0db_3models.png`
- `unseen_angle_comparison.png`

The repository also contains older naming variants:

- `benchmark_summary.json`
- `snr_robustness_curves.png`
- `confusion_matrices_0db.png`

`4_app.py` uses the older dashboard filenames and JSON schema. Run the benchmark first, and keep compatible summary/checkpoint artifacts available if the app's dashboard is to populate correctly.

## Data Shapes and File Formats

### NPZ contents

`radar_dataset.npz` contains NumPy arrays:

```text
X_train      float32 or complex64, shape (1755, 128)
y_train      int64, shape (1755,)
X_val        complex64, shape (243, 128)
y_val        int64, shape (243,)
X_test       complex64, shape (243, 128)
y_test       int64, shape (243,)
meta_*       filename and angle metadata
class_names  three class names
```

### 1D model input

```text
(batch_size, 4, 128)
```

### 2D model input

```text
(batch_size, 1, 64, 25)
```

### PyTorch checkpoint format

All checkpoints are model state dictionaries, not complete serialized model objects. They must be loaded into the corresponding architecture defined in `2_radar_utils.py`.

## Reproducibility

The training and benchmark script sets:

- Python random seed
- NumPy random seed
- PyTorch CPU seed
- PyTorch CUDA all-GPU seed

Random number generators for individual noise datasets are also created with fixed explicit seeds. Model training is further repeated consistently by resetting the seed before building each model.

Despite these controls, exact floating-point timing and CUDA training differences may vary across hardware and PyTorch versions.

## Implementation Notes

- The source dataset is stored in [`Data/`](Data/) and is excluded by [`.gitignore`](.gitignore).
- The virtual environment is stored in `radar-env/` and is excluded by [`.gitignore`](.gitignore).
- The data-preparation script uses fixed chronological ranges rather than random train/validation/test assignments.
- Experiment B uses angle metadata to verify that 45° and 135° do not overlap the training set.
- 1D feature extraction is more lightweight, but a complete 2D STFT run is part of the pipeline for the 2D models.
- The noise implementation uses SNR for AWGN and analogous signal-to-interference power ratios for the other interference distributions.
- Matplotlib plots are saved with a resolution of 150–200 DPI.
- Streamlit caching is used for the test dataset and loaded model resources.
