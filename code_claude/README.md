# Radar drone-vs-bird baselines (PyTorch)

Replication skeleton for Larrat & Sales, *Sensors* 2025, 25(3), 721
(https://doi.org/10.3390/s25030721): LSTM, GRU, Conv1D, Transformer and the proposed
Multimodal Transformer (MMT) on 60 GHz mmWave radar data (bionic bird, DJI Mavic, DJI Phantom 3 Pro),
including the four noise models (white, Pareto, impulsive, multipath).

Dataset (free IEEE account needed): Kang et al., "Millimeter Wave 60 GHz Radar Measurements: UAS and Birds",
DOI 10.21227/c8r5-6h79 (https://ieee-dataport.org/node/12665). Not bundled here.

## Quick start
```bash
pip install -r requirements.txt

# 1) smoke test with FAKE data (verifies the code runs; results are meaningless scientifically)
python make_synthetic.py --out synthetic.pkl --n-per-class 300
python train.py --data synthetic.pkl --model lstm --epochs 20

# 2) real data: ALWAYS inspect first, then pass the right flags
python inspect_data.py --data path/to/real.pkl
python train.py --data path/to/real.pkl --model mmt --layout complex

# 3) full benchmark: 5 models x 5 noise conditions x 3 seeds
python benchmark.py --data path/to/real.pkl --seeds 0 1 2 --epochs 40
```
Outputs go to `runs/<model>_<noise>_<noise-on>_s<seed>/` (`metrics.json`, `best.pt`, `report.png`),
and `runs/benchmark_summary.csv` for the benchmark.

Files: `data.py` (load/noise/features/split), `models.py`, `train.py`, `benchmark.py`,
`inspect_data.py`, `make_synthetic.py`. Search for "ASSUMPTION" to find every choice the paper leaves open.
