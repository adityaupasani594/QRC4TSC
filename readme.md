# QRC4TSC (Quantum SARC)

A PennyLane + PyTorch **Quantum Spectral-Aware Bidirectional Reservoir Computing** framework for fast and accurate time-series classification, adapted from [SARC (ICML 2025)](https://github.com/ZOF-pt/SARC).

## Architecture

1. **QFT Period Extraction ([extract_period.py](extract_period.py))**:
   - Decomposes the averaged training series into trend and wavelet bands via a Hodrick–Prescott filter and Daubechies-4 (`db4`) DWT.
   - Estimates dominant frequencies using a PennyLane **Quantum Fourier Transform (`qml.QFT`)** periodogram and caps extracted periods at `max(2, L // 2)`.
2. **Bidirectional Quantum Reservoir ([FreqRes.py](FreqRes.py))**:
   - **Two-Quadrature Bounded Encoding**: Squashes input drive (`theta_in = pi * tanh(x @ W_in)`) into `RY` amplitudes and sequential/cyclical feedback (`theta_fb = pi * tanh(h_{t-1} W_s + h_{t-p} W_c)`) into `RZ` phases, with asymmetric scaling ($\alpha_s = 0.8, \alpha_c = 0.6$).
   - **Entangling Reservoir Unitary**: Precompiles a fixed `QFT -> circular CZ ring -> RY(psi_seed)` unitary via `qml.matrix` and evolves all `(batch_size * k)` statevectors simultaneously in PyTorch.
   - **Observable Readout**: Measures single-qubit $\langle Z_i \rangle, \langle X_i \rangle$ and optional all-pairs $\langle Z_i Z_j \rangle$ correlators (`use_zz=True/False`), followed by leaky integration and per-sample closed-form ridge regression + max pooling.

## Installation

Python $\ge 3.10$ is recommended. Install dependencies from [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Prepare any UCR (univariate) or UEA (multivariate) dataset into `./data/<dataset_name>.npz` using [prepare_data.py](prepare_data.py):

```bash
python prepare_data.py --d GunPoint
```

## Usage

- **Single dataset ([run.py](run.py))**:
  ```bash
  python run.py --d GunPoint --n_qubits 5 --n_layers 1 --q_device lightning.qubit
  ```
- **14-dataset UCR benchmark with 5-fold CV tuning on `X_train` ([benchmark.py](benchmark.py))**:
  ```bash
  python benchmark.py
  ```
- **Qubit & observable ablation ([ablation_qubits.py](ablation_qubits.py))**:
  ```bash
  python ablation_qubits.py
  ```

## Results (`N=5` Qubits, 14 UCR Datasets)

Saved in [quantum_sarc_n5_results.csv](quantum_sarc_n5_results.csv) (5-seed `mean ± std`, `use_zz=True`) and [quantum_sarc_n5_v2_results.csv](quantum_sarc_n5_v2_results.csv) (`Ry+Rz + CZ-ring + tanh`, CV-selected `use_zz`, `seed=42`):

| Dataset | `N=5 v1` Acc (5-seed) | `N=5 v2` Acc (`seed=42`) |
| :--- | :---: | :---: |
| ItalyPowerDemand | `0.9588 ± 0.0015` | `0.9611` |
| Chinatown | `0.9691 ± 0.0051` | `0.9621` |
| SonyAIBORobotSurface1 | `0.9414 ± 0.0160` | `0.8602` |
| SonyAIBORobotSurface2 | `0.8902 ± 0.0191` | `0.9433` |
| ECG200 | `0.8920 ± 0.0075` | `0.8900` |
| TwoLeadECG | `0.9707 ± 0.0176` | `0.9956` |
| MoteStrain | `0.8375 ± 0.0190` | `0.8411` |
| GunPoint | `0.9920 ± 0.0027` | `0.9867` |
| Plane | `1.0000 ± 0.0000` | `1.0000` |
| ArrowHead | `0.8571 ± 0.0208` | `0.8629` |
| Coffee | `1.0000 ± 0.0000` | `1.0000` |
| Lightning7 | `0.6959 ± 0.0219` | `0.7260` |
| Meat | `0.9800 ± 0.0125` | `0.9500` |
| OSULeaf | `0.8430 ± 0.0292` | `0.8264` |

## Citation & Acknowledgements

Based on the original SARC paper and [UCR Time Series Classification Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/):

```bibtex
@inproceedings{sarc,
  title={Spectral-Aware Reservoir Computing for Fast and Accurate Time Series Classification},
  author={Liu, Shikang and Wei, Chuyang and Zhou, Xiren and Chen, Huanhuan},
  booktitle={International Conference on Machine Learning},
  year={2025},
  organization={PMLR}
}
```
