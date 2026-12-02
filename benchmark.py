import argparse
import csv
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold

from FreqRes import QuantumFreqBiReservoir
from extract_period import extract_period
from prepare_data import prepare_dataset
from run import get_data, set_seed

DATASETS = [
    "ItalyPowerDemand",
    "Chinatown",
    "SonyAIBORobotSurface1",
    "SonyAIBORobotSurface2",
    "ECG200",
    "TwoLeadECG",
    "MoteStrain",
    "GunPoint",
    "Plane",
    "ArrowHead",
    "Coffee",
    "Lightning7",
    "Meat",
    "OSULeaf",
]

SCALINGS = [0.5, 1.0, 2.0, 3.0]
REGULARS = [0.1, 0.5, 1.0, 2.0, 5.0]
RIDGE_ALPHAS = [0.1, 1.0, 10.0]
USE_ZZ_OPTIONS = [False, True]
SEEDS = [42]

DATA_DIR = "./data/"
RESULTS_CSV = "quantum_sarc_n5_v2_results.csv"


def ensure_dataset(name):
    npz_path = os.path.join(DATA_DIR, f"{name}.npz")
    if not os.path.exists(npz_path):
        print(f"Downloading {name}...")
        prepare_dataset(name, out_dir=DATA_DIR)


def get_cv_splitter(y_train):
    _, counts = np.unique(y_train, return_counts=True)
    min_count = int(np.min(counts))
    if min_count >= 5:
        return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    if min_count >= 2:
        return StratifiedKFold(n_splits=min_count, shuffle=True, random_state=42)
    return LeaveOneOut()


def tune_hyperparams(base_x_train, y_train_np, count_nan_train, periods, vary_length, n_qubits=5, use_zz_options=USE_ZZ_OPTIONS):
    """Select (use_zz, scaling, regular, ridge_alpha) strictly via CV on X_train."""
    splitter = get_cv_splitter(y_train_np)
    splits = list(splitter.split(np.zeros(len(y_train_np)), y_train_np))

    best_score = -1.0
    best_params = (use_zz_options[0], SCALINGS[0], REGULARS[0], RIDGE_ALPHAS[0])
    input_dim = base_x_train.shape[2]
    cn_arg = count_nan_train if vary_length else None

    for use_zz in use_zz_options:
        for scaling in SCALINGS:
            x_tr = scaling * base_x_train
            for regular in REGULARS:
                set_seed(42)
                model = QuantumFreqBiReservoir(
                    input_dim,
                    periods,
                    n_qubits=n_qubits,
                    n_layers=1,
                    spectral_radius=(0.8, 0.6),
                    regular=regular,
                    leaky=0.2,
                    use_zz=use_zz,
                    device_name="lightning.qubit",
                )
                tr_feat = model(x_tr, count_nan=cn_arg)

                for alpha in RIDGE_ALPHAS:
                    fold_accs = []
                    for tr_idx, val_idx in splits:
                        clf = RidgeClassifier(alpha=alpha)
                        clf.fit(tr_feat[tr_idx], y_train_np[tr_idx])
                        preds = clf.predict(tr_feat[val_idx])
                        fold_accs.append(accuracy_score(y_train_np[val_idx], preds))
                    mean_cv = float(np.mean(fold_accs))
                    if mean_cv > best_score:
                        best_score = mean_cv
                        best_params = (use_zz, scaling, regular, alpha)

    return best_params, best_score


def evaluate_dataset(name, n_qubits=5, use_zz_options=USE_ZZ_OPTIONS):
    ensure_dataset(name)
    set_seed(42)
    base_x_tr, y_tr, base_x_te, y_te, cn_tr, cn_te = get_data(DATA_DIR, f"{name}.npz", input_scaling=1.0)
    vary_tr = bool(torch.max(cn_tr).item() > 0)
    vary_te = bool(torch.max(cn_te).item() > 0)

    y_tr_np = y_tr.numpy()
    y_te_np = y_te.numpy()
    avg_x = torch.mean(base_x_tr, dim=(0, 2)).unsqueeze(dim=1).numpy()
    periods = extract_period(avg_x, k=1, wave="db4", mode="extended-100", device_name="lightning.qubit")

    print(
        f"\n=== {name} (N={n_qubits}, train={base_x_tr.shape[0]}, test={base_x_te.shape[0]}, "
        f"len={base_x_tr.shape[1]}, classes={len(np.unique(y_tr_np))}, periods={len(periods)}) ===",
        flush=True,
    )

    (best_zz, best_scale, best_reg, best_alpha), cv_acc = tune_hyperparams(
        base_x_tr, y_tr_np, cn_tr, periods, vary_tr, n_qubits=n_qubits, use_zz_options=use_zz_options
    )
    print(
        f"Best CV params: use_zz={best_zz}, scaling={best_scale}, regular={best_reg}, alpha={best_alpha} (CV acc={cv_acc:.4f})",
        flush=True,
    )

    x_tr = best_scale * base_x_tr
    x_te = best_scale * base_x_te
    cn_tr_arg = cn_tr if vary_tr else None
    cn_te_arg = cn_te if vary_te else None
    input_dim = x_tr.shape[2]

    accs, precs, recs, f1s, tr_times, te_times = [], [], [], [], [], []
    for seed in SEEDS:
        set_seed(seed)
        t0 = time.time()
        model = QuantumFreqBiReservoir(
            input_dim,
            periods,
            n_qubits=n_qubits,
            n_layers=1,
            spectral_radius=(0.8, 0.6),
            regular=best_reg,
            leaky=0.2,
            use_zz=best_zz,
            device_name="lightning.qubit",
        )
        tr_feat = model(x_tr, count_nan=cn_tr_arg)
        clf = RidgeClassifier(alpha=best_alpha)
        clf.fit(tr_feat, y_tr_np)
        t1 = time.time()

        te_feat = model(x_te, count_nan=cn_te_arg)
        y_pred = clf.predict(te_feat)
        t2 = time.time()

        accs.append(accuracy_score(y_te_np, y_pred))
        precs.append(precision_score(y_te_np, y_pred, average="macro", zero_division=0))
        recs.append(recall_score(y_te_np, y_pred, average="macro", zero_division=0))
        f1s.append(f1_score(y_te_np, y_pred, average="macro", zero_division=0))
        tr_times.append(t1 - t0)
        te_times.append(t2 - t1)

    row = {
        "dataset": name,
        "best_use_zz": best_zz,
        "best_scaling": best_scale,
        "best_regular": best_reg,
        "best_alpha": best_alpha,
        "cv_acc": round(cv_acc, 4),
        "acc_mean": round(float(np.mean(accs)), 4),
        "acc_std": round(float(np.std(accs)), 4),
        "prec_mean": round(float(np.mean(precs)), 4),
        "prec_std": round(float(np.std(precs)), 4),
        "rec_mean": round(float(np.mean(recs)), 4),
        "rec_std": round(float(np.std(recs)), 4),
        "f1_mean": round(float(np.mean(f1s)), 4),
        "f1_std": round(float(np.std(f1s)), 4),
        "train_time_s": round(float(np.mean(tr_times)), 2),
        "test_time_s": round(float(np.mean(te_times)), 2),
    }
    print(
        f"Result: Acc={row['acc_mean']:.4f}±{row['acc_std']:.4f}, "
        f"F1={row['f1_mean']:.4f}±{row['f1_std']:.4f}, "
        f"Train={row['train_time_s']:.2f}s, Test={row['test_time_s']:.2f}s",
        flush=True,
    )
    return row


def _write_csv(csv_path, fieldnames, rows_by_name):
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows_by_name.values():
            writer.writerow(r)


def main():
    parser = argparse.ArgumentParser(description="Run Quantum SARC UCR benchmark.")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, help="Subset of datasets to evaluate")
    parser.add_argument("--n_qubits", type=int, default=5, help="Number of qubits")
    parser.add_argument("--no_zz", action="store_true", help="Restrict CV to use_zz=False only")
    parser.add_argument("--results_csv", type=str, default=RESULTS_CSV, help="Output CSV path")
    args = parser.parse_args()
    use_zz_options = [False] if args.no_zz else USE_ZZ_OPTIONS

    fieldnames = [
        "dataset", "best_use_zz", "best_scaling", "best_regular", "best_alpha", "cv_acc",
        "acc_mean", "acc_std", "prec_mean", "prec_std",
        "rec_mean", "rec_std", "f1_mean", "f1_std",
        "train_time_s", "test_time_s",
    ]
    rows_by_name = {}
    if os.path.exists(args.results_csv):
        with open(args.results_csv, "r", newline="") as f:
            for r in csv.DictReader(f):
                rows_by_name[r["dataset"]] = r

    evaluated = []
    for name in args.datasets:
        row = evaluate_dataset(name, n_qubits=args.n_qubits, use_zz_options=use_zz_options)
        rows_by_name[name] = row
        evaluated.append(row)
        _write_csv(args.results_csv, fieldnames, rows_by_name)

    print("\n### Quantum SARC N=5 v2 Benchmark Summary\n")
    print("| Dataset | Best `(zz, scale, zeta, alpha)` | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Train (s) | Test (s) |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in evaluated:
        print(
            f"| {r['dataset']} | `({r['best_use_zz']}, {r['best_scaling']}, {r['best_regular']}, {r['best_alpha']})` | "
            f"{r['acc_mean']:.4f} | "
            f"{r['prec_mean']:.4f} | "
            f"{r['rec_mean']:.4f} | "
            f"{r['f1_mean']:.4f} | "
            f"{r['train_time_s']:.2f} | {r['test_time_s']:.2f} |"
        )


if __name__ == "__main__":
    main()
