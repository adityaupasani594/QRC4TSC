import csv
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score

from FreqRes import QuantumFreqBiReservoir
from benchmark import ensure_dataset, get_cv_splitter
from extract_period import extract_period
from run import get_data, set_seed

DATASETS = ["ECG200", "SonyAIBORobotSurface2", "Meat", "Lightning7", "OSULeaf"]

CONFIGS = [
    ("N=4, single-qubit (Z+X)", 4, False),
    ("N=4, with ZZ (Z+X+ZZ)", 4, True),
    ("N=5, single-qubit (Z+X)", 5, False),
    ("N=5, with ZZ (Z+X+ZZ)", 5, True),
    ("N=6, single-qubit (Z+X)", 6, False),
]

SCALINGS = [1.0, 2.0, 3.0]
REGULARS = [0.1, 0.5, 1.0, 2.0, 5.0]
RIDGE_ALPHAS = [0.1, 1.0, 10.0]
SEEDS = [42, 0, 1, 2, 3]

DATA_DIR = "./data/"
RESULTS_CSV = "qubit_ablation_results.csv"


def tune_config(base_x_train, y_train_np, cn_train, periods, vary_len, n_qubits, use_zz):
    splitter = get_cv_splitter(y_train_np)
    splits = list(splitter.split(np.zeros(len(y_train_np)), y_train_np))

    best_score = -1.0
    best_params = (SCALINGS[0], REGULARS[0], RIDGE_ALPHAS[0])
    input_dim = base_x_train.shape[2]
    cn_arg = cn_train if vary_len else None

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
                    best_params = (scaling, regular, alpha)

    return best_params, best_score


def eval_dataset_config(name, base_x_tr, y_tr_np, base_x_te, y_te_np, cn_tr, cn_te, vary_tr, vary_te, periods, cfg_label, n_qubits, use_zz):
    (best_scale, best_reg, best_alpha), cv_acc = tune_config(
        base_x_tr, y_tr_np, cn_tr, periods, vary_tr, n_qubits, use_zz
    )
    x_tr = best_scale * base_x_tr
    x_te = best_scale * base_x_te
    cn_tr_arg = cn_tr if vary_tr else None
    cn_te_arg = cn_te if vary_te else None
    input_dim = x_tr.shape[2]
    obs_dim = 2 * n_qubits + (n_qubits * (n_qubits - 1) // 2 if use_zz else 0)

    accs, f1s, tr_times, te_times = [], [], [], []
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
            use_zz=use_zz,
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
        f1s.append(f1_score(y_te_np, y_pred, average="macro", zero_division=0))
        tr_times.append(t1 - t0)
        te_times.append(t2 - t1)

    row = {
        "dataset": name,
        "config": cfg_label,
        "n_qubits": n_qubits,
        "use_zz": use_zz,
        "obs_dim": obs_dim,
        "combined_dim": 4 * obs_dim,
        "best_scaling": best_scale,
        "best_regular": best_reg,
        "best_alpha": best_alpha,
        "cv_acc": round(cv_acc, 4),
        "acc_mean": round(float(np.mean(accs)), 4),
        "acc_std": round(float(np.std(accs)), 4),
        "f1_mean": round(float(np.mean(f1s)), 4),
        "f1_std": round(float(np.std(f1s)), 4),
        "train_time_s": round(float(np.mean(tr_times)), 2),
        "test_time_s": round(float(np.mean(te_times)), 2),
    }
    print(
        f"  [{cfg_label}] obs={obs_dim} | params=({best_scale}, {best_reg}, {best_alpha}) "
        f"| Acc={row['acc_mean']:.4f}±{row['acc_std']:.4f} | F1={row['f1_mean']:.4f}±{row['f1_std']:.4f} "
        f"| Time={row['train_time_s']:.2f}s/{row['test_time_s']:.2f}s",
        flush=True,
    )
    return row


def main():
    fieldnames = [
        "dataset", "config", "n_qubits", "use_zz", "obs_dim", "combined_dim",
        "best_scaling", "best_regular", "best_alpha", "cv_acc",
        "acc_mean", "acc_std", "f1_mean", "f1_std", "train_time_s", "test_time_s",
    ]
    all_rows = []
    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        f.flush()

        for name in DATASETS:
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
                f"\n=== {name} (train={base_x_tr.shape[0]}, test={base_x_te.shape[0]}, "
                f"len={base_x_tr.shape[1]}, classes={len(np.unique(y_tr_np))}, periods={len(periods)}) ===",
                flush=True,
            )
            ds_rows = []
            for cfg_label, n_qubits, use_zz in CONFIGS:
                row = eval_dataset_config(
                    name, base_x_tr, y_tr_np, base_x_te, y_te_np, cn_tr, cn_te,
                    vary_tr, vary_te, periods, cfg_label, n_qubits, use_zz,
                )
                ds_rows.append(row)
                all_rows.append(row)
                writer.writerow(row)
                f.flush()

            print(f"\n#### {name}\n")
            print("| Config | Obs Dim | 5-Seed Accuracy | 5-Seed F1 (macro) | Avg Train / Test (s) |")
            print("| :--- | :---: | :---: | :---: | :---: |")
            for r in ds_rows:
                print(
                    f"| {r['config']} | {r['obs_dim']} ({r['combined_dim']}) | "
                    f"{r['acc_mean']:.4f} ± {r['acc_std']:.4f} | "
                    f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f} | "
                    f"{r['train_time_s']:.2f} / {r['test_time_s']:.2f} |"
                )


if __name__ == "__main__":
    main()
