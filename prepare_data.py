import os
import argparse
import numpy as np
from aeon.datasets import load_classification
from sklearn.preprocessing import LabelEncoder


def prepare_dataset(name, out_dir="./data"):
    # Returns (num_samples, channels, length) or list of arrays if variable-length
    X_train, y_train = load_classification(name, split="train")
    X_test, y_test = load_classification(name, split="test")

    def to_padded_array(X):
        if isinstance(X, np.ndarray) and X.ndim == 3:
            # Fixed-length: (N, C, L) -> (N, L, C)
            arr = np.transpose(X, (0, 2, 1)).astype(np.float32)
            count_nan = np.zeros(len(arr), dtype=np.int32)
            return arr, count_nan

        # Variable-length: left-pad shorter series with 0 and record count_nan
        max_len = max(sample.shape[1] for sample in X)
        n_channels = X[0].shape[0]
        arr = np.zeros((len(X), max_len, n_channels), dtype=np.float32)
        count_nan = np.zeros(len(X), dtype=np.int32)
        for i, sample in enumerate(X):
            length = sample.shape[1]
            pad = max_len - length
            arr[i, pad:, :] = sample.T
            count_nan[i] = pad
        return arr, count_nan

    train_x, train_count_nan = to_padded_array(X_train)
    test_x, test_count_nan = to_padded_array(X_test)

    le = LabelEncoder()
    train_y = le.fit_transform(y_train).astype(np.float32)
    test_y = le.transform(y_test).astype(np.float32)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}.npz")
    np.savez(
        out_path,
        train_x=train_x,
        train_y=train_y,
        test_x=test_x,
        test_y=test_y,
        train_count_nan=train_count_nan,
        test_count_nan=test_count_nan,
    )
    print(f"Saved {out_path} | train: {train_x.shape}, test: {test_x.shape}, classes: {len(le.classes_)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=str, required=True, help="UCR/UEA dataset name (e.g. Coffee, BasicMotions)")
    args = parser.parse_args()
    prepare_dataset(args.d)