import os
import warnings
warnings.filterwarnings("ignore")
import argparse
import time
import random
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from FreqRes import QuantumFreqBiReservoir
from extract_period import extract_period
import torch
import numpy as np
import torch.utils.data as Data
from sklearn.linear_model import RidgeClassifierCV


data_path = "./data/"
device = "cuda:0" if torch.cuda.is_available() else "cpu"
# device = "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def warmup_gpu(n_qubits=5, n_layers=1, q_device="lightning.qubit", shots=None):
    print(f"Warming up quantum backend ({q_device})...")
    model = QuantumFreqBiReservoir(
        1, [1, 2], n_qubits=n_qubits, n_layers=n_layers,
        device_name=q_device, shots=shots
    ).to(device)
    x = torch.randn(2, 10, 1).to(device)
    with torch.no_grad():
        _ = model(x)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    print("Warm-up complete.\n")


def get_data(data_path, dataset, input_scaling=1.0):
    """
    train_x, test_x: (num_samples, length, channel)
    train_y, test_y: (num_samples,)
    train_count_nan, test_count_nan: (num_samples,)
    """
    path = data_path + dataset
    data_dict = np.load(path)
    train_x = torch.from_numpy(data_dict['train_x'].astype(np.float32))
    train_y = torch.from_numpy(data_dict['train_y'].astype(np.float32))
    test_x = torch.from_numpy(data_dict['test_x'].astype(np.float32))
    test_y = torch.from_numpy(data_dict['test_y'].astype(np.float32))
    train_count_nan = torch.from_numpy(data_dict['train_count_nan'].astype(np.int32))
    test_count_nan = torch.from_numpy(data_dict['test_count_nan'].astype(np.int32))

    train_x = input_scaling * normalize(train_x, train_count_nan.numpy())
    test_x = input_scaling * normalize(test_x, test_count_nan.numpy())

    num = train_x.shape[0]
    random_index = list(range(num))
    random.shuffle(random_index)
    train_x = train_x[random_index, :, :]
    train_y = train_y[random_index]
    train_count_nan = train_count_nan[random_index]
    return train_x, train_y, test_x, test_y, train_count_nan, test_count_nan


def normalize(data, count_nan):
    """
    data: [num_of_data, time_len, input_size]
    """
    normalized = torch.zeros(data.shape)
    for i in range(data.size(0)):
        num = count_nan[i]
        mean = torch.mean(data[i, num:, :], dim=0)
        max_val = torch.max(torch.abs(data[i, num:, :]), dim=0)[0]
        normalized[i, num:, :] = (data[i, num:, :] - mean)/max_val
    return normalized


def get_features(transform, loader, vary_length):
    transform = transform.to(device)
    features = []
    if vary_length:
        for x, count_nan in loader:
            x = x.to(device)
            count_nan = count_nan.to(device)
            features.append(transform(x, count_nan))
    else:
        for x, _ in loader:
            x = x.to(device)
            features.append(transform(x))
    return np.concatenate(features, axis=0)


def run_dataset(data_name, n_qubits=5, n_layers=1, scaling=2.0, radius=(0.8, 0.6), k=1, regular=1.,
                leaky=0.2, wave="db4", mode="extended-100", q_device="lightning.qubit", shots=None):
    set_seed(42)

    print(data_name)
    dataset = data_name + ".npz"

    x_train, y_train, x_test, y_test, count_nan_train, count_nan_test = get_data(data_path, dataset, scaling)
    vary_length_train = False if torch.max(count_nan_train, dim=0)[0] == 0 else True
    vary_length_test = False if torch.max(count_nan_test, dim=0)[0] == 0 else True

    max_num = max(x_train.shape[0], x_test.shape[0])
    length = x_train.shape[1]

    """
    Please adjust batch size based on GPU memory.
    """
    if length >= 500:
        temp = 600000 // length
        train_batch = x_train.shape[0] // ((x_train.shape[0] + temp - 1) // temp) + 1
        test_batch = x_test.shape[0] // ((x_test.shape[0] + temp - 1) // temp) + 1
    else:
        train_batch = test_batch = max_num
    input_dim = x_train.shape[2]
    tr_loader = Data.DataLoader(dataset=Data.TensorDataset(x_train, count_nan_train),
                                batch_size=train_batch, shuffle=False, num_workers=0)
    te_loader = Data.DataLoader(dataset=Data.TensorDataset(x_test, count_nan_test),
                                batch_size=test_batch, shuffle=False, num_workers=0)
    y_train = y_train.numpy()
    y_test = y_test.numpy()

    unique_labels = np.unique(y_train)
    print("Train samples: %d,  Test samples: %d,  Length: %d,  Classes: %d" %
          (x_train.shape[0], x_test.shape[0], x_train.shape[1], len(unique_labels)))

    ridge_alpha = np.logspace(-3, 3, 10)
    clf = RidgeClassifierCV(ridge_alpha)

    start = time.time()
    avg_x_train = torch.mean(x_train, dim=(0, 2)).unsqueeze(dim=1).numpy()
    periods = extract_period(avg_x_train, k, wave, mode, device_name=q_device, shots=shots)

    transform = QuantumFreqBiReservoir(
        input_dim, periods, n_qubits=n_qubits, n_layers=n_layers,
        spectral_radius=radius, regular=regular, leaky=leaky,
        device_name=q_device, shots=shots
    )
    train_features = get_features(transform, tr_loader, vary_length_train)
    clf.fit(train_features, y_train)
    mid = time.time()
    test_features = get_features(transform, te_loader, vary_length_test)
    y_pred = clf.predict(test_features)
    end = time.time()

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted")
    recall = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")
    train_time = mid - start
    test_time = end - mid

    print("Accuracy: %.4f,  Precision: %.4f,  Recall: %.4f,  F1-score: %.4f" % (accuracy, precision, recall, f1))
    print("Train time : %.2fs,  Test time: %.2fs\n" % (train_time, test_time))

    torch.cuda.empty_cache()

    return accuracy, precision, recall, f1, train_time, test_time


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run Quantum SARC dataset classification.')
    parser.add_argument('--d', type=str, required=True, help='The dataset to be processed')
    parser.add_argument('--n_qubits', type=int, default=5, help='Number of qubits in the quantum reservoir')
    parser.add_argument('--n_layers', type=int, default=1, help='Number of Dressed QFT layers per reservoir step')
    parser.add_argument('--q_device', type=str, default='lightning.qubit', help='PennyLane quantum device')
    parser.add_argument('--shots', type=int, default=None, help='Number of measurement shots (None for exact statevector)')
    args = parser.parse_args()
    warmup_gpu(n_qubits=args.n_qubits, n_layers=args.n_layers, q_device=args.q_device, shots=args.shots)
    run_dataset(args.d, n_qubits=args.n_qubits, n_layers=args.n_layers, q_device=args.q_device, shots=args.shots)







