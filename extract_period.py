import math
import numpy as np
import pennylane as qml
import pywt
from statsmodels.tsa.filters.hp_filter import hpfilter


_QFT_QNODES = {}


def _get_qft_qnode(n_qubits, device_name="lightning.qubit", shots=None):
    """Return a cached PennyLane QNode that computes QFT power probabilities."""
    key = (n_qubits, device_name, shots)
    if key not in _QFT_QNODES:
        dev = qml.device(device_name, wires=n_qubits, shots=shots)

        @qml.qnode(dev)
        def _qft_circuit(state):
            qml.StatePrep(state, wires=range(n_qubits))
            qml.QFT(wires=range(n_qubits))
            return qml.probs(wires=range(n_qubits))

        _QFT_QNODES[key] = _qft_circuit
    return _QFT_QNODES[key]


def qft_periodogram(signal, fs=1.0, device_name="lightning.qubit", shots=None):
    """Estimate the power spectrum of a 1D real signal via Quantum Fourier Transform."""
    centered = np.asarray(signal, dtype=np.float64) - np.mean(signal)
    norm = np.linalg.norm(centered)
    if norm == 0.0:
        return np.array([]), np.array([])

    n_qubits = max(1, math.ceil(math.log2(len(centered))))
    n_fft = 2 ** n_qubits
    padded = np.zeros(n_fft, dtype=np.float64)
    padded[:len(centered)] = centered / norm

    probs = np.asarray(_get_qft_qnode(n_qubits, device_name, shots)(padded), dtype=np.float64)
    half = n_fft // 2
    freqs = np.arange(1, half + 1, dtype=np.float64) * (fs / n_fft)
    return freqs, probs[1:half + 1]


def wavelet_decompose(time_series, wavelet="db4", lamb=1600):
    cycle, trend = hpfilter(time_series, lamb=lamb)
    coeffs = pywt.wavedec(cycle, wavelet)
    imfs = [trend]
    for i in range(len(coeffs)):
        coeffs_temp = [np.zeros_like(c) for c in coeffs]
        coeffs_temp[i] = coeffs[i]
        imf = pywt.waverec(coeffs_temp, wavelet)
        imfs.append(imf[:len(time_series)])
    imfs = np.array(imfs)
    return imfs


def from_periodogram(imfs, k=1, fs=1.0, device_name="lightning.qubit", shots=None):
    all_periods = set()
    length = imfs.shape[1]
    for imf in imfs:
        f, Pxx = qft_periodogram(imf, fs=fs, device_name=device_name, shots=shots)
        if len(Pxx) == 0:
            continue
        top_k_indices = np.argsort(Pxx)[-k:][::-1]
        top_k_freqs = f[top_k_indices]
        top_k_periods_imf = [round(1 / freq) for freq in top_k_freqs if freq >= 1/(length - 1)]
        all_periods.update(top_k_periods_imf)
    return list(all_periods)


def extend(original_periods, length, upper=100):
    extended_periods = set(original_periods)
    for period in original_periods:
        if period <= length/5:
            extended_periods.update(list(range(period, min(length, upper), period)))
        else:
            extended_periods.update(list(range(period, length, period)))
    return list(extended_periods)


def extract_period(sample, k=1, wave="db4", mode="extended-100", device_name="lightning.qubit", shots=None):
    """
    sample: ndarray [length, dim]
    results: list
    """
    length, dim = sample.shape
    if mode.split("-")[0] == "all":
        periods = list(range(1, min(int(mode.split("-")[1]) + 1, length)))
        return periods

    single_dim_series = sample[:, 0]
    imfs = wavelet_decompose(single_dim_series, wavelet=wave)
    periods = from_periodogram(imfs, k, device_name=device_name, shots=shots)

    if mode.split("-")[0] == "extended":
        periods = extend(periods, length, upper=int(mode.split("-")[1]))

    max_period = max(2, length // 2)
    periods = sorted({p for p in periods if 1 <= p <= max_period})
    if not periods:
        periods = list(range(1, min(10, max_period + 1)))

    return periods







