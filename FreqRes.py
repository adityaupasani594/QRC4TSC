import math
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn


def get_res(in_dim, out_dim, radius, connectivity):
    """Generate a sparse random projection matrix scaled by radius."""
    w = np.random.randn(in_dim, out_dim)
    mask = np.random.choice([0, 1], size=(in_dim, out_dim),
                            p=[1 - connectivity, connectivity])
    w = w * mask
    norm = np.linalg.norm(w, ord=2)
    if norm == 0:
        return w
    return radius * w / norm


class QuantumFreqBiReservoir(nn.Module):
    """Frequency-aware Bidirectional Quantum Reservoir with two-quadrature Ry/Rz encoding and QFT + CZ-ring."""

    def __init__(self, input_dim, periods, n_qubits=5, n_layers=1,
                 spectral_radius=(0.8, 0.6), regular=1., leaky=0.,
                 use_zz=True, two_body=None, device_name="lightning.qubit", shots=None):
        super().__init__()
        self.input_dim = input_dim
        self.periods = list(periods)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.radius = spectral_radius  # (alpha_s, alpha_c)
        self.leaky = leaky
        self.use_zz = use_zz if two_body is None else two_body
        self.two_body = self.use_zz
        self.device_name = device_name
        self.shots = shots

        # Dual <Z_i>, <X_i> plus optional all-pairs <Z_i Z_j> observables
        self.n_pairs = n_qubits * (n_qubits - 1) // 2 if self.use_zz else 0
        self.obs_dim = 2 * n_qubits + self.n_pairs
        self.state_dim = 2 ** n_qubits
        self.connectivity = min(1., 10 / self.obs_dim)

        if self.use_zz and n_qubits >= 2:
            self.register_buffer("zz_signs", self._build_zz_parity_signs())
        else:
            self.zz_signs = None

        self.W_in = nn.Parameter(
            torch.randn(self.input_dim, self.n_qubits), requires_grad=False
        )
        W_fs = torch.from_numpy(
            get_res(self.obs_dim, self.n_qubits, self.radius[0], self.connectivity).astype(np.float32)
        )
        W_fc = [
            torch.from_numpy(
                get_res(self.obs_dim, self.n_qubits, self.radius[1], self.connectivity).astype(np.float32)
            )
            for _ in self.periods
        ]
        W_bs = torch.from_numpy(
            get_res(self.obs_dim, self.n_qubits, self.radius[0], self.connectivity).astype(np.float32)
        )
        W_bc = [
            torch.from_numpy(
                get_res(self.obs_dim, self.n_qubits, self.radius[1], self.connectivity).astype(np.float32)
            )
            for _ in self.periods
        ]
        self.W_fs = nn.Parameter(W_fs, requires_grad=False)
        self.W_fc = nn.Parameter(torch.stack(W_fc).unsqueeze(0), requires_grad=False)
        self.W_bs = nn.Parameter(W_bs, requires_grad=False)
        self.W_bc = nn.Parameter(torch.stack(W_bc).unsqueeze(0), requires_grad=False)
        self.regular = nn.Parameter(
            regular * torch.eye(4 * self.obs_dim).unsqueeze(0), requires_grad=False
        )

        # Fixed seed-dependent reservoir parameters (QFT -> circular CZ ring -> Ry(psi_seed))
        self.psi_f = np.random.uniform(-np.pi, np.pi, size=(self.n_layers, self.n_qubits))
        self.psi_b = np.random.uniform(-np.pi, np.pi, size=(self.n_layers, self.n_qubits))
        self.U_f = nn.Parameter(self._build_reservoir_unitary(self.psi_f), requires_grad=False)
        self.U_b = nn.Parameter(self._build_reservoir_unitary(self.psi_b), requires_grad=False)

    def _build_reservoir_unitary(self, psi_seed):
        """Compile fixed QFT -> circular CZ ring -> Ry(psi_seed) unitary matrix via PennyLane."""
        n_qubits = self.n_qubits
        n_layers = self.n_layers

        def reservoir_circuit():
            qml.QFT(wires=range(n_qubits))
            for layer in range(n_layers):
                if n_qubits > 1:
                    for i in range(n_qubits):
                        qml.CZ(wires=[i, (i + 1) % n_qubits])
                for i in range(n_qubits):
                    qml.RY(float(psi_seed[layer, i]), wires=i)

        mat = qml.matrix(reservoir_circuit, wire_order=range(n_qubits))()
        return torch.from_numpy(np.asarray(mat, dtype=np.complex64))

    def _apply_ry_rz_encoding(self, theta_in, theta_fb):
        """Build batched product state |psi> = prod_i RZ(theta_fb_i) RY(theta_in_i) |0>."""
        batch = theta_in.shape[0]
        half_in = 0.5 * theta_in
        half_fb = 0.5 * theta_fb
        c = torch.cos(half_in).to(torch.complex64)
        s = torch.sin(half_in).to(torch.complex64)
        phase_0 = torch.exp(-1j * half_fb.to(torch.complex64))
        phase_1 = torch.exp(1j * half_fb.to(torch.complex64))

        a0 = c * phase_0
        a1 = s * phase_1
        psi = torch.stack([a0[:, 0], a1[:, 0]], dim=-1)  # (B, 2)
        for i in range(1, self.n_qubits):
            q_i = torch.stack([a0[:, i], a1[:, i]], dim=-1)  # (B, 2)
            psi = (psi.unsqueeze(-1) * q_i.unsqueeze(1)).reshape(batch, -1)
        return psi

    def _build_zz_parity_signs(self):
        """Precompute (+1/-1) diagonal eigenvalues for all pairs Z_i Z_j (0 <= i < j < N)."""
        basis = np.arange(self.state_dim, dtype=np.int64)
        signs = []
        for i in range(self.n_qubits):
            bit_i = (basis >> (self.n_qubits - 1 - i)) & 1
            for j in range(i + 1, self.n_qubits):
                bit_j = (basis >> (self.n_qubits - 1 - j)) & 1
                signs.append(1.0 - 2.0 * (bit_i ^ bit_j))
        return torch.tensor(np.stack(signs, axis=0), dtype=torch.float32)

    def _measure_zx(self, psi):
        """Measure <Z_i>, <X_i>, and optional all-pairs <Z_i Z_j> from batched statevector psi."""
        batch = psi.shape[0]
        psi_t = psi.view(batch, *([2] * self.n_qubits))
        z_list = []
        x_list = []
        for i in range(self.n_qubits):
            p0 = psi_t.select(i + 1, 0)
            p1 = psi_t.select(i + 1, 1)
            sum_dims = tuple(range(1, self.n_qubits))
            exp_z = (p0.abs().square() - p1.abs().square()).sum(dim=sum_dims)
            exp_x = 2.0 * (p0.conj() * p1).real.sum(dim=sum_dims)
            z_list.append(exp_z)
            x_list.append(exp_x)

        parts = z_list + x_list
        if self.zz_signs is not None:
            probs = psi.abs().square()
            exp_zz = torch.matmul(probs, self.zz_signs.t())
            obs = torch.cat([torch.stack(parts, dim=-1), exp_zz], dim=-1).to(torch.float32)
        else:
            obs = torch.stack(parts, dim=-1).to(torch.float32)

        if self.shots is not None:
            std = torch.sqrt(torch.clamp(1.0 - obs.square(), min=0.0) / float(self.shots))
            obs = torch.clamp(obs + std * torch.randn_like(obs), -1.0, 1.0)
        return obs

    def _eval_reservoir_batched(self, U, theta_in, theta_fb):
        """Evolve all (batch_size * k) statevectors simultaneously via a single matmul."""
        orig_shape = theta_in.shape[:-1]
        psi_in = self._apply_ry_rz_encoding(
            theta_in.reshape(-1, self.n_qubits),
            theta_fb.reshape(-1, self.n_qubits),
        )
        psi_out = torch.matmul(psi_in, U.t())
        obs = self._measure_zx(psi_out)
        return obs.view(*orig_shape, self.obs_dim)

    def compute_state(self, x_transformed, W_s, W_c, U):
        batch_size, length, _ = x_transformed.shape
        k = len(self.periods)
        theta_in_all = math.pi * torch.tanh(x_transformed).unsqueeze(1).expand(batch_size, k, length, self.n_qubits)
        periods = torch.tensor(self.periods, device=x_transformed.device)
        W_c_exp = W_c.expand(batch_size, k, self.obs_dim, self.n_qubits)
        h_history = torch.zeros(batch_size, k, length, self.obs_dim, device=x_transformed.device)
        row_indices = torch.arange(k, device=x_transformed.device)

        for t in range(length):
            col_indices = t - periods
            h_pre_cyc = h_history[:, row_indices, col_indices, :].unsqueeze(dim=2)
            raw_fb = (
                torch.matmul(h_history[:, :, t - 1, :], W_s)
                + torch.matmul(h_pre_cyc, W_c_exp).squeeze(2)
            )
            theta_fb = math.pi * torch.tanh(raw_fb)
            m_t = self._eval_reservoir_batched(U, theta_in_all[:, :, t, :], theta_fb)
            h_history[:, :, t, :] = (1 - self.leaky) * m_t + self.leaky * h_history[:, :, t - 1, :]
        return h_history

    def get_feature(self, h_history, x):
        feature_vectors = []
        batch_size, length, _ = x.size()
        for idx, period in enumerate(self.periods):
            H = torch.cat(
                [h_history[:, idx, period - 1:length - 1, :], h_history[:, idx, :length - period, :]],
                dim=2,
            )
            X = x[:, period:, :]
            regular = self.regular
            Ht = H.transpose(1, 2)
            HtH = torch.bmm(Ht, H)
            HtX = torch.bmm(Ht, X)
            W_out = torch.linalg.solve(HtH + regular, HtX)
            feature_vectors.append(W_out.flatten(start_dim=1))
        features = torch.cat(feature_vectors, dim=1)
        features = torch.cat([features, torch.max(h_history, dim=2)[0].flatten(start_dim=1)], dim=1)
        return features

    def forward(self, x, count_nan=None):
        batch_size, length, _ = x.size()
        x_transformed = torch.matmul(x, self.W_in)
        h_f = self.compute_state(x_transformed, self.W_fs, self.W_fc, self.U_f)
        h_b = self.compute_state(x_transformed.flip(dims=[1]), self.W_bs, self.W_bc, self.U_b).flip(dims=[2])
        h = torch.cat([h_f, h_b], dim=3)

        if count_nan is not None:
            range_tensor = torch.arange(length, device=h.device).view(1, 1, length, 1)
            count_nan_exp = count_nan.view(batch_size, 1, 1, 1)
            mask = (range_tensor < count_nan_exp).expand(h.shape)
            h = h.masked_fill(mask, 0)

        features = self.get_feature(h, x)
        return features.cpu().numpy()


FreqBiESN = QuantumFreqBiReservoir
