"""Experimental drop-in QSARC reservoir; exact statevector simulation."""
import math
import torch
from FreqRes import QuantumFreqBiReservoir

class PersistentReservoir(QuantumFreqBiReservoir):
    def __init__(self, *args, memory='persistent', **kwargs):
        super().__init__(*args, **kwargs)
        if memory not in ('persistent', 'reset'):
            raise ValueError('memory must be persistent or reset')
        self.memory = memory

    def encode_state(self, psi, theta_in, theta_fb):
        # Apply local RY then RZ to an existing batched state.
        b = psi.shape[0]
        for i in range(self.n_qubits):
            a = psi.reshape(b, 2**i, 2, -1)
            c = torch.cos(theta_in[:, i]/2)[:, None, None]
            s = torch.sin(theta_in[:, i]/2)[:, None, None]
            p = torch.exp(-0.5j*theta_fb[:, i])[:, None, None]
            u, v = a[:,:,0,:], a[:,:,1,:]
            psi = torch.stack((p*(c*u-s*v), p.conj()*(s*u+c*v)), dim=2).reshape(b,-1)
        return psi

    def compute_state(self, x_transformed, W_s, W_c, U):
        b, length, _ = x_transformed.shape
        k = len(self.periods)
        theta = math.pi*torch.tanh(x_transformed)
        hist = torch.zeros(b,k,length,self.obs_dim,device=x_transformed.device)
        psi = torch.zeros(b*k,self.state_dim,device=x_transformed.device,dtype=U.dtype)
        psi[:,0] = 1
        zero = psi.clone()
        prev = torch.zeros_like(hist[:,:,0,:])
        for t in range(length):
            cyc = torch.stack([hist[:,j,t-p,:] if t>=p else torch.zeros_like(prev[:,j,:]) for j,p in enumerate(self.periods)],dim=1)
            fb = math.pi*torch.tanh(prev@W_s + (cyc.unsqueeze(2)@W_c).squeeze(2))
            inp = theta[:,t,:].unsqueeze(1).expand(b,k,self.n_qubits).reshape(b*k,-1)
            psi = self.encode_state(psi if self.memory=='persistent' else zero,inp,fb.reshape(b*k,-1))@U.t()
            obs = self._measure_zx(psi).reshape(b,k,self.obs_dim)
            prev = (1-self.leaky)*obs+self.leaky*prev
            hist[:,:,t,:] = prev
        return hist
