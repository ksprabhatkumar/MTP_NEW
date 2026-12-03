import torch
import torch.nn as nn
import torch.fft as fft

def to_fft_mag_phase(x, dim):
    # Apply FFT along the time axis
    Xf = fft.fft(x, dim=dim)  # FFT over temporal dimension T
    magnitude = torch.abs(Xf)
    phase = torch.angle(Xf)
    
    out = torch.cat([magnitude, phase], dim=dim)
    return out

def to_fft_real_img(x, dim):
    Xf = torch.fft.rfft(x, dim=dim)                
    Xf_real, Xf_img = Xf.real.to(x.dtype), Xf.imag.to(x.dtype)   

    out = torch.cat([Xf_real, Xf_img], dim=dim) 
    return out

# def to_fft_abs(x, dim):
#     Xf = torch.fft.rfft(x, dim=dim)                
#     out = torch.cat([torch.abs(Xf), x], dim=dim)
#     return out

class Data_Embedding_Module(nn.Module):
    def __init__(self, time_length, tau, d):
        super().__init__()
        self.L = time_length
        self.tau = tau

        assert self.L % self.tau == 0, "L must be divisible by tau"

        self.linear_t = nn.Linear(self.tau, d)
        # self.linear_f = nn.Linear(2*self.tau, d)
        self.linear_f = nn.Linear(2*self.tau, d)

        self.layer_norm_t = nn.LayerNorm(d) # eps=1e-05    
        self.layer_norm_f = nn.LayerNorm(d)

        self.relu_t = nn.ReLU()
        self.relu_f = nn.ReLU()

        self.linear_out = nn.Linear(2*d, 2*d)

    def forward(self, x):
        B, C, _ = x.shape                         # [B, C, L]
        T = self.L // self.tau

        x = x.view(B, C, T, self.tau)             # [B, C, T, tau]

        # x_fft_pair = to_fft(x, -1)              # [B, C, T, 2f]
        x_fft_pair = to_fft_mag_phase(x, -1)

        # separate FC + Norm + ReLU
        x_t = self.relu_t(self.layer_norm_t(self.linear_t(x)))
        x_f = self.relu_f(self.layer_norm_f(self.linear_f(x_fft_pair)))

        # concat
        x_concat = torch.cat([x_t, x_f], dim=-1)  # [B, C, T, 2d]
        out = self.linear_out(x_concat)           # [B, C, T, 2d]

        return out

class Mixer_Module(nn.Module):
    def __init__(self, time_length, num_channels, tau, d, sigma):
        super().__init__()
        self.Temporal_Mixing_Block = Temporal_Mixing_Block(time_length, tau, d, sigma)
        self.Modality_Mixing_Block = Modality_Mixing_Block(time_length, tau, d, sigma, num_channels)

    def forward(self, x):
        x = self.Temporal_Mixing_Block(x)   # [B, C, T, 2d]
        x = self.Modality_Mixing_Block(x)   # [B, C, T, 2d]

        return x


class Temporal_Mixing_Block(nn.Module):
    def __init__(self, time_length, tau, d, sigma):
        super().__init__()
        self.T = time_length // tau
        self.d = d

        self.dim = 2*self.d*self.T
        self.dim_sigma = int(self.dim*sigma)

        self.layernorm1 = nn.LayerNorm(self.dim)
        self.linear1 = nn.Linear(self.dim, self.dim_sigma)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(self.dim_sigma, self.dim)
        self.layernorm2 = nn.LayerNorm(self.dim)

    def forward(self, x):
        B, C, _, _ = x.shape
        x = x.view(B, C, self.dim)                          # [B, C, 2dT]
        x_ln = self.layernorm1(x)

        # Two FC layers with ratio sigma 
        x_fc = self.linear2(self.relu(self.linear1(x_ln)))  # [B, C, 2dsT] -> [B, C, 2dT]
        out = self.layernorm2(x+x_fc)

        out = out.view(B, C, self.T, 2*self.d)              # [B, C, T, 2d]

        return out

class Modality_Mixing_Block(nn.Module):
    def __init__(self, time_length, tau, d, sigma, num_channels):
        super().__init__()
        self.T = time_length // tau
        self.d = d
        self.C = num_channels
        self.dim = self.C*self.d*2    # 2dC
        self.dim_sigma = int(self.dim*sigma)

        self.linear1 = nn.Linear(self.dim, self.dim_sigma)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(self.dim_sigma, self.dim)

    def forward(self, x):
        B, C, _, _ = x.shape
        x_t = x.transpose(1,2).contiguous()                                 # [B, T, C, 2d]
        x_t = x_t.view(B, self.T, self.dim)                                 # [B, T, 2dC]

        x_fc = self.linear2(self.relu(self.linear1(x_t)))                   # 2dC -> 2dsC -> 2dC

        out = x_fc.view(B, self.T, C, 2*self.d).transpose(1,2).contiguous() # [B, T, C, 2d] -> [B, C, T, 2d]

        return x + out

