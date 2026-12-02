import torch
import torch.nn as nn

from .mlp import to_fft_real_img
from models.ev_layers import EVNLinear, EVLinearLeakyReLU, EVNLayerNorm, EVNNonLinearity

EPS = 1e-6

class EVN_Data_Embedding_Module(nn.Module):
    def __init__(self, args, time_length, tau, d, num_channels):
        super().__init__()
        self.L = time_length
        self.tau = tau
        self.C = num_channels

        assert self.L % self.tau == 0, "L must be divisible by tau"

        self.linear_t = EVNLinear(self.tau, d)
        self.linear_f = EVNLinear(self.tau+1, d)
        # self.linear_f = VNLinear(2*self.tau, d)
        
        self.layer_norm_t = EVNLayerNorm(d, vector_dim=-1) # eps=1e-05    
        self.layer_norm_f = EVNLayerNorm(d, vector_dim=-1)

        self.relu_t = EVNNonLinearity(d, args)
        self.relu_f = EVNNonLinearity(d, args)

        self.linear_out = EVNLinear(2*d, 2*d)

    def forward(self, x):
        B = x.size(0)                                                   # [B, L, C, 3]
        T = self.L // self.tau

        x = x.view(B, self.tau, T, self.C, 3)                           # [B, tau, T, C, 3]

        x_fft_pair = to_fft_real_img(x, 1)                              # [B, f+1, T, C, 3]
        
        # separate FC + Norm + ReLU
        x_t = self.relu_t(self.layer_norm_t(self.linear_t(x)))
        x_f = self.relu_f(self.layer_norm_f(self.linear_f(x_fft_pair))) 

        # concat
        x_concat = torch.cat([x_t, x_f], dim=1)                         # [B, 2d, T, C, 3]
        out = self.linear_out(x_concat)                                 # [B, 2d, T, C, 3]

        return out.contiguous()

class EVN_Mixer_Module(nn.Module):
    def __init__(self, args, time_length, num_channels, tau, d, sigma):
        super().__init__()
        self.VN_Temporal_Mixing_Block = EVN_Temporal_Mixing_Block(args, time_length, tau, d, sigma)
        self.VN_Modality_Mixing_Block = EVN_Modality_Mixing_Block(args, time_length, tau, d, sigma, num_channels)

    def forward(self, x):
        x = self.VN_Temporal_Mixing_Block(x)   # [B, 2d, T, C, 3]
        x = self.VN_Modality_Mixing_Block(x)   # [B, 2d, T, C, 3]

        return x


class EVN_Temporal_Mixing_Block(nn.Module):
    def __init__(self, args, time_length, tau, d, sigma):
        super().__init__()
        self.T = time_length // tau
        self.d = d

        self.dim = 2*self.d*self.T
        self.dim_sigma = int(self.dim*sigma)

        self.layernorm1 = EVNLayerNorm(self.dim, vector_dim=-1)
        self.linear1 = EVNLinear(self.dim, self.dim_sigma)
        self.relu = EVNNonLinearity(self.dim_sigma, args)
        self.linear2 = EVNLinear(self.dim_sigma, self.dim)
        self.layernorm2 = EVNLayerNorm(self.dim, vector_dim=-1)

    def forward(self, x):
        B, _, _, C, _ = x.shape
        x = x.view(B, self.dim, C, 3)                       # [B, 2dT, C, 3]
        x_ln = self.layernorm1(x)

        # Two FC layers with ratio sigma 
        x_fc = self.linear2(self.relu(self.linear1(x_ln)))  # [B, 2dsT, C, 3] -> [B, 2dT, C, 3]
        out = self.layernorm2(x+x_fc)

        out = out.view(B, 2*self.d , self.T, C, 3)          # [B, 2d, T, C, 3]

        return out


class EVN_Modality_Mixing_Block(nn.Module):
    def __init__(self, args, time_length, tau, d, sigma, num_channels):
        super().__init__()
        self.T = time_length // tau
        self.d = d
        self.C = num_channels
        self.dim = self.C*self.d*2      # 2dC
        self.dim_sigma = int(self.dim*sigma)

        self.linear1 = EVNLinear(self.dim, self.dim_sigma)
        self.relu = EVNNonLinearity(self.dim_sigma, args)
        self.linear2 = EVNLinear(self.dim_sigma, self.dim)

    def forward(self, x):                                                   # [B, 2d, T, C, 3]
        B = x.size(0)
        x_t = x.permute(0, 1, 3, 4, 2)                                      # [B, 2d, C, 3, T]
        x_t = x_t.reshape(B, self.dim, 3, self.T)                           # [B, 2dC, 3, T]

        x_fc = self.linear2(self.relu(self.linear1(x_t)))                   # 2dC -> 2dsC -> 2dC

        out = x_fc.reshape(B, 2*self.d, self.C, 3, self.T)                  # [B, 2d, C, 3, T] 
        out = out.permute(0, 1, 4, 2, 3)                                    # [B, 2d, T, C, 3]
        return x + out

'''
temp-dimension
'''
class EVNStdFeature_Temp(nn.Module):
    def __init__(self, args, in_channels, dim=4, normalize_frame=False, share_nonlinearity=False):
        super(EVNStdFeature_Temp, self).__init__()
        self.dim = dim
        self.normalize_frame = normalize_frame
        self.feat_dim = args.feat_dim
        
        self.vn1 = EVLinearLeakyReLU(in_channels, in_channels//2, args)
        self.vn2 = EVLinearLeakyReLU(in_channels//2, in_channels//4, args)
        if normalize_frame:
            self.vn_lin = nn.Linear(in_channels//4, 2, bias=False)
        else:
            self.vn_lin = nn.Linear(in_channels//4, 3, bias=False)
    
    def forward(self, x):
        '''
        x: point features of shape [B, N_feat, 3, N_samples, ...]
        '''
        z0 = x                                                  
        z0 = self.vn1(z0)                                      
        z0 = self.vn2(z0)                                       
        z0 = self.vn_lin(z0.transpose(1, -1)).transpose(1, -1) 
        
        if self.normalize_frame:
            # make z0 orthogonal. u2 = v2 - proj_u1(v2)
            v1 = z0[:,0,:]
            #u1 = F.normalize(v1, dim=1)
            v1_norm = torch.sqrt((v1*v1).sum(1, keepdims=True))
            u1 = v1 / (v1_norm+EPS)
            v2 = z0[:,1,:]
            v2 = v2 - (v2*u1).sum(1, keepdims=True)*u1
            #u2 = F.normalize(u2, dim=1)
            v2_norm = torch.sqrt((v2*v2).sum(1, keepdims=True))
            u2 = v2 / (v2_norm+EPS)

            # compute the cross product of the two output vectors        
            u3 = torch.cross(u1, u2)
            z0 = torch.stack([u1, u2, u3], dim=1).transpose(1, 2)
        else:
            # z0 = z0.transpose(1, 2)  # z0 : [B, 3(hidden), 3, ...] to [B, 3, 3(hidden), ...]
            z0 = z0.transpose(1, -1)  
            
        '''
            j = Initial x,y,z vector dimension of 3 
            k = Dimension D linearly transformed to 3

            x:  [B, 4dT, C, 3] -> z0: [B, 3(h), C, 3] -> z0: [B, 3, C, 3(h)]
        '''
        if self.dim == 4:
            x_std = torch.einsum('bimj,bjmk->bimk', x, z0)
            # Shape:
            # x:  [B, 4dT, C, 3] 
            # z0: (B, 3, C, 3(h))
            # ->  (B, 4dT, C, 3(h))
        else:
            raise ValueError(f'invalid self.dim: {self.dim}')
            
        # elif self.dim == 3:
        #     x_std = torch.einsum('bij,bjk->bik', x, z0)
        #     # Shape: 
        #     # x:  (B, D, 3),  
        #     # z0: (B, 3, 3) 
        #     # ->  (B, D, 3)

        # elif self.dim == 5:
        #     x_std = torch.einsum('bijmn,bjkmn->bikmn', x, z0)
        #     # Shape:
        #     # x:  (B, 2*D, 3, L, H) 
        #     # z0: (B, 3, 3, L, H) 
        #     # ->  (B, 2*D, 3, L, H)
        
        return x_std, z0

