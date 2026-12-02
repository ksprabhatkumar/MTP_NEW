import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .vn_layers import VNLeakyReLU, VNStdFeature, VNLinear

class VNInvAttentionWithContext(nn.Module):
    '''
    Global Temporal Attention from "Human Activity Recognition from Wearable Sensor Data Using Self-Attention" by Mahmud et al.

    Follows the work of Yang et al. [https://www.cs.cmu.edu/~diyiy/docs/naacl16.pdf]
    "Hierarchical Attention Networks for Document Classification"
    by using a context vector to assist the attention
    '''
    def __init__(self, hidden_dim, act_fn="vn_leaky_relu"):
        super(VNInvAttentionWithContext, self).__init__()
        self.fc1 = VNLinear(hidden_dim, hidden_dim)  
        
        if act_fn == "vn_leaky_relu":
            self.activation = VNLeakyReLU(hidden_dim, share_nonlinearity=False, negative_slope=0.2)
        elif act_fn == "vn_relu":
            self.activation = VNLeakyReLU(hidden_dim, share_nonlinearity=False, negative_slope=0.0)
        else:
            raise NotImplementedError
        
        # Invariant Layer for attn_weights
        self.attn_std_feature = VNStdFeature(hidden_dim, dim=4, normalize_frame=False)
        
        self.fc2 = nn.Linear(hidden_dim, 1)        

    def forward(self, x):
        # context = x[:, :-1, :]
        # last = x[:, -1, :]
        '''
        x: (B, D, 3, L)   where   D = d_model =nb_units // 3
        '''
        # First FC
        uit = self.activation(self.fc1(x))                                          # (B, D, 3, L)

        # Invariant Layer 
        # uit_mean = uit.mean(dim=-1, keepdim=True).expand(uit.size())
        # uit = torch.cat((uit, uit_mean), 1)                                       # (B, 2*D, 3, L)

        inv_uit, _ = self.attn_std_feature(uit)                                     # (B, D, 3, L)                                     
       
        # Second FC
        ait = self.fc2(inv_uit.transpose(1, -1)).transpose(1, -1)                                                     # (B, 1, 3, L)
       
        # Applying Attention Weight 
        attn_weights = F.softmax(ait, dim=3)                                      

        out = torch.einsum("b s v l, b d v l -> b s d v", attn_weights, x).squeeze(1)     # (B, D, 3)

        return out
