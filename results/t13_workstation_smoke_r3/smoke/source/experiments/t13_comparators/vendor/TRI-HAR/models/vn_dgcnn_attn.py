import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vn_dgcnn import get_graph_feature
from models.vn_layers import VNLinearLeakyReLU, VNStdFeature, VNLinear
from utils import dim_reshape
from models.vn_attn import VNEncoder

class VNDGCNNEncoder_ATTN(nn.Module):
    def __init__(self, num_neighbors, dims=[1, 21, 21, 42, 85, 341], use_bn=False):
        super().__init__()

        self.num_neighbors = num_neighbors
        self.dims = dims

        layers = []

        for dim_in, dim_out in zip(dims[:-2], dims[1:-1]):
            layers += [VNLinearLeakyReLU(2 * dim_in, dim_out, batch_norm=use_bn, dim=5)]

        layers += [VNLinearLeakyReLU(sum(dims[1:-1]), dims[-1], batch_norm=use_bn, dim=4, share_nonlinearity=True)]

        self.layers = nn.ModuleList(layers)

        self.VNEncoder = VNEncoder(d_model = 8*dims[1], n_heads = 4 , d_ff = 8*dims[1]*4, share_nonlinearity=False, negative_slope=0.0)

    def forward(self, x):
        '''
        input shape: (B, 1, 3, L)
        '''
        x_list = []

        for layer in self.layers[:-1]:
            x = get_graph_feature(x, k=self.num_neighbors)
            x = layer(x)
            x = x.mean(dim=-1)

            x_list += [x]

        x = torch.cat(x_list, dim=1)
        
        # self-attention
        x = self.VNEncoder(x)           # (B, D, 3, L)

        x = self.layers[-1](x)

        return x

'''
replace edge conv to attn
'''
class VNDGCNNEncoder_ATTN_v2(nn.Module):
    def __init__(self, num_neighbors, dims=[1, 21, 21, 42, 85, 341], use_bn=False):
        super().__init__()

        self.num_neighbors = num_neighbors
        self.dims = dims

        layers = []

        for dim_in, dim_out in zip(dims[:-2], dims[1:-1]):
            # layers += [VNLinearLeakyReLU(2 * dim_in, dim_out, batch_norm=use_bn, dim=5)]
            layers += [VNEncoder(d_model = 2 * dim_in,  n_heads = 4, d_ff = dim_out, share_nonlinearity=False, negative_slope=0.2)]

        layers += [VNLinearLeakyReLU(sum(dims[1:-1]), dims[-1], batch_norm=use_bn, dim=4, share_nonlinearity=True)]

        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        '''
        input shape: (B, 1, 3, L)
        '''
        x_list = []

        for layer in self.layers[:-1]:
            x = get_graph_feature(x, k=self.num_neighbors)
            x = layer(x)
            x = x.mean(dim=-1)

            x_list += [x]

        x = torch.cat(x_list, dim=1)

        x = self.layers[-1](x)

        return x

'''
before everything
'''
class VNDGCNNEncoder_ATTN_V3(nn.Module):
    def __init__(self, num_neighbors, dims=[1, 21, 21, 42, 85, 341], use_bn=False):
        super().__init__()

        self.num_neighbors = num_neighbors
        self.dims = dims

        self.vn_linear = VNLinear(dims[0], 256)
        self.VNEncoder = VNEncoder(d_model = 256, n_heads = 4 , d_ff = 256*4, share_nonlinearity=False, negative_slope=0.0)
        self.vn_linear2 = VNLinear(256, dims[0])

        layers = []

        for dim_in, dim_out in zip(dims[:-2], dims[1:-1]):
            layers += [VNLinearLeakyReLU(2 * dim_in, dim_out, batch_norm=use_bn, dim=5)]

        layers += [VNLinearLeakyReLU(sum(dims[1:-1]), dims[-1], batch_norm=use_bn, dim=4, share_nonlinearity=True)]

        self.layers = nn.ModuleList(layers)


    def forward(self, x):
        '''
        input shape: (B, 1, 3, L)
        '''
        x = self.vn_linear(x)
        x = self.VNEncoder(x)
        x = self.vn_linear2(x).contiguous()

        x_list = []

        for layer in self.layers[:-1]:
            x = get_graph_feature(x, k=self.num_neighbors)
            x = layer(x)
            x = x.mean(dim=-1)

            x_list += [x]

        x = torch.cat(x_list, dim=1)
        
        x = self.layers[-1](x)

        return x
    
class VNDGCNN_ATTN(nn.Module):
    def __init__(self, 
                 input_shape, 
                 nb_classes, 
                 num_pos, 
                 num_sensor, 
                 reshape_axis, 
                 num_neighbors, 
                 f_in,
                 f_out):
        super().__init__()
        # input_shape: (B, D, 3, L)

        # 1. (B, 2*f_out, 3, L)
        
        # 2. (B, 1, 3, L*V)

        # 3. (B, P, 3, L*S)

        # 4. (B, S, 3, L*P)
        self.time_length = input_shape[3]

        self.num_neighbors = num_neighbors

        self.num_pos = num_pos
        self.num_sensor = num_sensor
        self.reshape_axis = reshape_axis

        self.f_in = f_in
        self.f_out = f_out

        self.VNDGCNNEncoder_ATTN = VNDGCNNEncoder_ATTN(self.num_neighbors, 
                                             dims=[input_shape[1], 
                                                   self.f_in,
                                                   self.f_in,
                                                   2*self.f_in,
                                                   4*self.f_in,
                                                   self.f_out
                                                   ]
                                            #  dims=[input_shape[1], 21, 21, 42, 85, 341,self.f_out]
                                             ) # 1 to 2

        self.std_feature = VNStdFeature(2*self.f_out, dim=4, normalize_frame=False)

        # self.fc1 = nn.Linear(2*self.f_out*3*self.time_length, 4*nb_classes) 
 
        # self.relu = nn.ReLU()
        
        # self.dropout = nn.Dropout(p=0.2)

        # self.fc_out = nn.Linear(4*nb_classes, nb_classes)      

        self.linear1 = nn.Linear(4*self.f_out*3, 512) 
        self.bn1 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=0.5)
        self.linear2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=0.5)
        self.linear3 = nn.Linear(256, nb_classes)

    def forward(self, x):                                                 # (B, 1, L, 3*V)
        B = x.shape[0]

        # Reshape
        x = dim_reshape(x, self.num_pos, self.num_sensor, self.reshape_axis)                                               

        eq_x = self.VNDGCNNEncoder_ATTN(x)

        eq_x_mean = eq_x.mean(dim=-1, keepdim=True).expand(eq_x.size())
        eq_x_mean_concat = torch.cat((eq_x, eq_x_mean), 1)               

        x, _ = self.std_feature(eq_x_mean_concat)                  

        # x = x.reshape(B, -1)                                     

        # x = self.fc1(x)                                               
        # x = self.relu(x)
        # x = self.dropout(x)
        # out = self.fc_out(x)

        # with max pool
        x = x.reshape(B, -1, self.time_length)          

        x1 = F.adaptive_max_pool1d(x, 1).view(B, -1)
        x2 = F.adaptive_avg_pool1d(x, 1).view(B, -1)
        x = torch.cat((x1, x2), 1)

        x = F.leaky_relu(self.bn1(self.linear1(x)), negative_slope=0.2)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn2(self.linear2(x)), negative_slope=0.2)
        x = self.dp2(x)
        out = self.linear3(x)

        return out