import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from models.ev_layers import *
from models.ev_util import *

import models.rotm_util as rmutil
from utils import dim_reshape
from .mlp import to_fft_real_img

class TFV_DGCNN(nn.Module):
    def __init__(self, args, num_class, input_shape):
        super(TFV_DGCNN, self).__init__()
        self.args = args
        self.gpu_idx = args.gpu
        self.k = args.num_neighbors
        dim_list = list(range(int(args.rot_order.split('-')[0]), int(args.rot_order.split('-')[1])+1))
        args.dim_list = dim_list
        self.rot_configs = rmutil.init_rot_config(args.seed, dim_list, args.rot_type, args.gpu)
        self.rot_configs['constant_scale'] = args.psi_scale_type

        feat_dim = np.sum(2*np.array(dim_list)+1)
        args.feat_dim = feat_dim
        in_dim = int(args.in_dim)

        
        #########
        self.num_pos = args.num_pos
        self.num_sensor = args.num_sensor
        self.reshape_axis = args.shape

        if args.shape == 1:
            n_feat = 3 * self.num_pos * self.num_sensor
        elif args.shape == 2:
            n_feat = 3 
        elif args.shape == 3:
            n_feat = 3 * self.num_pos
        elif args.shape == 4:
            n_feat = 3 * self.num_sensor

        #########
        if args.psi_scale_type >= 2:
            self.make_feature = MakeHDFeature(self.rot_configs, args, n_feat) # n_feat adjusted as sensor channel instead of 3 (1 * 3 from get_graph_feature_cross)
        else:
            self.scale_params = nn.Parameter(data=torch.Tensor(torch.ones(len(self.rot_configs['dim_list']))), requires_grad=True)
            self.make_feature = lambda x: make_features(x, self.rot_configs, self.scale_params, 2)

        # freq
        self.time_length = input_shape[3]
        # V1
        self.fft_layer = EVLinearLeakyReLU(2*(self.time_length//2+1), self.time_length, args)
        self.time_layer = EVLinearLeakyReLU(self.time_length, self.time_length, args)
        self.fft_time_concat = EVNLinear(2*self.time_length, self.time_length)
        # self.fft_layer = nn.Sequential(
        #     EVNLinear(self.time_length+2, self.time_length),
        #     EVNNonLinearity(self.time_length, args),
        #     EVNLayerNorm(self.time_length, vector_dim=2)
        # )
        # self.time_layer = nn.Sequential(
        #     EVNLinear(self.time_length, self.time_length),
        #     EVNNonLinearity(self.time_length, args),
        #     EVNLayerNorm(self.time_length, vector_dim=2)
        # )

        # V2
        # self.fft_layer = EVLinearLeakyReLU(self.time_length+2, self.time_length, args)
        # self.time_layer = EVLinearLeakyReLU(self.time_length, self.time_length, args)
        # self.fft_time_concat = EVNLinear(2*self.time_length, 2*self.time_length)

        # V3
        # self.fft_layer = EVLinearLeakyReLU(self.time_length+2, self.time_length//2, args)
        # self.time_layer = EVLinearLeakyReLU(self.time_length, self.time_length//2, args)
        # self.fft_time_concat = EVNLinear(self.time_length, self.time_length)     

        midfeat_dim = np.minimum(feat_dim, 8)

        self.conv1 = EVLinearLeakyReLU(n_feat, in_dim//midfeat_dim, args)                   
        self.conv2 = EVLinearLeakyReLU(in_dim//midfeat_dim*2, in_dim//midfeat_dim, args)
        self.conv3 = EVLinearLeakyReLU(in_dim//midfeat_dim*2, 2*in_dim//midfeat_dim, args)
        self.conv4 = EVLinearLeakyReLU(2*in_dim//midfeat_dim*2, 4*in_dim//midfeat_dim, args)

        self.conv5 = EVLinearLeakyReLU(4*in_dim//midfeat_dim+2*in_dim//midfeat_dim+in_dim//midfeat_dim*2, 2*8*in_dim//feat_dim, args)

        self.std_feature = EVNStdFeature(2*8*in_dim//feat_dim*2, args, dim=4, normalize_frame=False)
        self.linear1 = nn.Linear((2*8*in_dim//feat_dim)*4*feat_dim, 8*in_dim//feat_dim)
        
        self.bn1 = nn.BatchNorm1d(8*in_dim//feat_dim)
        self.dp1 = nn.Dropout(p=0.5)
        self.linear2 = nn.Linear(8*in_dim//feat_dim, 4*in_dim//feat_dim)
        self.bn2 = nn.BatchNorm1d(4*in_dim//feat_dim)
        self.dp2 = nn.Dropout(p=0.5)
        self.linear3 = nn.Linear(4*in_dim//feat_dim, num_class)
        
        # without max pool
        # self.fc1 = nn.Linear((1024//feat_dim)*2*8*30, 512) 
 
        # self.relu = nn.ReLU()
        
        # self.dropout = nn.Dropout(p=0.2)

        # self.fc_out = nn.Linear(512, num_class)  

    def forward(self, x):
        x = dim_reshape(x, self.num_pos, self.num_sensor, self.reshape_axis)
        x = x.contiguous()                                               

        batch_size = x.size(0)
        # x = x.unsqueeze(1)
        
        # freq
        x = x.transpose(-1, 1)
        x_freq = to_fft_real_img(x, 1)
        x_freq = self.fft_layer(x_freq)

        x_time = self.time_layer(x)
        x_concat = torch.cat([x_freq, x_time], dim=1)
        x = self.fft_time_concat(x_concat)
        x = x.transpose(1, -1)


        x = get_graph_feature_cross(x, k=self.k)
        x = self.make_feature(x)
        x = self.conv1(x)
        x1 = torch.mean(x, -1)

        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = torch.mean(x, -1)
        
        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = torch.mean(x, -1)
        
        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = torch.mean(x, -1)
        x = torch.cat((x1, x2, x3, x4), dim=1)

        x = self.conv5(x)
        
        num_points = x.size(-1)
        x_mean = x.mean(dim=-1, keepdim=True).expand(x.size())
        x = torch.cat((x, x_mean), 1)
        x, trans = self.std_feature(x)
        inv_feat = x
        x = x.view(batch_size, -1, num_points)
        
        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
        x = torch.cat((x1, x2), 1)
        
        x = F.leaky_relu(self.bn1(self.linear1(x)), negative_slope=self.args.negative_slope)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn2(self.linear2(x)), negative_slope=self.args.negative_slope)
        x = self.dp2(x)
        x = self.linear3(x)

        # without max pool
        # inv_x = x.reshape(batch_size, -1)    
        # x = self.fc1(inv_x)                                               
        # x = self.relu(x)
        # x = self.dropout(x)
        # x = self.fc_out(x)
        
        # return x, inv_feat
        return x
    
    import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from models.ev_layers import *
from models.ev_util import *

import models.rotm_util as rmutil
from utils import dim_reshape
from .mlp import to_fft_real_img

class TFV_DGCNN(nn.Module):
    def __init__(self, args, num_class, input_shape):
        super(TFV_DGCNN, self).__init__()
        self.args = args
        self.gpu_idx = args.gpu
        self.k = args.num_neighbors
        dim_list = list(range(int(args.rot_order.split('-')[0]), int(args.rot_order.split('-')[1])+1))
        args.dim_list = dim_list
        self.rot_configs = rmutil.init_rot_config(args.seed, dim_list, args.rot_type, args.gpu)
        self.rot_configs['constant_scale'] = args.psi_scale_type

        feat_dim = np.sum(2*np.array(dim_list)+1)
        args.feat_dim = feat_dim
        in_dim = int(args.in_dim)

        
        #########
        self.num_pos = args.num_pos
        self.num_sensor = args.num_sensor
        self.reshape_axis = args.shape

        if args.shape == 1:
            n_feat = 3 * self.num_pos * self.num_sensor
        elif args.shape == 2:
            n_feat = 3 
        elif args.shape == 3:
            n_feat = 3 * self.num_pos
        elif args.shape == 4:
            n_feat = 3 * self.num_sensor

        #########
        if args.psi_scale_type >= 2:
            self.make_feature = MakeHDFeature(self.rot_configs, args, n_feat) # n_feat adjusted as sensor channel instead of 3 (1 * 3 from get_graph_feature_cross)
        else:
            self.scale_params = nn.Parameter(data=torch.Tensor(torch.ones(len(self.rot_configs['dim_list']))), requires_grad=True)
            self.make_feature = lambda x: make_features(x, self.rot_configs, self.scale_params, 2)

        # freq
        self.time_length = input_shape[3]
        self.EVN_Data_Embedding_Module = EVN_Data_Embedding_ModuleV5(args, input_shape[3])

        midfeat_dim = np.minimum(feat_dim, 8)

        self.conv1 = EVLinearLeakyReLU(n_feat, in_dim//midfeat_dim, args)                   
        self.conv2 = EVLinearLeakyReLU(in_dim//midfeat_dim*2, in_dim//midfeat_dim, args)
        self.conv3 = EVLinearLeakyReLU(in_dim//midfeat_dim*2, 2*in_dim//midfeat_dim, args)
        self.conv4 = EVLinearLeakyReLU(2*in_dim//midfeat_dim*2, 4*in_dim//midfeat_dim, args)

        self.conv5 = EVLinearLeakyReLU(4*in_dim//midfeat_dim+2*in_dim//midfeat_dim+in_dim//midfeat_dim*2, 2*8*in_dim//feat_dim, args)

        self.std_feature = EVNStdFeature(2*8*in_dim//feat_dim*2, args, dim=4, normalize_frame=False)
        self.linear1 = nn.Linear((2*8*in_dim//feat_dim)*4*feat_dim, 8*in_dim//feat_dim)
        
        self.bn1 = nn.BatchNorm1d(8*in_dim//feat_dim)
        self.dp1 = nn.Dropout(p=0.5)
        self.linear2 = nn.Linear(8*in_dim//feat_dim, 4*in_dim//feat_dim)
        self.bn2 = nn.BatchNorm1d(4*in_dim//feat_dim)
        self.dp2 = nn.Dropout(p=0.5)
        self.linear3 = nn.Linear(4*in_dim//feat_dim, num_class)
        
        # without max pool
        # self.fc1 = nn.Linear((1024//feat_dim)*2*8*30, 512) 
 
        # self.relu = nn.ReLU()
        
        # self.dropout = nn.Dropout(p=0.2)

        # self.fc_out = nn.Linear(512, num_class)  

    def forward(self, x):
        x = dim_reshape(x, self.num_pos, self.num_sensor, self.reshape_axis)
        x = x.contiguous()                                               

        batch_size = x.size(0)
        # x = x.unsqueeze(1)

        x = self.EVN_Data_Embedding_Module(x)           # [B, C, 3, L]

        x = get_graph_feature_cross(x, k=self.k)
        x = self.make_feature(x)
        x = self.conv1(x)
        x1 = torch.mean(x, -1)

        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = torch.mean(x, -1)
        
        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = torch.mean(x, -1)
        
        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = torch.mean(x, -1)
        x = torch.cat((x1, x2, x3, x4), dim=1)

        x = self.conv5(x)
        
        num_points = x.size(-1)
        x_mean = x.mean(dim=-1, keepdim=True).expand(x.size())
        x = torch.cat((x, x_mean), 1)
        x, trans = self.std_feature(x)
        inv_feat = x
        x = x.view(batch_size, -1, num_points)
        
        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
        x = torch.cat((x1, x2), 1)
        
        x = F.leaky_relu(self.bn1(self.linear1(x)), negative_slope=self.args.negative_slope)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn2(self.linear2(x)), negative_slope=self.args.negative_slope)
        x = self.dp2(x)
        x = self.linear3(x)

        # without max pool
        # inv_x = x.reshape(batch_size, -1)    
        # x = self.fc1(inv_x)                                               
        # x = self.relu(x)
        # x = self.dropout(x)
        # x = self.fc_out(x)
        
        # return x, inv_feat
        return x

# time and freq to adjoint space
class EVN_Data_Embedding_ModuleV1(nn.Module):
    def __init__(self, args, time_length):
        super().__init__()
        self.time_length = time_length
        self.fft_layer = EVLinearLeakyReLU(2*(self.time_length//2+1), self.time_length, args)
        self.time_layer = EVLinearLeakyReLU(self.time_length, self.time_length, args)
        self.fft_time_concat = EVNLinear(2*self.time_length, self.time_length)

    def forward(self, x):
        # freq
        x = x.transpose(-1, 1)                          # [B, L, 3, C]
        x_freq = to_fft_real_img(x, 1)
        x_freq = self.fft_layer(x_freq)

        x_time = self.time_layer(x)
        x_tf = torch.cat([x_freq, x_time], dim=1)
        x_tf = self.fft_time_concat(x_tf)

        #residual
        x_tf = x_tf.transpose(1, -1)                           

        return x_tf.contiguous()

# V1 with layernorm
class EVN_Data_Embedding_ModuleV2(nn.Module):
    def __init__(self, args, time_length):
        super().__init__()
        self.time_length = time_length
        self.fft_layer = nn.Sequential(
            EVNLinear(self.time_length+2, self.time_length),
            EVNNonLinearity(self.time_length, args),
            EVNLayerNorm(self.time_length, vector_dim=2)
        )
        self.time_layer = nn.Sequential(
            EVNLinear(self.time_length, self.time_length),
            EVNNonLinearity(self.time_length, args),
            EVNLayerNorm(self.time_length, vector_dim=2)
        )
        self.fft_time_concat = EVNLinear(2*self.time_length, self.time_length)

    def forward(self, x):
        # freq
        x = x.transpose(-1, 1)                          # [B, L, 3, C]
        x_freq = to_fft_real_img(x, 1)
        x_freq = self.fft_layer(x_freq)

        x_time = self.time_layer(x)
        x_tf = torch.cat([x_freq, x_time], dim=1)
        x_tf = self.fft_time_concat(x_tf)

        x_tf = x_tf.transpose(1, -1)                           

        return x_tf.contiguous()

# V1 with residual connection
class EVN_Data_Embedding_ModuleV3(nn.Module):
    def __init__(self, args, time_length):
        super().__init__()
        self.time_length = time_length
        self.fft_layer = EVLinearLeakyReLU(2*(self.time_length//2+1), self.time_length, args)
        self.time_layer = EVLinearLeakyReLU(self.time_length, self.time_length, args)
        self.fft_time_concat = EVNLinear(2*self.time_length, self.time_length)

    def forward(self, x):
        # freq
        x = x.transpose(-1, 1)                          # [B, L, 3, C]
        x_freq = to_fft_real_img(x, 1)
        x_freq = self.fft_layer(x_freq)

        x_time = self.time_layer(x)
        x_tf = torch.cat([x_freq, x_time], dim=1)
        x_tf = self.fft_time_concat(x_tf)

        #residual
        x = x_time + x_tf
        x = x.transpose(1, -1)                           

        return x.contiguous()

# in patches 
class EVN_Data_Embedding_ModuleV4(nn.Module):
    def __init__(self, args, time_length, num_channels):
        super().__init__()
        self.L = time_length
        self.C = num_channels

        self.tau = args.tau
        self.T = self.L // self.tau
        self.d = args.mlp_har_dim
        assert self.L % self.tau == 0, "L must be divisible by tau"

        self.linear_t = EVNLinear(self.tau, self.d)
        self.linear_f = EVNLinear(2*(self.tau//2+1), self.d)
        # self.linear_f = VNLinear(2*self.tau, d)
        
        self.layer_norm_t = EVNLayerNorm(self.d, vector_dim=2) # eps=1e-05    
        self.layer_norm_f = EVNLayerNorm(self.d, vector_dim=2)

        self.relu_t = EVNNonLinearity(self.d, args)
        self.relu_f = EVNNonLinearity(self.d, args)

        self.linear_out = EVNLinear(2*self.d, 2*self.d)

    def forward(self, x):
        B = x.size(0)                                                  
        T = self.L // self.tau

        x = x.transpose(-1, 1)                                          # [B, L, 3, C]
        x = x.view(B, self.tau, T, 3, self.C)                           # [B, tau, T, 3, C]

        x_fft_pair = to_fft_real_img(x, 1)                              # [B, f+1, T, 3, C]
        
        # separate FC + Norm + ReLU
        x_t = self.relu_t(self.layer_norm_t(self.linear_t(x)))
        x_f = self.relu_f(self.layer_norm_f(self.linear_f(x_fft_pair))) 

        # concat
        x_concat = torch.cat([x_t, x_f], dim=1)                         # [B, 2d, T, 3, C]
        out = self.linear_out(x_concat)                                 # [B, 2d, T, 3, C]
        out = out.reshape(B, self.d*T*2, 3, self.C)                        # [B, 2dT, 3, C]
        out = out.transpose(1,-1)                                       # [B, C, 3, 2dT]

        return out.contiguous()
    
# only encoding freq
class EVN_Data_Embedding_ModuleV5(nn.Module):
    def __init__(self, args, time_length):
        super().__init__()
        self.time_length = time_length
        self.fft_layer = EVLinearLeakyReLU(2*(self.time_length//2+1), self.time_length, args)
        self.time_layer = EVLinearLeakyReLU(self.time_length, self.time_length, args)
        self.fft_time_concat = EVNLinear(2*self.time_length, self.time_length)

    def forward(self, x):
        # freq
        x = x.transpose(-1, 1)                          # [B, L, 3, C]
        x_freq = to_fft_real_img(x, 1)
        x_freq = self.fft_layer(x_freq)

        x_tf = torch.cat([x_freq, x], dim=1)
        x_tf = self.fft_time_concat(x_tf)

        #residual
        x_tf = x_tf.transpose(1, -1)                           

        return x_tf.contiguous()